import sys
import os
import glob
import cv2
import numpy as np
import shutil
import torch
import torchvision.transforms as transforms
import pandas as pd
import warnings
from pathlib import Path

warnings.simplefilter('ignore', np.RankWarning)

# Ensure YOLOP is in path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(project_root, 'models/yolop/retrained_yolop_models'))
from lib.models import get_net
from lib.config import cfg
import torch.nn.functional as F

def calculate_iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    uni = np.logical_or(pred, gt).sum()
    return inter / (uni + 1e-6)

def load_model(weight_path, device):
    model = get_net(cfg)
    checkpoint = torch.load(weight_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
    model.to(device).eval()
    return model

def build_benchmark_dataset(num_per_town=50):
    """Creates a fixed benchmark dataset of pure CARLA images from raw_data."""
    bench_dir = os.path.join(project_root, "scripts", "carla_benchmark_set")
    if os.path.exists(bench_dir):
        return bench_dir
        
    os.makedirs(bench_dir)
    print(f"Building fixed CARLA benchmark set ({num_per_town} images per town)...")
    
    for town in ['Town01', 'Town02']:
        raw_rgb_dir = os.path.join(project_root, f"datasets/raw_data/{town}/rgb")
        rgb_files = sorted(glob.glob(os.path.join(raw_rgb_dir, "*.png")))
        
        # Sample evenly across the collected frames to get a mix of straights and curves
        if len(rgb_files) > num_per_town:
            indices = np.linspace(0, len(rgb_files)-1, num_per_town, dtype=int)
            selection = [rgb_files[i] for i in indices]
        else:
            selection = rgb_files
            
        for rgb_path in selection:
            fname = os.path.basename(rgb_path)
            frame_id = fname.replace('rgb_', '').replace('.png', '')
            seg_path = os.path.join(project_root, f"datasets/raw_data/{town}/seg/seg_{frame_id}.png")
            
            if os.path.exists(seg_path):
                new_fname = f"{town}_{fname}"
                shutil.copy(rgb_path, os.path.join(bench_dir, new_fname))
                shutil.copy(seg_path, os.path.join(bench_dir, new_fname.replace('rgb_', 'seg_')))
                
    return bench_dir

def run_unified_benchmark(baseline_weights, new_weights, out_dir_name="benchmark_results"):
    device = torch.device('cpu')
    out_dir = os.path.join(project_root, "scripts", out_dir_name)
    
    if os.path.exists(out_dir): shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "overlays"), exist_ok=True)
    
    bench_dir = build_benchmark_dataset()
    rgb_files = sorted(glob.glob(os.path.join(bench_dir, "*rgb*.png")))
    
    print("\nLoading Models...")
    model_orig = load_model(baseline_weights, device)
    model_new = load_model(new_weights, device)
    
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([transforms.ToTensor(), normalize])
    
    results = []
    print(f"Evaluating {len(rgb_files)} Pure CARLA images...")
    
    for rgb_path in rgb_files:
        fname = os.path.basename(rgb_path)
        town = fname.split('_')[0]
        seg_fname = fname.replace('rgb_', 'seg_')
        seg_path = os.path.join(bench_dir, seg_fname)
        
        # Load Pure CARLA Ground Truth
        seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
        seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
        
        da_gt = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8)
        da_gt = cv2.morphologyEx(da_gt, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        ll_gt = (seg_class == 6).astype(np.uint8)
        
        # Inference
        img_bgr = cv2.imread(rgb_path)
        h0, w0 = img_bgr.shape[:2]
        img_tensor = transform(cv2.resize(img_bgr, (640, 640))).to(device).unsqueeze(0)
        
        with torch.no_grad():
            _, da_orig, ll_orig = model_orig(img_tensor)
            _, da_new, ll_new = model_new(img_tensor)
            
        def get_masks(da_out, ll_out):
            da_p = F.interpolate(da_out, size=(h0, w0), mode='bilinear')
            ll_p = F.interpolate(ll_out, size=(h0, w0), mode='bilinear')
            _, da_m = torch.max(da_p, 1)
            _, ll_m = torch.max(ll_p, 1)
            return da_m.squeeze().cpu().numpy(), ll_m.squeeze().cpu().numpy()
            
        da_orig_m, ll_orig_m = get_masks(da_orig, ll_orig)
        da_new_m, ll_new_m = get_masks(da_new, ll_new)
        
        # Metrics
        results.append({
            'Image': fname,
            'Town': town,
            'Base_DA': calculate_iou(da_orig_m, da_gt),
            'New_DA': calculate_iou(da_new_m, da_gt),
            'Base_LL': calculate_iou(ll_orig_m, ll_gt),
            'New_LL': calculate_iou(ll_new_m, ll_gt)
        })
        
        # Save Overlay for the Montage (Only saving the new model for brevity, or we can save all)
        # We will save the side-by-side row directly to save space
        img_gt = img_bgr.copy()
        img_gt[da_gt > 0] = img_gt[da_gt > 0] * 0.7 + np.array([0, 255, 0]) * 0.3
        img_gt[ll_gt > 0] = img_gt[ll_gt > 0] * 0.5 + np.array([0, 0, 255]) * 0.5
        cv2.putText(img_gt, "CARLA GT", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        
        img_o = img_bgr.copy()
        img_o[da_orig_m > 0] = img_o[da_orig_m > 0] * 0.7 + np.array([0, 255, 0]) * 0.3
        img_o[ll_orig_m > 0] = img_o[ll_orig_m > 0] * 0.5 + np.array([0, 0, 255]) * 0.5
        cv2.putText(img_o, "Baseline (BDD100k)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        
        img_n = img_bgr.copy()
        img_n[da_new_m > 0] = img_n[da_new_m > 0] * 0.7 + np.array([0, 255, 0]) * 0.3
        img_n[ll_new_m > 0] = img_n[ll_new_m > 0] * 0.5 + np.array([0, 0, 255]) * 0.5
        cv2.putText(img_n, "Retrained (CARLA)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        
        row = cv2.hconcat([img_gt, img_o, img_n])
        cv2.imwrite(os.path.join(out_dir, "overlays", fname), row)

    # ---------------------------------------------------------
    # AGGREGATE METRICS & PRINT TABLE
    # ---------------------------------------------------------
    df = pd.DataFrame(results)
    df['DA_Improvement'] = df['New_DA'] - df['Base_DA']
    df['LL_Improvement'] = df['New_LL'] - df['Base_LL']
    
    town_summary = df.groupby('Town')[['Base_DA', 'New_DA', 'DA_Improvement', 'Base_LL', 'New_LL', 'LL_Improvement']].mean()
    global_summary = df[['Base_DA', 'New_DA', 'DA_Improvement', 'Base_LL', 'New_LL', 'LL_Improvement']].mean()
    global_summary.name = 'GLOBAL (All Towns)'
    
    summary = pd.concat([town_summary, global_summary.to_frame().T])
    # Format as percentages
    summary = (summary * 100).round(2).astype(str) + '%'
    
    print("\n" + "="*85)
    print("                      UNIFIED BENCHMARK RESULTS (100 CARLA Images)")
    print("="*85)
    print(summary.to_string())
    print("="*85)
    
    df.to_csv(os.path.join(out_dir, "full_metrics.csv"), index=False)
    
    # ---------------------------------------------------------
    # CREATE MONTAGE
    # ---------------------------------------------------------
    overlay_files = sorted(glob.glob(os.path.join(out_dir, "overlays", "*.png")))
    # Pick 5 evenly spaced images
    if len(overlay_files) >= 5:
        indices = np.linspace(0, len(overlay_files)-1, 5, dtype=int)
        montage_files = [overlay_files[i] for i in indices]
        rows = [cv2.imread(f) for f in montage_files]
        montage = cv2.vconcat(rows)
        cv2.imwrite(os.path.join(out_dir, "benchmark_montage.jpg"), montage)
        print(f"Montage saved to: {os.path.join(out_dir, 'benchmark_montage.jpg')}")

    print(f"Full benchmark data available in: {out_dir}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 scripts/benchmark.py <baseline_weights> <new_weights>")
    else:
        run_unified_benchmark(sys.argv[1], sys.argv[2])
