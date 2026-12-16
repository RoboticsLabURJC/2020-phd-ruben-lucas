import sys
import os
import glob
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
import pandas as pd
import warnings
from pathlib import Path

warnings.simplefilter('ignore', np.RankWarning)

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
    try:
        checkpoint = torch.load(weight_path, map_location=device)
        model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
        model.to(device).eval()
        return model
    except Exception as e:
        print(f"Error loading {weight_path}: {e}")
        return None

def run_production_benchmark(weights_dir):
    device = torch.device('cpu')
    bench_dir = os.path.join(project_root, "scripts", "carla_benchmark_set")
    if not os.path.exists(bench_dir):
        print("Error: benchmark set not found. Run scripts/benchmark.py first.")
        return

    rgb_files = sorted(glob.glob(os.path.join(bench_dir, "*rgb*.png")))
    # Recursively find all .pth files in the weights directory and its subdirectories
    model_paths = sorted(glob.glob(os.path.join(weights_dir, "**/*.pth"), recursive=True))
    
    results = []
    
    # Process models one by one to save VRAM
    for m_path in model_paths:
        # Use relative path to maintain folder hierarchy and avoid duplicate filename conflicts
        m_name = os.path.relpath(m_path, weights_dir)
        print(f"Benchmarking model: {m_name}...")
        model = load_model(m_path, device)
        if model is None: continue
        
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        transform = transforms.Compose([transforms.ToTensor(), normalize])
        
        model_scores = []
        for rgb_path in rgb_files:
            fname = os.path.basename(rgb_path)
            town = fname.split('_')[0]
            seg_path = os.path.join(bench_dir, fname.replace('rgb_', 'seg_'))
            
            seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
            seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
            da_gt = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8)
            da_gt = cv2.morphologyEx(da_gt, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
            ll_gt = (seg_class == 6).astype(np.uint8)
            
            img_bgr = cv2.imread(rgb_path)
            h0, w0 = img_bgr.shape[:2]
            img_tensor = transform(cv2.resize(img_bgr, (640, 640))).to(device).unsqueeze(0)
            
            with torch.no_grad():
                _, da_out, ll_out = model(img_tensor)
            
            da_p = F.interpolate(da_out, size=(h0, w0), mode='bilinear')
            ll_p = F.interpolate(ll_out, size=(h0, w0), mode='bilinear')
            _, da_m = torch.max(da_p, 1)
            _, ll_m = torch.max(ll_p, 1)
            
            da_m = da_m.squeeze().cpu().numpy()
            ll_m = ll_m.squeeze().cpu().numpy()
            
            model_scores.append({
                'Model': m_name,
                'Town': town,
                'DA_IoU': calculate_iou(da_m, da_gt),
                'LL_IoU': calculate_iou(ll_m, ll_gt)
            })
        
        results.extend(model_scores)
        # Clear VRAM for next model
        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    
    # Aggregate summary
    summary = df.groupby('Model')[['DA_IoU', 'LL_IoU']].mean()
    summary = (summary * 100).round(2).astype(str) + '%'
    
    print("\n" + "="*80)
    print("                 PRODUCTION MODELS BENCHMARK SUMMARY (100 CARLA Images)")
    print("="*80)
    print(summary.to_string())
    print("="*80)
    
    # Suggestion logic
    best_da = df.groupby('Model')['DA_IoU'].mean().idxmax()
    best_ll = df.groupby('Model')['LL_IoU'].mean().idxmax()
    
    print(f"\nCRITICAL ANALYSIS:")
    print(f"-> For Drivable Area (Shadows/Geometry): '{best_da}' is the superior starting point.")
    print(f"-> For Lane Lines (Precision/Borders):  '{best_ll}' is the superior starting point.")
    print(f"\nRecommendation: Use '{best_da}' as your backbone base, but merge it with the LL head weights of '{best_ll}'.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 scripts/production_benchmark.py <weights_dir>")
    else:
        run_production_benchmark(sys.argv[1])
