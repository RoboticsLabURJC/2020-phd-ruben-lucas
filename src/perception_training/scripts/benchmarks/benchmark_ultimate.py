import sys
import os
import glob
import cv2
import numpy as np
import json
import torch
import torchvision.transforms as transforms
import pandas as pd
import warnings
from pathlib import Path
import torch.nn.functional as F

warnings.simplefilter('ignore', np.RankWarning)

# Setup paths
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(project_root, 'models/yolop/retrained_yolop_models'))

from lib.models import get_net
from lib.config import cfg

# Check sys.argv early for --local_pbench flag
if "--local_pbench" in sys.argv:
    sys.path.insert(0, project_root)
    import perceptions_benchmark_automatic as p_bench
    print(">>> Using LOCAL perceptions_benchmark_automatic.py from repository root")
else:
    sys.path.append("/home/ruben/Desktop/unibotics/src/RL-Studio")
    import rl_studio.envs.carla.utils.perceptions_benchmark_automatic as p_bench
    print(">>> Using ORIGINAL perceptions_benchmark_automatic.py from RL-Studio")

def calculate_iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    uni = np.logical_or(pred, gt).sum()
    return inter / (uni + 1e-6)

def is_curve(gt_points, threshold=15.0):
    if len(gt_points) < 5:
        return False
    p_first = np.array(gt_points[0])
    p_last = np.array(gt_points[-1])
    line_vec = p_last - p_first
    line_len = np.linalg.norm(line_vec)
    if line_len == 0:
        return False
    line_unit = line_vec / line_len
    max_dist = 0.0
    for pt in gt_points:
        v = np.array(pt) - p_first
        proj_len = np.dot(v, line_unit)
        perp_vec = v - proj_len * line_unit
        perp_dist = np.linalg.norm(perp_vec)
        if perp_dist > max_dist:
            max_dist = perp_dist
    return max_dist > threshold

def get_curve_direction(gt_points):
    if len(gt_points) < 5:
        return "straight"
    if not is_curve(gt_points):
        return "straight"
    # Sort points bottom-up (Y descending)
    sorted_points = sorted(gt_points, key=lambda p: p[1], reverse=True)
    # Compare far point X with close point X
    dx = sorted_points[-1][0] - sorted_points[0][0]
    return "left" if dx < 0 else "right"

def evaluate_model_on_dataset(weight_path, model_name="YOLOP"):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # Clean the global perceptions_benchmark model state to force loading of the selected weights file
    p_bench.yolop_lines_model = None
    p_bench.current_weight_path = None
    p_bench.init_model(weight_path)
    
    model = p_bench.yolop_lines_model
    model.to(device).eval()
    
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([transforms.ToTensor(), normalize])
    
    raw_data_dir = os.path.join(project_root, "datasets/raw_data")
    towns = ['Town01', 'Town02', 'Town06', 'Town04']
    
    results = []
    
    for town in towns:
        town_dir = os.path.join(raw_data_dir, town)
        labels_json_path = os.path.join(town_dir, "labels.json")
        if not os.path.exists(labels_json_path):
            continue
            
        with open(labels_json_path, 'r') as f:
            town_labels = json.load(f)
            
        rgb_files = sorted(glob.glob(os.path.join(town_dir, "rgb/*.png")))
        print(f"Evaluating {model_name} on {town} ({len(rgb_files)} images)...")
        
        for rgb_path in rgb_files:
            fname = os.path.basename(rgb_path)
            frame_id = fname.replace('rgb_', '').replace('.png', '')
            frame_key = f"rgb_{frame_id}"
            
            # 1. Get ground truth centers
            gt_points = town_labels.get(frame_key, [])
            geom_type = "straight"
            if gt_points:
                if is_curve(gt_points):
                    geom_type = get_curve_direction(gt_points)
                    
            # 2. Get ground truth segmentation masks
            seg_path = os.path.join(town_dir, f"seg/seg_{frame_id}.png")
            if not os.path.exists(seg_path):
                continue
                
            seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
            seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
            
            da_gt = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8)
            da_gt = cv2.morphologyEx(da_gt, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
            ll_gt = (seg_class == 6).astype(np.uint8)
            
            # 3. YOLOP Inference (Raw segmentations)
            img_bgr = cv2.imread(rgb_path)
            h0, w0 = img_bgr.shape[:2]
            img_tensor = transform(cv2.resize(img_bgr, (640, 640))).to(device).unsqueeze(0)
            img_tensor = img_tensor.to(next(model.parameters()).dtype)
            
            with torch.no_grad():
                _, da_out, ll_out = model(img_tensor)
                
            da_p = F.interpolate(da_out, size=(h0, w0), mode='bilinear')
            ll_p = F.interpolate(ll_out, size=(h0, w0), mode='bilinear')
            _, da_m = torch.max(da_p, 1)
            _, ll_m = torch.max(ll_p, 1)
            
            da_pred = da_m.squeeze().cpu().numpy()
            ll_pred = ll_m.squeeze().cpu().numpy()
            
            da_iou = calculate_iou(da_pred, da_gt)
            ll_iou = calculate_iou(ll_pred, ll_gt)
            
            # 4. Center-line extraction using the custom RL-Studio postprocessing logic
            p_bench._g_prev_filtered_points = None
            p_bench._g_consecutive_jumps = 0
            detect_lines_results = p_bench.detect_lines(img_bgr, "yolop_v1_clean_optimized", "none", rgb_path,
                                                        prev_left_contour=None, prev_right_contour=None)
            center_lanes = detect_lines_results[2]
            
            # 5. Measure Center-Line Error
            avg_error = float('inf')
            points_compared = 0
            if gt_points and center_lanes is not None and len(center_lanes) > 0:
                total_error = 0
                for det_p in center_lanes:
                    y_diffs = np.abs(np.array(gt_points)[:, 1] - det_p[1])
                    if len(y_diffs) > 0:
                        closest_idx = np.argmin(y_diffs)
                        if y_diffs[closest_idx] < 15:
                            error = abs(gt_points[closest_idx][0] - det_p[0])
                            total_error += error
                            points_compared += 1
                avg_error = total_error / points_compared if points_compared > 0 else float('inf')
                
            center_success = (avg_error < 45 and points_compared > 0)
            
            # 6. Classification stats
            poor_line = (ll_iou < 0.15)
            good_line = (center_success or ll_iou >= 0.15)
            
            poor_da = (da_iou < 0.85)
            good_da = (da_iou >= 0.85)
            
            results.append({
                'Model': model_name,
                'Town': town,
                'Frame': fname,
                'Geometry': geom_type,
                'DA_IoU': da_iou,
                'LL_IoU': ll_iou,
                'Center_Error': avg_error if points_compared > 0 else -1.0,
                'Center_Success': 1 if center_success else 0,
                'Poor_Line': 1 if poor_line else 0,
                'Good_Line': 1 if good_line else 0,
                'Poor_DA': 1 if poor_da else 0,
                'Good_DA': 1 if good_da else 0
            })
            
    return pd.DataFrame(results)

def generate_report(df_baseline, df_new, out_path="scripts/benchmark_results/ultimate_report.md"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_all = pd.concat([df_baseline, df_new], ignore_index=True)
    
    with open(out_path, "w") as f:
        f.write("# Ultimate Perception Network Benchmarking Report\n\n")
        f.write("This report provides an objective, multi-dimensional evaluation comparing the YOLOPv2 baseline and your newly retrained model.\n\n")
        
        # -------------------------------------------------------------
        # Section 1: Overview and Overall Success Rates
        # -------------------------------------------------------------
        f.write("## 1. Overall Key Performance Indicators (KPIs)\n\n")
        
        kpis = []
        for model in df_all['Model'].unique():
            sub = df_all[df_all['Model'] == model]
            total = len(sub)
            success_centers = sub['Center_Success'].mean() * 100
            poor_line_pct = sub['Poor_Line'].mean() * 100
            good_line_pct = sub['Good_Line'].mean() * 100
            poor_da_pct = sub['Poor_DA'].mean() * 100
            good_da_pct = sub['Good_DA'].mean() * 100
            
            kpis.append({
                'Model': model,
                'Avg DA IoU': sub['DA_IoU'].mean(),
                'Avg LL IoU': sub['LL_IoU'].mean(),
                'Center Success Rate (%)': f"{success_centers:.2f}%",
                'Failed Centers (%)': f"{100 - success_centers:.2f}%",
                'Poor Lines (%)': f"{poor_line_pct:.2f}%",
                'Good Lines (%)': f"{good_line_pct:.2f}%",
                'Poor DA (%)': f"{poor_da_pct:.2f}%",
                'Good DA (%)': f"{good_da_pct:.2f}%"
            })
            
        f.write(pd.DataFrame(kpis).to_markdown(index=False) + "\n\n")
        
        # -------------------------------------------------------------
        # Section 2: Performance by Town
        # -------------------------------------------------------------
        f.write("## 2. Performance Breakdown by CARLA Town\n\n")
        town_stats = []
        for (model, town), sub in df_all.groupby(['Model', 'Town']):
            success_centers = sub['Center_Success'].mean() * 100
            town_stats.append({
                'Model': model,
                'Town': town,
                'DA IoU': sub['DA_IoU'].mean(),
                'LL IoU': sub['LL_IoU'].mean(),
                'Center Success (%)': f"{success_centers:.1f}%",
                'Poor Lines (%)': f"{(sub['Poor_Line'].mean() * 100):.1f}%",
                'Poor DA (%)': f"{(sub['Poor_DA'].mean() * 100):.1f}%"
            })
        f.write(pd.DataFrame(town_stats).to_markdown(index=False) + "\n\n")
        
        # -------------------------------------------------------------
        # Section 3: Curves vs. Straights
        # -------------------------------------------------------------
        f.write("## 3. Geometry Analysis: Curves vs. Straights\n\n")
        geom_stats = []
        for (model, geom), sub in df_all.groupby(['Model', 'Geometry']):
            success_centers = sub['Center_Success'].mean() * 100
            geom_stats.append({
                'Model': model,
                'Geometry/Direction': geom,
                'Samples': len(sub),
                'DA IoU': sub['DA_IoU'].mean(),
                'LL IoU': sub['LL_IoU'].mean(),
                'Center Success (%)': f"{success_centers:.1f}%",
                'Poor Lines (%)': f"{(sub['Poor_Line'].mean() * 100):.1f}%"
            })
        f.write(pd.DataFrame(geom_stats).to_markdown(index=False) + "\n\n")
        
        # -------------------------------------------------------------
        # Section 4: Town-Specific Geometry
        # -------------------------------------------------------------
        f.write("## 4. Cross-Analysis: Curves vs. Straights per Town\n\n")
        cross_stats = []
        for (model, town, geom), sub in df_all.groupby(['Model', 'Town', 'Geometry']):
            success_centers = sub['Center_Success'].mean() * 100
            cross_stats.append({
                'Model': model,
                'Town': town,
                'Geometry': geom,
                'LL IoU': sub['LL_IoU'].mean(),
                'Center Success (%)': f"{success_centers:.1f}%"
            })
        # Pivot table for comparison
        cross_df = pd.DataFrame(cross_stats)
        pivot_ll = cross_df.pivot(index=['Town', 'Geometry'], columns='Model', values='LL IoU').reset_index()
        pivot_center = cross_df.pivot(index=['Town', 'Geometry'], columns='Model', values='Center Success (%)').reset_index()
        
        f.write("### Lane Line IoU Comparison:\n")
        f.write(pivot_ll.to_markdown(index=False) + "\n\n")
        
        f.write("### Post-processed Center Line Success Comparison:\n")
        f.write(pivot_center.to_markdown(index=False) + "\n\n")
        
    print(f"Ultimate report successfully generated and saved to {out_path}!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Ultimate Perception Benchmark')
    parser.add_argument('--baseline', default="models/yolop/retrained_yolop_models/weights/retrained_v1.pth", help='Path to baseline weights')
    parser.add_argument('--new_model', default="models/yolop/retrained_yolop_models/runs/BddDataset/checkpoint.pth", help='Path to new model weights')
    parser.add_argument('--local_pbench', action='store_true', help='Use perceptions_benchmark_automatic.py from repository root')
    args_bench = parser.parse_args()
    
    baseline = args_bench.baseline
    new_model = args_bench.new_model
    
    baseline_name = os.path.basename(baseline)
    
    print("=================================================================")
    print(" Running Ultimate Perception Network Benchmark Suite             ")
    print("=================================================================")
    
    print(f"\n>>> Phase 1: Evaluating Baseline model ({baseline_name})...")
    df_baseline = evaluate_model_on_dataset(baseline, f"Baseline ({baseline_name})")
    
    print("\n>>> Phase 2: Evaluating New model (epoch-30)...")
    df_new = evaluate_model_on_dataset(new_model, "New Retrained (epoch-30)")
    
    print("\n>>> Phase 3: Generating comprehensive Multi-Dimensional Report...")
    generate_report(df_baseline, df_new)
    
    print("\n=================================================================")
    print(" Ultimate Benchmark Complete! Report is at:                      ")
    print(" scripts/benchmark_results/ultimate_report.md                    ")
    print("=================================================================")
