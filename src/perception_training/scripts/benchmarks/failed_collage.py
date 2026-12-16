import os
import sys
import glob
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
import torch.nn.functional as F

# 1. SETUP PATHS AND DYNAMIC IMPORTS
project_root = "/home/ruben/Desktop/unibotics/src/yolopV2-Carla"
sys.path.append(os.path.join(project_root, 'models/yolop/retrained_yolop_models'))

# Import original RL-Studio perception module
sys.path.append("/home/ruben/Desktop/unibotics/src/RL-Studio")
import rl_studio.envs.carla.utils.perceptions_benchmark_automatic as original_pbench

# Import local tangent-enforced/foreground-weighted perception module
sys.path.insert(0, project_root)
import perceptions_benchmark_automatic as local_pbench

# Set device
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def calculate_iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    uni = np.logical_or(pred, gt).sum()
    return inter / (uni + 1e-6)

def run_diagnostic_benchmark(weight_path):
    print("==========================================================")
    print(" Running Dual-Perception Diagnostic Benchmark & Collage   ")
    print("==========================================================")
    
    # Initialize both backends with the same weights
    print(">>> Initializing Original RL-Studio Backend...")
    original_pbench.init_model(weight_path)
    print(">>> Initializing Local Tangent-Enforced Backend...")
    local_pbench.init_model(weight_path)
    
    bench_dir = os.path.join(project_root, "scripts", "carla_benchmark_set")
    rgb_files = sorted(glob.glob(os.path.join(bench_dir, "*rgb*.png")))
    
    if not rgb_files:
        print("ERROR: No benchmark images found in scripts/carla_benchmark_set/")
        return
        
    print(f">>> Found {len(rgb_files)} high-signal images. Starting evaluations...")
    
    # Categories to capture
    improved = []
    worsened = []
    persistent_fail = []
    
    # We will evaluate all 100 images
    for idx, rgb_path in enumerate(rgb_files):
        fname = os.path.basename(rgb_path)
        seg_path = os.path.join(bench_dir, fname.replace('rgb_', 'seg_'))
        
        # Load GT segmentations and find ground truth curve center points
        seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
        seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
        da_gt = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8)
        ll_gt = (seg_class == 6).astype(np.uint8)
        
        # Find GT points (center of LL mask at each y coordinate)
        gt_points = []
        for y in range(0, seg_class.shape[0], 10):
            xs = np.where(ll_gt[y, :] > 0)[0]
            if len(xs) > 0:
                gt_points.append([int(np.mean(xs)), y])
                
        img_bgr = cv2.imread(rgb_path)
        
        # 1. RUN ORIGINAL PERCEPTION
        # We need to temporarily force the global models in p_bench
        original_pbench.yolop_lines_model = original_pbench.yolop_lines_model.to(device)
        orig_results = original_pbench.detect_lines(img_bgr, "yolop_v1_clean_optimized", "none", rgb_path,
                                                    prev_left_contour=None, prev_right_contour=None)
        orig_center = orig_results[2]
        
        # Calculate original centerline error
        orig_error = float('inf')
        orig_points_compared = 0
        if gt_points and orig_center is not None and len(orig_center) > 0:
            total_err = 0
            for det_p in orig_center:
                y_diffs = np.abs(np.array(gt_points)[:, 1] - det_p[1])
                if len(y_diffs) > 0:
                    closest_idx = np.argmin(y_diffs)
                    if y_diffs[closest_idx] < 15:
                        total_err += abs(gt_points[closest_idx][0] - det_p[0])
                        orig_points_compared += 1
            orig_error = total_err / orig_points_compared if orig_points_compared > 0 else float('inf')
        orig_success = (orig_error < 45 and orig_points_compared > 0)
        
        # 2. RUN LOCAL PERCEPTION
        local_pbench.yolop_lines_model = local_pbench.yolop_lines_model.to(device)
        local_results = local_pbench.detect_lines(img_bgr, "yolop_v1_clean_optimized", "none", rgb_path,
                                                 prev_left_contour=None, prev_right_contour=None)
        local_center = local_results[2]
        
        # Calculate local centerline error
        local_error = float('inf')
        local_points_compared = 0
        if gt_points and local_center is not None and len(local_center) > 0:
            total_err = 0
            for det_p in local_center:
                y_diffs = np.abs(np.array(gt_points)[:, 1] - det_p[1])
                if len(y_diffs) > 0:
                    closest_idx = np.argmin(y_diffs)
                    if y_diffs[closest_idx] < 15:
                        total_err += abs(gt_points[closest_idx][0] - det_p[0])
                        local_points_compared += 1
            local_error = total_err / local_points_compared if local_points_compared > 0 else float('inf')
        local_success = (local_error < 45 and local_points_compared > 0)
        
        # Draw visualization overlays for saving
        # Ground Truth Overlay
        vis_gt = img_bgr.copy()
        vis_gt[da_gt > 0] = vis_gt[da_gt > 0] * 0.7 + np.array([0, 255, 0]) * 0.3
        vis_gt[ll_gt > 0] = vis_gt[ll_gt > 0] * 0.5 + np.array([0, 0, 255]) * 0.5
        
        # Original overlay
        vis_orig = img_bgr.copy()
        # Draw original center points
        if orig_center is not None:
            for p in orig_center:
                cv2.circle(vis_orig, (int(p[0]), int(p[1])), 3, (0, 0, 255) if not orig_success else (0, 255, 0), -1)
        color = (0, 255, 0) if orig_success else (0, 0, 255)
        text = f"ORIG: {'OK' if orig_success else 'FAIL'} ({orig_error:.1f}px)"
        cv2.putText(vis_orig, text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Local overlay
        vis_local = img_bgr.copy()
        # Draw local center points
        if local_center is not None:
            for p in local_center:
                cv2.circle(vis_local, (int(p[0]), int(p[1])), 3, (0, 0, 255) if not local_success else (0, 255, 0), -1)
        color = (0, 255, 0) if local_success else (0, 0, 255)
        text = f"LOCAL: {'OK' if local_success else 'FAIL'} ({local_error:.1f}px)"
        cv2.putText(vis_local, text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        record = {
            'fname': fname,
            'vis_orig': cv2.resize(vis_orig, (320, 180)),
            'vis_local': cv2.resize(vis_local, (320, 180)),
            'vis_gt': cv2.resize(vis_gt, (320, 180)),
            'vis_rgb': cv2.resize(img_bgr, (320, 180))
        }
        
        # Classification
        if not orig_success and local_success:
            improved.append(record)
        elif orig_success and not local_success:
            worsened.append(record)
        elif not orig_success and not local_success:
            persistent_fail.append(record)
            
        if (idx + 1) % 10 == 0:
            print(f"  Evaluated {idx+1}/{len(rgb_files)} images...")
            
    print("\n================ DIAGNOSTIC REPORT ================")
    print(f"-> Improved frames (Orig FAIL -> Local OK):  {len(improved)}")
    print(f"-> Worsened frames (Orig OK -> Local FAIL):  {len(worsened)}")
    print(f"-> Persistent failures (Both FAIL):         {len(persistent_fail)}")
    print("===================================================")
    
    # 3. BUILD COLLAGE
    # Select up to 10 improved, 5 worsened, and 5 persistent fails to compose a rich collage
    collage_rows = []
    
    def add_section_header(title):
        header = np.zeros((40, 1280, 3), dtype=np.uint8)
        cv2.putText(header, title, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return header
        
    # Headers
    col_header = np.zeros((40, 1280, 3), dtype=np.uint8)
    labels = ["1. Original RGB", "2. Ground Truth", "3. Original Post-Proc", "4. Local Tangent-Enforced"]
    for i, label in enumerate(labels):
        cv2.putText(col_header, label, (i*320 + 15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
    collage_rows.append(col_header)
    
    if improved:
        collage_rows.append(add_section_header(f"SECTION A: IMPROVED CURVE TRACKING ({len(improved)} frames)"))
        for rec in improved[:8]: # Cap at 8 rows for size efficiency
            row = np.hstack([rec['vis_rgb'], rec['vis_gt'], rec['vis_orig'], rec['vis_local']])
            collage_rows.append(row)
            
    if worsened:
        collage_rows.append(add_section_header(f"SECTION B: WORSENED TRACKING ({len(worsened)} frames)"))
        for rec in worsened[:4]:
            row = np.hstack([rec['vis_rgb'], rec['vis_gt'], rec['vis_orig'], rec['vis_local']])
            collage_rows.append(row)
            
    if persistent_fail:
        collage_rows.append(add_section_header(f"SECTION C: PERSISTENT FAILURES (Remaining Gaps - {len(persistent_fail)} frames)"))
        for rec in persistent_fail[:4]:
            row = np.hstack([rec['vis_rgb'], rec['vis_gt'], rec['vis_orig'], rec['vis_local']])
            collage_rows.append(row)
            
    # Combine into a single diagnostic collage image
    collage = np.vstack(collage_rows)
    out_dir = os.path.join(project_root, "scripts", "benchmark_results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "diagnostics_collage.jpg")
    cv2.imwrite(out_path, collage)
    print(f"\n>>> Diagnostic Collage successfully generated!")
    print(f">>> Saved to: {out_path}")
    print("==========================================================")

if __name__ == "__main__":
    run_diagnostic_benchmark("models/yolop/retrained_models/End-to-end-best.pth")
