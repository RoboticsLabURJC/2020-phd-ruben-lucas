import cv2
import glob
import os
import sys
import torch
import numpy as np
import torchvision.transforms as transforms
from tqdm import tqdm

# Add YOLOP to path
sys.path.append('models/yolop/retrained_yolop_models')
from lib.config import cfg
from lib.models import get_net
from lib.utils.utils import select_device

# --- Constants and Configuration ---
WEIGHTS_PATH = 'models/yolop/retrained_yolop_models/weights/End-to-end.pth'
RAW_DATA_DIR = 'datasets/raw_data'
OUTPUT_DIR = 'pseudo_label_refinement_test'
TOWNS = ['Town04'] # Test on Town04
NUM_SAMPLES = 10
ROAD_LINE_CLASS = 6

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- YOLOP Inference Setup ---
device = select_device(None, '0')
model = get_net(cfg)
checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
model.to(device).eval()

normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
transform = transforms.Compose([transforms.ToTensor(), normalize])

def get_yolop_pred(img_bgr, carla_gt):
    # Resize for YOLOP (640x640)
    h0, w0 = img_bgr.shape[:2]
    img_resized = cv2.resize(img_bgr, (640, 640))
    img_tensor = transform(img_resized).to(device).unsqueeze(0)
    
    with torch.no_grad():
        _, _, ll_seg_out = model(img_tensor)
    
    # Interpolate back to original size
    ll_seg_mask = torch.nn.functional.interpolate(ll_seg_out, size=(h0, w0), mode='bilinear')
    _, ll_seg_mask = torch.max(ll_seg_mask, 1)
    y_pred = ll_seg_mask.squeeze().cpu().numpy().astype(np.uint8) * 255

    # --- Selective Filtering ---
    # Only keep YOLOP predictions that are "connected" to a CARLA GT dash
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(y_pred, connectivity=8)
    trusted_y_pred = np.zeros_like(y_pred)
    
    # Dilate CARLA GT slightly to make intersection check more robust
    kernel_dil = np.ones((5,5), np.uint8)
    carla_gt_dil = cv2.dilate(carla_gt, kernel_dil)
    
    for i in range(1, num_labels):
        comp_mask = (labels == i).astype(np.uint8)
        # If this YOLOP component overlaps with a CARLA dash
        if cv2.bitwise_and(comp_mask, carla_gt_dil).any():
            trusted_y_pred[labels == i] = 255
            
    return trusted_y_pred

def connect_lane_segments(vis_mask):
    """ The Spatial Instance Tracking logic from convert_to_yolop.py """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(vis_mask, connectivity=8)
    if num_labels <= 2: return vis_mask
    
    H, W = vis_mask.shape
    dashes = []
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 3: continue # LOWERED from 10 to 3 to catch tiny horizon dots
        y_coords, x_coords = np.where(labels == i)
        top_idx, bottom_idx = np.argmin(y_coords), np.argmax(y_coords)
        top_pt = np.array([x_coords[top_idx], y_coords[top_idx]])
        bottom_pt = np.array([x_coords[bottom_idx], y_coords[bottom_idx]])
        vec = top_pt - bottom_pt
        length = np.linalg.norm(vec)
        vec = vec / length if length >= 2 else np.array([0.0, -1.0])
        if vec[1] > 0: vec = -vec
        dashes.append({'top_pt': top_pt, 'bottom_pt': bottom_pt, 'centroid': centroids[i], 'vec': vec})
    
    dashes.sort(key=lambda d: d['centroid'][1], reverse=True)
    tracks = []
    for dash in dashes:
        best_track_idx, best_score = -1, float('inf')
        for t_idx, track in enumerate(tracks):
            last_dash = track[-1]
            if dash['centroid'][1] > last_dash['centroid'][1] - 3: continue
            
            jump_vec = dash['bottom_pt'] - last_dash['top_pt']
            dist = np.linalg.norm(jump_vec)
            if dist == 0: continue
            
            # DYNAMIC DISTANCE: Gaps appear much smaller near the horizon due to perspective.
            # A 400-pixel jump at the bottom is normal, but at the horizon it would cross 4 lanes.
            max_dist = max(50, 400 * (last_dash['top_pt'][1] / H))
            if dist > max_dist: continue 
            
            jump_dir = jump_vec / dist
            alignment = np.dot(last_dash['vec'], jump_dir)
            dash_alignment = np.dot(dash['vec'], jump_dir)
            
            # DYNAMIC ALIGNMENT: Large jumps require much stricter alignment to prevent crossing lanes
            min_alignment = 0.85 + 0.10 * (dist / max_dist) # Scales from 0.85 up to 0.95
            
            if alignment > min_alignment and dash_alignment > 0.80 and dist < best_score:
                best_score, best_track_idx = dist, t_idx
                
        if best_track_idx != -1: tracks[best_track_idx].append(dash)
        else: tracks.append([dash])
        
    new_ll_mask = np.zeros_like(vis_mask)
    for track in tracks:
        if len(track) > 1:
            for i in range(len(track) - 1):
                cv2.line(new_ll_mask, tuple(track[i]['top_pt'].astype(int)), 
                         tuple(track[i+1]['bottom_pt'].astype(int)), 255, thickness=4)
        
        # --- EXTEND TO BOTTOM OF IMAGE ---
        bottom_dash = track[0]
        bottom_pt = bottom_dash['bottom_pt']
        vec = bottom_dash['vec']
        
        top_dash = track[-1]
        track_spatial_length = np.linalg.norm(bottom_pt - top_dash['top_pt'])
        
        # Changed to 0.7 (lower 30% of the image)
        if bottom_pt[1] > H * 0.7 and bottom_pt[1] < H - 5 and track_spatial_length > 100:
            down_vec = -vec 
            if down_vec[1] > 0.1: 
                dy = (H - 1) - bottom_pt[1]
                t = dy / down_vec[1]
                dx = t * down_vec[0]
                new_bottom_x = bottom_pt[0] + dx
                ext_pt = np.array([new_bottom_x, H - 1])
                cv2.line(new_ll_mask, tuple(bottom_pt.astype(int)), tuple(ext_pt.astype(int)), 255, thickness=4)

    return cv2.bitwise_or(vis_mask, new_ll_mask)

# --- Main Refinement Loop ---
print(f"Refining {NUM_SAMPLES} samples from {TOWNS}...")
for town in TOWNS:
    rgb_paths = sorted(glob.glob(os.path.join(RAW_DATA_DIR, town, 'rgb', '*.png')))[:NUM_SAMPLES]
    for rgb_path in tqdm(rgb_paths):
        fname = os.path.basename(rgb_path)
        frame_id = fname.split('_')[1].split('.')[0]
        seg_path = os.path.join(RAW_DATA_DIR, town, 'seg', f'seg_{frame_id}.png')
        
        img = cv2.imread(rgb_path)
        seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
        if len(seg.shape) == 3: seg_class = seg[:, :, 2]
        else: seg_class = seg
        
        # 1. Original CARLA GT (Dashed)
        carla_gt = ((seg_class == ROAD_LINE_CLASS)).astype(np.uint8) * 255
        
        # 2. Selective YOLOP Prediction (Only keeping strands that touch CARLA dashes)
        yolop_pred = get_yolop_pred(img, carla_gt)
        
        # 3. MERGE: Hybrid Pseudo-Label
        merged_raw = cv2.bitwise_or(carla_gt, yolop_pred)
        
        # 4. REFINE: Apply geometric tracking to the merge
        refined_gt = connect_lane_segments(merged_raw)
        
        # --- Visualization ---
        # Blue: Original YOLOP Pred, Red: Original CARLA GT, Green: Refined Hybrid
        vis_refined = img.copy()
        vis_refined[refined_gt > 0] = [0, 255, 0] # Final choice (Green)
        
        comparison = np.hstack([
            img,
            cv2.cvtColor(carla_gt, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(yolop_pred, cv2.COLOR_GRAY2BGR),
            vis_refined
        ])
        
        # Add labels to comparison
        cv2.putText(comparison, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(comparison, "CARLA GT (Dashed)", (img.shape[1] + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(comparison, "YOLOP Pred", (img.shape[1]*2 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(comparison, "Refined Hybrid", (img.shape[1]*3 + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"refine_{fname}"), comparison)

print(f"Test complete. Results available in {OUTPUT_DIR}/")
