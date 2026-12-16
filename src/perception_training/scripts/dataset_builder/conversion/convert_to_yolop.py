import os
import glob
import cv2
import numpy as np
import argparse
from sklearn.model_selection import train_test_split
import shutil
import sys
import torch
import torchvision.transforms as transforms
import json

# CARLA Semantic Tags
ROAD_CLASS = 7
ROAD_LINE_CLASS = 6

# YOLOP Configuration for Pseudo-labeling
YOLOP_WEIGHTS = 'models/yolop/retrained_yolop_models/weights/End-to-end.pth'
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
transform = transforms.Compose([transforms.ToTensor(), normalize])

def setup_yolop_model():
    sys.path.append('models/yolop/retrained_yolop_models')
    from lib.config import cfg
    from lib.models import get_net
    from lib.utils.utils import select_device
    
    device = select_device(None, '0')
    model = get_net(cfg)
    
    if not os.path.exists(YOLOP_WEIGHTS):
        print(f"Warning: Original YOLOP weights not found at {YOLOP_WEIGHTS}. Pseudo-labeling will be disabled.")
        return None, device
        
    checkpoint = torch.load(YOLOP_WEIGHTS, map_location=device)
    model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
    model.to(device).eval()
    return model, device

def get_yolop_pred(img_bgr, carla_gt, model, device):
    h0, w0 = img_bgr.shape[:2]
    img_resized = cv2.resize(img_bgr, (640, 640))
    img_tensor = transform(img_resized).to(device).unsqueeze(0)
    
    with torch.no_grad():
        _, _, ll_seg_out = model(img_tensor)
    
    ll_seg_mask = torch.nn.functional.interpolate(ll_seg_out, size=(h0, w0), mode='bilinear')
    _, ll_seg_mask = torch.max(ll_seg_mask, 1)
    y_pred = ll_seg_mask.squeeze().cpu().numpy().astype(np.uint8) * 255

    # Selective Filtering: Only keep YOLOP predictions touching CARLA dashes
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(y_pred, connectivity=8)
    trusted_y_pred = np.zeros_like(y_pred)
    kernel_dil = np.ones((5,5), np.uint8)
    carla_gt_dil = cv2.dilate(carla_gt, kernel_dil)
    
    for i in range(1, num_labels):
        comp_mask = (labels == i).astype(np.uint8)
        if cv2.bitwise_and(comp_mask, carla_gt_dil).any():
            trusted_y_pred[labels == i] = 255
            
    return trusted_y_pred

def convert_dataset(input_dir, output_dir, val_split=0.2, towns=None, include_ll=False):
    model, device = None, None
    if include_ll:
        print(">>> Initializing Original YOLOP model for pseudo-labeling...")
        model, device = setup_yolop_model()

    # Clean the output directory completely to ensure no old/unwanted towns are mixed in
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
        
    if towns:
        town_list = [t.strip() for t in towns.split(',')]
        rgb_files = []
        for t in town_list:
            rgb_files.extend(glob.glob(os.path.join(input_dir, t, "rgb", "*.png")))
        rgb_files = sorted(rgb_files)
    else:
        # Search for all rgb images in any town-specific sub-folder
        rgb_files = sorted(glob.glob(os.path.join(input_dir, "**", "rgb", "*.png"), recursive=True))

    if not rgb_files:
        print(f"Error: No RGB images found in {input_dir}. Make sure data collection has finished.")
        return

    # Create YOLOP output structure
    yolop_images_train = os.path.join(output_dir, "images", "train")
    yolop_images_val = os.path.join(output_dir, "images", "val")
    
    yolop_da_train = os.path.join(output_dir, "da_seg_annotations", "train")
    yolop_da_val = os.path.join(output_dir, "da_seg_annotations", "val")

    yolop_ll_train = os.path.join(output_dir, "ll_seg_annotations", "train")
    yolop_ll_val = os.path.join(output_dir, "ll_seg_annotations", "val")

    yolop_det_train = os.path.join(output_dir, "det_annotations", "train")
    yolop_det_val = os.path.join(output_dir, "det_annotations", "val")

    for d in [yolop_images_train, yolop_images_val, yolop_da_train, yolop_da_val, yolop_ll_train, yolop_ll_val, yolop_det_train, yolop_det_val]:
        os.makedirs(d, exist_ok=True)


    
    # Train/Val Split
    train_files, val_files = train_test_split(rgb_files, test_size=val_split, random_state=42)

    def process_files(files, split):
        print(f"Processing {len(files)} files for {split}...")
        for rgb_path in files:
            filename = os.path.basename(rgb_path)
            
            # Use the directory structure to find the corresponding segmentation mask
            # rgb_path is datasets/raw_data/Town01/rgb/rgb_000000.png
            # seg_path should be datasets/raw_data/Town01/seg/seg_000000.png
            town_dir = os.path.dirname(os.path.dirname(rgb_path))
            frame_id = filename.split('_')[1].split('.')[0]
            seg_path = os.path.join(town_dir, "seg", f"seg_{frame_id}.png")

            if not os.path.exists(seg_path):
                print(f"Warning: Missing seg mask for {filename}")
                continue

            # Load images
            rgb_img = cv2.imread(rgb_path)
            # CARLA saves seg tags in the Red channel, assuming BGRA/BGR reading
            seg_img = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
            if seg_img is None:
                continue
                
            # If 3 or 4 channels, usually R channel holds the class ID.
            if len(seg_img.shape) == 3:
                seg_class = seg_img[:, :, 2] # R channel in BGR
            else:
                seg_class = seg_img

            # Extract masks 
            # In CARLA, a pixel can only have one label. If a lane line or vehicle is on the road, it punches a hole in the "Road" mask.
            # To fix the "missing/patchy drivable area" issue, we define the Drivable Area as the Road AND the Road Lines.
            da_mask = ((seg_class == ROAD_CLASS) | (seg_class == ROAD_LINE_CLASS)).astype(np.uint8)
            
            # Apply a morphological close to fill in small holes left by vehicles or shadows
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
            da_mask = cv2.morphologyEx(da_mask, cv2.MORPH_CLOSE, kernel)
            
            if include_ll:
                # 1. Base CARLA GT (Dashed)
                carla_gt = (seg_class == ROAD_LINE_CLASS).astype(np.uint8) * 255
                
                # 2. Add Selective YOLOP predictions (Pseudo-labeling)
                if model is not None:
                    yolop_pred = get_yolop_pred(rgb_img, carla_gt, model, device)
                    vis_mask = cv2.bitwise_or(carla_gt, yolop_pred)
                else:
                    vis_mask = carla_gt
                
                # 3. Connect segments robustly
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(vis_mask, connectivity=8)
                
                if num_labels > 2:
                    H, W = vis_mask.shape
                    dashes = []
                    for i in range(1, num_labels):
                        if stats[i, cv2.CC_STAT_AREA] < 3: continue # Keep tiny horizon dots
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
                            
                            # DYNAMIC DISTANCE: Gaps appear smaller near horizon
                            max_dist = max(50, 400 * (last_dash['top_pt'][1] / H))
                            if dist > max_dist: continue 
                            
                            jump_dir = jump_vec / dist
                            alignment = np.dot(last_dash['vec'], jump_dir)
                            dash_alignment = np.dot(dash['vec'], jump_dir)
                            
                            # DYNAMIC ALIGNMENT: Large jumps require strict alignment
                            min_alignment = 0.85 + 0.10 * (dist / max_dist) 
                            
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
                        
                        # 30% of image, not already at bottom, valid length
                        if bottom_pt[1] > H * 0.7 and bottom_pt[1] < H - 5 and track_spatial_length > 100:
                            down_vec = -vec 
                            if down_vec[1] > 0.1: 
                                dy = (H - 1) - bottom_pt[1]
                                t = dy / down_vec[1]
                                dx = t * down_vec[0]
                                new_bottom_x = bottom_pt[0] + dx
                                ext_pt = np.array([new_bottom_x, H - 1])
                                cv2.line(new_ll_mask, tuple(bottom_pt.astype(int)), tuple(ext_pt.astype(int)), 255, thickness=4)

                    ll_mask = ((cv2.bitwise_or(vis_mask, new_ll_mask)) > 0).astype(np.uint8)
                else:
                    ll_mask = (vis_mask > 0).astype(np.uint8)
            else:
                # If not including LL, we create a blank mask for consistency.
                # This allows hybrid training (DA from CARLA, LL from MuLane).
                ll_mask = np.zeros_like(da_mask)

            # Define output paths
            out_img_dir = yolop_images_train if split == 'train' else yolop_images_val
            out_da_dir = yolop_da_train if split == 'train' else yolop_da_val
            out_ll_dir = yolop_ll_train if split == 'train' else yolop_ll_val
            out_det_dir = yolop_det_train if split == 'train' else yolop_det_val

            # Prepend town name to prevent filename collisions between different towns
            town_name = os.path.basename(town_dir)
            new_filename = f"{town_name}_{filename}"
            new_filename_no_ext = os.path.splitext(new_filename)[0]

            # Copy RGB
            shutil.copy(rgb_path, os.path.join(out_img_dir, new_filename))

            # Save masks
            # YOLOP loader expects standard PNG images (0 and 1/255). 
            # Depending on lib/dataset/AutoDriveDataset.py, it might expect 255 or 1. Let's use 255 for visibility, YOLOP normalizes it.
            cv2.imwrite(os.path.join(out_da_dir, new_filename), da_mask * 255)
            cv2.imwrite(os.path.join(out_ll_dir, new_filename), ll_mask * 255)

            # Write dummy object detection annotations expected by YOLOP
            with open(os.path.join(out_det_dir, f"{new_filename_no_ext}.json"), 'w') as f:
                json.dump({"frames": [{"objects": []}]}, f)

    process_files(train_files, 'train')
    process_files(val_files, 'val')
    print(f"Conversion complete. Dataset available at {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', default='datasets/raw_data', help='Raw CARLA data directory')
    parser.add_argument('--output_dir', default='data_conversion/yolop_dataset', help='Output YOLOP dataset directory')
    parser.add_argument('--val_split', default=0.2, type=float, help='Validation split fraction')
    parser.add_argument('--towns', default=None, type=str, help='Comma-separated list of towns to convert (e.g., Town01,Town04)')
    parser.add_argument('--include_ll', action='store_true', help='Include Lane Line processing for CARLA data')
    args = parser.parse_args()
    convert_dataset(args.input_dir, args.output_dir, args.val_split, args.towns, args.include_ll)
