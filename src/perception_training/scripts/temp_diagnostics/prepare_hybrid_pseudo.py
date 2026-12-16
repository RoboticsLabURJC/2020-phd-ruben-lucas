import os
import sys
import glob
import cv2
import numpy as np
import shutil
import torch

# Add scripts directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models_wrapper import YOLOPWrapper

def prepare_dataset(subset_train_size=1500, subset_val_size=150):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # Paths
    yolop_weights = os.path.join(project_root, "models/yolop/retrained_yolop_models/weights/retrained_v1.pth")
    carla_src_dir = os.path.join(project_root, "scripts/data_conversion/yolop_ultimate")
    tulane_src_dir = os.path.join(project_root, "CARALALANE_dataset/CARLANE/TuLane" if os.path.exists(os.path.join(project_root, "CARALALANE_dataset")) else "CARLALANE_dataset/CARLANE/TuLane")
    # Correct path to CARLALANE_dataset
    tulane_src_dir = os.path.join(project_root, "CARLALANE_dataset/CARLANE/TuLane")
    mulane_src_dir = os.path.join(project_root, "CARLALANE_dataset/CARLANE/MuLane")
    
    dest_dir = os.path.join(project_root, "CARLALANE_dataset/CARLANE/HybridPseudo")
    
    print("=" * 60)
    print(">>> PREPARING PSEUDO-LABELED HYBRID DATASET")
    print(f"Device: {device}")
    print(f"Destination: {dest_dir}")
    print("=" * 60)
    
    # Initialize YOLOP Wrapper for predicting Drivable Area on real images
    print("Loading YOLOP Model...")
    yolop = YOLOPWrapper("YOLOP_v1", yolop_weights, device, project_root)
    
    # Create target directories
    for split in ['train', 'val']:
        os.makedirs(os.path.join(dest_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dest_dir, "da_seg_annotations", split), exist_ok=True)
        os.makedirs(os.path.join(dest_dir, "ll_seg_annotations", split), exist_ok=True)

    np.random.seed(42)  # For reproducible sampling
    
    for split in ['train', 'val']:
        size = subset_train_size if split == 'train' else subset_val_size
        print(f"\nProcessing Split: {split.upper()} (Target: {size} images per source)")
        
        # --- 1. Copy CARLA (Synthetic) ---
        carla_imgs = sorted(glob.glob(os.path.join(carla_src_dir, "images", split, "*.png")))
        print(f"Found {len(carla_imgs)} CARLA images.")
        if len(carla_imgs) > size:
            carla_selected = np.random.choice(carla_imgs, size, replace=False)
        else:
            carla_selected = carla_imgs
            
        print(f"Copying {len(carla_selected)} CARLA synthetic samples...")
        for img_path in carla_selected:
            fname = os.path.basename(img_path)
            shutil.copy(img_path, os.path.join(dest_dir, "images", split, fname))
            shutil.copy(img_path.replace("images", "da_seg_annotations"), os.path.join(dest_dir, "da_seg_annotations", split, fname))
            shutil.copy(img_path.replace("images", "ll_seg_annotations"), os.path.join(dest_dir, "ll_seg_annotations", split, fname))

        # --- 2. Process TuLane (Real-world) with YOLOP DA Pseudo-labels ---
        tulane_pattern = os.path.join(tulane_src_dir, "data", split, "target", "**", "*_image.jpg")
        tulane_imgs = sorted(glob.glob(tulane_pattern, recursive=True))
        print(f"Found {len(tulane_imgs)} TuLane images.")
        if len(tulane_imgs) > size:
            tulane_selected = np.random.choice(tulane_imgs, size, replace=False)
        else:
            tulane_selected = tulane_imgs
            
        print(f"Processing {len(tulane_selected)} TuLane samples with YOLOP...")
        for idx, img_path in enumerate(tulane_selected):
            if (idx + 1) % 250 == 0:
                print(f"  Processed {idx + 1}/{len(tulane_selected)}...")
            fname = os.path.basename(img_path)
            new_fname = f"tulane_{idx:04d}_{fname.replace('.jpg', '.png')}"
            
            # Predict Drivable Area with YOLOP
            img_bgr = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            da_mask, _, _ = yolop.predict(img_rgb)
            
            # Scale mask to 0-255 for saving
            da_mask_scaled = (da_mask * 255).astype(np.uint8)
            
            # Load hand-labeled lanes
            label_path = img_path.replace("_image.jpg", "_label.png")
            if os.path.exists(label_path):
                ll_mask = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
            else:
                ll_mask = np.zeros_like(da_mask_scaled)
                
            # Save files
            cv2.imwrite(os.path.join(dest_dir, "images", split, new_fname), img_bgr)
            cv2.imwrite(os.path.join(dest_dir, "da_seg_annotations", split, new_fname), da_mask_scaled)
            cv2.imwrite(os.path.join(dest_dir, "ll_seg_annotations", split, new_fname), ll_mask)

        # --- 3. Process MuLane (Real-world) with YOLOP DA Pseudo-labels ---
        mulane_pattern = os.path.join(mulane_src_dir, "data", split, "target", "**", "*_image.jpg")
        mulane_imgs = sorted(glob.glob(mulane_pattern, recursive=True))
        print(f"Found {len(mulane_imgs)} MuLane images.")
        if len(mulane_imgs) > size:
            mulane_selected = np.random.choice(mulane_imgs, size, replace=False)
        else:
            mulane_selected = mulane_imgs
            
        print(f"Processing {len(mulane_selected)} MuLane samples with YOLOP...")
        for idx, img_path in enumerate(mulane_selected):
            if (idx + 1) % 250 == 0:
                print(f"  Processed {idx + 1}/{len(mulane_selected)}...")
            fname = os.path.basename(img_path)
            new_fname = f"mulane_{idx:04d}_{fname.replace('.jpg', '.png')}"
            
            # Predict Drivable Area with YOLOP
            img_bgr = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            da_mask, _, _ = yolop.predict(img_rgb)
            
            # Scale mask to 0-255 for saving
            da_mask_scaled = (da_mask * 255).astype(np.uint8)
            
            # Load hand-labeled lanes
            label_path = img_path.replace("_image.jpg", "_label.png")
            if os.path.exists(label_path):
                ll_mask = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
            else:
                ll_mask = np.zeros_like(da_mask_scaled)
                
            # Save files
            cv2.imwrite(os.path.join(dest_dir, "images", split, new_fname), img_bgr)
            cv2.imwrite(os.path.join(dest_dir, "da_seg_annotations", split, new_fname), da_mask_scaled)
            cv2.imwrite(os.path.join(dest_dir, "ll_seg_annotations", split, new_fname), ll_mask)

    print("\n" + "=" * 60)
    print(">>> HYBRID PSEUDO-LABELED DATASET CREATED SUCCESSFULLY!")
    print(f"Location: {dest_dir}")
    print("=" * 60)

if __name__ == '__main__':
    prepare_dataset()
