import os
import glob
import shutil
import argparse
import cv2
import numpy as np

def merge(external_root, yolop_root):
    if not os.path.exists(external_root):
        print(f"Warning: External dataset root not found at {external_root}. Skipping integration.")
        return

    print(f"Integrating external dataset from {external_root}...")
    
    # Recursively find all images in train/val splits
    for split in ['train', 'val']:
        # Search for .png images inside any 'images' folder under the external root
        external_imgs = glob.glob(os.path.join(external_root, "**", split, "images", "*.png"), recursive=True)
        if not external_imgs:
            external_imgs = glob.glob(os.path.join(external_root, "**", "images", split, "*.png"), recursive=True)
        if not external_imgs:
            external_imgs = glob.glob(os.path.join(external_root, "**", split, "*.png"), recursive=True)
            
        target_img_dir = os.path.join(yolop_root, "images", split)
        target_da_dir = os.path.join(yolop_root, "da_seg_annotations", split)
        target_ll_dir = os.path.join(yolop_root, "ll_seg_annotations", split)
        
        os.makedirs(target_img_dir, exist_ok=True)
        os.makedirs(target_da_dir, exist_ok=True)
        os.makedirs(target_ll_dir, exist_ok=True)
        
        for img_path in external_imgs:
            filename = os.path.basename(img_path)
            # 1. Symlink Image
            target_img_path = os.path.join(target_img_dir, f"mulane_{filename}")
            if not os.path.exists(target_img_path):
                try:
                    os.symlink(os.path.abspath(img_path), target_img_path)
                except Exception:
                    shutil.copy(img_path, target_img_path)
            
            # 2. Find and Symlink LL Mask
            possible_mask_paths = [
                img_path.replace("images", "lanes"),
                img_path.replace("images", "ll_seg_annotations"),
                os.path.join(os.path.dirname(os.path.dirname(img_path)), "lanes", split, filename),
                os.path.join(external_root, "lanes", split, filename),
                os.path.join(external_root, split, "lanes", filename)
            ]
            
            mask_found = False
            for mp in possible_mask_paths:
                if os.path.exists(mp):
                    target_ll_path = os.path.join(target_ll_dir, f"mulane_{filename}")
                    if not os.path.exists(target_ll_path):
                        try:
                            os.symlink(os.path.abspath(mp), target_ll_path)
                        except Exception:
                            shutil.copy(mp, target_ll_path)
                    mask_found = True
                    break
            
            if not mask_found:
                continue

            # 3. Create Dummy DA mask (all zeros) for MuLane image
            target_da_path = os.path.join(target_da_dir, f"mulane_{filename}")
            if not os.path.exists(target_da_path):
                img = cv2.imread(img_path)
                if img is not None:
                    dummy_da = np.zeros(img.shape[:2], dtype=np.uint8)
                    cv2.imwrite(target_da_path, dummy_da)
                    
            # 4. Create Dummy JSON detection label (empty objects)
            target_det_dir = os.path.join(yolop_root, "det_annotations", split)
            os.makedirs(target_det_dir, exist_ok=True)
            filename_no_ext = os.path.splitext(filename)[0]
            target_det_path = os.path.join(target_det_dir, f"mulane_{filename_no_ext}.json")
            if not os.path.exists(target_det_path):
                import json
                with open(target_det_path, 'w') as f:
                    json.dump({"frames": [{"objects": []}]}, f)

    print("MuLane integration complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mulane", required=True)
    parser.add_argument("--yolop", required=True)
    args = parser.parse_args()
    merge(args.mulane, args.yolop)
