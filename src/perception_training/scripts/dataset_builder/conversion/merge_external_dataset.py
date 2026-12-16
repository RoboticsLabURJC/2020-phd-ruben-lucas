import os
import glob
import shutil
import argparse
import cv2
import numpy as np

def merge(external_root, yolop_root):
    if not os.path.exists(external_root):
        print(f"Warning: External dataset root not found at {external_root}. Skipping LL integration.")
        return

    print(f"Integrating external datasets from {external_root}...")
    
    for split in ['train', 'val']:
        target_img_dir = os.path.join(yolop_root, "images", split)
        target_da_dir = os.path.join(yolop_root, "da_seg_annotations", split)
        target_ll_dir = os.path.join(yolop_root, "ll_seg_annotations", split)
        
        os.makedirs(target_img_dir, exist_ok=True)
        os.makedirs(target_da_dir, exist_ok=True)
        os.makedirs(target_ll_dir, exist_ok=True)
        
        # CARLANE datasets seem to have images as *_image.jpg or *_image.png and masks as *_label.png
        # Let's search recursively for *_image.*
        search_pattern = os.path.join(external_root, "**", split, "**", "*_image.*")
        external_imgs = glob.glob(search_pattern, recursive=True)
        
        count = 0
        for img_path in external_imgs:
            dataset_name = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(img_path))))
            filename = os.path.basename(img_path)
            # Make sure it's an image
            if not (filename.endswith('.png') or filename.endswith('.jpg')): continue
            
            # The label is usually in the same directory but ends with _label.png
            mask_path = img_path.rsplit('_image.', 1)[0] + '_label.png'
            
            if not os.path.exists(mask_path):
                # Maybe it is in a sibling folder, fallback to old logic if needed, but CARLANE usually pairs them
                continue
                
            new_filename_base = f"ext_{dataset_name}_{filename.split('_image.')[0]}"
            new_img_filename = new_filename_base + ".png" # Convert to png for yolop
            
            # 1. Copy Image (converting jpg to png if necessary)
            target_img_path = os.path.join(target_img_dir, new_img_filename)
            if not os.path.exists(target_img_path):
                img = cv2.imread(img_path)
                if img is not None:
                    cv2.imwrite(target_img_path, img)
            
            # 2. Copy LL Mask
            target_ll_path = os.path.join(target_ll_dir, new_img_filename)
            if not os.path.exists(target_ll_path):
                # Masks in CARLANE are typically already 0-1 or 0-255. 
                # Let's read and ensure they are 255 for YOLOP (if they are 1)
                mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
                if mask is not None:
                    if np.max(mask) == 1:
                        mask = mask * 255
                    cv2.imwrite(target_ll_path, mask)
            
            # 3. Create Dummy DA mask (all zeros)
            target_da_path = os.path.join(target_da_dir, new_img_filename)
            if not os.path.exists(target_da_path):
                dummy_da = np.zeros(img.shape[:2], dtype=np.uint8)
                cv2.imwrite(target_da_path, dummy_da)
                
            # 4. Create Dummy JSON detection label (empty objects)
            target_det_dir = os.path.join(yolop_root, "det_annotations", split)
            os.makedirs(target_det_dir, exist_ok=True)
            target_det_path = os.path.join(target_det_dir, new_filename_base + ".json")
            if not os.path.exists(target_det_path):
                import json
                with open(target_det_path, 'w') as f:
                    json.dump({"frames": [{"objects": []}]}, f)
                
            count += 1
            
        print(f"Added {count} external images for {split} split.")

    print("External dataset integration complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--external_path", required=True)
    parser.add_argument("--yolop", required=True)
    args = parser.parse_args()
    merge(args.external_path, args.yolop)
