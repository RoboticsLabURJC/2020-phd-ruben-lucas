import os
import cv2
import glob
import numpy as np

def inspect_dataset_folder(dataset_name, dataset_path):
    print(f"\n==================================================")
    print(f"Inspecting Dataset: {dataset_name}")
    print(f"Path: {dataset_path}")
    print(f"==================================================")
    
    # Check structure
    images_dir = os.path.join(dataset_path, "images")
    da_dir = os.path.join(dataset_path, "da_seg_annotations")
    ll_dir = os.path.join(dataset_path, "ll_seg_annotations")
    
    if not os.path.exists(images_dir):
        print(f"Error: {images_dir} does not exist!")
        return
        
    for split in ["train", "val"]:
        split_img_dir = os.path.join(images_dir, split)
        if not os.path.exists(split_img_dir):
            print(f"Split {split} not found in images.")
            continue
            
        img_files = sorted(glob.glob(os.path.join(split_img_dir, "*")))
        print(f"[{split.upper()}] Found {len(img_files)} images.")
        
        if len(img_files) == 0:
            continue
            
        # Inspect first 2 files of this split
        sample_count = min(2, len(img_files))
        for i in range(sample_count):
            img_path = img_files[i]
            fname = os.path.basename(img_path)
            
            # Try to load image
            img = cv2.imread(img_path)
            if img is None:
                print(f"  [ERROR] Failed to load image: {img_path}")
                continue
                
            h, w, c = img.shape
            print(f"  File: {fname}")
            print(f"    Image: shape={img.shape}, dtype={img.dtype}, range=[{img.min()}, {img.max()}]")
            
            # Check DA mask
            da_mask_path = os.path.join(da_dir, split, fname)
            if os.path.exists(da_mask_path):
                da_mask = cv2.imread(da_mask_path, cv2.IMREAD_UNCHANGED)
                if da_mask is not None:
                    print(f"    DA Mask: shape={da_mask.shape}, dtype={da_mask.dtype}, unique={np.unique(da_mask)}")
                else:
                    print(f"    [ERROR] DA Mask found but failed to load: {da_mask_path}")
            else:
                print(f"    DA Mask: NOT FOUND (expected at {da_mask_path})")
                
            # Check LL mask
            ll_mask_path = os.path.join(ll_dir, split, fname)
            if os.path.exists(ll_mask_path):
                ll_mask = cv2.imread(ll_mask_path, cv2.IMREAD_UNCHANGED)
                if ll_mask is not None:
                    print(f"    LL Mask: shape={ll_mask.shape}, dtype={ll_mask.dtype}, unique={np.unique(ll_mask)}")
                else:
                    print(f"    [ERROR] LL Mask found but failed to load: {ll_mask_path}")
            else:
                print(f"    LL Mask: NOT FOUND (expected at {ll_mask_path})")

def main():
    base_dir = "scripts/data_conversion"
    subfolders = [
        "yolop_curvy_balanced",
        "yolop_balanced_tulane_carla",
        "yolop_hybrid_ultimate",
        "yolop_ultimate"
    ]
    
    for folder in subfolders:
        path = os.path.join(base_dir, folder)
        if os.path.exists(path):
            inspect_dataset_folder(folder, path)
        else:
            print(f"Folder {folder} does not exist under {base_dir}")

if __name__ == "__main__":
    main()
