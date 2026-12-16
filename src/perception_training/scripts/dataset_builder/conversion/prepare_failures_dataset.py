import os
import glob
import random
import shutil
import argparse
import json

def prepare_failures_dataset(src_dir, dest_dir, val_split=0.2):
    print("==========================================================")
    print(" PREPARING YOLOP DATASET FROM HARDEST FAILURE CURVES      ")
    print(f" Source failures: {src_dir}")
    print(f" Destination dataset: {dest_dir}")
    print("==========================================================")

    # Recreate the directory structure
    for split in ['train', 'val']:
        os.makedirs(os.path.join(dest_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dest_dir, "da_seg_annotations", split), exist_ok=True)
        os.makedirs(os.path.join(dest_dir, "ll_seg_annotations", split), exist_ok=True)
        os.makedirs(os.path.join(dest_dir, "det_annotations", split), exist_ok=True)

    # Find all failure RGB images
    rgb_files = sorted(glob.glob(os.path.join(src_dir, "rgb", "*.png")))
    if not rgb_files:
        print("Error: No failure images found! Make sure collection is complete.")
        return False

    print(f"Found {len(rgb_files)} mined failure curve images. Splitting into train/val...")
    
    # Shuffle and split
    random.seed(42)
    random.shuffle(rgb_files)
    
    val_count = int(len(rgb_files) * val_split)
    train_files = rgb_files[val_count:]
    val_files = rgb_files[:val_count]

    def copy_split_files(files, split_name):
        print(f"Processing {len(files)} files for {split_name}...")
        for rgb_path in files:
            filename = os.path.basename(rgb_path)
            
            # Form corresponding paths
            da_path = os.path.join(src_dir, "da_gt", filename)
            ll_path = os.path.join(src_dir, "ll_gt", filename)
            
            # Destination paths
            dest_rgb = os.path.join(dest_dir, "images", split_name, filename)
            dest_da = os.path.join(dest_dir, "da_seg_annotations", split_name, filename)
            dest_ll = os.path.join(dest_dir, "ll_seg_annotations", split_name, filename)
            dest_det = os.path.join(dest_dir, "det_annotations", split_name, f"{os.path.splitext(filename)[0]}.json")
            
            # Copy file contents
            if os.path.exists(da_path) and os.path.exists(ll_path):
                shutil.copy(rgb_path, dest_rgb)
                shutil.copy(da_path, dest_da)
                shutil.copy(ll_path, dest_ll)
                
                # Write dummy object detection annotations expected by YOLOP
                with open(dest_det, 'w') as f:
                    json.dump({"frames": [{"objects": []}]}, f)
            else:
                print(f"Warning: Missing ground truth masks for {filename}")

    copy_split_files(train_files, 'train')
    copy_split_files(val_files, 'val')
    print("==========================================================")
    print(" Failure Curves YOLOP Dataset successfully compiled!     ")
    print("==========================================================")
    return True

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare Failure Curves YOLOP Dataset')
    parser.add_argument('--src_dir', default='datasets/raw_data/failures', help='Raw failures folder')
    parser.add_argument('--dest_dir', default='datasets/failures_yolop_dataset', help='Destination folder')
    parser.add_argument('--split', default=0.2, type=float, help='Validation split fraction')
    args = parser.parse_args()
    prepare_failures_dataset(args.src_dir, args.dest_dir, args.split)
