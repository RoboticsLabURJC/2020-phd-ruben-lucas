import os
import glob
import random
import shutil
import argparse
import json

def merge_failures(src_dir, dest_dir, val_split=0.2):
    print("==========================================================")
    print(" MERGING HARDEST FAILURE CURVES INTO MAIN YOLOP DATASET   ")
    print(f" Source failures: {src_dir}")
    print(f" Target dataset: {dest_dir}")
    print("==========================================================")

    # Find all failure RGB images
    rgb_files = sorted(glob.glob(os.path.join(src_dir, "rgb", "*.png")))
    if not rgb_files:
        print("Warning: No failure images found in raw_data/failures/!")
        return False

    print(f"Found {len(rgb_files)} mined failure curve images. Splitting and merging into {dest_dir}...")
    
    # Shuffle and split
    random.seed(42)
    random.shuffle(rgb_files)
    
    val_count = int(len(rgb_files) * val_split)
    train_files = rgb_files[val_count:]
    val_files = rgb_files[:val_count]

    def merge_split_files(files, split_name):
        print(f"Merging {len(files)} files into {split_name} split...")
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
            
            # Copy if valid
            if os.path.exists(da_path) and os.path.exists(ll_path):
                shutil.copy(rgb_path, dest_rgb)
                shutil.copy(da_path, dest_da)
                shutil.copy(ll_path, dest_ll)
                
                # Write dummy object detection annotations expected by YOLOP
                with open(dest_det, 'w') as f:
                    json.dump({"frames": [{"objects": []}]}, f)

    merge_split_files(train_files, 'train')
    merge_split_files(val_files, 'val')
    print("==========================================================")
    print(" Failures merged successfully!")
    print("==========================================================")
    return True

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Merge Failure Curves into Main YOLOP Dataset')
    parser.add_argument('--src_dir', default='datasets/raw_data/failures', help='Raw failures folder')
    parser.add_argument('--dest_dir', default='datasets/yolop_dataset', help='Destination folder')
    parser.add_argument('--split', default=0.2, type=float, help='Validation split fraction')
    args = parser.parse_args()
    merge_failures(args.src_dir, args.dest_dir, args.split)
