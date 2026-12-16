import os
import shutil
import random
import glob

def create_mixed_dataset():
    random.seed(42)
    
    out_dir = os.path.join(os.path.dirname(__file__), "../../../datasets/raw_data/Town_Mixed_DA")
    
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
        
    os.makedirs(os.path.join(out_dir, "rgb"))
    os.makedirs(os.path.join(out_dir, "seg"))

    def copy_samples(source_town, num_samples):
        rgb_dir = os.path.join(os.path.dirname(__file__), f"../../../datasets/raw_data/{source_town}/rgb")
        if not os.path.exists(rgb_dir):
            print(f"Skipping {source_town}, not found.")
            return []

        all_rgb = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
        num_to_take = min(num_samples, len(all_rgb))
        
        if "Hard" in source_town:
            selected = all_rgb[:num_to_take]
        else:
            selected = random.sample(all_rgb, num_to_take)

        return selected

    all_selected = []
    all_selected.extend([(f, 'Town01_Hard_DA') for f in copy_samples("Town01_Hard_DA", 30)])
    all_selected.extend([(f, 'Town01') for f in copy_samples("Town01", 100)])
    all_selected.extend([(f, 'Town04') for f in copy_samples("Town04", 50)])
    
    # Re-index to ensure perfect compliance with `convert_to_yolop.py` naming logic
    valid_count = 0
    for rgb_path, source_town in all_selected:
        orig_filename = os.path.basename(rgb_path)
        orig_frame_id = orig_filename.split('_')[1].split('.')[0]
        seg_path = os.path.join(os.path.dirname(__file__), f"../../../datasets/raw_data/{source_town}/seg/seg_{orig_frame_id}.png")
        
        if os.path.exists(seg_path):
            new_id = f"{valid_count:06d}"
            new_rgb_name = f"rgb_{new_id}.png"
            new_seg_name = f"seg_{new_id}.png"
            
            shutil.copy(rgb_path, os.path.join(out_dir, "rgb", new_rgb_name))
            shutil.copy(seg_path, os.path.join(out_dir, "seg", new_seg_name))
            valid_count += 1

    total = len(os.listdir(os.path.join(out_dir, "rgb")))
    print(f"Dataset complete! Total valid images: {total}")

if __name__ == "__main__":
    create_mixed_dataset()
