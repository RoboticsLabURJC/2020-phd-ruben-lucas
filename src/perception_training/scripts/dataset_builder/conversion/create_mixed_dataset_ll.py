import os
import shutil
import random
import glob

def create_mixed_dataset():
    random.seed(42)
    out_dir = os.path.join(os.path.dirname(__file__), "../../../datasets/raw_data/Town_Mixed_LL")
    if os.path.exists(out_dir): shutil.rmtree(out_dir)
    os.makedirs(os.path.join(out_dir, "rgb"))
    os.makedirs(os.path.join(out_dir, "seg"))

    def copy_samples(source_town, num_samples, is_hard=False):
        rgb_dir = os.path.join(os.path.dirname(__file__), f"../../../datasets/raw_data/{source_town}/rgb")
        all_rgb = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
        selected = all_rgb[:num_samples] if is_hard else random.sample(all_rgb, min(num_samples, len(all_rgb)))
        return [(f, source_town) for f in selected]

    all_selected = []
    all_selected.extend(copy_samples("Town01_Hard_LL", 30, is_hard=True))
    all_selected.extend(copy_samples("Town04", 50)) # Anchors from the town where LL was better

    for i, (rgb_path, source_town) in enumerate(all_selected):
        orig_filename = os.path.basename(rgb_path)
        frame_id = orig_filename.split('_')[1].split('.')[0]
        seg_path = os.path.join(os.path.dirname(__file__), f"../../../datasets/raw_data/{source_town}/seg/seg_{frame_id}.png")
        if os.path.exists(seg_path):
            new_id = f"{i:06d}"
            shutil.copy(rgb_path, os.path.join(out_dir, "rgb", f"rgb_{new_id}.png"))
            shutil.copy(seg_path, os.path.join(out_dir, "seg", f"seg_{new_id}.png"))

    print(f"Lane Line Balanced Dataset complete! Total images: {len(os.listdir(os.path.join(out_dir, 'rgb')))}")

if __name__ == "__main__":
    create_mixed_dataset()
