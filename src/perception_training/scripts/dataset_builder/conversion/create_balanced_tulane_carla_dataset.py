import os
import glob
import cv2
import numpy as np
import shutil

def select_and_copy_balanced():
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    carla_src = os.path.join(project_root, "scripts/data_conversion/yolop_ultimate")
    tulane_src = os.path.join(project_root, "CARLALANE_dataset/CARLANE/TuLane")
    dest_root = os.path.join(project_root, "scripts/data_conversion/yolop_balanced_tulane_carla")

    print("==============================================================")
    print("Building Balanced TuLane & CARLA Dataset")
    print(f"CARLA Source: {carla_src}")
    print(f"TuLane Source: {tulane_src}")
    print(f"Target Destination: {dest_root}")
    print("==============================================================")

    # Define targets
    splits_config = {
        'train': {
            'carla_count': 3000,
            'tulane_count': 3000,
            'tulane_subpath': "data/train"
        },
        'val': {
            'carla_count': 800,
            'tulane_count': 800,
            'tulane_subpath': "data/val"
        }
    }

    # Clean existing destination if any
    if os.path.exists(dest_root):
        print(f"Cleaning existing destination: {dest_root}")
        shutil.rmtree(dest_root)

    for split, config in splits_config.items():
        print(f"\nProcessing [{split.upper()}] split...")
        
        # Create output directories
        split_img_dir = os.path.join(dest_root, "images", split)
        split_da_dir = os.path.join(dest_root, "da_seg_annotations", split)
        split_ll_dir = os.path.join(dest_root, "ll_seg_annotations", split)
        
        os.makedirs(split_img_dir, exist_ok=True)
        os.makedirs(split_da_dir, exist_ok=True)
        os.makedirs(split_ll_dir, exist_ok=True)

        # ----------------------------------------------------------------------
        # 1. PROCESS SYNTHETIC (CARLA) SAMPLES
        # ----------------------------------------------------------------------
        carla_img_src_dir = os.path.join(carla_src, "images", split)
        carla_da_src_dir = os.path.join(carla_src, "da_seg_annotations", split)
        carla_ll_src_dir = os.path.join(carla_src, "ll_seg_annotations", split)

        if not os.path.exists(carla_img_src_dir):
            raise FileNotFoundError(f"CARLA source images directory not found: {carla_img_src_dir}")

        carla_img_files = sorted(glob.glob(os.path.join(carla_img_src_dir, "*.png")))
        carla_to_take = min(config['carla_count'], len(carla_img_files))
        selected_carla_imgs = carla_img_files[:carla_to_take]

        print(f"  CARLA (Synthetic): Selected {len(selected_carla_imgs)} / {len(carla_img_files)} images.")

        for img_path in selected_carla_imgs:
            fname = os.path.basename(img_path)
            shutil.copy2(img_path, os.path.join(split_img_dir, fname))
            shutil.copy2(os.path.join(carla_da_src_dir, fname), os.path.join(split_da_dir, fname))
            shutil.copy2(os.path.join(carla_ll_src_dir, fname), os.path.join(split_ll_dir, fname))

        # ----------------------------------------------------------------------
        # 2. PROCESS REAL-WORLD (TULANE) SAMPLES
        # ----------------------------------------------------------------------
        tulane_split_dir = os.path.join(tulane_src, config['tulane_subpath'])
        if not os.path.exists(tulane_split_dir):
            print(f"  [Warning] TuLane split path not found: {tulane_split_dir}. Skipping TuLane for {split}.")
            continue

        # Find all raw TuLane image paths recursively under the split folder
        search_pattern = os.path.join(tulane_split_dir, "**", "*_image.jpg")
        all_img_files = sorted(glob.glob(search_pattern, recursive=True))
        
        tulane_to_take = config['tulane_count']
        if len(all_img_files) == 0:
            print(f"  [Warning] No TuLane images found in {tulane_split_dir}!")
            continue

        left_curves = [f for f in all_img_files if "left_curve" in f]
        right_curves = [f for f in all_img_files if "right_curve" in f]
        straights = [f for f in all_img_files if "straight" in f or "target" in f]

        print(f"  TuLane Dataset breakdown:")
        print(f"    - Left Curves: {len(left_curves)}")
        print(f"    - Right Curves: {len(right_curves)}")
        print(f"    - Straights / Others: {len(straights)}")

        # Target proportions: 35% Left curves, 35% Right curves, 30% Straights
        p_left = int(tulane_to_take * 0.35)
        p_right = int(tulane_to_take * 0.35)
        p_straight = tulane_to_take - p_left - p_right

        selected_tulane_imgs = []

        def sample_subset(files, count):
            if len(files) == 0: return []
            stride = max(1, len(files) // count)
            sampled = [files[i * stride] for i in range(count) if i * stride < len(files)]
            return sampled

        selected_tulane_imgs.extend(sample_subset(left_curves, p_left))
        selected_tulane_imgs.extend(sample_subset(right_curves, p_right))
        selected_tulane_imgs.extend(sample_subset(straights, p_straight))

        # Sort to ensure mixed loading
        selected_tulane_imgs = sorted(list(set(selected_tulane_imgs)))

        print(f"  TuLane (Real): Intelligently sampled {len(selected_tulane_imgs)} / {len(all_img_files)} images (Left:{p_left}, Right:{p_right}, Straight:{p_straight}).")

        for idx, img_path in enumerate(selected_tulane_imgs):
            # Check the corresponding label path
            label_path = img_path.replace("_image.jpg", "_label.png")
            if not os.path.exists(label_path):
                continue

            # We format a clean unique filename for YOLOP
            new_fname = f"ext_tulane_{split}_{idx:05d}.png"

            # 1. Read and save RGB image as PNG
            img = cv2.imread(img_path)
            if img is None:
                continue
            cv2.imwrite(os.path.join(split_img_dir, new_fname), img)

            # 2. Read, scale to 255, and save LL mask
            mask = cv2.imread(label_path, cv2.IMREAD_UNCHANGED)
            if mask is not None:
                if np.max(mask) == 1:
                    mask = mask * 255
                cv2.imwrite(os.path.join(split_ll_dir, new_fname), mask)

            # 3. Create and save Dummy DA mask (all zeros)
            dummy_da = np.zeros(img.shape[:2], dtype=np.uint8)
            cv2.imwrite(os.path.join(split_da_dir, new_fname), dummy_da)

        # Print summary for this split
        total_images = len(os.listdir(split_img_dir))
        total_da = len(os.listdir(split_da_dir))
        total_ll = len(os.listdir(split_ll_dir))
        print(f"  => Split [{split.upper()}] completed successfully!")
        print(f"     Total Images: {total_images}")
        print(f"     Total DA Annotations: {total_da}")
        print(f"     Total LL Annotations: {total_ll}")

    print("\n==============================================================")
    print("BALANCED DATASET CREATION SUCCESSFUL!")
    print("==============================================================")

if __name__ == "__main__":
    select_and_copy_balanced()
