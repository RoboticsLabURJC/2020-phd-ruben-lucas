import os
import glob
import shutil

def main():
    src_dir = "CARLALANE_dataset/CARLANE/TuLane/data/val/target/0531"
    dest_dir = "datasets/yolop_dataset_tulane/images"
    os.makedirs(dest_dir, exist_ok=True)
    
    # Find all image paths
    image_pattern = os.path.join(src_dir, "**/20_image.jpg")
    all_images = glob.glob(image_pattern, recursive=True)
    print(f"Found {len(all_images)} total TuLane images.")
    
    # Select 10 images with a step to ensure diversity
    selected_images = []
    if len(all_images) >= 10:
        step = len(all_images) // 10
        for i in range(10):
            selected_images.append(all_images[i * step])
    else:
        selected_images = all_images
        
    print("Selected 10 distinct images:")
    for idx, img_path in enumerate(selected_images):
        # We rename them as tulane_01.jpg, tulane_02.jpg, etc.
        new_name = f"tulane_{idx+1:02d}.jpg"
        dest_path = os.path.join(dest_dir, new_name)
        shutil.copy(img_path, dest_path)
        print(f"  Copied {img_path} -> {dest_path}")
        
        # Also copy the corresponding ground-truth label for visual reference/comparison
        label_path = img_path.replace("20_image.jpg", "20_label.png")
        if os.path.exists(label_path):
            label_dest_dir = "datasets/yolop_dataset_tulane/labels_gt"
            os.makedirs(label_dest_dir, exist_ok=True)
            label_dest_path = os.path.join(label_dest_dir, f"tulane_{idx+1:02d}_gt.png")
            shutil.copy(label_path, label_dest_path)
            print(f"    Copied GT Label -> {label_dest_path}")

if __name__ == "__main__":
    main()
