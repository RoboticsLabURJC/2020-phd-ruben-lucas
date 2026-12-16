import cv2
import glob
import os
import numpy as np

# Create output folder
out_dir = 'dataset_visual_check'
os.makedirs(out_dir, exist_ok=True)

# Find all images in the training set
imgs = glob.glob('datasets/yolop_dataset/images/train/*.png')

# Separate CARLA (Town) and TuLane (ext_) images
carla_imgs = [f for f in imgs if 'Town' in os.path.basename(f)][:10]
tulane_imgs = [f for f in imgs if 'ext_' in os.path.basename(f)][:10]

combined = carla_imgs + tulane_imgs

count = 0
for img_path in combined:
    # Read the RGB image
    img = cv2.imread(img_path)
    if img is None: continue
    
    # Find the corresponding mask
    mask_path = img_path.replace('images', 'll_seg_annotations')
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None: continue

    # Create a green overlay where the mask exists (handling both 0-1 and 0-255 masks)
    colored_mask = np.zeros_like(img)
    colored_mask[mask > 0] = (0, 255, 0)
    
    # Blend the image and the mask
    blended = cv2.addWeighted(img, 0.7, colored_mask, 0.3, 0)
    
    # Save the result
    filename = os.path.basename(img_path)
    cv2.imwrite(os.path.join(out_dir, filename), blended)
    count += 1

print(f"Successfully generated {count} overlay images in the '{out_dir}/' directory.")