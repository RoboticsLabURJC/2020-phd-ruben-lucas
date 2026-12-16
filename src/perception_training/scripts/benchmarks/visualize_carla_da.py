import cv2
import numpy as np
import os
import glob

# Find a CARLA seg mask
seg_paths = glob.glob("datasets/raw_data/Town04/seg/*.png")
if not seg_paths:
    print("No CARLA masks found.")
    exit(1)

seg_path = seg_paths[0]
rgb_path = seg_path.replace('seg', 'rgb')
print(f"Using {seg_path}")

seg_class = cv2.imread(seg_path, 0)
rgb = cv2.imread(rgb_path)

ROAD_CLASS = 7
da_mask = (seg_class == ROAD_CLASS).astype(np.uint8) * 255

# Overlay
green_mask = np.zeros_like(rgb)
green_mask[:, :, 1] = da_mask
overlay = cv2.addWeighted(rgb, 0.7, green_mask, 0.3, 0)

out_dir = "scripts/visual_test/carla_da_comparison"
os.makedirs(out_dir, exist_ok=True)

cv2.imwrite(os.path.join(out_dir, "raw_rgb.png"), rgb)
cv2.imwrite(os.path.join(out_dir, "generated_da_mask.png"), da_mask)
cv2.imwrite(os.path.join(out_dir, "overlay.png"), overlay)
print(f"Saved visualization to {out_dir}")
