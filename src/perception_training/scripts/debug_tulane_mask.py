import cv2
import numpy as np
import glob
import os

mask_path = glob.glob("CARLALANE_dataset/CARLANE/TuLane/data/val/target/**/*.png", recursive=True)[0]
rgb_path = mask_path.replace('_label.png', '_image.jpg')

mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
rgb = cv2.imread(rgb_path)

print(f"Mask values: {np.unique(mask)}")

# Create visualization
vis = rgb.copy()
colors = [
    [0, 0, 255],   # Red (Lane 1)
    [0, 255, 0],   # Green (Lane 2)
    [255, 0, 0],   # Blue (Lane 3)
    [0, 255, 255], # Yellow (Lane 4)
    [255, 0, 255]  # Magenta (Lane 5)
]

for val in np.unique(mask):
    if val == 0: continue
    color = colors[(val-1) % len(colors)]
    vis[mask == val] = vis[mask == val] * 0.5 + np.array(color) * 0.5

out_path = "scripts/debug_tulane_vis.png"
cv2.imwrite(out_path, vis)
print(f"Visualization saved to {out_path}")
