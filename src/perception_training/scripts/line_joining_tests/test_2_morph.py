import cv2
import numpy as np
import os
import sys

img_dir = sys.argv[1]
seg_dir = sys.argv[2]
out_dir = sys.argv[3]
os.makedirs(out_dir, exist_ok=True)

for rgb_path in os.listdir(img_dir):
    if not (rgb_path.endswith('.png') or rgb_path.endswith('.jpg')): continue
    
    frame_id = rgb_path.replace('rgb_', '').replace('.png', '').replace('.jpg', '')
    seg_path = os.path.join(seg_dir, f"seg_{frame_id}.png")
    
    if not os.path.exists(seg_path): continue
        
    rgb = cv2.imread(os.path.join(img_dir, rgb_path))
    seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
    
    seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
    ll_mask = (seg_class == 6).astype(np.uint8)
    
    # Use a tall, slightly wide kernel to bridge vertical gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 65))
    continuous_mask = cv2.morphologyEx(ll_mask, cv2.MORPH_CLOSE, kernel)
    
    # Create overlay
    color_seg = np.zeros_like(rgb)
    color_seg[:, :, 2] = continuous_mask * 255 # Red channel
    
    overlay = cv2.addWeighted(rgb, 0.7, color_seg, 0.5, 0)
    cv2.imwrite(os.path.join(out_dir, rgb_path), overlay)

print(f"Finished Morphological approach. Saved to {out_dir}")
