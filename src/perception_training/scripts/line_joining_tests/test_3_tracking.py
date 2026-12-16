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
    
    continuous_mask = ll_mask.copy()
    
    # Get connected components (the individual dashes)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ll_mask, connectivity=8)
    
    valid_comps = []
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 5: # Ignore tiny noise
            valid_comps.append({
                'centroid': centroids[i],
                'box': stats[i]
            })
            
    # Sort from bottom of the image upwards (Highest Y to Lowest Y)
    valid_comps = sorted(valid_comps, key=lambda c: c['centroid'][1], reverse=True)
    
    # Draw lines connecting nearby segments
    for i in range(len(valid_comps)):
        x1, y1 = valid_comps[i]['centroid']
        
        best_match = None
        min_dist = float('inf')
        
        # Look at segments higher up in the image (y2 < y1)
        for j in range(i+1, len(valid_comps)):
            x2, y2 = valid_comps[j]['centroid']
            
            dy = y1 - y2
            dx = abs(x1 - x2)
            
            # Constraints: Must be going UP, and not too far horizontally (avoids crossing lanes)
            if 5 < dy < 150 and dx < 60:
                dist = np.hypot(dx, dy)
                if dist < min_dist:
                    min_dist = dist
                    best_match = (x2, y2)
        
        if best_match:
            x2, y2 = best_match
            cv2.line(continuous_mask, (int(x1), int(y1)), (int(x2), int(y2)), 1, thickness=5)
            
    # Create overlay
    color_seg = np.zeros_like(rgb)
    color_seg[:, :, 2] = continuous_mask * 255 # Red channel
    
    overlay = cv2.addWeighted(rgb, 0.7, color_seg, 0.5, 0)
    cv2.imwrite(os.path.join(out_dir, rgb_path), overlay)

print(f"Finished Tracking/Vector approach. Saved to {out_dir}")
