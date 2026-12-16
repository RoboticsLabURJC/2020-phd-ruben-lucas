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
    
    # Clean up small noise first
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    ll_mask = cv2.morphologyEx(ll_mask, cv2.MORPH_OPEN, kernel_clean)
    
    continuous_mask = ll_mask.copy()
    
    # Get connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ll_mask, connectivity=8)
    
    valid_comps = []
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 10:
            # Find the top-most and bottom-most points of this segment
            component_pixels = np.argwhere(labels == i)
            # component_pixels are [y, x]
            top_pt = component_pixels[np.argmin(component_pixels[:, 0])] # [y, x]
            bot_pt = component_pixels[np.argmax(component_pixels[:, 0])] # [y, x]
            
            valid_comps.append({
                'id': i,
                'centroid': centroids[i],
                'top': [top_pt[1], top_pt[0]], # [x, y]
                'bot': [bot_pt[1], bot_pt[0]], # [x, y]
                'area': stats[i, cv2.CC_STAT_AREA]
            })
            
    # Sort from bottom of the image upwards
    valid_comps = sorted(valid_comps, key=lambda c: c['bot'][1], reverse=True)
    
    for i in range(len(valid_comps)):
        # Start from the TOP of the current segment
        x1, y1 = valid_comps[i]['top']
        
        best_match = None
        min_cost = float('inf')
        
        # Search for the BOTTOM of a segment higher up
        for j in range(i + 1, len(valid_comps)):
            x2, y2 = valid_comps[j]['bot']
            
            dy = y1 - y2 # Always positive since y2 < y1
            dx = x1 - x2
            
            if dy <= 0: continue
            
            dist = np.hypot(dx, dy)
            
            # Dynamic Constraints:
            # Gaps at the bottom (high y) are larger than at the top (low y)
            # Perspective means a 300px gap at y=700 is like a 30px gap at y=350.
            max_allowed_dy = 450 if y1 > 500 else 150
            
            # Angular check:
            # angle_deg = 90 means perfectly vertical connection.
            # We want to avoid connections that are too horizontal (jumping lanes).
            angle_deg = np.degrees(np.arctan2(dy, abs(dx)))
            
            if dy < max_allowed_dy and angle_deg > 65:
                # Cost function: prioritize proximity but penalize horizontal offset
                cost = dist + (abs(dx) * 2) 
                
                if cost < min_cost:
                    min_cost = cost
                    best_match = (x2, y2)
        
        if best_match:
            x2, y2 = best_match
            cv2.line(continuous_mask, (int(x1), int(y1)), (int(x2), int(y2)), 1, thickness=4)
            
    # Create overlay
    color_seg = np.zeros_like(rgb)
    color_seg[:, :, 2] = continuous_mask * 255 # Red
    
    overlay = cv2.addWeighted(rgb, 0.7, color_seg, 0.4, 0)
    cv2.imwrite(os.path.join(out_dir, rgb_path), overlay)

print(f"Finished Improved Tracking (V2). Saved to {out_dir}")
