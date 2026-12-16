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
    
    continuous_mask = np.zeros_like(ll_mask)
    
    # Simple Heuristic: Split into Left and Right halves for basic fitting
    y, x = np.where(ll_mask > 0)
    mid_x = ll_mask.shape[1] // 2
    
    for half in ['left', 'right']:
        idx = (x < mid_x) if half == 'left' else (x >= mid_x)
        hx, hy = x[idx], y[idx]
        
        if len(hx) > 30: # Need enough points to fit a curve
            # Fit 2nd degree polynomial: x = A*y^2 + B*y + C
            poly = np.polyfit(hy, hx, 2)
            
            y_plot = np.arange(np.min(hy), np.max(hy), 1)
            x_plot = np.polyval(poly, y_plot).astype(int)
            
            # Keep within bounds
            valid = (x_plot >= 0) & (x_plot < ll_mask.shape[1])
            x_plot = x_plot[valid]
            y_plot = y_plot[valid]
            
            if len(x_plot) > 0:
                pts = np.vstack((x_plot, y_plot)).astype(np.int32).T
                cv2.polylines(continuous_mask, [pts], isClosed=False, color=1, thickness=5)
    
    # Create overlay
    color_seg = np.zeros_like(rgb)
    color_seg[:, :, 2] = continuous_mask * 255 # Red channel
    
    overlay = cv2.addWeighted(rgb, 0.7, color_seg, 0.5, 0)
    cv2.imwrite(os.path.join(out_dir, rgb_path), overlay)

print(f"Finished Polyfit approach. Saved to {out_dir}")
