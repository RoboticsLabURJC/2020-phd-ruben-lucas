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
    
    # 1. CLUSTERING VIA PREDICTIVE TRACKING
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ll_mask, connectivity=8)
    
    img_h, img_w = ll_mask.shape
    vp_x, vp_y = img_w / 2, img_h * 0.4 # Approximate Vanishing Point
    
    comps = []
    for i in range(1, num_labels):
        # Keep EVERYTHING > 0 to not miss perspective lines
        pts = np.argwhere(labels == i) # [y, x]
        if len(pts) == 0: continue
            
        top_pt = pts[np.argmin(pts[:, 0])]
        bot_pt = pts[np.argmax(pts[:, 0])]
        
        dy = top_pt[0] - bot_pt[0] # negative
        dx = top_pt[1] - bot_pt[1]
        
        slope = dx / dy if dy != 0 else 0
        height = abs(dy)
        
        # If it's a tiny dot, guess its slope based on the vanishing point
        if height < 8:
            vp_dy = vp_y - top_pt[0]
            slope = (vp_x - top_pt[1]) / vp_dy if vp_dy != 0 else 0
            
        comps.append({
            'pts': pts,
            'top': (top_pt[1], top_pt[0]), # (x, y)
            'bot': (bot_pt[1], bot_pt[0]), # (x, y)
            'slope': slope,
        })
        
    # Sort bottom to top
    comps = sorted(comps, key=lambda c: c['bot'][1], reverse=True)
    tracks = []
    
    for comp in comps:
        best_track = None
        min_error = float('inf')
        
        for t_idx, track in enumerate(tracks):
            t_top_x, t_top_y = track['top']
            dy = comp['bot'][1] - t_top_y # negative distance up
            if dy >= 0: continue 
                
            predicted_x = t_top_x + track['slope'] * dy
            error_x = abs(comp['bot'][0] - predicted_x)
            
            # Dynamic Error: Allow larger errors at the bottom, very strict at the top
            max_error = max(5.0, (comp['bot'][1] / img_h) * 80.0)
            
            if error_x < max_error and error_x < min_error:
                min_error = error_x
                best_track = t_idx
                
        if best_track is not None:
            tracks[best_track]['comps'].append(comp)
            conn_dy = comp['bot'][1] - tracks[best_track]['top'][1]
            conn_dx = comp['bot'][0] - tracks[best_track]['top'][0]
            conn_slope = conn_dx / conn_dy if conn_dy != 0 else tracks[best_track]['slope']
            
            tracks[best_track]['slope'] = 0.5 * tracks[best_track]['slope'] + 0.5 * conn_slope
            tracks[best_track]['top'] = comp['top']
        else:
            tracks.append({'comps': [comp], 'top': comp['top'], 'slope': comp['slope']})

    # 2. RENDER USING STRAIGHT LINES (TRACKING)
    continuous_mask = ll_mask.copy()
    for track in tracks:
        t_comps = sorted(track['comps'], key=lambda c: c['bot'][1], reverse=True)
        for i in range(len(t_comps) - 1):
            pt1 = t_comps[i]['top']
            pt2 = t_comps[i+1]['bot']
            cv2.line(continuous_mask, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), 1, thickness=4)

    color_seg = np.zeros_like(rgb)
    color_seg[:, :, 2] = continuous_mask * 255
    overlay = cv2.addWeighted(rgb, 0.7, color_seg, 0.5, 0)
    cv2.imwrite(os.path.join(out_dir, rgb_path), overlay)

print(f"Finished V3 Tracking. Saved to {out_dir}")