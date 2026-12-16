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
    
    # 1. CLUSTERING VIA PREDICTIVE TRACKING (Same as V3)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ll_mask, connectivity=8)
    img_h, img_w = ll_mask.shape
    vp_x, vp_y = img_w / 2, img_h * 0.4 
    
    comps = []
    for i in range(1, num_labels):
        pts = np.argwhere(labels == i) 
        if len(pts) == 0: continue
            
        top_pt = pts[np.argmin(pts[:, 0])]
        bot_pt = pts[np.argmax(pts[:, 0])]
        
        dy = top_pt[0] - bot_pt[0] 
        dx = top_pt[1] - bot_pt[1]
        slope = dx / dy if dy != 0 else 0
        
        if abs(dy) < 8:
            vp_dy = vp_y - top_pt[0]
            slope = (vp_x - top_pt[1]) / vp_dy if vp_dy != 0 else 0
            
        comps.append({'pts': pts, 'top': (top_pt[1], top_pt[0]), 'bot': (bot_pt[1], bot_pt[0]), 'slope': slope})
        
    comps = sorted(comps, key=lambda c: c['bot'][1], reverse=True)
    tracks = []
    
    for comp in comps:
        best_track, min_error = None, float('inf')
        for t_idx, track in enumerate(tracks):
            dy = comp['bot'][1] - track['top'][1] 
            if dy >= 0: continue 
                
            predicted_x = track['top'][0] + track['slope'] * dy
            error_x = abs(comp['bot'][0] - predicted_x)
            max_error = max(5.0, (comp['bot'][1] / img_h) * 80.0)
            
            if error_x < max_error and error_x < min_error:
                min_error, best_track = error_x, t_idx
                
        if best_track is not None:
            tracks[best_track]['comps'].append(comp)
            conn_dy = comp['bot'][1] - tracks[best_track]['top'][1]
            conn_slope = (comp['bot'][0] - tracks[best_track]['top'][0]) / conn_dy if conn_dy != 0 else tracks[best_track]['slope']
            tracks[best_track]['slope'] = 0.5 * tracks[best_track]['slope'] + 0.5 * conn_slope
            tracks[best_track]['top'] = comp['top']
        else:
            tracks.append({'comps': [comp], 'top': comp['top'], 'slope': comp['slope']})

    # 2. RENDER USING POLYNOMIAL FITTING
    continuous_mask = np.zeros_like(ll_mask)
    for track in tracks:
        all_y, all_x = [], []
        for comp in track['comps']:
            all_y.extend(comp['pts'][:, 0])
            all_x.extend(comp['pts'][:, 1])
            
        if len(all_y) == 0: continue
        all_y, all_x = np.array(all_y), np.array(all_x)
        
        y_spread = np.max(all_y) - np.min(all_y)
        if y_spread > 40 and len(all_y) > 20:
            # Enough spread to fit a curve
            poly = np.polyfit(all_y, all_x, 2)
            y_plot = np.arange(np.min(all_y), np.max(all_y), 1)
            x_plot = np.polyval(poly, y_plot).astype(int)
            
            valid = (x_plot >= 0) & (x_plot < img_w)
            pts = np.vstack((x_plot[valid], y_plot[valid])).astype(np.int32).T
            if len(pts) > 0:
                cv2.polylines(continuous_mask, [pts], isClosed=False, color=1, thickness=4)
        else:
            # Fallback to lines if it's too short
            for comp in track['comps']:
                continuous_mask[comp['pts'][:, 0], comp['pts'][:, 1]] = 1
            t_comps = sorted(track['comps'], key=lambda c: c['bot'][1], reverse=True)
            for i in range(len(t_comps) - 1):
                pt1 = t_comps[i]['top']
                pt2 = t_comps[i+1]['bot']
                cv2.line(continuous_mask, (int(pt1[0]), int(pt1[1])), (int(pt2[0]), int(pt2[1])), 1, thickness=4)

    color_seg = np.zeros_like(rgb)
    color_seg[:, :, 2] = continuous_mask * 255
    overlay = cv2.addWeighted(rgb, 0.7, color_seg, 0.5, 0)
    cv2.imwrite(os.path.join(out_dir, rgb_path), overlay)

print(f"Finished V2 Polyfit. Saved to {out_dir}")