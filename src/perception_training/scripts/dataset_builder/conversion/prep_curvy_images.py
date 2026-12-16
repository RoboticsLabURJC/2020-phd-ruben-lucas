import cv2
import numpy as np
import os
import shutil
import glob
import warnings

warnings.simplefilter('ignore', np.RankWarning)

def get_curvature(seg_path):
    seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
    if seg is None: return 0
    seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
    ll_mask = (seg_class == 6).astype(np.uint8)
    y, x = np.where(ll_mask > 0)
    if len(y) < 100: return 0
    try: return abs(np.polyfit(y, x, 2)[0])
    except: return 0

base_out = "scripts/curvy_test"
img_out = os.path.join(base_out, "images")
seg_out = os.path.join(base_out, "seg")

if os.path.exists(base_out):
    shutil.rmtree(base_out)
os.makedirs(img_out, exist_ok=True)
os.makedirs(seg_out, exist_ok=True)

for town in ['Town01', 'Town02']:
    files = []
    print(f"Scanning {town} for curviest frames...")
    for sf in glob.glob(f"datasets/raw_data/{town}/seg/*.png"):
        c = get_curvature(sf)
        if c > 0: files.append((sf, c))
    
    files.sort(key=lambda x: x[1], reverse=True)
    top20 = files[:20]
    
    for sf, c in top20:
        rf = sf.replace('/seg/seg_', '/rgb/rgb_')
        frame_id = os.path.basename(rf).replace('rgb_', '').replace('.png', '')
        
        new_rgb = f"rgb_{town}_{frame_id}.png"
        new_seg = f"seg_{town}_{frame_id}.png"
        
        shutil.copy(rf, os.path.join(img_out, new_rgb))
        shutil.copy(sf, os.path.join(seg_out, new_seg))

print(f"\nExtracted 40 highly curved images to {base_out}")
