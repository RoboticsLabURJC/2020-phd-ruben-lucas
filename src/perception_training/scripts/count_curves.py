import cv2
import numpy as np
import glob

def get_curvature(seg_path):
    seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
    if seg is None: return 0
    seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
    ll_mask = (seg_class == 6).astype(np.uint8)
    y, x = np.where(ll_mask > 0)
    if len(y) < 100: return 0
    try:
        poly = np.polyfit(y, x, 2)
        return abs(poly[0])
    except:
        return 0

towns = ['Town01', 'Town02']
curve_counts = {"gentle": 0, "moderate": 0, "sharp": 0}

for town in towns:
    seg_files = glob.glob(f"datasets/raw_data/{town}/seg/*.png")
    for sp in seg_files:
        c = get_curvature(sp)
        if c > 0.01:
            curve_counts["sharp"] += 1
        elif c > 0.002:
            curve_counts["moderate"] += 1
        elif c > 0.0005:
            curve_counts["gentle"] += 1

print(f"Total files scanned: {len(glob.glob('datasets/raw_data/Town0[12]/seg/*.png'))}")
print(f"Sharp curves: {curve_counts['sharp']}")
print(f"Moderate curves: {curve_counts['moderate']}")
print(f"Gentle curves: {curve_counts['gentle']}")
