import cv2
import numpy as np
import os
import glob

def get_curvature(seg_path):
    seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
    if seg is None: return 0
    seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
    # Lane line class is 6
    ll_mask = (seg_class == 6).astype(np.uint8)
    
    y, x = np.where(ll_mask > 0)
    if len(y) < 100: return 0
    
    # Fit a 2nd degree polynomial: x = Ay^2 + By + C
    try:
        poly = np.polyfit(y, x, 2)
        # The 'A' coefficient (poly[0]) represents the curvature
        return abs(poly[0])
    except:
        return 0

towns = ['Town01', 'Town02']
results = []

for town in towns:
    print(f"Scanning {town}...")
    seg_files = sorted(glob.glob(f"datasets/raw_data/{town}/seg/*.png"))
    for sp in seg_files:
        curv = get_curvature(sp)
        if curv > 0.0005: # Heuristic for "curvy enough"
            results.append((town, sp, curv))

# Sort by curvature
results.sort(key=lambda x: x[2], reverse=True)

print("\nTop 10 Curved Images found:")
for t, p, c in results[:10]:
    rgb_p = p.replace('/seg/seg_', '/rgb/rgb_')
    print(f"{t} | {os.path.basename(rgb_p)} | Curvature: {c:.6f}")

# Create a visualization montage of the top 8
import matplotlib.pyplot as plt
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
for i, (t, p, c) in enumerate(results[:8]):
    rgb_p = p.replace('/seg/seg_', '/rgb/rgb_')
    img = cv2.imread(rgb_p)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Overlay DA and LL from GT
    seg = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
    da_mask = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8)
    ll_mask = (seg_class == 6).astype(np.uint8)
    
    overlay = img.copy()
    overlay[da_mask > 0] = overlay[da_mask > 0] * 0.7 + np.array([0, 255, 0]) * 0.3
    overlay[ll_mask > 0] = overlay[ll_mask > 0] * 0.5 + np.array([255, 0, 0]) * 0.5
    
    ax = axes[i//4, i%4]
    ax.imshow(overlay)
    ax.set_title(f"{t}: {os.path.basename(rgb_p)}\nCurv: {c:.5f}")
    ax.axis('off')

plt.tight_layout()
plt.savefig('scripts/curve_verification.png')
print("\nVerification montage saved to scripts/curve_verification.png")
