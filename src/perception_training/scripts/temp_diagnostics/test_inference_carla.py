import sys
import os
import cv2
import torch
import numpy as np

# Append scripts folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models_wrapper import SegFormerWrapper

def iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    uni = np.logical_or(pred, gt).sum()
    return inter / (uni + 1e-6)

def test_model(name, path):
    device = torch.device('cpu')
    print(f"\n--- Testing {name} model ---")
    m = SegFormerWrapper(name, path, device)
    
    rgb_path = 'scripts/carla_benchmark_set/Town01_rgb_000000.png'
    img_bgr = cv2.imread(rgb_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    seg_path = 'scripts/carla_benchmark_set/Town01_seg_000000.png'
    seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
    seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
    da_gt = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8)
    ll_gt = (seg_class == 6).astype(np.uint8)
    
    da, ll, _ = m.predict(img_rgb)
    print("Predictions uniques:", np.unique(da), np.unique(ll))
    print("DA predicted pixels:", da.sum(), "LL predicted pixels:", ll.sum())
    print("DA IoU:", iou(da, da_gt))
    print("LL IoU:", iou(ll, ll_gt))
    
    # Check if classes are flipped
    print("IoU if LL is class 1:", iou(da, ll_gt))
    print("IoU if DA is class 2:", iou(ll, da_gt))

if __name__ == '__main__':
    test_model('SegFormer_CARLA', 'training/SegFormer_CARLA_v2/final_master_b5')
    test_model('SegFormer_Hybrid', 'training/SegFormer_Hybrid/final_hybrid_b5')
