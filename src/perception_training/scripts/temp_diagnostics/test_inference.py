import sys
import os
import cv2
import torch
import numpy as np

# Append scripts folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models_wrapper import SegFormerWrapper

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading SegFormer_Hybrid on {device}...")
    m = SegFormerWrapper('Hybrid', 'training/SegFormer_Hybrid/final_hybrid_b5', device)
    
    import glob
    files = sorted(glob.glob('scripts/carla_benchmark_set/*rgb*.png'))[:5]
    if not files:
        print("No files found!")
        return
        
    for f in files:
        img = cv2.imread(f)
        da, ll, _ = m.predict(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        print(f"{f} -> DA pixels: {da.sum()}, LL pixels: {ll.sum()}")

if __name__ == '__main__':
    main()
