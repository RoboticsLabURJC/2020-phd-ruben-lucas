import cv2
import numpy as np
import glob
import os

img_path = glob.glob("scripts/benchmark_results/overlays/*Town02*.png")[0]
img = cv2.imread(img_path)
print(f"Loaded {img_path}")
