import cv2
import glob
import os
import numpy as np

def clean_labels():
    print("Mathematical Label Smoothing initiated...")
    ll_dir = 'scripts/data_conversion/yolop_hybrid_ultimate/ll_seg_annotations'
    
    # We use a tall, narrow kernel. This is a powerful robotics trick for lane lines.
    # It assumes lane lines are mostly vertical/diagonal. 
    # It will mathematically delete horizontal noise (wobbles) and connect vertical gaps.
    kernel_open = np.ones((5, 2), np.uint8)
    kernel_close = np.ones((9, 3), np.uint8)
    
    cleaned_count = 0
    for split in ['train', 'val']:
        files = glob.glob(os.path.join(ll_dir, split, "*.png"))
        for f in files:
            img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            if img is None: continue
            
            # 1. Opening: Deletes tiny isolated noise pixels (fake lines)
            clean_img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel_open)
            
            # 2. Closing: Fills in gaps and smooths the edges of the remaining lines
            clean_img = cv2.morphologyEx(clean_img, cv2.MORPH_CLOSE, kernel_close)
            
            # 3. Final polish: slight blur and threshold to soften jagged AI pixelation
            clean_img = cv2.GaussianBlur(clean_img, (3, 3), 0)
            _, clean_img = cv2.threshold(clean_img, 127, 255, cv2.THRESH_BINARY)
            
            cv2.imwrite(f, clean_img)
            cleaned_count += 1
            if cleaned_count % 500 == 0:
                print(f"  Cleaned {cleaned_count} masks...")

    print(f"Successfully smoothed and de-noised {cleaned_count} lane line masks!")

if __name__ == "__main__":
    clean_labels()
