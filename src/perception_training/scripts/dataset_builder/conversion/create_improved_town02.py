import os
import glob
import cv2
import numpy as np
import argparse
from sklearn.model_selection import train_test_split
import shutil
import sys
import torch
import torchvision.transforms as transforms

# CARLA Semantic Tags
ROAD_CLASS = 7
ROAD_LINE_CLASS = 6

YOLOP_WEIGHTS = 'models/yolop/retrained_yolop_models/weights/End-to-end.pth'
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
transform = transforms.Compose([transforms.ToTensor(), normalize])

def setup_yolop_model():
    sys.path.append('models/yolop/retrained_yolop_models')
    from lib.config import cfg
    from lib.models import get_net
    from lib.utils.utils import select_device
    
    device = select_device(None, '0')
    model = get_net(cfg)
    checkpoint = torch.load(YOLOP_WEIGHTS, map_location=device)
    model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
    model.to(device).eval()
    return model, device

def get_yolop_pred(img_bgr, model, device):
    h0, w0 = img_bgr.shape[:2]
    img_resized = cv2.resize(img_bgr, (640, 640))
    img_tensor = transform(img_resized).to(device).unsqueeze(0)
    
    with torch.no_grad():
        _, _, ll_seg_out = model(img_tensor)
    
    ll_seg_mask = torch.nn.functional.interpolate(ll_seg_out, size=(h0, w0), mode='bilinear')
    _, ll_seg_mask = torch.max(ll_seg_mask, 1)
    y_pred = ll_seg_mask.squeeze().cpu().numpy().astype(np.uint8) * 255
    return y_pred

def create_improved():
    input_dir = 'datasets/raw_data'
    output_dir = 'scripts/data_conversion/yolop_town02_improved'
    
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
        
    rgb_files = sorted(glob.glob(os.path.join(input_dir, "Town02", "rgb", "*.png")))
    train_files, val_files = train_test_split(rgb_files, test_size=0.2, random_state=42)
    
    for d in ["images/train", "images/val", "da_seg_annotations/train", "da_seg_annotations/val", "ll_seg_annotations/train", "ll_seg_annotations/val", "det_annotations/train", "det_annotations/val"]:
        os.makedirs(os.path.join(output_dir, d), exist_ok=True)
        
    model, device = setup_yolop_model()
    
    def process_split(files, split):
        print(f"Processing {split}...")
        for rgb_path in files:
            filename = os.path.basename(rgb_path)
            frame_id = filename.split('_')[1].split('.')[0]
            seg_path = os.path.join(input_dir, "Town02", "seg", f"seg_{frame_id}.png")
            
            rgb_img = cv2.imread(rgb_path)
            seg_img = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
            seg_class = seg_img[:, :, 2] if len(seg_img.shape) == 3 else seg_img
            
            # DA MASK
            da_mask = ((seg_class == ROAD_CLASS) | (seg_class == ROAD_LINE_CLASS)).astype(np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
            da_mask = cv2.morphologyEx(da_mask, cv2.MORPH_CLOSE, kernel)
            
            # CARLA GT LL (Center lines)
            carla_gt = (seg_class == ROAD_LINE_CLASS).astype(np.uint8) * 255
            
            # YOLOP PRED (Side boundaries + Center lines from original model)
            yolop_pred = get_yolop_pred(rgb_img, model, device)
            
            # MERGE: Keep ALL YOLOP predictions (to preserve side lines) AND add CARLA GT
            ll_mask = cv2.bitwise_or(yolop_pred, carla_gt)
            ll_mask_binary = (ll_mask > 0).astype(np.uint8) * 255
            
            # Save
            new_filename = f"Town02_{filename}"
            shutil.copy(rgb_path, os.path.join(output_dir, "images", split, new_filename))
            cv2.imwrite(os.path.join(output_dir, "da_seg_annotations", split, new_filename), da_mask * 255)
            cv2.imwrite(os.path.join(output_dir, "ll_seg_annotations", split, new_filename), ll_mask_binary)
            
            filename_noext = os.path.splitext(new_filename)[0]
            with open(os.path.join(output_dir, "det_annotations", split, f"{filename_noext}.json"), 'w') as f:
                f.write('{"frames": [{"objects": []}]}')
                
    process_split(train_files, 'train')
    process_split(val_files, 'val')

if __name__ == "__main__":
    create_improved()
