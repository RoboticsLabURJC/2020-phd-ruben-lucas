import cv2
import numpy as np
import os
import glob
import shutil
from sklearn.model_selection import train_test_split
import sys
import torch
import torchvision.transforms as transforms

# Reuse logic from convert_to_yolop.py
ROAD_CLASS = 7
ROAD_LINE_CLASS = 6

# Original YOLOP for pseudo-labeling side boundaries (from the distilled knowledge we agreed on)
YOLOP_WEIGHTS = 'models/yolop/retrained_yolop_models/weights/End-to-end.pth'
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
transform = transforms.Compose([transforms.ToTensor(), normalize])

def setup_yolop_model():
    sys.path.append('models/yolop/retrained_yolop_models')
    from lib.models import get_net
    from lib.config import cfg
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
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
    return ll_seg_mask.squeeze().cpu().numpy().astype(np.uint8) * 255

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
    except: return 0

def run():
    input_dir = 'datasets/raw_data'
    output_dir = 'scripts/data_conversion/yolop_curvy_balanced'
    
    if os.path.exists(output_dir): shutil.rmtree(output_dir)
    for d in ["images", "da_seg_annotations", "ll_seg_annotations", "det_annotations"]:
        for s in ["train", "val"]: os.makedirs(os.path.join(output_dir, d, s), exist_ok=True)

    model, device = setup_yolop_model()
    
    all_files = []
    for town in ['Town01', 'Town02']:
        rgb_files = glob.glob(os.path.join(input_dir, town, "rgb", "*.png"))
        for rf in rgb_files:
            fid = os.path.basename(rf).replace('rgb_', '').replace('.png', '')
            sf = os.path.join(input_dir, town, "seg", f"seg_{fid}.png")
            if os.path.exists(sf):
                c = get_curvature(sf)
                all_files.append({'rgb': rf, 'seg': sf, 'curv': c, 'town': town})

    # SORT BY CURVATURE
    all_files.sort(key=lambda x: x['curv'], reverse=True)
    
    # BALANCING STRATEGY:
    # Take top 1000 sharpest curves
    # Take 1000 random straight/gentle roads
    curves = [f for f in all_files if f['curv'] > 0.0005]
    straights = [f for f in all_files if f['curv'] <= 0.0005]
    
    selected = curves[:1500] # Prioritize up to 1500 curves
    import random
    random.seed(42)
    selected += random.sample(straights, min(len(straights), 1000))
    
    train_f, val_f = train_test_split(selected, test_size=0.15, random_state=42)
    
    def process(files, split):
        print(f"Processing {len(files)} files for {split}...")
        for item in files:
            rgb_img = cv2.imread(item['rgb'])
            seg_img = cv2.imread(item['seg'], cv2.IMREAD_UNCHANGED)
            seg_class = seg_img[:, :, 2] if len(seg_img.shape) == 3 else seg_img
            
            # DA Mask
            da_mask = ((seg_class == ROAD_CLASS) | (seg_class == ROAD_LINE_CLASS)).astype(np.uint8)
            da_mask = cv2.morphologyEx(da_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
            
            # Hybrid LL Mask (Knowledge Distillation)
            carla_gt = (seg_class == ROAD_LINE_CLASS).astype(np.uint8) * 255
            yolop_p = get_yolop_pred(rgb_img, model, device)
            ll_mask = cv2.bitwise_or(yolop_p, carla_gt)
            
            fname = f"{item['town']}_{os.path.basename(item['rgb'])}"
            shutil.copy(item['rgb'], os.path.join(output_dir, "images", split, fname))
            cv2.imwrite(os.path.join(output_dir, "da_seg_annotations", split, fname), da_mask * 255)
            cv2.imwrite(os.path.join(output_dir, "ll_seg_annotations", split, fname), (ll_mask > 0).astype(np.uint8) * 255)
            
            fid_noext = os.path.splitext(fname)[0]
            with open(os.path.join(output_dir, "det_annotations", split, f"{fid_noext}.json"), 'w') as f:
                f.write('{"frames": [{"objects": []}]}')

    process(train_f, 'train')
    process(val_f, 'val')
    print("Balanced Dataset Complete.")

if __name__ == "__main__": run()
