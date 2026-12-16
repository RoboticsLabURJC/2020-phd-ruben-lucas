import sys
import os
import cv2
import torch
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '../models/yolop/retrained_yolop_models'))
from lib.models import get_net
from lib.config import cfg
import torchvision.transforms as transforms
import glob
import random

def evaluate_carla_da_ll(weight_path, town, num_samples=50):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = get_net(cfg)
    checkpoint = torch.load(weight_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
    model = model.to(device)
    model.eval()

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([transforms.ToTensor(), normalize])

    rgb_dir = os.path.join(os.path.dirname(__file__), f"datasets/raw_data/{town}/rgb")
    if not os.path.exists(rgb_dir):
        print(f"Directory not found: {rgb_dir}")
        return

    rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
    if not rgb_files:
        return
        
    random.seed(42)
    sample_files = random.sample(rgb_files, min(num_samples, len(rgb_files)))

    da_intersection, da_union = 0, 0
    ll_intersection, ll_union = 0, 0

    for img_path in sample_files:
        img_name = os.path.basename(img_path)
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (640, 640))
        img_tensor = transform(img_resized).unsqueeze(0).to(device)

        frame_id = img_name.split('_')[1].split('.')[0]
        gt_path = os.path.join(os.path.dirname(__file__), f"datasets/raw_data/{town}/seg/seg_{frame_id}.png")
        if not os.path.exists(gt_path): continue

        gt_seg = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
        seg_class = gt_seg[:, :, 2] if len(gt_seg.shape) == 3 else gt_seg
        
        # DA GT
        da_gt = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        da_gt = cv2.morphologyEx(da_gt, cv2.MORPH_CLOSE, kernel)
        da_gt_resized = cv2.resize(da_gt, (640, 640), interpolation=cv2.INTER_NEAREST)

        # LL GT
        ll_gt = (seg_class == 6).astype(np.uint8)
        ll_gt_resized = cv2.resize(ll_gt, (640, 640), interpolation=cv2.INTER_NEAREST)

        # Infer
        with torch.no_grad():
            _, da_pred, ll_pred = model(img_tensor)
            
            _, da_pred_mask = torch.max(da_pred, 1)
            da_pred_np = da_pred_mask.squeeze().cpu().numpy()
            
            _, ll_pred_mask = torch.max(ll_pred, 1)
            ll_pred_np = ll_pred_mask.squeeze().cpu().numpy()

        da_intersection += np.logical_and(da_gt_resized, da_pred_np).sum()
        da_union += np.logical_or(da_gt_resized, da_pred_np).sum()

        ll_intersection += np.logical_and(ll_gt_resized, ll_pred_np).sum()
        ll_union += np.logical_or(ll_gt_resized, ll_pred_np).sum()

    da_iou = da_intersection / (da_union + 1e-6)
    ll_iou = ll_intersection / (ll_union + 1e-6)
    print(f"Town: {town} | DA IoU: {da_iou:.4f} | LL IoU: {ll_iou:.4f}")

if __name__ == "__main__":
    evaluate_carla_da_ll(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 50)
