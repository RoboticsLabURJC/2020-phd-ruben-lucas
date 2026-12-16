import sys
import os
import cv2
import torch
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '../models/yolop/retrained_yolop_models'))
from lib.models import get_net
from lib.config import cfg
import torchvision.transforms as transforms

def get_iou(weight_path, img_list, town):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = get_net(cfg)
    checkpoint = torch.load(weight_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
    model = model.to(device).eval()

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([transforms.ToTensor(), normalize])

    results = {}
    for img_name in img_list:
        img_path = os.path.join(os.path.dirname(__file__), f"datasets/raw_data/{town}/rgb/{img_name}")
        frame_id = img_name.split('_')[1].split('.')[0]
        gt_path = os.path.join(os.path.dirname(__file__), f"datasets/raw_data/{town}/seg/seg_{frame_id}.png")
        
        if not os.path.exists(img_path) or not os.path.exists(gt_path):
            continue

        img = cv2.imread(img_path)
        img_resized = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (640, 640))
        img_tensor = transform(img_resized).unsqueeze(0).to(device)

        gt_seg = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
        seg_class = gt_seg[:, :, 2] if len(gt_seg.shape) == 3 else gt_seg
        da_gt = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        da_gt = cv2.morphologyEx(da_gt, cv2.MORPH_CLOSE, kernel)
        da_gt_resized = cv2.resize(da_gt, (640, 640), interpolation=cv2.INTER_NEAREST)

        with torch.no_grad():
            _, da_pred, _ = model(img_tensor)
            _, da_pred_mask = torch.max(da_pred, 1)
            da_pred_np = da_pred_mask.squeeze().cpu().numpy()

        inter = np.logical_and(da_gt_resized, da_pred_np).sum()
        uni = np.logical_or(da_gt_resized, da_pred_np).sum()
        results[img_name] = inter / (uni + 1e-6)
    return results

imgs = ["rgb_000051.png", "rgb_000087.png", "rgb_000124.png", "rgb_000011.png"]
old_res = get_iou("models/yolop/retrained_yolop_models/runs/BddDataset/End-to-end-0503.pth", imgs, "Town01")
new_res = get_iou("models/yolop/retrained_yolop_models/runs/BddDataset/_2026-05-03-21-04/epoch-15.pth", imgs, "Town01")

for img in imgs:
    print(f"{img}: {old_res.get(img, 0):.4f} -> {new_res.get(img, 0):.4f} (Gain: {new_res.get(img,0)-old_res.get(img,0):.4f})")
