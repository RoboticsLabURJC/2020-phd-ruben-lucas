import sys
import os
import cv2
import torch
import numpy as np

# Add YOLOP to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../models/yolop/retrained_yolop_models'))
from lib.models import get_net
from lib.config import cfg
import torchvision.transforms as transforms

def evaluate_carla_da(weight_path):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = get_net(cfg)
    checkpoint = torch.load(weight_path, map_location=device)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    model.eval()

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([transforms.ToTensor(), normalize])

    # Test images
    img_dir = os.path.join(os.path.dirname(__file__), "visual_test_phase1/images")
    if not os.path.exists(img_dir):
        print("Test images not found!")
        return 0.0

    intersection = 0
    union = 0

    for img_name in os.listdir(img_dir):
        if not img_name.endswith('.png'): continue
        
        # Load image
        img_path = os.path.join(img_dir, img_name)
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (640, 640))
        img_tensor = transform(img_resized).unsqueeze(0).to(device)

        # Load GT
        frame_id = img_name.split('_')[1].split('.')[0]
        # Search for GT in raw data
        gt_found = False
        for town in ['Town01', 'Town02', 'Town03', 'Town04']:
            gt_path = os.path.join(os.path.dirname(__file__), f"datasets/raw_data/{town}/seg/seg_{frame_id}.png")
            if os.path.exists(gt_path):
                gt_found = True
                break
        
        if not gt_found:
            continue

        gt_seg = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
        seg_class = gt_seg[:, :, 2] if len(gt_seg.shape) == 3 else gt_seg
        da_gt = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        da_gt = cv2.morphologyEx(da_gt, cv2.MORPH_CLOSE, kernel)
        da_gt_resized = cv2.resize(da_gt, (640, 640), interpolation=cv2.INTER_NEAREST)

        # Infer
        with torch.no_grad():
            _, da_pred, _ = model(img_tensor)
            _, da_pred_mask = torch.max(da_pred, 1)
            da_pred_np = da_pred_mask.squeeze().cpu().numpy()

        # Calculate IoU
        inter = np.logical_and(da_gt_resized, da_pred_np).sum()
        uni = np.logical_or(da_gt_resized, da_pred_np).sum()
        intersection += inter
        union += uni

    iou = intersection / (union + 1e-6)
    print(f"DA IoU for {os.path.basename(weight_path)}: {iou:.4f}")
    return iou

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Provide weight path")
        sys.exit(1)
    evaluate_carla_da(sys.argv[1])
