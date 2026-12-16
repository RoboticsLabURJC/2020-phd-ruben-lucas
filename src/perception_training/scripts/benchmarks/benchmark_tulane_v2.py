import sys
import os
import glob
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
import pandas as pd
import warnings

warnings.simplefilter('ignore', np.RankWarning)

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(project_root, 'models/yolop/retrained_yolop_models'))
from lib.models import get_net
from lib.config import cfg
import torch.nn.functional as F

def calculate_iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    uni = np.logical_or(pred, gt).sum()
    return inter / (uni + 1e-6)

def load_model(weight_path, device):
    model = get_net(cfg)
    try:
        checkpoint = torch.load(weight_path, map_location=device)
        model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
        model.to(device).eval()
        return model
    except Exception as e:
        print(f"Error loading {weight_path}: {e}")
        return None

def run_tulane_benchmark():
    device = torch.device('cpu') # Use CPU to avoid interrupting training
    tulane_val_dir = os.path.join(project_root, "CARLALANE_dataset/CARLANE/TuLane/data/val/target")
    
    out_dir = os.path.join(project_root, "scripts/tulane_benchmark_results")
    if os.path.exists(out_dir):
        import shutil
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    os.makedirs(os.path.join(out_dir, "overlays"))

    # Gather 50 TuLane real-world images
    all_imgs = sorted(glob.glob(os.path.join(tulane_val_dir, "**/*_image.jpg"), recursive=True))
    np.random.seed(42)
    selected_imgs = np.random.choice(all_imgs, 50, replace=False)
    
    models_info = [
        ("Base_BDD", os.path.join(project_root, "models/yolop/retrained_yolop_models/weights/End-to-end.pth")),
        ("M6_Robust", "/home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/envs/carla/utils/yolop/weights/all-towns/all-lightings/retrained_6_robustness_2026_05_22.pth"),
        ("M7_Excellence", "/home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/envs/carla/utils/yolop/weights/all-towns/all-lightings/retrained_7_excellence_2026_05_24.pth")
    ]
    
    loaded_models = {}
    print("Loading Models for Real-World Benchmark...")
    for name, path in models_info:
        model = load_model(path, device)
        if model is not None:
            loaded_models[name] = model

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([transforms.ToTensor(), normalize])
    
    results = []
    print(f"\nEvaluating {len(selected_imgs)} Real-World TuLane images...")
    
    for idx, img_path in enumerate(selected_imgs):
        fname = img_path.split('/')[-2] + ".png" # Use the parent folder ID as a unique name
        
        # Load TuLane Ground Truth (Lane Lines Only)
        label_path = img_path.replace('_image.jpg', '_label.png')
        if not os.path.exists(label_path): continue
            
        ll_gt = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if ll_gt is None: continue
        # TuLane masks are usually 0/1 or 0/255. Normalize to 0/1 binary.
        ll_gt = (ll_gt > 0).astype(np.uint8)
        
        img_bgr = cv2.imread(img_path)
        h0, w0 = img_bgr.shape[:2]
        img_tensor = transform(cv2.resize(img_bgr, (640, 640))).to(device).unsqueeze(0)
        
        row_data = {'Image': fname}
        
        for name, model in loaded_models.items():
            with torch.no_grad():
                _, _, ll_out = model(img_tensor)
            
            ll_p = F.interpolate(ll_out, size=(h0, w0), mode='bilinear')
            _, ll_m = torch.max(ll_p, 1)
            ll_m = ll_m.squeeze().numpy()
            
            row_data[f'{name}_LL'] = calculate_iou(ll_m, ll_gt)
            
        results.append(row_data)

    df = pd.DataFrame(results)
    cols = [c for c in df.columns if '_LL' in c]
    summary = df[cols].mean()
    summary = (summary * 100).round(2).astype(str) + '%'
    
    print("\n" + "="*80)
    print("            REAL-WORLD BOUNDARY BENCHMARK (TuLane Dataset)")
    print("="*80)
    print(summary.to_string())
    print("="*80)

if __name__ == "__main__":
    run_tulane_benchmark()
