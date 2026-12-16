import cv2
import numpy as np
import os
import glob
import shutil
import sys
import torch
import torchvision.transforms as transforms

sys.path.append('models/yolop/retrained_yolop_models')
from lib.models import get_net
from lib.config import cfg
import torch.nn.functional as F

WEIGHTS = 'models/yolop/retrained_yolop_models/weights/drivable_refinement_End-to-end.pth'
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
transform = transforms.Compose([transforms.ToTensor(), normalize])

def setup_model():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = get_net(cfg)
    checkpoint = torch.load(WEIGHTS, map_location=device)
    model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
    model.to(device).eval()
    return model, device

def get_loss_score(img_bgr, gt_da, model, device):
    h0, w0 = img_bgr.shape[:2]
    img_resized = cv2.resize(img_bgr, (640, 640))
    img_tensor = transform(img_resized).to(device).unsqueeze(0)
    
    with torch.no_grad():
        _, da_pred, _ = model(img_tensor)
        
    da_mask = F.interpolate(da_pred, size=(h0, w0), mode='bilinear')
    _, da_pred_mask = torch.max(da_mask, 1)
    pred = da_pred_mask.squeeze().cpu().numpy()
    
    # Simple XOR to find areas of disagreement
    gt_binary = (gt_da > 0).astype(np.uint8)
    error_mask = np.logical_xor(pred, gt_binary)
    error_score = np.sum(error_mask) / (h0 * w0)
    return error_score

def run():
    print("Initializing model for Hard Negative Mining...")
    model, device = setup_model()
    
    results = []
    print("Evaluating frames from balanced dataset...")
    
    # We mine from the curvy balanced dataset to find the hardest of the hard
    train_dir = 'scripts/data_conversion/yolop_curvy_balanced/images/train'
    val_dir = 'scripts/data_conversion/yolop_curvy_balanced/images/val'
    
    for d in [train_dir, val_dir]:
        files = glob.glob(os.path.join(d, "*.png"))
        for i, img_path in enumerate(files):
            if i % 200 == 0: print(f"Scanned {i}/{len(files)}...")
            filename = os.path.basename(img_path)
            
            da_path = img_path.replace('/images/', '/da_seg_annotations/')
            if not os.path.exists(da_path): continue
                
            img = cv2.imread(img_path)
            gt_da = cv2.imread(da_path, cv2.IMREAD_GRAYSCALE)
            
            score = get_loss_score(img, gt_da, model, device)
            results.append((img_path, score))

    results.sort(key=lambda x: x[1], reverse=True)
    
    # Take top 30% hardest frames
    top_n = int(len(results) * 0.3)
    hardest = results[:top_n]
    
    print(f"\nIdentified {len(hardest)} hard negative frames.")
    
    out_dir = 'scripts/data_conversion/yolop_hard_negatives'
    if os.path.exists(out_dir): shutil.rmtree(out_dir)
    
    for d in ["images", "da_seg_annotations", "ll_seg_annotations", "det_annotations"]:
        for s in ["train", "val"]: os.makedirs(os.path.join(out_dir, d, s), exist_ok=True)
        
    from sklearn.model_selection import train_test_split
    train_f, val_f = train_test_split(hardest, test_size=0.1, random_state=42)
    
    def copy_split(files, split):
        for img_path, score in files:
            fname = os.path.basename(img_path)
            
            # Copy all related files
            shutil.copy(img_path, os.path.join(out_dir, "images", split, fname))
            shutil.copy(img_path.replace('/images/', '/da_seg_annotations/'), os.path.join(out_dir, "da_seg_annotations", split, fname))
            shutil.copy(img_path.replace('/images/', '/ll_seg_annotations/'), os.path.join(out_dir, "ll_seg_annotations", split, fname))
            
            json_name = fname.replace('.png', '.json')
            shutil.copy(img_path.replace('/images/', '/det_annotations/').replace('.png', '.json'), os.path.join(out_dir, "det_annotations", split, json_name))

    print("Building Hard Negative Dataset...")
    copy_split(train_f, 'train')
    copy_split(val_f, 'val')
    print("Done!")

if __name__ == "__main__":
    run()
