import sys
import os
import glob
import cv2
import numpy as np
import torch
import pandas as pd
import warnings
from models_wrapper import YOLOPWrapper, SegFormerWrapper

warnings.simplefilter('ignore', np.RankWarning)

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def calculate_iou(pred, gt, class_id=1):
    inter = np.logical_and(pred == class_id, gt == class_id).sum()
    uni = np.logical_or(pred == class_id, gt == class_id).sum()
    return inter / (uni + 1e-6)

def calculate_miou(da_m, ll_m, da_gt, ll_gt):
    # Reconstruimos una mascara de 3 clases para calculo unificado
    # 0: Fondo, 1: Road, 2: Lane
    pred_3c = np.zeros_like(da_m)
    pred_3c[da_m > 0] = 1
    pred_3c[ll_m > 0] = 2
    
    gt_3c = np.zeros_like(da_gt)
    gt_3c[da_gt > 0] = 1
    gt_3c[ll_gt > 0] = 2
    
    ious = []
    for c in range(3):
        inter = np.logical_and(pred_3c == c, gt_3c == c).sum()
        uni = np.logical_or(pred_3c == c, gt_3c == c).sum()
        ious.append(inter / (uni + 1e-6))
    
    return np.mean(ious)

def get_granular_metrics(pred, gt):
    p = pred.ravel()
    g = gt.ravel()
    TP = np.logical_and(p == 1, g == 1).sum()
    FP = np.logical_and(p == 1, g == 0).sum()
    FN = np.logical_and(p == 0, g == 1).sum()
    precision = TP / (TP + FP + 1e-6)
    recall = TP / (TP + FN + 1e-6)
    return precision, recall

def run_benchmark(loaded_models, test_set="CARLA"):
    if test_set == "CARLA":
        bench_dir = os.path.join(project_root, "scripts", "carla_benchmark_set")
        rgb_files = sorted(glob.glob(os.path.join(bench_dir, "*rgb*.png")))
    else: # TuLane
        bench_dir = os.path.join(project_root, "CARLALANE_dataset/CARLANE/TuLane/data/val/target")
        rgb_files = sorted(glob.glob(os.path.join(bench_dir, "**/*_image.jpg"), recursive=True))
        if len(rgb_files) > 50:
            np.random.seed(42)
            rgb_files = sorted(np.random.choice(rgb_files, 50, replace=False))

    if not rgb_files:
        print(f"Error: No images found for {test_set}.")
        return None

    results = []
    print(f"\nEvaluando {len(rgb_files)} imágenes de {test_set}...")
    
    for idx, rgb_path in enumerate(rgb_files):
        if (idx + 1) % 10 == 0: print(f"  Procesada {idx+1}/{len(rgb_files)}...")
        
        img_bgr = cv2.imread(rgb_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Cargar GT
        if test_set == "CARLA":
            fname = os.path.basename(rgb_path)
            seg_path = os.path.join(os.path.dirname(rgb_path), fname.replace('rgb_', 'seg_'))
            seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
            seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
            da_gt = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8)
            da_gt = cv2.morphologyEx(da_gt, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
            ll_gt = (seg_class == 6).astype(np.uint8)
        else:
            label_path = rgb_path.replace('_image.jpg', '_label.png')
            ll_gt = (cv2.imread(label_path, cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
            da_gt = np.zeros_like(ll_gt) # Dummy para calculo de mIoU en TuLane

        row_data = {'Image': os.path.basename(rgb_path)}
        for m in loaded_models:
            try:
                da_m, ll_m, _ = m.predict(img_rgb)
                
                # mIoU (Cálculo unificado)
                row_data[f'{m.name}_mIoU'] = calculate_miou(da_m, ll_m, da_gt, ll_gt)
                
                # IoU por tarea
                row_data[f'{m.name}_LL_IoU'] = calculate_iou(ll_m, ll_gt)
                ll_p, ll_r = get_granular_metrics(ll_m, ll_gt)
                row_data[f'{m.name}_LL_Prec'] = ll_p
                row_data[f'{m.name}_LL_Rec'] = ll_r
                
                if test_set == "CARLA":
                    row_data[f'{m.name}_DA_IoU'] = calculate_iou(da_m, da_gt)
            except Exception as e:
                continue

        results.append(row_data)

    df = pd.DataFrame(results)
    
    # Resumen
    display_data = {}
    for m in loaded_models:
        row = {}
        if f'{m.name}_mIoU' in df.columns:
            row['mIoU'] = f"{df[f'{m.name}_mIoU'].mean()*100:.2f}%"
        if f'{m.name}_LL_IoU' in df.columns:
            row['LL_IoU'] = f"{df[f'{m.name}_LL_IoU'].mean()*100:.2f}%"
        if f'{m.name}_DA_IoU' in df.columns:
            row['DA_IoU'] = f"{df[f'{m.name}_DA_IoU'].mean()*100:.2f}%"
        
        if row: display_data[m.name] = row
        
    return pd.DataFrame(display_data).T

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Uso: python3 scripts/benchmark_comparison.py prefix:path Name prefix:path Name ...")
        sys.exit(1)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f">>> Inicializando modelos para Benchmark en {device}...")
    models = []
    
    paths, names = sys.argv[1::2], sys.argv[2::2]
    
    for path, name in zip(paths, names):
        try:
            if path.startswith('v1:') or path.startswith('v2:'):
                m = YOLOPWrapper(name, path.split(':', 1)[1], device, project_root)
            elif path.startswith('segformer:'):
                m = SegFormerWrapper(name, path.split(':', 1)[1], device)
            else: continue
            models.append(m)
        except: pass

    for set_name in ["CARLA", "TULANE"]:
        print("\n" + "="*80)
        print(f"                      {set_name} BENCHMARK")
        print("="*80)
        summary = run_benchmark(models, set_name)
        if summary is not None:
            print(summary)
    print("\n" + "="*80)
