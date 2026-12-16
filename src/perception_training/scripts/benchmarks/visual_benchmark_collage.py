import os
import cv2
import numpy as np
import torch
import glob
import sys
from models_wrapper import YOLOPWrapper, SegFormerWrapper

def calculate_iou_local(pred, gt):
    inter = np.logical_and(pred == 1, gt == 1).sum()
    uni = np.logical_or(pred == 1, gt == 1).sum()
    return inter / (uni + 1e-6)

def create_visual_collage(models, images_count=60):
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # --- Selección de Imágenes ---
    bench_dir = os.path.join(project_root, "scripts", "carla_benchmark_set")
    rgb_files = sorted(glob.glob(os.path.join(bench_dir, "*rgb*.png")))[:images_count]
    
    if not rgb_files:
        print("No se encontraron imágenes en el set de benchmark.")
        return

    output_dir = os.path.join(project_root, "scripts", "benchmark_results", "collages")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f">>> Generando collage extendido para {len(models)} modelos ({images_count} imágenes)...")
    
    all_rows = []
    for idx, img_path in enumerate(rgb_files):
        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h0, w0 = img_bgr.shape[:2]
        
        # Cargar GT para calcular IoU real en cada imagen
        fname = os.path.basename(img_path)
        seg_path = os.path.join(os.path.dirname(img_path), fname.replace('rgb_', 'seg_'))
        seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
        seg_class = seg[:, :, 2] if len(seg.shape) == 3 else seg
        da_gt = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8)
        ll_gt = (seg_class == 6).astype(np.uint8)

        # Columna 1: Original
        row_images = [cv2.resize(img_bgr, (400, 225))]
        
        # Columna 2: Ground Truth (Añadida)
        vis_gt = img_bgr.copy()
        vis_gt[da_gt > 0] = vis_gt[da_gt > 0] * 0.7 + np.array([0, 255, 0]) * 0.3
        vis_gt[ll_gt > 0] = vis_gt[ll_gt > 0] * 0.5 + np.array([0, 0, 255]) * 0.5
        row_images.append(cv2.resize(vis_gt, (400, 225)))
        
        for m in models:
            try:
                da, ll, _ = m.predict(img_rgb)
                
                # Calcular IoU local para diagnóstico
                cur_da_iou = calculate_iou_local(da, da_gt)
                cur_ll_iou = calculate_iou_local(ll, ll_gt)
                
                vis = img_bgr.copy()
                # Overlay Drivable (Verde)
                vis[da > 0] = vis[da > 0] * 0.7 + np.array([0, 255, 0]) * 0.3
                # Overlay Lanes (Rojo)
                vis[ll > 0] = vis[ll > 0] * 0.5 + np.array([0, 0, 255]) * 0.5
                
                # Añadir texto con IoU a la imagen
                cv2.putText(vis, f"DA:{cur_da_iou:.2f} LL:{cur_ll_iou:.2f}", (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                row_images.append(cv2.resize(vis, (400, 225)))
            except Exception as e:
                row_images.append(np.zeros((225, 400, 3), dtype=np.uint8))

        all_rows.append(np.hstack(row_images))
        if (idx + 1) % 10 == 0: print(f"  Procesadas {idx+1}/{len(rgb_files)}")

    # Guardar en varios archivos si es muy grande, o un archivo muy alto
    # 4500px es el límite cómodo para muchos visualizadores. Haremos bloques de 20.
    num_cols = len(row_images)
    header_h = 50
    header_w = 400 * num_cols
    header_img = np.zeros((header_h, header_w, 3), dtype=np.uint8)
    
    # Add column labels in the header
    labels = ["Original", "Ground Truth"] + [m.name for m in models]
    for idx, label in enumerate(labels):
        x_center = idx * 400 + 200
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        x_pos = x_center - text_w // 2
        y_pos = int(header_h / 2) + text_h // 2
        cv2.putText(header_img, label, (x_pos, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    for i in range(0, len(all_rows), 20):
        block = np.vstack([header_img] + all_rows[i:i+20])
        block_path = os.path.join(output_dir, f"comparison_extended_part_{i//20 + 1}.jpg")
        cv2.imwrite(block_path, block)
        print(f">>> Bloque {i//20 + 1} guardado en: {block_path}")

    print(f"\n==========================================================")
    print(f" COLLAGES GENERADOS EN: {output_dir}")
    print(f" Estructura: [Original] | [Ground Truth] | " + " | ".join([f"[{m.name}]" for m in models]))
    print(f"==========================================================")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Uso: python3 scripts/visual_benchmark_collage.py prefix:path Name ...")
        sys.exit(1)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    models = []
    paths = sys.argv[1::2]
    names = sys.argv[2::2]
    
    for path, name in zip(paths, names):
        try:
            if path.startswith('v1:'):
                m = YOLOPWrapper(name, path.split(':', 1)[1], device, project_root)
            elif path.startswith('segformer:'):
                m = SegFormerWrapper(name, path.split(':', 1)[1], device)
            else: continue
            models.append(m)
        except Exception as e:
            print(f"Error cargando {name}: {e}")

    create_visual_collage(models, 60)
