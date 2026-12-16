import time
import torch
import numpy as np
import cv2
import os
from models_wrapper import YOLOPWrapper, SegFormerWrapper

def benchmark_latency():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Crear una imagen dummy de CARLA (1280x720)
    dummy_img = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    
    # --- Cargar Modelos ---
    models = []
    print(">>> Cargando modelos para benchmark de velocidad...")
    
    try:
        yolop = YOLOPWrapper("YOLOP_Retrained", "models/yolop/retrained_yolop_models/weights/retrained_v1.pth", device, project_root)
        models.append(yolop)
    except Exception as e: print(f"Error YOLOP: {e}")

    try:
        segformer = SegFormerWrapper("SegFormer_B5", "nvidia/segformer-b5-finetuned-cityscapes-1024-1024", device)
        models.append(segformer)
    except Exception as e: print(f"Error SegFormer: {e}")

    print("\n" + "="*60)
    print(f" BENCHMARK DE VELOCIDAD EN {device}")
    print("="*60)
    print(f"{'Modelo':<20} | {'Latencia (ms)':<15} | {'FPS':<10}")
    print("-" * 60)

    for m in models:
        # 1. Warm-up (Calentar la GPU)
        # Las GPUs tardan un poco en alcanzar su velocidad máxima de reloj
        for _ in range(20):
            _ = m.predict(dummy_img)
        
        # 2. Medición real
        iterations = 50
        start_time = time.time()
        
        for _ in range(iterations):
            _ = m.predict(dummy_img)
            
        end_time = time.time()
        
        avg_time = (end_time - start_time) / iterations
        latency_ms = avg_time * 1000
        fps = 1 / avg_time
        
        print(f"{m.name:<20} | {latency_ms:>10.2f} ms   | {fps:>8.1f}")

    print("="*60)
    print("Nota: El tiempo incluye Pre-procesado + Inferencia + Post-procesado (Resize/Argmax)")

if __name__ == "__main__":
    benchmark_latency()
