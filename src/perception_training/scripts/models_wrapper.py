import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
import sys
import torchvision.transforms as transforms

class ModelWrapper:
    def __init__(self, name, device):
        self.name = name
        self.device = device
        self.model = None

    def predict(self, img_rgb):
        raise NotImplementedError

class YOLOPWrapper(ModelWrapper):
    def __init__(self, name, weight_path, device, project_root):
        super().__init__(name, device)
        sys.path.append(os.path.join(project_root, 'models/yolop/retrained_yolop_models'))
        from lib.models.YOLOP import get_net
        from lib.config import cfg
        
        self.model = get_net(cfg)
        checkpoint = torch.load(weight_path, map_location=device)
        self.model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
        self.model.to(device).eval()
        
        self.transform = transforms.Compose([
            transforms.ToTensor(), 
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, img_rgb):
        h0, w0 = img_rgb.shape[:2]
        img_resized = cv2.resize(img_rgb, (640, 640))
        input_tensor = self.transform(img_resized).to(self.device).unsqueeze(0)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
        
        da_out, ll_out = outputs[1], outputs[2]
        
        # Optimización: Interpolación directa en GPU
        da_p = F.interpolate(da_out, size=(h0, w0), mode='bilinear', align_corners=False)
        ll_p = F.interpolate(ll_out, size=(h0, w0), mode='bilinear', align_corners=False)
        
        da_mask = torch.max(da_p, 1)[1].squeeze().cpu().numpy()
        ll_mask = torch.max(ll_p, 1)[1].squeeze().cpu().numpy()
        return da_mask, ll_mask, None

class SegFormerWrapper(ModelWrapper):
    def __init__(self, name, model_id, device):
        super().__init__(name, device)
        from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        self.processor = SegformerImageProcessor.from_pretrained(model_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_id)
        self.model.to(device).eval()
        
        # Optimización: Pre-calcular la normalización para evitar el procesador de HF en cada frame
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

    def predict(self, img_rgb):
        h0, w0 = img_rgb.shape[:2]
        
        # Optimización de Pre-procesado
        img_resized = cv2.resize(img_rgb, (640, 640))
        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float().to(self.device).unsqueeze(0)
        img_tensor = (img_tensor / 255.0 - self.mean) / self.std
        
        with torch.no_grad():
            outputs = self.model(pixel_values=img_tensor)
        
        logits = outputs.logits # [1, 3, 160, 160]
        
        # Optimización de Post-procesado: Upsample masivo en GPU
        # Esto ahorra los 150-200ms de latencia que veías
        upsampled_logits = F.interpolate(logits, size=(h0, w0), mode='bilinear', align_corners=False)
        labels = upsampled_logits.argmax(dim=1).squeeze().cpu().numpy()
        
        da_mask = (labels == 1).astype(np.uint8)
        ll_mask = (labels == 2).astype(np.uint8)
        return da_mask, ll_mask, None
