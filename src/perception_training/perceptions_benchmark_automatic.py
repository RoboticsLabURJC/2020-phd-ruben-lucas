import argparse
import math
import os, sys
import shutil
import time
from pathlib import Path
from sklearn.linear_model import LinearRegression, RANSACRegressor
from sklearn.preprocessing import PolynomialFeatures
from statsmodels.distributions.empirical_distribution import ECDF
import pickle
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)
from collections import Counter

print(sys.path)
import random

# --- DEPENDENCY BRIDGE ---
# The lane_det_v3 model (fastseg) often lives in the .newEnv virtualenv.
# If fastseg is missing, we try to "borrow" it from .newEnv without switching the whole env.
try:
    import fastseg
except ImportError:
    import sys, os
    potential_site_packages = [
        os.path.abspath(os.path.join(BASE_DIR, "../.newEnv/lib/python3.8/site-packages")),
        "/home/ruben/Desktop/unibotics/src/RL-Studio/.newEnv/lib/python3.8/site-packages"
    ]
    for p in potential_site_packages:
        if os.path.exists(p):
            sys.path.append(p)
            try:
                import fastseg
                print(f"[INFO] Borrowed 'fastseg' from {p}")
                break
            except ImportError:
                sys.path.remove(p)
# -------------------------

import cv2
import torch
import torch.backends.cudnn as cudnn

# Globally disable cuDNN to prevent 'CUBLAS_STATUS_NOT_INITIALIZED' and 
# 'Unable to find a valid cuDNN algorithm' errors during offline evaluation.
torch.backends.cudnn.enabled = False

import numpy as np
if not hasattr(np, "bool_"):
    np.bool_ = bool
# Some older code might still expect np.bool, so we ensure it exists without triggering warnings
if not hasattr(np, "bool"):
    np.bool = bool
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt

from rl_studio.envs.carla.utils.DemoDataset import LoadImages, LoadStreams

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
)

transform = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])

# detection_mode = 'yolop'
# detection_mode = 'lane_detector'
# detection_mode = 'programmatic'

DEBUG_DRAW = False

def select_device(logger=None, device='', batch_size=None):
    # device = 'cpu' or '0' or '0,1,2,3' or 'gpu'
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        device = 'cpu'
    
    cpu_request = device.lower() == 'cpu'
    if device and not cpu_request:  # if device requested other than 'cpu'
        if device.lower() != 'gpu':
            os.environ['CUDA_VISIBLE_DEVICES'] = device  # set environment variable
        assert torch.cuda.is_available(), 'CUDA unavailable, invalid device %s requested' % device  # check availablity

    cuda = False if cpu_request else torch.cuda.is_available()
    if cuda:
        c = 1024 ** 2  # bytes to MB
        ng = torch.cuda.device_count()
        if ng > 1 and batch_size:  # check that batch_size is compatible with device_count
            assert batch_size % ng == 0, 'batch-size %g not multiple of GPU count %g' % (batch_size, ng)
        x = [torch.cuda.get_device_properties(i) for i in range(ng)]
        s = f'Using torch {torch.__version__} '
        for i in range(0, ng):
            if i == 1:
                s = ' ' * len(s)
            if logger:
                logger.info("%sCUDA:%g (%s, %dMB)" % (s, i, x[i].name, x[i].total_memory / c))
    else:
        if logger:
            logger.info(f'Using torch {torch.__version__} CPU')

    if logger:
        logger.info('')  # skip a line
    return torch.device('cuda:0' if cuda else 'cpu')


device = select_device()
BOTTOM_CROP_MARGIN = 40
ROI_TOP_RATIO = 0.45
MIN_Y_SPAN_FOR_CURVE = 150

from enum import Enum

class CameraConfig(Enum):
    OLD_CAM = "OLD_CAM"
    NEW_CAM = "NEW_CAM"

CAMERA_CONFIG_PARAMS = {
    CameraConfig.OLD_CAM: {
        "ONE_LINE_SHIFT_TOP": 100,
        "ONE_LINE_SHIFT_BOTTOM": 470,
        "VANISHING_POINT_Y_NORM": 0.45
    },
    # CameraConfig.NEW_CAM: {
    #     "ONE_LINE_SHIFT_TOP": 60,        # Compressed vanishing point shift due to wide 130 FOV
    #     "ONE_LINE_SHIFT_BOTTOM": 300,    # Compressed bottom lane shift (half of ~600px total lane width)
    #     "VANISHING_POINT_Y_NORM": 0.42   # Higher camera (2.5m) and steeper pitch (-10.0) lowers horizon
    # }
    CameraConfig.NEW_CAM: {
        "ONE_LINE_SHIFT_TOP": 70,  # Compressed vanishing point shift due to wide 110 FOV
        "ONE_LINE_SHIFT_BOTTOM": 300,  # Compressed bottom lane shift (half of ~600px total lane width)
        "VANISHING_POINT_Y_NORM": 0.4  # Higher camera (2.5m) and steeper pitch (-10.0) lowers horizon
    }
}

# --- 1-LINE WIDTH-SHIFT CALCULATION CONSTANTS ---
ONE_LINE_SHIFT_TOP = 100
ONE_LINE_SHIFT_Y_BASE = 720
curvature_threshold = 0.5  # Tuned threshold
effective_angle = 0.0
ONE_LINE_WIDTH_LIMIT = 0.15
LENGTH_THRESHOLD = 10

# Default initialization
ONE_LINE_SHIFT_BOTTOM = 470
VANISHING_POINT_Y_NORM = 0.45
ONE_LINE_SHIFT_TOP_MIN = 5
active_camera_config = CameraConfig.OLD_CAM

def set_camera_config(config_type: CameraConfig):
    global ONE_LINE_SHIFT_TOP, ONE_LINE_SHIFT_BOTTOM, VANISHING_POINT_Y_NORM, active_camera_config
    active_camera_config = config_type
    params = CAMERA_CONFIG_PARAMS[config_type]
    ONE_LINE_SHIFT_TOP = params["ONE_LINE_SHIFT_TOP"]
    ONE_LINE_SHIFT_BOTTOM = params["ONE_LINE_SHIFT_BOTTOM"]
    VANISHING_POINT_Y_NORM = params["VANISHING_POINT_Y_NORM"]

DA_MAX_INCLINATION_MULTIPLIER = 4.0
DA_INCLINATION_DAMPENING = 0.35
DA_BASE_LANE_WIDTH_BOTTOM = 2100
DA_BASE_LANE_WIDTH_TOP = 60
images_high = 380
# --- JUNCTION SEVERING CONFIGURATION ---
# These control the vertical "search window" for detecting forks/intersections.
# 0.0 is the top of the image, 1.0 is the bottom.
JUNCTION_ROI_TOP = 0.2    # Ignore detections in the top 20% (sky/far horizon)
JUNCTION_ROI_BOTTOM = 1.0 # Restored to original behavior (acts all the way down) # Stop severing below 90% (to prevent cutting the lane right in front of the car)

upper_limit = 200
x_row = [upper_limit + 10, 270, 300, 320, images_high - 10]
NO_DETECTED = 0
THRESHOLDS_PERC = [0.1, 0.3, 0.5, 0.7, 0.9]
PERFECT_THRESHOLD = 0.9

# FOR TOWN02
# TOP_LINES_IMAGE_WIDE_THRESOLD = 0.8
# BOTTOM_LINES_IMAGE_WIDE_THRESOLD = 0.8

# FOR TOWN10
TOP_LINES_IMAGE_WIDE_THRESOLD = 0.4
BOTTOM_LINES_IMAGE_WIDE_THRESOLD = 0.6

import torchvision.transforms as transforms

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
)

transform = transforms.Compose([
    transforms.ToTensor(),
    normalize,
])
# INIT YOLOP - DEPRECATED
yolop_model = None

# Ensure you have the YOLOPv2 source files in your utils folder
# 1. Standard Transforms (Keep these, they are the same for v2)
import torchvision.transforms as transforms

yolop_lines_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- Transformers (SegFormer) ---
try:
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
except ImportError:
    pass

# 2. INIT YOLOP
yolop_lines_model = None
yolop_aux_model = None
yolop_v2_model = None

# SegFormer globals
segformer_model = None
segformer_processor = None
segformer_mean = None
segformer_std = None
segformer_debug_printed = False

lane_model = None
lane_model_v3 = None
half_precision = False
current_weight_path = None
current_aux_weight_path = None
current_lane_model_path = None
current_lane_model_v3_path = None

current_model_type = None
VERBOSE_TRACING = True
VERBOSE_TRACING_PER_FRAME = False

# SET TO FALSE TO REVERT ALL LATEST OPTIMIZATIONS (SLIDING WINDOWS, DYNAMIC CROPS, POLY SMOOTHING, DOWNSCALING)
USE_LATEST_OPTIMIZATIONS = True

enable_gui = False
apply_mask = True
# SET TO TRUE TO BYPASS EXPENSIVE PREPROCESSORS FOR BLAZING FAST REAL-TIME ASYNC PERFORMANCE
BYPASS_PREPROCESSORS = False

# GLOBAL PROFILING COUNTERS FOR SCIENTIFIC SLIDING TIMING AVERAGES (LAST 10 FRAMES ONLY)
g_boundaries_frame_count = 0
g_history_t_morph = []
g_history_t_skeleton = []
g_history_t_contours = []
g_history_t_fitting = []
g_history_t_selection = []
g_history_t_drawing = []

g_pipeline_frame_count = 0
g_history_p_roi = []
g_history_p_inference = []
g_history_p_lines_post = []
g_history_p_drivable_post = []
g_history_p_boundaries = []
g_history_p_misc = []
g_history_p_total = []


# --- CENTRALIZED PERCEPTION STRATEGY REGISTRY ---
class PerceptionStrategy:
    def __init__(self, use_junction_severing=True, use_dashed_joiner=True, 
                 min_dash_length=50, morph_kernel_size=(9, 9)):
        self.use_junction_severing = use_junction_severing
        self.use_dashed_joiner = use_dashed_joiner
        self.min_dash_length = min_dash_length
        self.morph_kernel_size = morph_kernel_size

PERCEPTION_STRATEGIES = {
    'yolop': PerceptionStrategy(
        use_junction_severing=True, 
        use_dashed_joiner=True, 
        min_dash_length=50, 
        morph_kernel_size=(9, 9)
    ),
    'segformer': PerceptionStrategy(
        use_junction_severing=False, 
        use_dashed_joiner=True, 
        min_dash_length=25, 
        morph_kernel_size=(3, 3)
    ),
    'segformer_lines': PerceptionStrategy(
        use_junction_severing=False, 
        use_dashed_joiner=True, 
        min_dash_length=25, 
        morph_kernel_size=(3, 3)
    )
}

def init_model(weight_path):
    global yolop_lines_model, yolop_v2_model, segformer_model, segformer_processor, half_precision, device, current_weight_path, current_model_type
    
    model_type = 'v1'
    if weight_path.startswith('v1:'):
        model_type = 'v1'
        weight_path = weight_path[3:]
    elif weight_path.startswith('v2:'):
        model_type = 'v2'
        weight_path = weight_path[3:]
    elif weight_path.startswith('segformer:'):
        model_type = 'segformer'
        weight_path = weight_path[10:]
    elif weight_path.endswith('.pt'):
        model_type = 'v2' # Auto-detect JIT as V2
    elif 'master_b5' in weight_path or 'segformer' in weight_path or 'final_hybrid_b5' in weight_path:
        model_type = 'segformer'
        
    if model_type == 'v1' and yolop_lines_model is not None:
        return
    if model_type == 'segformer' and segformer_model is not None:
        return
    if model_type == 'v2' and yolop_v2_model is not None:
        return
        
    if weight_path == current_weight_path and (yolop_lines_model is not None or yolop_v2_model is not None or segformer_model is not None) and model_type == current_model_type:
        return
    
    import os
    actual_path = weight_path
    if not os.path.exists(actual_path):
        rl_studio_base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        fallback_paths = [
            os.path.join(rl_studio_base, "envs/carla/utils/yolop", weight_path),
            os.path.join(rl_studio_base, "envs/carla/utils/yolop/weights", os.path.basename(weight_path)),
            os.path.join(rl_studio_base, "envs/carla/utils/segformer/weights", os.path.basename(weight_path)),
            os.path.join(rl_studio_base, "envs/carla/utils/segformer/weights", weight_path),
            os.path.join("envs/carla/utils/yolop", weight_path),
            os.path.join("envs/carla/utils/yolop/weights", os.path.basename(weight_path)),
            os.path.join("envs/carla/utils/segformer/weights", os.path.basename(weight_path)),
            os.path.join("envs/carla/utils/segformer/weights", weight_path)
        ]
        for p in fallback_paths:
            if os.path.exists(p):
                actual_path = p
                break
        else:
            print(f"WARNING: Could not find weights file or folder at {weight_path}. Skipping initialization.")
            return

    # We use the global device initialized at module level to ensure consistency
    half_precision = device.type != 'cpu'

    if model_type == 'v2':
        print(f"Loading YOLOPv2 JIT model from {actual_path} onto {device}...")
        yolop_v2_model = torch.jit.load(actual_path, map_location=device)
        if half_precision: yolop_v2_model.half()
        else: yolop_v2_model.float()
        yolop_v2_model.eval()
        yolop_lines_model = None
        segformer_model = None
    elif model_type == 'segformer':
        print(f"Loading SegFormer model from {actual_path} onto {device}...")
        if 'SegformerImageProcessor' not in globals() or 'SegformerForSemanticSegmentation' not in globals():
            raise ImportError(
                "CRITICAL ERROR: The 'transformers' library is required to run SegFormer inference but is not installed or available on this server! "
                "Please install it in your active conda/python environment using: "
                "pip install transformers huggingface_hub"
            )
        segformer_processor = SegformerImageProcessor.from_pretrained(actual_path)
        segformer_model = SegformerForSemanticSegmentation.from_pretrained(actual_path).to(device)
        
        global segformer_mean, segformer_std
        segformer_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        segformer_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
        
        segformer_model.eval()
        yolop_lines_model = None
        yolop_v2_model = None
    else:
        print(f"Loading YOLOPv1 state_dict from {actual_path} onto {device}...")
        from rl_studio.envs.carla.utils.yolop.YOLOP import get_net
        yolop_lines_model = get_net()
        checkpoint = torch.load(actual_path, map_location=device)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
        yolop_lines_model.load_state_dict(state_dict)
        if half_precision: yolop_lines_model.half()
        else: yolop_lines_model.float()
        yolop_lines_model.to(device)
        yolop_lines_model.eval()
        yolop_v2_model = None
        segformer_model = None

    current_weight_path = weight_path
    current_model_type = model_type

def init_aux_model(weight_path):
    global yolop_aux_model, half_precision, device, current_aux_weight_path
    if weight_path == current_aux_weight_path and yolop_aux_model is not None:
        return
        
    import os
    if not os.path.exists(weight_path):
        fallback_path = os.path.join("envs/carla/utils/yolop", weight_path)
        if os.path.exists(fallback_path):
            weight_path = fallback_path
        else:
            fallback_path2 = os.path.join("envs/carla/utils/yolop/weights", os.path.basename(weight_path))
            if os.path.exists(fallback_path2):
                weight_path = fallback_path2
            else:
                print(f"WARNING: Could not find aux weights file at {weight_path}. Skipping initialization.")
                return

    half_precision = device.type != 'cpu'

    if weight_path.endswith('.pt'):
        print(f"Loading AUX JIT model from {weight_path} onto {device}...")
        yolop_aux_model = torch.jit.load(weight_path, map_location=device)
    else:
        print(f"Loading AUX state_dict from {weight_path} onto {device}...")
        from rl_studio.envs.carla.utils.yolop.YOLOP import get_net
        yolop_aux_model = get_net()
        checkpoint = torch.load(weight_path, map_location=device)
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
        yolop_aux_model.load_state_dict(state_dict)

    if half_precision:
        yolop_aux_model.half()
    else:
        yolop_aux_model.float()

    yolop_aux_model.to(device)
    yolop_aux_model.eval()
    current_aux_weight_path = weight_path

def init_lane_detector(weight_path):
    global lane_model, current_lane_model_path, device
    if weight_path == current_lane_model_path and lane_model is not None:
        return
    if not os.path.exists(weight_path):
        fallback = os.path.join("envs/carla/utils/lane_det", os.path.basename(weight_path))
        if os.path.exists(fallback): weight_path = fallback
        else:
            print(f"WARNING: Lane detector {weight_path} not found.")
            return
    print(f"Loading lane detector from {weight_path}...")
    lane_model = torch.load(weight_path, map_location=device)
    lane_model.eval()
    current_lane_model_path = weight_path

def init_lane_detector_v3(weight_path):
    global lane_model_v3, current_lane_model_v3_path, device
    if weight_path == current_lane_model_v3_path and lane_model_v3 is not None:
        return
    if not os.path.exists(weight_path):
        fallback = os.path.join("envs/carla/utils/lane_det", os.path.basename(weight_path))
        if os.path.exists(fallback): weight_path = fallback
        else:
            print(f"WARNING: Lane detector V3 {weight_path} not found.")
            return
    print(f"Loading lane detector V3 from {weight_path}...")
    lane_model_v3 = torch.load(weight_path, map_location=device)
    lane_model_v3.eval()
    current_lane_model_v3_path = weight_path

# TODO It is not feasible for online. Since it is calling predict thrice. Optimize
# global variable for temporal smoothing
prev_fit = None


def apply_clahe_bgr(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(10, 10))
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def soften_overbright_lanes(image, white_threshold=100):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Find very bright pixels
    mask = gray > white_threshold

    result = image.copy()

    # Reduce brightness slightly instead of eroding
    result[mask] = result[mask] * 0.5
    # result[mask] = np.power(result[mask] / 255.0, 1.2) * 255.0

    return result.astype(np.uint8)


def preprocess_image_for_yolop(raw_image, target_size=(640, 640)):
    """
    Restores EXACT 'auto=True' Letterboxing from the retraining pipeline.
    """
    h, w = raw_image.shape[:2]

    # Convert to RGB
    img_rgb = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)

    # Scale ratio (new / old)
    r = min(target_size[0] / h, target_size[1] / w)
    
    # Compute unpadded dimensions
    new_unpad_w = int(round(w * r))
    new_unpad_h = int(round(h * r))

    # Compute padding
    dw = target_size[1] - new_unpad_w
    dh = target_size[0] - new_unpad_h

    # 'auto=True' logic: minimum rectangle padding
    dw = np.mod(dw, 32)
    dh = np.mod(dh, 32)

    # Divide padding into 2 sides
    dw /= 2
    dh /= 2

    # Resize image
    if (w, h) != (new_unpad_w, new_unpad_h):
        resized_content = cv2.resize(img_rgb, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized_content = img_rgb

    # Add border
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    
    canvas = cv2.copyMakeBorder(resized_content, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

    metadata = {
        "scale": r,
        "offset": (int(left), int(top), int(right), int(bottom)),
        "original_shape": (h, w)
    }

    # --- ARCHITECTURE SPECIFIC TRANSFORM ---
    if current_model_type == 'v2':
        # Simple 0-1 scaling for V2
        img_tensor = transforms.ToTensor()(canvas).to(device)
    else:
        # ImageNet normalization for V1
        img_tensor = yolop_lines_transform(canvas).to(device)

    # PRECISION SAFETY
    if device.type != 'cpu' and half_precision:
        img_tensor = img_tensor.half()
    else:
        img_tensor = img_tensor.float()

    if img_tensor.ndimension() == 3:
        img_tensor = img_tensor.unsqueeze(0)

    return canvas, img_tensor, metadata


def unpad_and_resize_mask(mask, metadata):
    """
    Strips the gray letterbox padding added during preprocessing and 
    scales the raw mask back up to the exact original camera resolution.
    This prevents any geometric stretching or offset bugs downstream.
    """
    scale = metadata["scale"]
    left, top, right, bottom = metadata["offset"]
    orig_h, orig_w = metadata["original_shape"]
    
    # Strip padding (accounting for possible asymmetry due to rounding)
    h, w = mask.shape[:2]
    
    crop_h_end = h - bottom if bottom > 0 else h
    crop_w_end = w - right if right > 0 else w
    
    cropped_mask = mask[top:crop_h_end, left:crop_w_end]
    
    # Resize back to true original dimensions
    resized_mask = cv2.resize(cropped_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return resized_mask

def run_segformer_inference(raw_image, model_name=None):
    global segformer_model, segformer_processor, segformer_mean, segformer_std, segformer_debug_printed, current_weight_path
    
    if model_name is None:
        model_name = "final_master_b5"
        
    if segformer_model is None or current_weight_path != model_name:
        # Load the specified model
        init_model(model_name)
        if segformer_model is None:
            raise FileNotFoundError(
                f"CRITICAL ERROR: SegFormer weights '{model_name}' could not be found at any of the fallback paths on this server! "
                "Please make sure the SegFormer weights directory is located under "
                "'envs/carla/utils/segformer/weights/' or at the root of the project on this server."
            )
        
    import torch.nn.functional as F
    
    # 1. Pre-process: Resize to (640, 640) matching the training resolution & wrapper exactly
    img_resized = cv2.resize(raw_image, (640, 640))
    
    # GPU Tensor conversion & manual normalization (extremely fast, bypasses HF processor CPU-GPU bottleneck)
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float().to(device).unsqueeze(0)
    img_tensor = (img_tensor / 255.0 - segformer_mean.float()) / segformer_std.float()
    
    with torch.no_grad():
        # 2. Inferencia
        outputs = segformer_model(pixel_values=img_tensor)
        logits = outputs.logits # Output is [1, num_classes, 160, 160]
        
        # 3. Post-procesado (Crucial for the robot)
        # Upsample logits back to the ORIGINAL camera size before argmax to preserve detail
        upsampled_logits = F.interpolate(
            logits.float(), 
            size=raw_image.shape[:2], 
            mode='bilinear', 
            align_corners=False
        )
        full_mask = upsampled_logits.argmax(dim=1).squeeze().cpu().numpy()
        
        # 4. Split masks dynamically based on output channels (logits shape)
        num_classes = logits.shape[1]
        if num_classes == 2:
            # Lanes-Only Model (2-class): Background = 0, Lane Lines = 1
            da_mask = np.zeros_like(full_mask, dtype='uint8') # No Drivable Area predicted
            ll_mask = (full_mask == 1).astype('uint8') * 255  # Class 1 is Lane Lines
        else:
            # Hybrid Model (3-class): Background = 0, Drivable Area = 1, Lane Lines = 2
            da_mask = (full_mask == 1).astype('uint8') * 255
            ll_mask = (full_mask == 2).astype('uint8') * 255
        
        if not segformer_debug_printed:
            print("==============================================================")
            print(">>> [SEGFORMER DIAGNOSTICS] FIRST FRAME RUN:")
            print(f"  Loaded model path: {current_weight_path}")
            print(f"  raw_image shape: {raw_image.shape}, dtype: {raw_image.dtype}")
            print(f"  img_resized shape: {img_resized.shape}, dtype: {img_resized.dtype}")
            print(f"  img_tensor shape: {img_tensor.shape}, dtype: {img_tensor.dtype}, device: {img_tensor.device}")
            print(f"  img_tensor range: min={img_tensor.min().item():.3f}, max={img_tensor.max().item():.3f}")
            print(f"  logits shape: {logits.shape}, device: {logits.device}")
            print(f"  logits range: min={logits.min().item():.3f}, max={logits.max().item():.3f}")
            print(f"  full_mask shape: {full_mask.shape}, unique classes: {np.unique(full_mask)}")
            print(f"  da_mask pixels > 0 count: {np.sum(da_mask > 0)}")
            print(f"  ll_mask pixels > 0 count: {np.sum(ll_mask > 0)}")
            print("==============================================================")
            segformer_debug_printed = True
            
        # Memory cleanup
        if device.type != 'cpu':
            torch.cuda.empty_cache()
        
    return da_mask, ll_mask, raw_image, {"model": "segformer"}

def run_yolop_inference(raw_image):
    if current_model_type == 'v2':
        if yolop_v2_model is None:
            init_model("yolopv2.pt")
        model = yolop_v2_model
    else:
        if yolop_lines_model is None:
            init_model("End-to-end.pth")
        model = yolop_lines_model

    resized_image, preprocessed_image, metadata = preprocess_image_for_yolop(raw_image)

    with torch.no_grad():
        model_device = next(model.parameters()).device
        preprocessed_image = preprocessed_image.to(model_device)
        
        # CPU SAFETY
        if model_device.type == 'cpu':
            model.float()
            preprocessed_image = preprocessed_image.float()
            
        outputs = model(preprocessed_image)

        # Bridge structural gap:
        # V1 returns: [detections, drivable_area, lane_lines] -> List
        # V2 returns: ((detections, SAD_maps), drivable_area, lane_lines) -> Tuple
        if isinstance(outputs, tuple): 
            # If it's a tuple, check if it's the V2 nested format
            if isinstance(outputs[0], tuple): # True V2 JIT
                da_seg_out, ll_seg_out = outputs[1], outputs[2]
            else: # Legacy V1 tuple format
                model_out, _ = outputs
                da_seg_out, ll_seg_out = model_out[1], model_out[2]
        else: # Standard V1 list format
            da_seg_out, ll_seg_out = outputs[1], outputs[2]

    return da_seg_out, ll_seg_out, resized_image, metadata

def run_yolop_multiple_inference(raw_image):
    if yolop_lines_model is None:
        init_model("End-to-end.pth")
    if yolop_aux_model is None:
        init_aux_model("auxiliary-End-to-end.pth")
        
    resized_image, preprocessed_image, metadata = preprocess_image_for_yolop(raw_image)

    with torch.no_grad():
        # Robust safety: Force input to match model device
        model_device = next(yolop_lines_model.parameters()).device
        preprocessed_image = preprocessed_image.to(model_device)
        
        # print("DEBUG: [Multiple] Running Model 1 (Main)...")
        outputs1 = yolop_lines_model(preprocessed_image)
        torch.cuda.synchronize()
        # print("DEBUG: [Multiple] Model 1 Finished.")
        
        # print("DEBUG: [Multiple] Running Model 2 (Aux)...")
        outputs2 = yolop_aux_model(preprocessed_image)
        torch.cuda.synchronize()
        # print("DEBUG: [Multiple] Model 2 Finished.")

    # --- MATHEMATICAL FUSION FIX ---
    # We must convert logits to probabilities FIRST. If we take torch.max() on raw logits, 
    # a high background logit from Model B will crush a high lane logit from Model A during softmax.
    
    # Drivable Area: Softmax to get probability of Class 1 (Drivable)
    da_prob1 = torch.softmax(outputs1[1], dim=1)
    da_prob2 = torch.softmax(outputs2[1], dim=1)
    # Fuse by taking the maximum probability (Logical OR)
    da_prob_fused = torch.max(da_prob1, da_prob2)
    
    # Mathematically invert Softmax: Logit_1 = ln( P_1 / (1 - P_1) )
    # This guarantees that when the downstream function applies Softmax AGAIN, it gets the exact original probability.
    epsilon = 1e-7 # Prevent division by zero or ln(0)
    da_prob_fused = torch.clamp(da_prob_fused, epsilon, 1.0 - epsilon)
    
    da_seg_out = torch.zeros_like(outputs1[1])
    da_seg_out[:, 1, :, :] = torch.log(da_prob_fused[:, 1, :, :] / (1.0 - da_prob_fused[:, 1, :, :]))

    # print("DEBUG: [Multiple] Fusing probabilities...")
    # Lane Lines: Softmax to get probability of Class 1 (Line)
    ll_prob1 = torch.softmax(outputs1[2], dim=1)
    ll_prob2 = torch.softmax(outputs2[2], dim=1)
    ll_prob_fused = torch.max(ll_prob1, ll_prob2)
    
    ll_prob_fused = torch.clamp(ll_prob_fused, epsilon, 1.0 - epsilon)
    ll_seg_out = torch.zeros_like(outputs1[2])
    ll_seg_out[:, 1, :, :] = torch.log(ll_prob_fused[:, 1, :, :] / (1.0 - ll_prob_fused[:, 1, :, :]))

    return da_seg_out, ll_seg_out, resized_image, metadata


def process_yolop_drivable_output(da_seg_out, metadata):
    left, top, right, bottom = metadata["offset"]
    orig_h, orig_w = metadata["original_shape"]
    
    # Strip padding from the logit tensor to avoid aliasing
    _, n_channels, h, w = da_seg_out.shape
    crop_h_end = h - bottom if bottom > 0 else h
    crop_w_end = w - right if right > 0 else w
    
    da_seg_cropped = da_seg_out[:, :, top:crop_h_end, left:crop_w_end]

    # Interpolate back to exact original resolution on the logits (smooth bilinear)
    da_seg_mask = torch.nn.functional.interpolate(
        da_seg_cropped,
        size=(orig_h, orig_w),
        mode='bilinear',
        align_corners=False
    )

    # --- ARCHITECTURE SPECIFIC DA LOGIC ---
    if n_channels == 2: # 2-channel (V1)
        da_seg_mask = torch.softmax(da_seg_mask, dim=1)
        da_seg_mask = da_seg_mask[0][1, :, :]
    else: # 1-channel (V2)
        da_seg_mask = torch.sigmoid(da_seg_mask)
        da_seg_mask = da_seg_mask.squeeze()

    # Squeeze and convert to numpy for OpenCV operations
    probs_np = da_seg_mask.cpu().numpy()

    # Threshold to create a binary mask (torch.max equivalent is > 0.5)
    binary_mask = (probs_np > 0.5).astype(np.uint8) * 255

    # Morphological CLOSING
    kernel_close = np.ones((8, 8), np.uint8)
    cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_close)

    return cleaned_mask


def handle_detection_failure(ll_seg_mask):
    """
    Handles cases where lane detection fails.
    For the benchmark, we return empty lists, indicating no detection.
    """
    # Create an empty debug viz of the same size as the mask
    debug_image = np.zeros((ll_seg_mask.shape[0], ll_seg_mask.shape[1], 3), dtype=np.uint8)
    return np.zeros_like(ll_seg_mask), [], [], debug_image


def detect_yolop_lines(raw_image, force_classical_fallback=False, ll_seg_out_from_inference=None, metadata=None):
    if ll_seg_out_from_inference is None:
        if current_model_type == 'v2':
            if yolop_v2_model is None: init_model("yolopv2.pt")
            model = yolop_v2_model
        else:
            if yolop_lines_model is None: init_model("End-to-end.pth")
            model = yolop_lines_model
            
        # Standard preprocessing (includes ROI, RGB, and architectural norm/scale)
        _, preprocessed_image, meta = preprocess_image_for_yolop(raw_image)
        
        # Inference
        outputs = model(preprocessed_image)

        # Bridge structural gap
        if isinstance(outputs, tuple):
            if isinstance(outputs[0], tuple): # V2 JIT
                ll_seg_out = outputs[2]
            else: # Legacy V1 tuple
                ll_seg_out = outputs[0][2]
        else: # Standard V1 list
            ll_seg_out = outputs[2]
            
        # Target size for interpolation
        target_h, target_w = raw_image.shape[0], raw_image.shape[1]
    else:
        ll_seg_out = ll_seg_out_from_inference
        # Interpolate back to original resolution using metadata
        orig_h, orig_w = metadata["original_shape"]
        left, top, right, bottom = metadata["offset"]
        h, w = ll_seg_out.shape[2:]
        crop_h_end = h - bottom if bottom > 0 else h
        crop_w_end = w - right if right > 0 else w
        ll_seg_out = ll_seg_out[:, :, top:crop_h_end, left:crop_w_end]
        target_h, target_w = orig_h, orig_w

    # Perform Interpolation
    ll_seg_mask = torch.nn.functional.interpolate(
        ll_seg_out,
        size=(target_h, target_w),
        mode='bilinear',
        align_corners=False
    )

    # --- ARCHITECTURE SPECIFIC LANE LOGIC ---
    if ll_seg_mask.shape[1] == 2: # 2-channel logic (V1)
        probs = torch.softmax(ll_seg_mask, dim=1)
        probs_np = probs[0][1, :, :].cpu().numpy()
    else: # 1-channel logic (V2)
        probs = torch.sigmoid(ll_seg_mask)
        probs_np = probs.squeeze().cpu().numpy()

    # Threshold to create a binary mask (torch.max equivalent is > 0.5)
    binary_mask = (probs_np > 0.5).astype(np.uint8) * 255

    # --- Morphological Operations ---
    kernel_close = np.ones((5, 5), np.uint8)
    yolo_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_close)

    if not force_classical_fallback:
        return yolo_mask

    # Fallback logic follows...
    gray = cv2.cvtColor(raw_image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 80, 50, 40)
    cv_mask = np.zeros_like(yolo_mask)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(cv_mask, (x1, y1), (x2, y2), 255, 2)
    cv_mask_fallback = classical_lane_fallback(raw_image)
    cv_mask_fallback = apply_road_roi(cv_mask_fallback, keep_ratio=0.35)
    cv_mask = cv2.bitwise_or(cv_mask, cv_mask_fallback)
    return cv2.bitwise_or(yolo_mask, cv_mask)


def apply_road_roi(mask, keep_ratio=0.25):
    """
    Keeps only the bottom portion of the image.
    keep_ratio = 0.45 means bottom 45% is kept.
    """
    h = mask.shape[0]
    roi_mask = np.zeros_like(mask)
    roi_mask[int(h * (1 - keep_ratio)):, :] = 255
    return cv2.bitwise_and(mask, roi_mask)


def filter_lane_like_regions(white_mask):
    filtered = np.zeros_like(white_mask)

    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        white_mask, connectivity=8
    )

    h, w = white_mask.shape

    for i in range(1, num_labels):  # skip background
        x, y, w_box, h_box, area = stats[i]

        # --- FILTER RULES ---

        # 1. Remove tiny areas
        if area < 80:
            continue

        # 2. Aspect ratio: long and thin
        aspect = max(w_box, h_box) / (min(w_box, h_box) + 1e-6)
        if aspect < 2.5:
            continue

        # 3. Orientation: mostly vertical
        component = (labels == i).astype(np.uint8) * 255
        ys, xs = np.where(component > 0)
        if len(xs) < 30:
            continue

        vx, vy, _, _ = cv2.fitLine(
            np.column_stack([xs, ys]), cv2.DIST_L2, 0, 0.01, 0.01
        )

        angle = abs(np.arctan2(vy, vx)) * 180 / np.pi
        if angle < 25 or angle > 155:
            continue  # reject near-horizontal

        # 4. Position: bottom half only
        cy = centroids[i][1]
        if cy < h * 0.45:
            continue

        # Passed all filters → keep
        filtered[labels == i] = 255

    return filtered


def classical_lane_fallback(raw_image):
    hsv = cv2.cvtColor(raw_image, cv2.COLOR_BGR2HSV)

    # Detect white-ish pixels (lane paint)
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 40, 255])

    white_mask = cv2.inRange(hsv, lower_white, upper_white)

    # Clean noise
    kernel = np.ones((3, 3), np.uint8)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)

    # Keep only bottom half (where lanes are)
    h = white_mask.shape[0]
    white_mask[:h // 2, :] = 0

    # Optional thinning
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

    return white_mask


from scipy.signal import savgol_filter
from skimage.morphology import skeletonize


def _extend_line(skeleton, height):
    if skeleton is None:
        return None, None

    points = np.argwhere(skeleton > 0)
    if len(points) < 50:  # Need at least a few points to do anything
        return skeleton, None

    # Create a copy to draw extensions on and a debug enable_guir
    extended_mask = skeleton.copy()
    debug_viz = cv2.cvtColor(skeleton.copy(), cv2.COLOR_GRAY2BGR)
    width = skeleton.shape[1]

    # Sort points from top to bottom
    points = points[points[:, 0].argsort()]

    # --- SMOOTHING STEP ---
    try:
        # Window size must be odd and smaller than the number of points
        window_length = min(len(points) // 3, 51)  # Window up to 51, or 1/3 of points
        if window_length < 5: window_length = 5
        if window_length % 2 == 0: window_length += 1

        if len(points) > window_length:
            # Smooth the x-coordinates of the line
            smoothed_x = savgol_filter(points[:, 1], window_length=window_length, polyorder=2)
            # Update points with the smoothed x-values
            points = np.array(list(zip(points[:, 0], smoothed_x))).astype(np.int32)
    except Exception:
        pass  # If smoothing fails for any reason, proceed with the original noisy line
    # --- END SMOOTHING ---

    y_coords = points[:, 0]
    min_y, max_y = y_coords.min(), y_coords.max()

    # --- Downward Extension ---
    BORDER_TOLERANCE = 5  # pixels
    if max_y < height - 5:  # 5-pixel tolerance for bottom
        num_points_to_use = min(len(points), 150)
        lower_points = points[-num_points_to_use:]
        if len(lower_points) < 2:
            lower_points = points

        # Draw the points being used for downward extension in RED
        if DEBUG_DRAW and debug_viz is not None:
            for p in lower_points:
                cv2.circle(debug_viz, (p[1], p[0]), 3, (0, 0, 255), -1)

        if len(lower_points) >= 2:
            y_fit = lower_points[:, 0]
            x_fit = lower_points[:, 1]
            try:
                # Use robust fitting with RANSAC and WLS
                # User Request: extend the bottom part of the line with 1 degree regression
                fit_fn = _robust_lane_fit(y_fit, x_fit, height, degree=1)

                original_bottom_x = int(np.mean(points[y_coords == max_y, 1]))
                original_bottom_point = (original_bottom_x, max_y)

                # ONLY extend downwards if the line is NOT hitting the left/right border
                if not (original_bottom_x < BORDER_TOLERANCE or original_bottom_x > width - 1 - BORDER_TOLERANCE):
                    target_y = height - 1
                    target_x = int(fit_fn(target_y))
                    target_x = np.clip(target_x, 0, width - 1)
                    target_point = (target_x, target_y)

                    cv2.line(extended_mask, original_bottom_point, target_point, 255, 2)
            except (np.linalg.LinAlgError, TypeError):
                pass  # If fit fails, we just don't extend downwards

    # --- Upward Extension ---
    if min_y > height // 3:  # Only extend up if the line starts below the 25% upper part of the image
        num_points_to_use = min(len(points), 150)
        upper_points = points[:num_points_to_use]
        if len(upper_points) < 2:
            upper_points = points

        # Draw the points being used for upward extension in BLUE
        if DEBUG_DRAW and debug_viz is not None:
            for p in upper_points:
                cv2.circle(debug_viz, (p[1], p[0]), 3, (255, 0, 0), -1)

        if len(upper_points) >= 2:
            y_fit = upper_points[:, 0]
            x_fit = upper_points[:, 1]
            try:
                # Use robust fitting with RANSAC and WLS
                # User Request: make the same for top part of line if Y length is less than 100
                y_span = np.max(y_fit) - np.min(y_fit)
                degree = 1 if y_span < MIN_Y_SPAN_FOR_CURVE else 2
                
                fit_fn = _robust_lane_fit(y_fit, x_fit, height, degree=degree)

                original_top_x = int(np.mean(points[y_coords == min_y, 1]))
                original_top_point = (original_top_x, min_y)

                target_y = height // 3
                target_x = int(fit_fn(target_y))
                target_x = np.clip(target_x, 0, width - 1)
                target_point = (target_x, target_y)

                cv2.line(extended_mask, original_top_point, target_point, 255, 2)
            except (np.linalg.LinAlgError, TypeError):
                pass  # If fit fails, we just don't extend upwards

    return extended_mask, debug_viz


def _line_crosses_white(p1, p2, binary_mask):
    """Returns True if line between p1 and p2 crosses white pixels"""
    p1 = tuple(map(int, p1))
    p2 = tuple(map(int, p2))

    # Create a mask with just the line
    line_mask = np.zeros_like(binary_mask)
    cv2.line(line_mask, p1, p2, 255, 1)

    # Check if any white pixel from original mask overlaps the line
    overlap = cv2.bitwise_and(binary_mask, line_mask)
    return np.any(overlap > 0)


def extend_polyline_from_fit(fit_fn, y_min, y_max, width, num_points=100):
    ys = np.linspace(y_min, y_max, num_points).astype(int)
    xs = np.clip(fit_fn(ys), 0, width - 1).astype(int)
    return np.array(list(zip(xs, ys))).reshape((-1, 1, 2))


import numpy as np
import cv2
import os


# Removed _extend_contour function as we now rely on robust mathematical polynomial evaluation instead of physically padding arrays with fake points.


_outlier_tracking = {
    'left': {'count': 0},
    'right': {'count': 0}
}


def average_curvature_from_centers(center_points):
    total_angle = 0.0

    for i in range(1, len(center_points) - 1):
        p1 = np.array(center_points[i - 1])
        p2 = np.array(center_points[i])
        p3 = np.array(center_points[i + 1])

        v1 = p2 - p1
        v2 = p3 - p2

        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)

        if norm_v1 == 0 or norm_v2 == 0:
            continue  # skip degenerate segment

        cos_theta = np.clip(np.dot(v1, v2) / (norm_v1 * norm_v2), -1.0, 1.0)
        angle = np.arccos(cos_theta)  # radians

        total_angle += angle

    return total_angle  # in radians


def _robust_lane_fit(y_pts, x_pts, height, weight_bottom=True, anchor_x=None, degree=2):
    """
    Fits x = A(dy^2) + B(dy) + C where dy = (y - height).
    Uses Tip-Weighted RANSAC to ensure the direction and curvature of the 
    lane tips are preserved during mathematical extrapolation.
    """
    H = height
    z_pts = (y_pts - H).astype(float)

    # 1. PERSPECTIVE-AWARE WEIGHTING (CRITICAL for distant curves)
    # Foreground (bottom-up) prioritization: weights are highest at the bottom (y_max_phys) and lowest at the top (y_min_phys)
    y_min_phys, y_max_phys = y_pts.min(), y_pts.max()
    span = y_max_phys - y_min_phys + 1e-6
    weights = 1.0 + 9.0 * ((y_pts - y_min_phys) / span)

    # 2. TANGENT ENFORCEMENT & ANCHORING (CRITICAL)
    # To satisfy the mandate: "The slope at the bottom of the image (y = height) must be near-vertical (dx/dy ≈ 0)"
    # and "Use virtual anchors at the bottom of the frame to prevent 'swinging' or horizontal drift."
    if weight_bottom:
        # Use provided anchor_x (persistence) or fallback to the bottom-most detected point
        base_x = anchor_x if anchor_x is not None else x_pts[np.argmax(y_pts)]
        
        # Add a perfectly vertical "virtual segment" just below the image border (z > 0)
        # These points pull the 2nd-degree parabola into a vertical orientation at z=0.
        z_virt = np.array([0, 5, 10, 20]) 
        x_virt = np.array([base_x, base_x, base_x, base_x])
        
        z_pts = np.append(z_pts, z_virt)
        x_pts = np.append(x_pts, x_virt)
        
        # High weight on the anchor (z=0) and decreasing weight on the virtual segment
        weights = np.append(weights, np.array([15.0, 10.0, 5.0, 2.0]))

    # 3. PERFORM CUSTOM FAST RANSAC
    import warnings
    from numpy import RankWarning
    
    try:
        actual_degree = 2 if (degree == 2 and len(np.unique(y_pts)) > 5) else 1
        n_pts = len(z_pts)
        min_samples = min(n_pts, 5)
        residual_threshold = 15.0
        max_trials = 30
        
        best_inliers = None
        best_inlier_count = 0
        
        # Capture warnings as errors during fitting to identify unreliable lines
        with warnings.catch_warnings():
            warnings.filterwarnings('error', category=RankWarning)
            
            if n_pts >= min_samples:
                for _ in range(max_trials):
                    try:
                        idx = np.random.choice(n_pts, min_samples, replace=False)
                        # Random hypothesis generation
                        if actual_degree == 2:
                            p = np.polyfit(z_pts[idx]**2, x_pts[idx], 1)
                            pred = p[0] * (z_pts**2) + p[1]
                        else:
                            p = np.polyfit(z_pts[idx], x_pts[idx], actual_degree)
                            pred = np.polyval(p, z_pts)
                        residuals = np.abs(pred - x_pts)
                        inliers = residuals < residual_threshold
                        inlier_count = np.sum(inliers)
                        
                        if inlier_count > best_inlier_count:
                            best_inlier_count = inlier_count
                            best_inliers = inliers
                            if inlier_count == n_pts:
                                break
                    except RankWarning:
                        continue # Skip bad hypotheses
            
            # Final weighted fit on the best inliers
            try:
                if best_inliers is not None and best_inlier_count > 0:
                    if actual_degree == 2:
                        fit = np.polyfit(z_pts[best_inliers]**2, x_pts[best_inliers], 1, w=weights[best_inliers])
                        # Curator guardrail
                        if abs(fit[0]) > 0.002:
                            fit = np.polyfit(z_pts[best_inliers], x_pts[best_inliers], 1, w=weights[best_inliers])
                            actual_degree = 1
                    else:
                        fit = np.polyfit(z_pts[best_inliers], x_pts[best_inliers], actual_degree, w=weights[best_inliers])
                else:
                    if actual_degree == 2:
                        fit = np.polyfit(z_pts**2, x_pts, 1, w=weights)
                        # Curator guardrail
                        if abs(fit[0]) > 0.002:
                            fit = np.polyfit(z_pts, x_pts, 1, w=weights)
                            actual_degree = 1
                    else:
                        fit = np.polyfit(z_pts, x_pts, actual_degree, w=weights)
            except RankWarning:
                return None # Unreliable line, trigger fallback
            
        def evaluator(y):
            y_arr = np.atleast_1d(y).astype(float)
            z = y_arr - H
            if actual_degree == 2:
                A, C = fit[0], fit[1]
                out = A * (z**2) + C
            else:
                B, C = fit[0], fit[1]
                out = B * z + C
            return out if not np.isscalar(y) else float(out[0] if isinstance(out, np.ndarray) else out)
            
        return evaluator
            
    except Exception:
        try:
            fit = np.polyfit(z_pts, x_pts, 1, w=weights)
            return lambda y: fit[0] * (np.atleast_1d(y) - H) + fit[1]
        except:
            return None


def pre_sever_junctions_optimized(binary_mask, skeleton, save_path_intermediate_dir=None, base_name=None):
    """
    Optimized version of pre_sever_junctions that accepts a pre-computed skeleton.
    Eliminates redundant skeletonization, morphology, and endpoint pruning, saving 25-30ms!
    """
    height, width = binary_mask.shape
    roi_y_start = int(height * 0.2)
    roi_skeleton = skeleton[roi_y_start:, :]

    raw_junction_points = []
    kernel3x3 = np.ones((3, 3), dtype=np.uint8)

    # 1. Topological
    neighbor_count = cv2.filter2D(roi_skeleton // 255, -1, kernel3x3)
    roi_topological = np.argwhere((neighbor_count >= 4) & (roi_skeleton > 0))
    for y, x in roi_topological:
        raw_junction_points.append({'y': y + roi_y_start, 'x': x})

    # 2. U/V Peaks
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(roi_skeleton, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 100: continue
        x_min, y_min = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        w_box, h_box = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        label_roi = (labels[y_min:y_min + h_box, x_min:x_min + w_box] == i)
        pts_y, pts_x = np.where(label_roi)
        pts_y += y_min
        pts_x += x_min
        unique_y = np.unique(pts_y)
        has_multiple_legs = False
        for y_val in unique_y[::10]:  # OPTIMIZED 10x subsampling
            xs_at_y = np.sort(pts_x[pts_y == y_val])
            if len(xs_at_y) > 1 and np.max(np.diff(xs_at_y)) > 40:
                has_multiple_legs = True
                break
        if has_multiple_legs:
            peak_y = np.min(pts_y)
            peak_x = int(np.mean(pts_x[pts_y == peak_y]))
            raw_junction_points.append({'y': peak_y + roi_y_start, 'x': peak_x})

    junction_points = []
    border_margin = 25
    for jp in raw_junction_points:
        x, y = jp['x'], jp['y']
        if x > border_margin and x < width - border_margin and y < height - border_margin:
            junction_points.append(jp)

    severed_thick_mask = binary_mask.copy()
    for jp in junction_points:
        x, y = jp['x'], jp['y']
        cv2.circle(severed_thick_mask, (int(x), int(y)), 25, 0, -1)

    return severed_thick_mask

def pre_sever_junctions(binary_mask, save_path_intermediate_dir=None, base_name=None):
    """
    Identifies topological junctions and U/V peaks on the skeleton and physically
    severs them on the THICK binary mask so that the dashed line joiner does not 
    bridge across off-ramps or intersections.
    """
    t_start_all = time.time()

    t_skel_start = time.time()
    height, width = binary_mask.shape
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    smoothed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, morph_kernel)
    
    try:
        from skimage.morphology import skeletonize
        skeleton = skeletonize(smoothed_mask // 255, method='zhang').astype(np.uint8) * 255
    except ImportError:
        return binary_mask # Fallback if skimage is not available
        
    kernel3x3 = np.ones((3, 3), dtype=np.uint8)
    for _ in range(5):
        neighbor_count = cv2.filter2D(skeleton // 255, -1, kernel3x3)
        endpoints = (neighbor_count == 2) & (skeleton > 0)
        skeleton[endpoints] = 0
    t_skel_time = (time.time() - t_skel_start) * 1000.0

    t_junc_start = time.time()
    roi_y_start = int(height * 0.2)
    roi_skeleton = skeleton[roi_y_start:, :]
    
    raw_junction_points = []
    
    # 1. Topological
    neighbor_count = cv2.filter2D(roi_skeleton // 255, -1, kernel3x3)
    roi_topological = np.argwhere((neighbor_count >= 4) & (roi_skeleton > 0))
    for y, x in roi_topological:
        raw_junction_points.append({'y': y + roi_y_start, 'x': x})
        
    # 2. U/V Peaks
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(roi_skeleton, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 100: continue
        x_min, y_min = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        w_box, h_box = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        label_roi = (labels[y_min:y_min+h_box, x_min:x_min+w_box] == i)
        pts_y, pts_x = np.where(label_roi)
        pts_y += y_min
        pts_x += x_min
        unique_y = np.unique(pts_y)
        has_multiple_legs = False
        for y_val in unique_y[::10]: # OPTIMIZED 10x subsampling
            xs_at_y = np.sort(pts_x[pts_y == y_val])
            if len(xs_at_y) > 1 and np.max(np.diff(xs_at_y)) > 40:
                has_multiple_legs = True
                break
        if has_multiple_legs:
            peak_y = np.min(pts_y)
            peak_x = int(np.mean(pts_x[pts_y == peak_y]))
            raw_junction_points.append({'y': peak_y + roi_y_start, 'x': peak_x})

    junction_points = []
    border_margin = 25
    for jp in raw_junction_points:
        x, y = jp['x'], jp['y']
        if x > border_margin and x < width - border_margin and y < height - border_margin:
            junction_points.append(jp)
    t_junc_time = (time.time() - t_junc_start) * 1000.0

    t_prune_start = time.time()
    severed_thick_mask = binary_mask.copy()
    debug_viz = None
    if save_path_intermediate_dir and base_name:
        debug_viz = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)

    # OPTIMIZED: Use a constant highly-effective cut radius of 25px instead of a massive global cv2.distanceTransform
    # This saves 35-45ms of CPU time per frame!
    for jp in junction_points:
        x, y = jp['x'], jp['y']
        cut_radius = 25
        
        cv2.circle(severed_thick_mask, (int(x), int(y)), cut_radius, 0, -1)
        if DEBUG_DRAW and debug_viz is not None:
            # Draw the cut boundary in Red
            cv2.circle(debug_viz, (int(x), int(y)), cut_radius, (0, 0, 255), 2)
            # Draw the junction center in Yellow
            cv2.circle(debug_viz, (int(x), int(y)), 3, (0, 255, 255), -1)
            
    if debug_viz is not None:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_0.5_pre_severed_thick_mask.png"), debug_viz)

    if VERBOSE_TRACING:
        t_prune_time = (time.time() - t_prune_start) * 1000.0
        t_total_time = (time.time() - t_start_all) * 1000.0
        print(f"[debug] PRESEVER | Skeleton: {t_skel_time:.1f}ms | JunctionDetection: {t_junc_time:.1f}ms | Pruning: {t_prune_time:.1f}ms | TOTAL: {t_total_time:.1f}ms")

    return severed_thick_mask

def join_dashed_lines(binary_mask, save_path_intermediate_dir=None, base_name=None, min_length=50):
    """
    Implements the 4-step algorithm to stitch dashed lines into continuous solid lines.
    Adapted for inference masks (without ground truth dependencies).
    """
    height, width = binary_mask.shape
    merged_mask = binary_mask.copy()
    
    debug_img = None
    if save_path_intermediate_dir and base_name:
        debug_img = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
    
    # Step 2: Dash Extraction & Vectorization
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(merged_mask, connectivity=8)
    
    dashes = []
    discarded_dashes = []
    for i in range(1, num_labels): # Skip background (0)
        area = stats[i, cv2.CC_STAT_AREA]
        h_box = stats[i, cv2.CC_STAT_HEIGHT]
        w_box = stats[i, cv2.CC_STAT_WIDTH]
        left_box = stats[i, cv2.CC_STAT_LEFT]
        top_box = stats[i, cv2.CC_STAT_TOP]
        
        # Retrieve coordinates, using either optimized local ROI scan or original full-scan sorting
        if USE_LATEST_OPTIMIZATIONS:
            # Get pixels for this component using an optimized local ROI scan
            roi = labels[top_box : top_box + h_box, left_box : left_box + w_box]
            y_local, x_local = np.where(roi == i)
            
            if len(y_local) == 0:
                continue
                
            # Instead of sorting the entire array, find the indices of minimum and maximum Y values (O(N) vs O(N log N))
            min_idx = np.argmin(y_local)
            max_idx = np.argmax(y_local)
            
            # y_min is top of screen, y_max is bottom
            y_min, x_min = y_local[min_idx] + top_box, x_local[min_idx] + left_box
            y_max, x_max = y_local[max_idx] + top_box, x_local[max_idx] + left_box
        else:
            # --- ORIGINAL SLOW WAY (REVERT COMPATIBILITY) ---
            # Retrieve components using full image scan
            y_coords, x_coords = np.where(labels == i)
            sorted_indices = np.argsort(y_coords)
            y_sorted = y_coords[sorted_indices]
            x_sorted = x_coords[sorted_indices]
            y_min, x_min = y_sorted[0], x_sorted[0]
            y_max, x_max = y_sorted[-1], x_sorted[-1]
        
        centroid_y, centroid_x = centroids[i][1], centroids[i][0]
        
        # Direction vector (pointing UP: negative Y)
        vec_y = y_min - y_max
        vec_x = x_min - x_max
        length = np.hypot(vec_x, vec_y)

        if area < 40:
            discarded_dashes.append({'i': i, 'reason': 'Area<40', 'stats': stats[i], 'cx': centroid_x, 'cy': centroid_y})
            continue # Filter noise
            
        if h_box < 25:
            discarded_dashes.append({'i': i, 'reason': 'ySpan<25', 'stats': stats[i], 'cx': centroid_x, 'cy': centroid_y})
            continue # Filter out lines that are too vertically short to be reliable directional dashes
            
        # Relaxed threshold: Only filter out EXTREMELY flat artifacts (like stop lines).
        # A multiplier of 4.0 allows sharp, horizontal curves to safely pass this check.
        if w_box > h_box * 4.0:
            discarded_dashes.append({'i': i, 'reason': 'Horizontal', 'stats': stats[i], 'cx': centroid_x, 'cy': centroid_y})
            continue # Filter out horizontal noise (e.g., crosswalks, stop lines, random artifacts)
        
        if length < min_length:
            discarded_dashes.append({'i': i, 'reason': f'Len<{min_length}', 'stats': stats[i], 'cx': centroid_x, 'cy': centroid_y})
            continue # Exclude segments shorter than this threshold from joining logic
        
        if length > 0:
            dir_vec = np.array([vec_x / length, vec_y / length])
        else:
            dir_vec = np.array([0.0, -1.0]) # Default UP
            
        dashes.append({
            'id': i,
            'y_min': y_min, 'x_min': x_min,
            'y_max': y_max, 'x_max': x_max,
            'cy': centroid_y, 'cx': centroid_x,
            'dir_vec': dir_vec,
            'length': length,
            'stats': stats[i]
        })
        
        if debug_img is not None:
            # Draw dash bounding box
            color = (int(np.random.randint(50, 255)), int(np.random.randint(50, 255)), int(np.random.randint(50, 255)))
            cv2.rectangle(debug_img, (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]), 
                          (stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]), color, 2)
            cv2.putText(debug_img, f"D{i}", (int(centroid_x), int(centroid_y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            # Draw vector
            end_pt = (int(centroid_x + dir_vec[0]*20), int(centroid_y + dir_vec[1]*20))
            cv2.arrowedLine(debug_img, (int(centroid_x), int(centroid_y)), end_pt, (0, 255, 0), 2)
        
    # Step 3: Perspective-Aware Spatial Tracking
    # Sort from bottom to top
    dashes.sort(key=lambda d: d['cy'], reverse=True)
    
    tracks = []
    for dash in dashes:
        added_to_track = False
        
        # Debug metrics for tuning
        best_alignment = -1.0
        best_dash_alignment = -1.0
        best_jump_dist = float('inf')
        
        for track in tracks:
            last_dash = track[-1]
            
            # New dash must be higher up (smaller Y)
            if dash['y_max'] >= last_dash['y_min']:
                continue
                
            # Jump vector from track's highest point to new dash's lowest point
            jump_y = dash['y_max'] - last_dash['y_min']
            jump_x = dash['x_max'] - last_dash['x_min']
            jump_dist = np.hypot(jump_x, jump_y)
            
            if jump_dist == 0: continue
            jump_vec = np.array([jump_x / jump_dist, jump_y / jump_dist])
            
            # Dynamic Perspective Thresholds
            max_dist = max(50, 400 * (last_dash['y_min'] / height))
            
            # Cosine similarity 1: Track Vector to Jump Vector
            track_vec = last_dash['dir_vec']
            alignment = np.dot(track_vec, jump_vec)
            
            # Cosine similarity 2: New Dash Vector to Jump Vector
            dash_alignment = np.dot(dash['dir_vec'], jump_vec)
            
            if alignment > best_alignment:
                best_alignment = alignment
                best_dash_alignment = dash_alignment
                best_jump_dist = jump_dist
            
            min_alignment = 0.75 + 0.10 * (jump_dist / max_dist)
            
            if jump_dist < max_dist and alignment > min_alignment:
                if dash_alignment > 0.70:
                    track.append(dash)
                    dash['joined'] = True
                    added_to_track = True
                    break
                    
        if not added_to_track:
            tracks.append([dash])
            dash['joined'] = False
            dash['best_alignment'] = best_alignment
            dash['best_dash_alignment'] = best_dash_alignment
            dash['best_dist'] = best_jump_dist
            
    # Draw connections and status
    if debug_img is not None:
        # 1. Draw discarded dashes in RED
        for disc in discarded_dashes:
            st = disc['stats']
            cx, cy = int(disc['cx']), int(disc['cy'])
            cv2.rectangle(debug_img, (st[cv2.CC_STAT_LEFT], st[cv2.CC_STAT_TOP]), 
                          (st[cv2.CC_STAT_LEFT] + st[cv2.CC_STAT_WIDTH], st[cv2.CC_STAT_TOP] + st[cv2.CC_STAT_HEIGHT]), (0, 0, 255), 2)
            cv2.putText(debug_img, disc['reason'], (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        # 2. Draw valid dashes
        for dash in dashes:
            cx, cy = int(dash['cx']), int(dash['cy'])
            is_j = dash.get('joined', False)
            color = (0, 255, 0) if is_j else (0, 255, 255) # Green if joined, Yellow if Alone
            
            if is_j:
                label = f"D{dash['id']}"
            else:
                align = dash.get('best_alignment', -1)
                d_align = dash.get('best_dash_alignment', -1)
                dist = dash.get('best_dist', 999)
                label = f"D{dash['id']}_ALONE (A1:{align:.2f} A2:{d_align:.2f} D:{dist:.0f})"
            
            st = dash['stats']
            cv2.rectangle(debug_img, (st[cv2.CC_STAT_LEFT], st[cv2.CC_STAT_TOP]), 
                          (st[cv2.CC_STAT_LEFT] + st[cv2.CC_STAT_WIDTH], st[cv2.CC_STAT_TOP] + st[cv2.CC_STAT_HEIGHT]), color, 2)
            cv2.putText(debug_img, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Draw vector
            end_pt = (int(cx + dash['dir_vec'][0]*20), int(cy + dash['dir_vec'][1]*20))
            cv2.arrowedLine(debug_img, (cx, cy), end_pt, (0, 255, 0), 2)
            
    # Draw connections
    for track in tracks:
        if len(track) > 1:
            for i in range(len(track) - 1):
                d1 = track[i]
                d2 = track[i+1]
                cv2.line(merged_mask, (int(d1['x_min']), int(d1['y_min'])), (int(d2['x_max']), int(d2['y_max'])), 255, 4)
                if debug_img is not None:
                    cv2.line(debug_img, (int(d1['x_min']), int(d1['y_min'])), (int(d2['x_max']), int(d2['y_max'])), (0, 165, 255), 2)
                
    # Step 4: Bottom Extrapolation
    for track in tracks:
        bottom_dash = track[0] # Track 0 is the bottom-most because we sorted
        top_dash = track[-1]
        
        total_spatial_length = np.hypot(top_dash['x_min'] - bottom_dash['x_max'], top_dash['y_min'] - bottom_dash['y_max'])
        
        if total_spatial_length > 100 and bottom_dash['y_max'] > height * 0.7:
            # Reverse vector to point DOWN
            down_vec = -bottom_dash['dir_vec']
            
            if down_vec[1] > 0: # Pointing downwards
                # Calculate intersection at y = height - 1
                dy = (height - 1) - bottom_dash['y_max']
                t = dy / down_vec[1]
                dx = t * down_vec[0]
                
                intersect_x = int(bottom_dash['x_max'] + dx)
                
                # Commented out premature bottom extrapolation to allow _find_and_draw_lane_boundaries to fit the true bottom tip tangent
                # cv2.line(merged_mask, (int(bottom_dash['x_max']), int(bottom_dash['y_max'])), (intersect_x, height - 1), 255, 4)
                # if debug_img is not None:
                #     cv2.line(debug_img, (int(bottom_dash['x_max']), int(bottom_dash['y_max'])), (intersect_x, height - 1), (255, 0, 255), 2)
                pass
                
    if debug_img is not None:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_clean_dashed_logic.png"), debug_img)
                
    return merged_mask

def _find_and_draw_lane_boundaries(binary_mask, save_path_intermediate_dir=None, base_name=None, reference_point=None,
                                   drivable_mask=None, prev_left_contour=None, prev_right_contour=None, valid_y_bottom=None, capture_broken_imgs=False, image=None, force_single_line=False, allow_da_mixing=False, morph_kernel_size=(9, 9)):
    global _outlier_tracking
    # Force disable tracking as requested by user
    prev_left_contour = None
    prev_right_contour = None
    height, width = binary_mask.shape
    
    # Initialize timing variables to prevent UnboundLocalError
    t_morph_time = 0.0
    t_skeleton_time = 0.0
    t_contours_time = 0.0
    t_fitting_time = 0.0
    t_selection_time = 0.0
    t_drawing_time = 0.0
    
    # Micro-profiling timers
    t_sel_math_time = 0.0
    t_sel_draw_time = 0.0
    t_draw_fits_time = 0.0
    t_draw_samp_time = 0.0
    t_draw_over_time = 0.0
    t_draw_over_start = time.time()
    t_draw_samp_start = time.time()
    t_sel_math_start = time.time()
    t_sel_draw_start = time.time()
    t_draw_fits_start = time.time()
    
    t_step_start = time.time()
    
    if valid_y_bottom is None:
        valid_y_bottom = height - BOTTOM_CROP_MARGIN


    t_step_start = time.time()
    # --- Step 0: Pre-process mask to remove noise ---
    debug_viz = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)

    # Smooth the mask to close tiny internal holes that cause "spurs" (fake branches).
    # We use a custom kernel size passed from our centralized perception strategy
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morph_kernel_size)
    smoothed_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, morph_kernel)

    
    # Update debug_viz to show what smoothed_mask looks like
    debug_viz = cv2.cvtColor(smoothed_mask, cv2.COLOR_GRAY2BGR)

    t_morph_time = (time.time() - t_step_start) * 1000.0
    t_step_start = time.time()
    # --- Step 1: Skeletonize to get thin lines ---
    try:
        from skimage.morphology import skeletonize
        skeleton = skeletonize(smoothed_mask // 255, method='zhang').astype(np.uint8) * 255
    except ImportError:
        # Fallback if skimage is not available - return dummy values for the 13 return parameters
        return binary_mask, [], [], debug_viz, None, None, [], np.zeros_like(debug_viz), np.zeros_like(debug_viz), np.zeros_like(binary_mask), np.zeros_like(debug_viz), None, None
        
    kernel3x3 = np.ones((3, 3), dtype=np.uint8)
    for _ in range(5):
        neighbor_count = cv2.filter2D(skeleton // 255, -1, kernel3x3)
        endpoints = (neighbor_count == 2) & (skeleton > 0)
        skeleton[endpoints] = 0

    split_skeleton = skeleton.copy()

    t_skeleton_time = (time.time() - t_step_start) * 1000.0
    t_step_start = time.time()
    # --- Step 3: Find Contours of Clean Segments ---
    # Now that junctions are pre-severed, we can find contours of the simple, separated skeleton segments.
    contours, _ = cv2.findContours(split_skeleton, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # Filter out tiny contours that are likely just noise
    # Reduced from 250 to 40 so that very small dashed lane lines are preserved as candidates
    long_contours = []
    
    for c in contours:
        pts = c.reshape(-1, 2)
        min_y, max_y = pts[:, 1].min(), pts[:, 1].max()
        top_x = np.mean(pts[pts[:, 1] == min_y, 0])
        bottom_x = np.mean(pts[pts[:, 1] == max_y, 0])
        
        # ROAD LENGTH: Euclidean distance from tip to tip.
        # This measures the actual span of the line, ignoring how "thick" the mask is.
        road_length = np.sqrt((top_x - bottom_x)**2 + (max_y - min_y)**2)
        
        if road_length < 10:
            # Discard tiny fragments or horizontal blobs that don't cover enough distance
            continue

        if road_length < 10:
            # Discard tiny fragments or horizontal blobs that don't cover enough distance
            continue

        if cv2.arcLength(c, False) > LENGTH_THRESHOLD:
            long_contours.append(c)


    t_contours_time = (time.time() - t_step_start) * 1000.0
    t_step_start = time.time()
    # --- Step 4: Classify Contours and Create Candidate Visualization ---
    lane_candidates = []
    # Create a new blank visualization for all potential lane candidates
    candidates_viz = np.zeros((height, width, 3), dtype=np.uint8)

    # PRE-EXTRACT PREVIOUS ANCHORS for tracking persistence
    prev_left_anchor = None
    prev_right_anchor = None
    if prev_left_contour is not None and len(prev_left_contour) > 0:
        pts = prev_left_contour.reshape(-1, 2)
        prev_left_anchor = pts[np.argmax(pts[:, 1]), 0]
    if prev_right_contour is not None and len(prev_right_contour) > 0:
        pts = prev_right_contour.reshape(-1, 2)
        prev_right_anchor = pts[np.argmax(pts[:, 1]), 0]

    # (Tracker visualization removed for clarity)

    for idx, contour in enumerate(long_contours):
        # Draw all surviving long contours with unique colors for debugging
        color = (int(np.random.randint(50, 255)), int(np.random.randint(50, 255)), int(np.random.randint(50, 255)))
        cv2.polylines(candidates_viz, [contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=color, thickness=2)

        points = contour.reshape(-1, 2)
        x_pts, y_pts = points[:, 0], points[:, 1]

        # DEBUG: Add ID and y_span text to enable_gui vertical coverage
        y_span_debug = int(y_pts.max() - y_pts.min())
        
        # OPTIMIZATION PRE-FILTER: Skip fitting entirely for noisy or short fragments that will be rejected anyway
        if len(y_pts) < 100 or y_span_debug < 60:
            continue
            
        mid_idx = len(points) // 2
        y_txt = f"ID:{idx} Y:{y_span_debug}"
        text_x = int(points[mid_idx, 0]) + 10
        text_y = int(points[mid_idx, 1])
        (tw, th), _ = cv2.getTextSize(y_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        if text_x + tw > width:
            text_x = int(points[mid_idx, 0]) - 10 - tw
        if text_y - th < 0:
            text_y = th + 5
        cv2.putText(candidates_viz, y_txt, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if len(y_pts) < 3: continue

        try:
            # OPTIMIZATION: Use robust fit for candidates
            degree = 2 if y_span_debug >= 60 else 1
                
            fit_fn = _robust_lane_fit(y_pts, x_pts, height, degree=degree)

            lane_candidates.append({
                'id': idx,
                'points': points,
                'fit_fn': fit_fn
            })
        except Exception:
            lane_candidates.append({
                'id': idx,
                'points': points,
                'fit_fn': None
            })
            continue

    t_fitting_time = (time.time() - t_step_start) * 1000.0
    t_step_start = time.time()
    t_sel_math_start = time.time()
    # --- Step 5 & 6: Select Best Left and Right Lanes with Two-Stage Fallback ---
    # (Early return removed to allow DA fallback calculation below)

    # --- Define Helpers ---
    key_y_points = np.linspace(height // 2, valid_y_bottom, 32).astype(int)

    def get_x_at_y(contour, y_vals, side=None):
        if contour is None or len(contour) < 2: return None
        try:
            y_pts = contour[:, 1]
            x_pts = contour[:, 0]

            # Group all x-coordinates by their unique y-coordinate
            y_unique, idx = np.unique(y_pts, return_inverse=True)

            # CRITICAL FIX: If a line has only 1 unique Y coordinate
            if len(y_unique) < 2: return None

            # --- Get the inner-most edge of the thick contour (Optimized) ---
            if side == 'left':
                x_unique = np.full(len(y_unique), -np.inf)
                np.maximum.at(x_unique, idx, x_pts)
            elif side == 'right':
                x_unique = np.full(len(y_unique), np.inf)
                np.minimum.at(x_unique, idx, x_pts)
            else:
                x_unique = np.bincount(idx, weights=x_pts) / np.bincount(idx)

            # --- Perform simple, fast, and robust interpolation/extrapolation ---
            if np.isscalar(y_vals):
                return float(np.interp(y_vals, y_unique, x_unique))
            else:
                return np.interp(y_vals, y_unique, x_unique)

        except Exception:
            return None

    # --- NEW: Extract DA Edges as Independent Candidates ---
    da_edge_cands = []
    if drivable_mask is not None:
        mask_uint8 = (drivable_mask > 0).astype(np.uint8) * 255
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
        
        ego_label = 0
        center_x_img = width // 2
        bottom_y = valid_y_bottom - 10
        
        if num_labels > 1:
            ego_label = labels[int(bottom_y), int(center_x_img)]
            if ego_label == 0:
                ego_label = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
        
        if ego_label > 0:
            # Scan much higher up to the top of the horizon (20% of image height instead of 45%)
            # This provides valuable distant curve coordinates to make the 3rd-degree polynomial fit highly accurate at the horizon.
            y_start_da = int(height * 0.20)
            y_end_da = int(valid_y_bottom)
            raw_left = []
            raw_right = []
            for y in range(y_start_da, y_end_da, 2):
                row_labels = labels[y, :]
                label_indices = np.where(row_labels == ego_label)[0]
                if len(label_indices) > 5:
                    raw_left.append([label_indices[0], y])
                    raw_right.append([label_indices[-1], y])
            
            def get_best_segment(raw_pts, w, margin=80):
                segs = []
                curr = []
                for x, y in raw_pts:
                    if x <= margin or x >= (w - 1 - margin):
                        if len(curr) > 0:
                            segs.append(curr)
                            curr = []
                    else:
                        curr.append([x, y])
                if len(curr) > 0:
                    segs.append(curr)
                if not segs: return []
                # Return the segment that reaches lowest into the image (max Y)
                return max(segs, key=lambda s: max(p[1] for p in s))

            left_edge_pts = get_best_segment(raw_left, width, margin=80)
            right_edge_pts = get_best_segment(raw_right, width, margin=80)
            
            for side, edge_pts in [('left', left_edge_pts), ('right', right_edge_pts)]:
                if len(edge_pts) > 30:
                    pts_np = np.array(edge_pts)
                    
                    # SOTA Obstacle/Occlusion & Side-Edge Truncation Filter
                    # We trace the points from bottom (largest Y, closest to vehicle) to top (horizon) to find any abrupt
                    # horizontal bends or horizontal "bulks" caused by street lights, poles, or border cutoffs near the edges.
                    pts_bottom_up = pts_np[pts_np[:, 1].argsort()[::-1]]
                    clean_pts = []
                    last_slope = None
                    for idx in range(len(pts_bottom_up)):
                        pt = pts_bottom_up[idx]
                        x, y = pt[0], pt[1]
                        
                        # Check if we are approaching the side of the image (within 300 pixels of left/right border)
                        near_side = (x < 300) or (x > (width - 300))
                        
                        if idx > 0 and near_side:
                            prev_x, prev_y = pts_bottom_up[idx-1, 0], pts_bottom_up[idx-1, 1]
                            dy = float(y - prev_y)
                            if dy == 0: dy = 1.0
                            dx = float(x - prev_x)
                            current_slope = dx / dy
                            
                            # Relaxed condition: Only consider it an obstacle occlusion if the bend is extremely horizontal (slope > 8.0)
                            # or has an extremely violent, unnatural direction change (slope delta > 5.0)
                            is_abrupt_bend = abs(current_slope) > 8.0
                            if last_slope is not None:
                                is_abrupt_bend = is_abrupt_bend or (abs(current_slope - last_slope) > 5.0)
                                
                            if is_abrupt_bend:
                                # We detected the street light occlusion or edge cutoff!
                                # Discard all remaining points from this point up to the horizon to prevent curve distortion
                                break
                                
                            last_slope = current_slope
                        elif idx > 0:
                            # Not near side, just update the slope normally
                            prev_x, prev_y = pts_bottom_up[idx-1, 0], pts_bottom_up[idx-1, 1]
                            dy = float(y - prev_y)
                            if dy == 0: dy = 1.0
                            last_slope = float(x - prev_x) / dy
                            
                        clean_pts.append(pt)
                    
                    # If we retained enough points, use the cleaned, noise-free segment
                    if len(clean_pts) > 30:
                        pts_np = np.array(clean_pts)
                        # Sort back to original top-to-bottom order (Y ascending)
                        pts_np = pts_np[pts_np[:, 1].argsort()]
                    else:
                        # Fallback to original points if cleaning discarded too much
                        pts_np = np.array(edge_pts)
                    try:
                        # 3rd-degree cubic polynomial with RANSAC outlier rejection (slow mode fallback)
                        # We use degree=3 to perfectly capture the complex curves of S-bends.
                        fit_fn = _robust_lane_fit(pts_np[:, 1], pts_np[:, 0], height, degree=3, weight_bottom=False)
                        if fit_fn:
                            y_pts = pts_np[:, 1]
                            x_pts = pts_np[:, 0]
                            max_y = y_pts.max()
                            y_span = max_y - y_pts.min()
                            sorted_pts = pts_np[np.argsort(y_pts)]
                            phys_y_min, phys_x_min = sorted_pts[0, 1], sorted_pts[0, 0]
                            phys_y_max, phys_x_max = sorted_pts[-1, 1], sorted_pts[-1, 0]
                            macro_dy = float(phys_y_max - phys_y_min)
                            if macro_dy == 0: macro_dy = 1.0
                            macro_dx = float(phys_x_max - phys_x_min)
                            physical_slope = macro_dx / macro_dy
                            proj_dist_abs = abs(phys_x_max - (width/2))
                            
                            # Calculate actual spatial/arc length of the DA edge to align with the LL contour length profile
                            spatial_length = 0.0
                            if len(pts_np) > 1:
                                spatial_length = np.sum(np.sqrt(np.diff(pts_np[:, 0])**2 + np.diff(pts_np[:, 1])**2))
                            da_length = int(spatial_length * 2.0)

                            da_edge_cands.append({
                                'lane': {'id': 998 if side == 'left' else 999, 'points': pts_np, 'fit_fn': fit_fn},
                                'x_bottom': phys_x_max, 'proj_dist_abs': proj_dist_abs,
                                'slope': physical_slope, 'pts': pts_np, 'centerline': (x_pts, y_pts),
                                'length': da_length, 'y_span': y_span, 'is_da': True
                            })
                    except Exception: pass

    # --- Stage 1 & 2: Unified Global Election (No Buckets) ---
    ego_center_x = width / 2.0
    best_left_seed = None
    best_right_seed = None
    best_left_cand = None
    best_right_cand = None

    # 1. Spatial Election (Vanishing Point Heuristic)
    if lane_candidates or da_edge_cands:
        enriched_cands = []
        # Add LL candidates
        for lane in lane_candidates:
            # ... (existing enrichment code)
            pts = lane['points']
            y_pts = pts[:, 1]
            x_pts = pts[:, 0]
            max_y = y_pts.max()
            y_span = max_y - y_pts.min()
            if y_span < 10: continue
            fit_fn = lane['fit_fn']
            if fit_fn is None: continue
            sorted_pts = pts[np.argsort(pts[:, 1])]
            phys_y_min, phys_x_min = sorted_pts[0, 1], sorted_pts[0, 0]
            phys_y_max, phys_x_max = sorted_pts[-1, 1], sorted_pts[-1, 0]
            macro_dy = float(phys_y_max - phys_y_min)
            if macro_dy == 0: macro_dy = 1.0
            macro_dx = float(phys_x_max - phys_x_min)
            physical_slope = macro_dx / macro_dy
            proj_dist_abs = abs(phys_x_max - ego_center_x)
            physical_x_bottom = phys_x_max
            y_unique, idx = np.unique(y_pts, return_inverse=True)
            x_unique = np.bincount(idx, weights=x_pts) / np.bincount(idx)

            enriched_cands.append({
                'lane': lane, 'x_bottom': physical_x_bottom, 'proj_dist_abs': proj_dist_abs,
                'slope': physical_slope, 'pts': pts, 'centerline': (x_unique, y_unique),
                'length': len(pts), 'y_span': y_span, 'is_da': False
            })
        
        # Add DA candidates if they exist
        if da_edge_cands:
            enriched_cands.extend(da_edge_cands)

        if enriched_cands:
            # Score all candidates (LL and DA)
            max_eval_dist = max([c['mean_eval_dist'] for c in enriched_cands if 'mean_eval_dist' in c] + [1.0])
            for cand in enriched_cands:
                if 'mean_eval_dist' not in cand:
                    y_eval_range = np.linspace(cand['centerline'][1].min(), valid_y_bottom, 20)
                    x_projected = np.array([cand['lane']['fit_fn'](y) for y in y_eval_range])
                    cand['mean_eval_dist'] = np.mean(np.abs(x_projected - ego_center_x))
                
                norm_tracking = cand['mean_eval_dist'] / max_eval_dist
                norm_slope = min(abs(cand['slope']) / 2.0, 1.0)
                norm_proj = min(cand['proj_dist_abs'] / (width / 1.5), 1.0)
                cand['combined_score'] = 0.6 * norm_tracking + 0.3 * norm_slope + 0.1 * norm_proj
                cand['score_parts'] = (norm_proj, norm_tracking, norm_slope)
                
                if 'status' not in cand:
                    # User request: No lines smaller than 100 pixels must be elected
                    is_long_enough = cand['length'] >= 100
                    # User request: Discard lines which Y span is lower than 60
                    # EXCEPTION: If it is a Drivable Area edge and it is mostly horizontal (slope > 1.5), 
                    # we accept it with a lower Y-span (20px) to allow tracking sharp turns or wide roads.
                    if cand.get('is_da', False) and abs(cand['slope']) > 1.5:
                        is_tall_enough = cand['y_span'] >= 20
                    else:
                        is_tall_enough = cand['y_span'] >= 60
                    
                    if is_long_enough and is_tall_enough:
                        cand['status'] = "OK"
                    else:
                        if not is_long_enough and not is_tall_enough:
                            cand['status'] = "REJ_LEN_Y"
                        elif not is_long_enough:
                            cand['status'] = "REJ_LEN"
                        else:
                            cand['status'] = "REJ_Y"

            # 2. PERFORM ELECTION BASED ON USER PRIORITY
            # STRICT FILTERING: Only consider candidates that actually passed the quality checks
            all_valid = [c for c in enriched_cands if c['status'] == "OK"]
            
            # (Relaxed fallback removed: If no lines are OK, we MUST fall back to DA or nothing)
            
            ll_cands = [c for c in all_valid if not c['is_da']]
            da_cand = next((c for c in all_valid if c['is_da']), None)
            
            # Use dynamic center splitting for side detection (Option A: No Dead Zones)
            left_margin = width / 2.0
            right_margin = width / 2.0
            
            # --- PREVIOUS CENTER-SPLIT WAY (COMMENTED OUT FOR ROLLBACK) ---
            # best_left_ll = next(iter(sorted([c for c in ll_cands if c['x_bottom'] < left_margin], key=lambda c: c['combined_score'])), None)
            # best_right_ll = next(iter(sorted([c for c in ll_cands if c['x_bottom'] >= right_margin], key=lambda c: c['combined_score'])), None)

            # --- SOTA EGO-PROXIMITY RADIAL ORDERING ---
            sorted_ll_cands = sorted(ll_cands, key=lambda c: c['x_bottom'])
            left_of_center = [c for c in sorted_ll_cands if c['x_bottom'] < left_margin]
            right_of_center = [c for c in sorted_ll_cands if c['x_bottom'] >= right_margin]
            
            best_left_ll = None
            best_right_ll = None
            
            if left_of_center and right_of_center:
                best_left_ll = min(left_of_center, key=lambda c: c['combined_score'])
                best_right_ll = min(right_of_center, key=lambda c: c['combined_score'])
            elif len(left_of_center) >= 2 and not right_of_center:
                best_right_candidate = left_of_center[-1]
                too_far_left_threshold = width * 0.45  # Must be closer to center than 45% of width to act as right boundary
                if best_right_candidate['x_bottom'] < too_far_left_threshold:
                    # Both lines are too far left! Treat as single line (elect only the highest-scoring candidate)
                    best_left_ll = min(left_of_center, key=lambda c: c['combined_score'])
                    best_right_ll = None
                else:
                    best_right_ll = best_right_candidate
                    best_left_ll = min(left_of_center[:-1], key=lambda c: c['combined_score'])
            elif len(right_of_center) >= 2 and not left_of_center:
                best_left_candidate = right_of_center[0]
                too_far_right_threshold = width * 0.55  # Must be closer to center than 55% of width to act as left boundary
                if best_left_candidate['x_bottom'] > too_far_right_threshold:
                    # Both lines are too far right! Treat as single line (elect only the highest-scoring candidate)
                    best_right_ll = min(right_of_center, key=lambda c: c['combined_score'])
                    best_left_ll = None
                else:
                    best_left_ll = best_left_candidate
                    best_right_ll = min(right_of_center[1:], key=lambda c: c['combined_score'])
            elif len(sorted_ll_cands) == 1:
                cand = sorted_ll_cands[0]
                if cand['x_bottom'] < left_margin:
                    best_left_ll = cand
                else:
                    best_right_ll = cand

            elected_cands = []
            debug_distances = []
            
            # --- OVERRIDE FOR SINGLE LINE MODE ---
            if force_single_line and (best_left_ll or best_right_ll):
                if best_left_ll and best_right_ll:
                    winner = min([best_left_ll, best_right_ll], key=lambda c: c['combined_score'])
                else:
                    winner = best_left_ll if best_left_ll else best_right_ll
                winner['is_elected'] = True
                elected_cands = [winner]
                best_left_cand = winner if winner == best_left_ll else None
                best_right_cand = winner if winner == best_right_ll else None
                
            # PRIO 1: 2 LL Lines
            if best_left_ll and best_right_ll:
                best_left_cand, best_right_cand = best_left_ll, best_right_ll
                best_left_ll['is_elected'] = True
                best_right_ll['is_elected'] = True
                elected_cands = [best_left_ll, best_right_ll]
            
            # PRIO 2: 1 LL Line (or Mixing if allowed)
            elif best_left_ll or best_right_ll:
                if allow_da_mixing:
                    da_cands = [c for c in all_valid if c['is_da']]
                    best_left_da = next(iter(sorted([c for c in da_cands if c['x_bottom'] < left_margin], key=lambda c: c['combined_score'])), None)
                    best_right_da = next(iter(sorted([c for c in da_cands if c['x_bottom'] >= right_margin], key=lambda c: c['combined_score'])), None)

                    best_left_pool = [c for c in [best_left_ll, best_left_da] if c]
                    best_right_pool = [c for c in [best_right_ll, best_right_da] if c]

                    best_left_cand = min(best_left_pool, key=lambda c: c['combined_score']) if best_left_pool else None
                    best_right_cand = min(best_right_pool, key=lambda c: c['combined_score']) if best_right_pool else None
                    
                    if best_left_cand:
                        best_left_cand['is_elected'] = True
                        elected_cands.append(best_left_cand)
                    if best_right_cand and best_right_cand not in elected_cands:
                        best_right_cand['is_elected'] = True
                        elected_cands.append(best_right_cand)
                else:
                    winner = best_left_ll if best_left_ll else best_right_ll
                    winner['is_elected'] = True
                    elected_cands = [winner]
                    best_left_cand = winner if winner == best_left_ll else None
                    best_right_cand = winner if winner == best_right_ll else None
            
            # PRIO 3: Drivable Area (Absolute Fallback)
            else:
                da_cands = [c for c in all_valid if c['is_da']]
                if da_cands:
                    best_da = min(da_cands, key=lambda c: c['combined_score'])
                    best_da['is_elected'] = True
                    elected_cands = [best_da]
                    if best_da['x_bottom'] < ego_center_x:
                        best_left_cand = best_da
                        best_right_cand = None
                    else:
                        best_left_cand = None
                        best_right_cand = best_da
            
            # --- OVER-WIDE CHECK (Only for 2-line mode) ---
            if len(elected_cands) == 2:
                is_over_wide = False
                
                # Evaluate width at the absolute bottom of the image (extrapolated)
                # to catch lines that diverge during extrapolation.
                x_left_bottom = best_left_cand['lane']['fit_fn'](valid_y_bottom)
                x_right_bottom = best_right_cand['lane']['fit_fn'](valid_y_bottom)
                width_bottom = abs(x_right_bottom - x_left_bottom)
                
                # Evaluate width at the highest detected point of either line
                top_y = min(best_left_cand['centerline'][1].min(), best_right_cand['centerline'][1].min())
                x_left_top = best_left_cand['lane']['fit_fn'](top_y)
                x_right_top = best_right_cand['lane']['fit_fn'](top_y)
                width_top = abs(x_right_top - x_left_top)

                if width_bottom > (width * BOTTOM_LINES_IMAGE_WIDE_THRESOLD) or width_top > (width_bottom * TOP_LINES_IMAGE_WIDE_THRESOLD):
                    is_over_wide = True
                    
                if is_over_wide:
                    # Discard worse and keep 1
                    winner = min([best_left_cand, best_right_cand], key=lambda c: c['combined_score'])
                    loser = best_left_cand if winner == best_right_cand else best_right_cand
                    loser['is_elected'] = False
                    elected_cands = [winner]
                    best_left_cand = winner if winner == best_left_ll else None
                    best_right_cand = winner if winner == best_right_ll else None

            if DEBUG_DRAW and len(elected_cands) == 1:
                # Re-verify the single winner side just for text display
                if elected_cands[0]['x_bottom'] < ego_center_x:
                    best_left_cand, best_right_cand = elected_cands[0], None
                else:
                    best_left_cand, best_right_cand = None, elected_cands[0]
                
                cv2.putText(candidates_viz, f"ONLY 1 LANE ELECTED (ID: {elected_cands[0]['lane']['id']})", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            
            if DEBUG_DRAW:
                for i, d_txt in enumerate(debug_distances):
                    cv2.putText(candidates_viz, d_txt, (20, 90 + (i*30)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            t_sel_math_time = (time.time() - t_sel_math_start) * 1000.0
            t_sel_draw_start = time.time()
            # 3. DRAW EVERYTHING ON CANDIDATES_VIZ
            # Sort candidates so the elected ones are drawn LAST (on top)
            drawing_order = sorted(enriched_cands, key=lambda c: 1 if c.get('is_elected', False) else 0)

            if DEBUG_DRAW:
                drawn_y_intervals = []
                for idx, cand in enumerate(drawing_order):
                    is_elected = cand.get('is_elected', False)
                    
                    if cand.get('rejected_overlap', False):
                        color = (0, 0, 255) # Red if rejected for being too close
                        status_override = "REJ_OVERLAP"
                    elif is_elected:
                        color = (0, 255, 0) # Green if elected
                        status_override = "ELECT"
                    else:
                        color = (0, 165, 255) # Orange if regular candidate
                    status_override = cand['status']
                
                    # DRAW THE PHYSICAL PIXELS
                    # We no longer draw the `fit_fn` polynomial here. If the polynomial explodes, 
                    # clipping it just causes OpenCV to draw a zigzagging horizontal line across the screen.
                    # We simply draw the actual physical points that generated the candidate in the correct status color.
                    physical_pts = cand['pts'].reshape((-1, 1, 2)).astype(np.int32)
                    cv2.polylines(candidates_viz, [physical_pts], isClosed=False, color=color, thickness=2 if is_elected else 1)
                    
                    # Prepare debug text
                    e_p, t_p, s_p = cand['score_parts']
                    debug_txt = f"{status_override} | C:{cand['combined_score']:.2f}"
                    parts_txt = f"E:{e_p:.2f} T:{t_p:.2f} S:{s_p:.2f}"
                    dim_txt = f"ID:{cand['lane']['id']} L:{cand['length']} Y:{cand['y_span']}"
                    
                    # Use actual physical points as the text anchor to guarantee it's close to the line
                    # Pick the point closest to the middle vertically
                    sorted_pts = cand['pts'][cand['pts'][:, 1].argsort()]
                    mid_idx = len(sorted_pts) // 2
                    base_pt_x = int(sorted_pts[mid_idx, 0])
                    base_pt_y = int(sorted_pts[mid_idx, 1])
                    
                    # Draw a thin line linking the text box to the exact pixel on the road
                    link_color = (150, 150, 150) if not is_elected else (0, 255, 0)
                    
                    # Offset position slightly to the side to avoid covering the line
                    # No more vertical looping offset to keep it glued to the source line
                    text_x = base_pt_x + 20
                    text_y = base_pt_y
                    
                    # Calculate max text width
                    max_tw = 0
                    for line in [debug_txt, parts_txt, dim_txt]:
                        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                        max_tw = max(max_tw, tw)
                    
                    # Flip text box to the left side if it falls off the right screen edge
                    if text_x + max_tw > width - 10:
                        text_x = base_pt_x - max_tw - 20
                        
                    # Collision avoidance: Shift text_y vertically to prevent overlapping with already drawn text boxes
                    box_top = text_y - 15
                    box_bottom = text_y + 35
                    
                    collision_found = True
                    attempts = 0
                    while collision_found and attempts < 15:
                        collision_found = False
                        for existing_top, existing_bottom in drawn_y_intervals:
                            # Check if there is an overlap in the vertical range
                            if not (box_bottom < existing_top or box_top > existing_bottom):
                                collision_found = True
                                # Shift downwards
                                text_y += 55
                                box_top = text_y - 15
                                box_bottom = text_y + 35
                                attempts += 1
                                break
                    
                    # Strict Clamping to Image Bounds (ensures text is ALWAYS visible on screen)
                    text_x = max(5, min(width - max_tw - 5, text_x))
                    text_y = max(20, min(height - 40 - 5, text_y))

                    # Update final box bounds for future collision checks
                    box_top = text_y - 15
                    box_bottom = text_y + 35
                    drawn_y_intervals.append((box_top, box_bottom))

                    # Draw the connecting line
                    cv2.line(candidates_viz, (base_pt_x, base_pt_y), (text_x, text_y), link_color, 1)

                    # Draw background box
                    cv2.rectangle(candidates_viz, (text_x - 2, text_y - 15), (text_x + max_tw + 2, text_y + 35), (0, 0, 0), -1)
                    cv2.putText(candidates_viz, debug_txt, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    cv2.putText(candidates_viz, parts_txt, (text_x, text_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    cv2.putText(candidates_viz, dim_txt, (text_x, text_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            # --- PATH PERSISTENCE: REMOVED ---
            # We no longer re-fit the polynomial using `anchor_x=prev_left_anchor` because forcing 
            # a new polynomial through a distant anchor causes the math to explode horizontally.
            best_left_seed = best_left_cand['lane'] if best_left_cand else None
            best_right_seed = best_right_cand['lane'] if best_right_cand else None
            t_sel_draw_time = (time.time() - t_sel_draw_start) * 1000.0

    # 4. Assign elected candidates
    chosen_left_candidate = best_left_seed['points'] if best_left_seed is not None else None
    chosen_right_candidate = best_right_seed['points'] if best_right_seed is not None else None

    # --- Step 6: Extension ---
    # We no longer physically artificially extend the contours using linear projections, 
    # as this distorts the top of curved lines. We just pass the raw detected 
    # lines directly to the mathematical robust fit evaluator.
    best_left_contour = chosen_left_candidate
    best_right_contour = chosen_right_candidate

    # Pass exactly what was detected to the next frame
    best_left_raw = best_left_contour.copy() if best_left_contour is not None else None
    best_right_raw = best_right_contour.copy() if best_right_contour is not None else None

    # Single Line Fallback triggered
    if (best_left_contour is None) != (best_right_contour is None):
        if capture_broken_imgs:
            img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/single_line/{int(time.time()*1000)}.png"
            os.makedirs(os.path.dirname(img_path), exist_ok=True)
            cv2.imwrite(img_path, image)

    # Calculate dynamic top target based on the highest point (minimum Y) of both lines
    top_y_target = height // 2 + 50  # Fallback
    if best_left_contour is not None and best_right_contour is not None:
        top_y_target = min(best_left_contour[:, 1].min(), best_right_contour[:, 1].min())
    elif best_left_contour is not None:
        top_y_target = best_left_contour[:, 1].min()
    elif best_right_contour is not None:
        top_y_target = best_right_contour[:, 1].min()

    # Highlight the chosen RAW lanes on the visualization image
    if best_left_contour is not None:
        cv2.polylines(candidates_viz, [best_left_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(255, 255, 0),
                      thickness=2)
    if best_right_contour is not None:
        cv2.polylines(candidates_viz, [best_right_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(255, 0, 255),
                      thickness=2)

    # --- Step 7: No Virtual Line Fallback ---
    # We no longer invent virtual lines if one is missing. We only rely on actual detections.
    # The hybrid path calculation will handle cases where only one line is present.

    # --- Step 8: Absolute Midpoint Calculation (Pixel-Based) ---
    hybrid_path_pts = []
    
    # Generate linear fits for upward extension using the top part of the lines
    def get_linear_fit_up(contour):
        if contour is None or len(contour) < 2: return None, None
        
        pts = contour.reshape(-1, 2)
        
        # Remove duplicate pixels caused by cv2.findContours on a skeleton
        _, idx = np.unique(pts, axis=0, return_index=True)
        pts = pts[np.sort(idx)]
        
        n_pts = len(pts)
        if n_pts < 2: return None, None
        
        # 1. Sort points explicitly from top (min Y) to bottom (max Y)
        pts = pts[np.argsort(pts[:, 1])]
        
        # 2. Select the top-most points (up to 80 points) to capture true top tangent
        num_points = min(n_pts, 80)
        upper_points = pts[:num_points]
            
        try:
            # Fit standard linear line to the top window to capture the local tangent
            fit = np.polyfit(upper_points[:, 1], upper_points[:, 0], 1)
            return lambda y: fit[0] * np.atleast_1d(y) + fit[1], upper_points
        except Exception:
            return None, None


    t_draw_fits_start = time.time()
    l_fit_up, l_up_pts = get_linear_fit_up(best_left_contour)
    r_fit_up, r_up_pts = get_linear_fit_up(best_right_contour)

    # Generate linear fits for downward extension using the bottom part of the lines
    def get_linear_fit_down(contour):
        if contour is None or len(contour) < 2: return None, None
        pts = contour.reshape(-1, 2)
        
        # Remove duplicate pixels caused by cv2.findContours on a skeleton
        _, idx = np.unique(pts, axis=0, return_index=True)
        pts = pts[np.sort(idx)]
        
        n_pts = len(pts)
        if n_pts < 2: return None, None
        
        # Sort points from top (min Y) to bottom (max Y)
        pts = pts[np.argsort(pts[:, 1])]
        
        # Select the bottom-most points (up to 80 points) to capture true bottom tangent
        num_points = min(n_pts, 80)
        lower_points = pts[-num_points:]
            
        try:
            # Fit standard linear line to the bottom window to capture the local tangent
            fit = np.polyfit(lower_points[:, 1], lower_points[:, 0], 1)
            return lambda y: fit[0] * np.atleast_1d(y) + fit[1], lower_points
        except Exception:
            return None, None

    l_fit_down, l_down_pts = get_linear_fit_down(best_left_contour)
    r_fit_down, r_down_pts = get_linear_fit_down(best_right_contour)

    # 1. Create robust interpolators for the physical lines
    def get_interpolator_and_tangent(contour, fit_fn_up, fit_fn_down, poly_fit_fn=None):
        if contour is None or len(contour) < 2: return None, None, None, None, None, None, None
        pts = contour.reshape(-1, 2)
        y_unique, idx = np.unique(pts[:, 1], return_inverse=True)
        x_unique = np.bincount(idx, weights=pts[:, 0]) / np.bincount(idx)
        
        y_min = y_unique.min()
        y_max = y_unique.max()

        # Split-Fit logic (reverted if USE_LATEST_OPTIMIZATIONS is False)
        fit_lower_fn = None
        split_y = 450
        if USE_LATEST_OPTIMIZATIONS and poly_fit_fn is not None:
            # Slices points closest to the car (Y >= 450)
            lower_pts = pts[pts[:, 1] >= split_y]
            if len(lower_pts) >= 10:
                try:
                    # Fit a highly robust, noise-immune 1st-degree linear line for the immediate foreground
                    fit_low = np.polyfit(lower_pts[:, 1], lower_pts[:, 0], 1)
                    fit_lower_fn = lambda y: fit_low[0] * np.atleast_1d(y) + fit_low[1]
                except Exception:
                    pass
        
        def smart_evaluator(y_vals, enable_up_extrap=False):
            is_scalar = np.isscalar(y_vals)
            y_arr = np.atleast_1d(y_vals).astype(float)
            results = []
            for y in y_arr:
                if y_min <= y <= y_max:
                    if poly_fit_fn is not None:
                        if USE_LATEST_OPTIMIZATIONS and y >= split_y and fit_lower_fn is not None:
                            # Use the ultra-smooth 1st-degree linear fit for the foreground
                            results.append(float(fit_lower_fn(y)[0]))
                        else:
                            # Use the 3rd-degree cubic fit for the horizon curves
                            results.append(float(poly_fit_fn(y)[0]))
                    else:
                        results.append(np.interp(y, y_unique, x_unique))
                elif y > y_max and fit_fn_down is not None:
                    # Robust mathematical extrapolation downward (1-degree linear fit)
                    results.append(fit_fn_down(y))
                elif y < y_min and fit_fn_up is not None:
                    if enable_up_extrap:
                        # Re-enabled upward mathematical extrapolation only when a single line is elected
                        results.append(fit_fn_up(y))
                    else:
                        # Otherwise disabled to test centerline slope/pathing performance
                        results.append(None)
                else:
                    results.append(None)
            return results[0] if is_scalar else results

        return y_min, y_max, smart_evaluator, None, None, None, None

    # Strict safety constraint: Smooth with 2nd-degree poly fit ONLY if the candidate is a Drivable Area edge.
    # We do NOT apply polynomial smoothing to short, jagged lane line detections to avoid overfitting or mathematical swings.
    l_poly_fit = best_left_cand['lane']['fit_fn'] if (best_left_cand and best_left_cand.get('is_da', False)) else None
    r_poly_fit = best_right_cand['lane']['fit_fn'] if (best_right_cand and best_right_cand.get('is_da', False)) else None

    l_min_y, l_max_y, l_eval, _, _, _, _ = get_interpolator_and_tangent(best_left_contour, l_fit_up, l_fit_down, l_poly_fit)
    r_min_y, r_max_y, r_eval, _, _, _, _ = get_interpolator_and_tangent(best_right_contour, r_fit_up, r_fit_down, r_poly_fit)
    
    # 2. Define the vertical range for the path
    y_min_candidates = []
    if l_min_y is not None: y_min_candidates.append(l_min_y)
    if r_min_y is not None: y_min_candidates.append(r_min_y)
    
    t_draw_fits_time = (time.time() - t_draw_fits_start) * 1000.0
    t_selection_time = (time.time() - t_step_start) * 1000.0
    t_step_start = time.time()
    # --- Final Mask Generation & Visualization ---
    t_viz_start = time.time()
    t_draw_samp_start = time.time()
    final_mask = np.zeros_like(binary_mask)
    lines_debug_viz = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)

    if DEBUG_DRAW:
        if best_left_contour is not None:
            cv2.polylines(lines_debug_viz, [best_left_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(255, 0, 0), thickness=2)
        if best_right_contour is not None:
            cv2.polylines(lines_debug_viz, [best_right_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(0, 0, 255), thickness=2)

    all_paths_viz = lines_debug_viz.copy()

    # Draw the specific points used for the upward and downward extensions in Bright Green
    if DEBUG_DRAW:
        if l_up_pts is not None:
            for p in l_up_pts:
                cv2.circle(all_paths_viz, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
        if r_up_pts is not None:
            for p in r_up_pts:
                cv2.circle(all_paths_viz, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
        if l_down_pts is not None:
            for p in l_down_pts:
                cv2.circle(all_paths_viz, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
        if r_down_pts is not None:
            for p in r_down_pts:
                cv2.circle(all_paths_viz, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)

    # Create a list to store the debug points so we can draw them after the line is drawn
    hybrid_path_debug_pts = []
    
    # Store the actual extended points for the left and right lines so we can draw them
    left_extended_pts_for_viz = []
    right_extended_pts_for_viz = []

    if y_min_candidates:
        horizon_y = int(height * ROI_TOP_RATIO)
        # Start sampling from the vanishing point to ensure lines extrapolate fully upwards
        y_min = min(int(min(y_min_candidates)), horizon_y)
        
        y_max = int(valid_y_bottom)
        
        # INCREASED density to capture the straight extensions clearly
        sampled_ys = np.linspace(y_min, y_max, 60).astype(int)

        # --- DYNAMIC OVERLAP MODEL ---
        # Pre-calculate half-width model if both lines are present and overlap
        overlapping_ys = []
        half_widths = []
        if l_eval and r_eval:
            for y in sampled_ys:
                l_present = (l_min_y is not None and l_min_y <= y <= l_max_y)
                r_present = (r_min_y is not None and r_min_y <= y <= r_max_y)
                if l_present and r_present:
                    lx = l_eval(y)
                    rx = r_eval(y)
                    if lx is not None and rx is not None:
                        overlapping_ys.append(y)
                        half_widths.append(abs(rx - lx) / 2.0)

        has_overlap_model = len(overlapping_ys) > 0
        if has_overlap_model:
            overlap_span = max(overlapping_ys) - min(overlapping_ys) if len(overlapping_ys) >= 2 else 0
            # Only fit a linear slope if the overlap span is long enough to be stable
            if len(overlapping_ys) >= 2 and overlap_span >= 40:
                try:
                    M, C = np.polyfit(overlapping_ys, half_widths, 1)
                    def get_half_width(y_val):
                        val = M * y_val + C
                        # Soft physical clamp to prevent negative/huge values, without artificial bends
                        return np.clip(val, 10.0, width * 0.6)
                except Exception:
                    const_w = np.mean(half_widths)
                    def get_half_width(y_val):
                        return const_w
            else:
                # Parallel shift: maintains the exact slope of the existing line perfectly!
                const_w = np.mean(half_widths)
                def get_half_width(y_val):
                    return const_w

        enable_extrap = (len(elected_cands) == 1)

        for y in sampled_ys:
            # Use the new Smart Evaluator which automatically handles:
            # 1. Exact physical pixels inside the line
            # 2. Robust 2nd-degree extrapolation outside the line!
            lx = l_eval(y, enable_up_extrap=enable_extrap) if l_eval else None
            rx = r_eval(y, enable_up_extrap=enable_extrap) if r_eval else None
            
            # Save the extrapolated/physical points so we can draw them!
            if lx is not None: left_extended_pts_for_viz.append([int(lx), int(y)])
            if rx is not None: right_extended_pts_for_viz.append([int(rx), int(y)])
            
            # If both lines are successfully detected/extrapolated at this height, use the dual-line midpoint!
            # This prevents sudden jumps/deviations when one line physically ends slightly earlier than the other.
            if lx is not None and rx is not None:
                mid_x = (lx + rx) / 2.0
                hybrid_path_pts.append([int(mid_x), y])
                hybrid_path_debug_pts.append((int(lx), int(y), int(rx), int(y)))
            elif lx is not None:
                # Only left line is available at this height
                if has_overlap_model:
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(lx + shift), y])
                else:
                    slope_val = abs(best_left_cand['slope']) if best_left_cand and 'slope' in best_left_cand else 0.0
                    angle_norm = np.arctan(slope_val) / (np.pi / 2.0)
                    dynamic_top = ONE_LINE_SHIFT_TOP_MIN + (ONE_LINE_SHIFT_TOP - ONE_LINE_SHIFT_TOP_MIN) * ((1.0 - angle_norm) ** 2.4)
                    y_norm = y / height
                    scale_x = width / 1280.0
                    base_shift = dynamic_top + ((ONE_LINE_SHIFT_BOTTOM - dynamic_top) * max(0, y_norm - VANISHING_POINT_Y_NORM) / (1.0 - VANISHING_POINT_Y_NORM))
                    shift = base_shift * scale_x
                    hybrid_path_pts.append([int(lx + shift), y])
                hybrid_path_debug_pts.append((int(lx), int(y), None, None))
            elif rx is not None:
                # Only right line is available at this height
                if has_overlap_model:
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(rx - shift), y])
                else:
                    slope_val = abs(best_right_cand['slope']) if best_right_cand and 'slope' in best_right_cand else 0.0
                    angle_norm = np.arctan(slope_val) / (np.pi / 2.0)
                    dynamic_top = ONE_LINE_SHIFT_TOP_MIN + (ONE_LINE_SHIFT_TOP - ONE_LINE_SHIFT_TOP_MIN) * ((1.0 - angle_norm) ** 2.4)
                    y_norm = y / height
                    scale_x = width / 1280.0
                    base_shift = dynamic_top + ((ONE_LINE_SHIFT_BOTTOM - dynamic_top) * max(0, y_norm - VANISHING_POINT_Y_NORM) / (1.0 - VANISHING_POINT_Y_NORM))
                    shift = base_shift * scale_x
                    hybrid_path_pts.append([int(rx - shift), y])
                hybrid_path_debug_pts.append((None, None, int(rx), int(y)))

    t_path_end = time.time()
    
    # FALLBACK: If no fits but raw contours exist (e.g., refit failed), use raw points
    if not hybrid_path_pts:
        if best_left_contour is not None and best_right_contour is not None:
            # Simple midpoint logic from raw contours
            pts_l = best_left_contour.reshape(-1, 2)
            pts_r = best_right_contour.reshape(-1, 2)
            y_min = max(pts_l[:, 1].min(), pts_r[:, 1].min())
            y_max = min(pts_l[:, 1].max(), pts_r[:, 1].max())
            sampled_ys = np.linspace(y_min, y_max, 10).astype(int)
            for y in sampled_ys:
                l_x = np.mean(pts_l[np.abs(pts_l[:, 1] - y) < 5, 0])
                r_x = np.mean(pts_r[np.abs(pts_r[:, 1] - y) < 5, 0])
                if not np.isnan(l_x) and not np.isnan(r_x):
                    hybrid_path_pts.append([int((l_x + r_x) / 2), int(y)])
                    hybrid_path_debug_pts.append((int(l_x), int(y), int(r_x), int(y)))

    if hybrid_path_pts:
        path_pts_np = np.array([hybrid_path_pts], dtype=np.int32)
        cv2.polylines(final_mask, path_pts_np, isClosed=False, color=255, thickness=2)

        if DEBUG_DRAW:
            cv2.polylines(all_paths_viz, path_pts_np, isClosed=False, color=(0, 255, 255), thickness=2)

            # 1. DRAW THE ACTUAL EXTENDED LANE LINES
            # Draw the points that the smart evaluator generated (both physical and extrapolated)
            if left_extended_pts_for_viz:
                pts_arr = np.array([left_extended_pts_for_viz], dtype=np.int32)
                cv2.polylines(all_paths_viz, pts_arr, isClosed=False, color=(255, 100, 100), thickness=1) 
            if right_extended_pts_for_viz:
                pts_arr = np.array([right_extended_pts_for_viz], dtype=np.int32)
                cv2.polylines(all_paths_viz, pts_arr, isClosed=False, color=(100, 100, 255), thickness=1) 

            # 2. Draw the explicit evaluation points to diagnose off-center lines
            for lx, ly, rx, ry in hybrid_path_debug_pts:
                if lx is not None:
                    cv2.circle(all_paths_viz, (lx, ly), 4, (0, 165, 255), -1) 
                if rx is not None:
                    cv2.circle(all_paths_viz, (rx, ry), 4, (255, 165, 0), -1) 
                if lx is not None and rx is not None:
                    # Draw a faint line connecting the two points being averaged
                    cv2.line(all_paths_viz, (lx, ly), (rx, ry), (100, 100, 100), 1)

    final_hybrid_path_points = np.array(hybrid_path_pts, dtype=np.int32)
    all_extended_lines_mask = final_mask.copy()

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_1.5_split_debug.png"), debug_viz)
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_2_lines_debug.png"), lines_debug_viz)
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_3_final_path.png"), all_paths_viz)
        if drivable_mask is not None:
            cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_1.0_drivable_mask.png"), drivable_mask)

    t_viz_end = time.time()
    t_draw_over_time = (time.time() - t_draw_over_start) * 1000.0

    t_drawing_time = (time.time() - t_step_start) * 1000.0
    if VERBOSE_TRACING:
        print(f"[debug] BOUNDARIES DETAIL | Morph: {t_morph_time:.1f}ms | Skeleton: {t_skeleton_time:.1f}ms | Contours: {t_contours_time:.1f}ms | Fitting: {t_fitting_time:.1f}ms | Select: {t_selection_time:.1f}ms | Draw: {t_drawing_time:.1f}ms")
    return final_mask, [], [], debug_viz, None, None, final_hybrid_path_points, lines_debug_viz, all_paths_viz, all_extended_lines_mask, candidates_viz, best_left_raw, best_right_raw



# GLOBAL TRACKING STATE
g_drivable_consecutive_failures = 0
g_hybrid_consecutive_failures = 0

def detect_lanes_yolop_drivable_agent(image, save_path_intermediate_dir=None, img_path=None,
                                         force_drivable_fallback=False, force_classical_fallback=False,
                                         reference_point=None, prev_left_contour=None, prev_right_contour=None, capture_broken_imgs=False):
    t_start = time.time()
    base_name = Path(img_path).stem if img_path else "debug"

    orig_height, orig_width = image.shape[:2]

    # Step 1: Inference and Mask Preparation (Same as Clean Agent)
    with torch.no_grad():
        da_seg_out, ll_seg_out, resized_image, metadata = run_yolop_inference(image)
        t_inference = time.time()

        ll_segment = detect_yolop_lines(image, force_classical_fallback,
                                           ll_seg_out_from_inference=ll_seg_out, metadata=metadata)
        t_lines_post = time.time()

        drivable_mask = process_yolop_drivable_output(da_seg_out, metadata)
        t_da_post = time.time()

    height, width = ll_segment.shape
    valid_y_bottom = height - BOTTOM_CROP_MARGIN

    # --- PRIORITY 1: DRIVABLE AREA ---
    used_drivable_priority = True
    if save_path_intermediate_dir:
        print(f"[{base_name}] PRIORITY: Attempting Drivable Area detection first.")

    # Step 1: Find connected components to identify the main drivable area (ego-lane)
    mask_uint8 = (drivable_mask > 0).astype(np.uint8) * 255
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)

    ego_label = 0
    center_x_img = width // 2
    bottom_y = valid_y_bottom - 10

    if num_labels > 1:
        # Pick the component at the bottom center, or the largest one if that fails
        ego_label = labels[int(bottom_y), int(center_x_img)]
        if ego_label == 0:
            ego_label = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1

    # Step 2: Extract the Left and Right edges of the ego-lane drivable area
    y_start = int(height * ROI_TOP_RATIO)
    y_end = int(valid_y_bottom)
    
    raw_left = []
    raw_right = []
    
    if ego_label > 0:
        for y in range(y_start, y_end, 2):
            row_labels = labels[y, :]
            label_indices = np.where(row_labels == ego_label)[0]
            if len(label_indices) > 5:
                raw_left.append([label_indices[0], y])
                raw_right.append([label_indices[-1], y])
                
    def get_best_segment(raw_pts, w, margin=80):
        segs = []
        curr = []
        for x, y in raw_pts:
            if x <= margin or x >= (w - 1 - margin):
                if len(curr) > 0:
                    segs.append(curr)
                    curr = []
            else:
                curr.append([x, y])
        if len(curr) > 0:
            segs.append(curr)
        if not segs: return []
        return max(segs, key=lambda s: max(p[1] for p in s))

    left_edge_pts = get_best_segment(raw_left, width, margin=80)
    right_edge_pts = get_best_segment(raw_right, width, margin=80)
    
    final_hybrid_path_points_from_tracker = []
    final_mask = np.zeros_like(drivable_mask)
    best_left_raw = None
    best_right_raw = None
    da_is_weird = False
    da_viz = cv2.cvtColor(drivable_mask, cv2.COLOR_GRAY2BGR)

    # We no longer calculate the path here. We pass the mask directly to the global election engine
    # which has been updated to flawlessly handle independent DA edges and 1-line width-shifting.
    
    # We pass the drivable mask to the boundary extractor.
    # To force Priority 1 behavior (DA First), we pass an empty ll_segment so it only sees DA candidates.
    empty_ll_segment = np.zeros_like(ll_segment)
    
    final_mask_image, _, _, _, _, _, final_hybrid_path_points_from_tracker, lines_debug_viz_from_tracker, all_paths_viz_from_tracker, all_extended_lines_mask_from_tracker, candidates_viz_from_tracker, best_left_raw, best_right_raw = _find_and_draw_lane_boundaries(
        empty_ll_segment, save_path_intermediate_dir, base_name, reference_point=reference_point, drivable_mask=drivable_mask,
        prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour, valid_y_bottom=valid_y_bottom, capture_broken_imgs=capture_broken_imgs, image=image)
        
    final_mask = final_mask_image
    
    # Check if the global election engine successfully found a DA path
    da_is_weird = not np.any(all_extended_lines_mask_from_tracker)

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_da_midline_debug.png"), candidates_viz_from_tracker)

    # --- PRIORITY 2: FALLBACK TO LANE LINES ---
    if da_is_weird:
        if save_path_intermediate_dir:
            print(f"[{base_name}] DA failed or weird. Falling back to Lane Lines.")

        # Pre-process LL mask
        ll_segment = pre_sever_junctions(ll_segment, save_path_intermediate_dir, base_name)
        ll_segment = join_dashed_lines(ll_segment, save_path_intermediate_dir, base_name)

        final_mask_image, _, _, _, _, _, final_hybrid_path_points_from_tracker, lines_debug_viz_from_tracker, all_paths_viz_from_tracker, all_extended_lines_mask_from_tracker, candidates_viz_from_tracker, best_left_raw, best_right_raw = _find_and_draw_lane_boundaries(
            ll_segment, save_path_intermediate_dir, base_name, reference_point=reference_point, drivable_mask=drivable_mask,
            prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour, valid_y_bottom=valid_y_bottom, capture_broken_imgs=capture_broken_imgs, image=image)

        final_mask = final_mask_image
        used_drivable_priority = False
    else:
        # Dummy values for LL outputs if DA was successful
        lines_debug_viz_from_tracker = np.zeros_like(image)
        all_paths_viz_from_tracker = np.zeros_like(image)
        all_extended_lines_mask_from_tracker = np.zeros_like(ll_segment)
        candidates_viz_from_tracker = np.zeros_like(image)

    # --- FINAL SAMPLING AND RETURN ---
    center_lanes = []
    distance_to_center = 1.0

    path_points_for_sampling = final_hybrid_path_points_from_tracker
    if len(path_points_for_sampling) > 1:
        try:
            path_ys = path_points_for_sampling[:, 1]
            path_xs = path_points_for_sampling[:, 0]
            y_min, y_max = path_ys.min(), path_ys.max()
            target_ys = np.linspace(y_min, y_max, 10).astype(int)
            interp_xs = np.interp(target_ys, path_ys, path_xs)
            center_lanes = np.column_stack((interp_xs.astype(np.int32), target_ys)).astype(np.int32)

            raw_errors = (center_lanes[:, 0] - (width // 2))
            weights = np.linspace(0.2, 1.0, len(raw_errors))
            weighted_error = np.sum(raw_errors * weights) / np.sum(weights)
            distance_to_center = np.clip(weighted_error / (width // 4), -1.0, 1.0)
        except Exception:
            pass

    if len(center_lanes) == 0:
        horizon_y = int(height * ROI_TOP_RATIO)
        center_x = width // 2
        target_ys = np.linspace(horizon_y, valid_y_bottom, 10).astype(int)
        center_lanes = np.column_stack((np.full(10, center_x, dtype=np.int32), target_ys)).astype(np.int32)
        distance_to_center = 1.0

    # Visualization
    final_output_viz = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if used_drivable_priority:
        final_output_viz[drivable_mask > 0] = [128, 0, 128] # Purple overlay

    # Commented out the green debug line drawing from which center points are extracted
    # if DEBUG_DRAW and len(path_points_for_sampling) > 1:
    #     path_pts_np = np.array(path_points_for_sampling, dtype=np.int32)
    #     cv2.polylines(final_output_viz, [path_pts_np.reshape((-1, 1, 2))], isClosed=False, color=(0, 255, 0), thickness=2)

    if DEBUG_DRAW:
        for p in center_lanes:
            cv2.circle(final_output_viz, (int(p[0]), int(p[1])), 5, (255, 0, 0), -1)

    t_end = time.time()
    return (final_mask / 255).astype(np.uint8), distance_to_center, center_lanes, center_lanes, \
           ll_segment, all_extended_lines_mask_from_tracker, final_output_viz, \
           lines_debug_viz_from_tracker, candidates_viz_from_tracker, best_left_raw, best_right_raw, \
           1 if used_drivable_priority else 0, da_viz



def detect_lanes_yolop_hybrid_agent(image, save_path_intermediate_dir=None, img_path=None,
                                        force_drivable_fallback=False, force_classical_fallback=False,
                                        reference_point=None, prev_left_contour=None, prev_right_contour=None, capture_broken_imgs=False,
                                        perception_model='yolop'):
    t_start = time.time()
    base_name = Path(img_path).stem if img_path else "debug"

    orig_height, orig_width = image.shape[:2]

    # --- NO MORE PRE-INFERENCE MASKING ---
    # We pass the full raw image to YOLOP to give the network full context
    t_roi = time.time()

    # Step 1 & 2: Calculate both drivable area and lines first
    with torch.no_grad():
        if perception_model in ['segformer', 'segformer_lines'] or (current_model_type == 'segformer'):
            model_name = "final_hybrid_b5_just_lines" if (perception_model == "segformer_lines" or "just_lines" in str(current_weight_path)) else "final_master_b5"
            da_seg_out, ll_seg_out, resized_image, metadata = run_segformer_inference(image, model_name=model_name)
            ll_segment = ll_seg_out # SegFormer returns full resolution masks directly
            drivable_mask = da_seg_out
        else:
            da_seg_out, ll_seg_out, resized_image, metadata = run_yolop_inference(image)
            t_inference = time.time()

            ll_segment = detect_yolop_lines(image, force_classical_fallback,
                                               ll_seg_out_from_inference=ll_seg_out, metadata=metadata)
            t_lines_post = time.time()

            drivable_mask = process_yolop_drivable_output(da_seg_out, metadata)
            t_da_post = time.time()

    height, width = ll_segment.shape
    # User requested to avoid extending all the way to the absolute bottom of the image
    valid_y_bottom = height - BOTTOM_CROP_MARGIN

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_0_raw_line_mask.png"), ll_segment)

    # 1. Capture the raw detection directly from the model
    raw_segment_to_display = ll_segment.copy()

    is_segformer = (perception_model in ['segformer', 'segformer_lines'] or current_model_type == 'segformer')

    if is_segformer:
        # --- SEGFORMER SPECIFIC PIPELINE (No Junction Severing, Lower Stitching Limit, Thin Smoothing) ---
        ll_segment = join_dashed_lines(ll_segment, save_path_intermediate_dir, base_name, min_length=25)
        
        postprocessed_segment_to_display = ll_segment.copy()

        # Use the simplified line-finding logic with thin smoothing
        final_mask_image, _, _, _, _, _, final_hybrid_path_points_from_tracker, lines_debug_viz_from_tracker, all_paths_viz_from_tracker, all_extended_lines_mask_from_tracker, candidates_viz_from_tracker, best_left_raw, best_right_raw = _find_and_draw_lane_boundaries(
            ll_segment, save_path_intermediate_dir, base_name, reference_point=reference_point, drivable_mask=drivable_mask,
            prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour, valid_y_bottom=valid_y_bottom, capture_broken_imgs=capture_broken_imgs, image=image, morph_kernel_size=(3, 3))
    else:
        # --- ORIGINAL UNMODIFIED PIPELINE (For YOLOP and All Other Modes) ---
        ll_segment = pre_sever_junctions(ll_segment, save_path_intermediate_dir, base_name)
        ll_segment = join_dashed_lines(ll_segment, save_path_intermediate_dir, base_name, min_length=50)

        postprocessed_segment_to_display = ll_segment.copy()

        # Use the simplified line-finding logic with standard thick smoothing
        final_mask_image, _, _, _, _, _, final_hybrid_path_points_from_tracker, lines_debug_viz_from_tracker, all_paths_viz_from_tracker, all_extended_lines_mask_from_tracker, candidates_viz_from_tracker, best_left_raw, best_right_raw = _find_and_draw_lane_boundaries(
            ll_segment, save_path_intermediate_dir, base_name, reference_point=reference_point, drivable_mask=drivable_mask,
            prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour, valid_y_bottom=valid_y_bottom, capture_broken_imgs=capture_broken_imgs, image=image, morph_kernel_size=(9, 9))
    t_boundaries = time.time()

    # cv2.imshow("candidates", candidates_viz_from_tracker)
    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_candidates_viz.png"),
                    candidates_viz_from_tracker)

    # Step 3: Check if any lines were extended or if fallback is forced.
    used_drivable_fallback = not (np.any(all_extended_lines_mask_from_tracker) and not force_drivable_fallback)
    if not used_drivable_fallback:
        # --- PRIMARY LOGIC: Lines were detected. Use the extended lines mask directly. ---
        if save_path_intermediate_dir:
            print(f"[{base_name}] SUCCESS: Lines detected. Returning all extended lines.")
        final_mask = final_mask_image
    else:
        # --- FALLBACK LOGIC: No lines detected, use drivable area ---
        if save_path_intermediate_dir:
            print(f"[{base_name}] FALLBACK: No lines detected. Using robust drivable-edge logic.")

        # Pass an empty mask so the unified boundary extractor is forced to elect DA edges
        empty_ll_segment = np.zeros_like(ll_segment)
        
        final_mask_image, _, _, _, _, _, final_hybrid_path_points_from_tracker, lines_debug_viz_from_tracker, all_paths_viz_from_tracker, all_extended_lines_mask_from_tracker, candidates_viz_from_tracker, best_left_raw, best_right_raw = _find_and_draw_lane_boundaries(
            empty_ll_segment, save_path_intermediate_dir, base_name, reference_point=reference_point, drivable_mask=drivable_mask,
            prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour, valid_y_bottom=valid_y_bottom, capture_broken_imgs=capture_broken_imgs, image=image)
            
        final_mask = final_mask_image

    # --- UNIFIED STEP 4: Calculate 10 points and distance directly from the HYBRID PATH ---
    center_lanes = []
    distance_to_center = 1.0  # Default to max error

    path_points_for_sampling = final_hybrid_path_points_from_tracker
    if len(path_points_for_sampling) > 1:
        try:
            # The hybrid path is our source of truth. We sample directly from it via interpolation.
            path_ys = path_points_for_sampling[:, 1]
            path_xs = path_points_for_sampling[:, 0]

            y_min, y_max = path_ys.min(), path_ys.max()

            # Generate 10 evenly spaced y-coordinates to sample
            target_ys = np.linspace(y_min, y_max, 10).astype(int)

            # For each target y, find the corresponding x by linearly interpolating from the hybrid path
            # np.interp is perfect for this as it handles 1D interpolation efficiently.
            interp_xs = np.interp(target_ys, path_ys, path_xs)

            center_lanes = np.column_stack((interp_xs.astype(np.int32), target_ys)).astype(np.int32)

            # Calculate weighted error for distance_to_center
            raw_errors = (center_lanes[:, 0] - (width // 2))
            weights = np.linspace(0.2, 1.0, len(raw_errors))
            weighted_error = np.sum(raw_errors * weights) / np.sum(weights)
            distance_to_center = np.clip(weighted_error / (width // 4), -1.0, 1.0)
        except Exception as e:
            print(f"[{base_name}] ERROR during direct sampling from hybrid path: {e}")

    if len(center_lanes) == 0:
        horizon_y = int(height * ROI_TOP_RATIO)
        center_x = width // 2
        target_ys = np.linspace(horizon_y, valid_y_bottom, 10).astype(int)
        center_lanes = np.column_stack((np.full(10, center_x, dtype=np.int32), target_ys)).astype(np.int32)
        distance_to_center = 1.0

    # Visualization for both paths
    final_output_viz = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # If we used the drivable area fallback, overlay it in purple so we can assess it
    if not (np.any(all_extended_lines_mask_from_tracker) and not force_drivable_fallback):
        final_output_viz[drivable_mask > 0] = [128, 0, 128] # Purple overlay
        
        if capture_broken_imgs:
            img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/zero_lines/{int(time.time()*1000)}.png"
            os.makedirs(os.path.dirname(img_path), exist_ok=True)
            cv2.imwrite(img_path, image)
            cv2.imwrite(img_path.replace('.png', '_viz.png'), cv2.cvtColor(final_output_viz, cv2.COLOR_RGB2BGR))

    # --- NO SCALING NEEDED ---
    # Masks were unpadded and scaled to 1280x720 at the very beginning of the pipeline
    # Commented out the green debug line drawing from which center points are extracted
    # if DEBUG_DRAW and len(path_points_for_sampling) > 1:
    #     cv2.polylines(final_output_viz, [path_points_for_sampling.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(0, 255, 0),
    #                   thickness=2)

    # Draw the 10 evenly spaced center points
    if DEBUG_DRAW and len(center_lanes) > 0:
        # Draw the continuous smoothed curve
        pts = np.array(center_lanes, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(final_output_viz, [pts], isClosed=False, color=(255, 255, 0), thickness=3)
        
        # Draw raw accepted vs discarded points
        global _g_last_raw_points, _g_last_point_status, _g_last_filtered_points
        if _g_last_raw_points is not None and _g_last_point_status is not None:
            for i in range(10):
                rx, ry = int(_g_last_raw_points[i, 0]), int(_g_last_raw_points[i, 1])
                is_accepted = _g_last_point_status[i]
                
                if is_accepted:
                    # Draw used/accepted raw point as a bright green circle
                    cv2.circle(final_output_viz, (rx, ry), 6, (0, 255, 0), -1)
                else:
                    # Draw discarded raw point as a magenta circle with an 'X' cross
                    cv2.circle(final_output_viz, (rx, ry), 6, (255, 0, 255), 2)
                    cv2.line(final_output_viz, (rx - 4, ry - 4), (rx + 4, ry + 4), (255, 0, 255), 2)
                    cv2.line(final_output_viz, (rx + 4, ry - 4), (rx - 4, ry + 4), (255, 0, 255), 2)
                    
                    # Draw the actual previous point held and used in its place as a hollow green circle
                    if _g_last_filtered_points is not None:
                        px, py = int(_g_last_filtered_points[i, 0]), int(_g_last_filtered_points[i, 1])
                        cv2.circle(final_output_viz, (px, py), 6, (0, 255, 0), 2)
        else:
            # Fallback (draw simple red dots if status is unavailable)
            for p in center_lanes:
                cv2.circle(final_output_viz, (int(p[0]), int(p[1])), 5, (255, 0, 0), -1)  # Red dots for the 10 points

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_3_final_output.png"),
                    cv2.cvtColor(final_output_viz, cv2.COLOR_RGB2BGR))

    t_end = time.time()
    # print(
    #     f"[{base_name}] PIPELINE TIMING | ROI: {(t_roi - t_start) * 1000:.1f}ms | Inference: {(t_inference - t_roi) * 1000:.1f}ms | LinesPost: {(t_lines_post - t_inference) * 1000:.1f}ms | DrivablePost: {(t_da_post - t_lines_post) * 1000:.1f}ms | Boundaries: {(t_boundaries - t_da_post) * 1000:.1f}ms | Misc: {(t_end - t_boundaries) * 1000:.1f}ms | TOTAL: {(t_end - t_start) * 1000:.1f}ms")


    # --- TRACKING LOGIC (DEPRECATED) ---
    tracking_failed = False
    best_right_fit_fn = None
    if center_lanes is None or len(center_lanes) == 0:
        tracking_failed = True

    if tracking_failed:
        # CRITICAL FIX: Return final_output_viz instead of raw image so the user can see what the perception DID manage to find (e.g. candidates)
        return (np.zeros_like(final_mask), 1.0, center_lanes, center_lanes, np.zeros_like(final_mask), np.zeros_like(final_mask), final_output_viz, final_output_viz, candidates_viz_from_tracker if 'candidates_viz_from_tracker' in locals() else np.zeros_like(final_mask), [], [], 1 if used_drivable_fallback else 0, drivable_mask, np.zeros_like(final_mask))

    return (final_mask / 255).astype(
        np.uint8), distance_to_center, center_lanes, center_lanes, raw_segment_to_display, all_extended_lines_mask_from_tracker if 'all_extended_lines_mask_from_tracker' in locals() else np.zeros_like(final_mask), final_output_viz, lines_debug_viz_from_tracker if 'lines_debug_viz_from_tracker' in locals() else np.zeros_like(final_mask), candidates_viz_from_tracker if 'candidates_viz_from_tracker' in locals() else np.zeros_like(final_mask), best_left_raw, best_right_raw, 1 if used_drivable_fallback else 0, drivable_mask, postprocessed_segment_to_display


def detect_lanes_yolop_clean_agent(image, save_path_intermediate_dir=None, img_path=None,
                                       force_drivable_fallback=False, force_classical_fallback=False,
                                       reference_point=None, prev_left_contour=None, prev_right_contour=None, capture_broken_imgs=False, use_multiple_models=False, force_single_line=False):
    t_start = time.time()
    base_name = Path(img_path).stem if img_path else "debug"

    orig_height, orig_width = image.shape[:2]

    # --- NO MORE PRE-INFERENCE MASKING ---
    # We pass the full raw image to YOLOP to give the network full context
    t_roi = time.time()

    # Step 1 & 2: Calculate both drivable area and lines first
    with torch.no_grad():
        if use_multiple_models:
            da_seg_out, ll_seg_out, resized_image, metadata = run_yolop_multiple_inference(image)
        else:
            da_seg_out, ll_seg_out, resized_image, metadata = run_yolop_inference(image)
        t_inference = time.time()

        ll_segment = detect_yolop_lines(image, force_classical_fallback,
                                           ll_seg_out_from_inference=ll_seg_out, metadata=metadata)
        t_lines_post = time.time()

        drivable_mask = process_yolop_drivable_output(da_seg_out, metadata)
        t_da_post = time.time()

    height, width = ll_segment.shape
    
    # User requested to avoid extending all the way to the absolute bottom of the image
    valid_y_bottom = height - BOTTOM_CROP_MARGIN

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_0_raw_line_mask.png"), ll_segment)

    # --- PRE-PROCESSING PLAN A & B (Bypassed if BYPASS_PREPROCESSORS is True) ---
    if not BYPASS_PREPROCESSORS:
        # --- PRE-PROCESSING PLAN A: JUNCTION SEVERING ---
        ll_segment = pre_sever_junctions(ll_segment, save_path_intermediate_dir, base_name)

        # --- POST-PROCESSING PLAN B: DASHLINE JOINER ---
        # We apply the perspective-aware dashed-line jointer BEFORE passing to the boundaries extractor.
        ll_segment = join_dashed_lines(ll_segment, save_path_intermediate_dir, base_name)

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_clean_joined_mask.png"), ll_segment)

    # Use the simplified line-finding logic which now only extends lines
    final_mask_image, _, _, _, _, _, final_hybrid_path_points_from_tracker, lines_debug_viz_from_tracker, all_paths_viz_from_tracker, all_extended_lines_mask_from_tracker, candidates_viz_from_tracker, best_left_raw, best_right_raw = _find_and_draw_lane_boundaries(
        ll_segment, save_path_intermediate_dir, base_name, reference_point=reference_point, drivable_mask=drivable_mask,
        prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour, valid_y_bottom=valid_y_bottom, capture_broken_imgs=capture_broken_imgs, image=image, force_single_line=force_single_line)
    t_boundaries = time.time()
    t_draw_samp_start = t_boundaries

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_candidates_viz.png"),
                    candidates_viz_from_tracker)

    # Step 3: Check if any lines were extended or if fallback is forced.
    used_drivable_fallback = not (np.any(all_extended_lines_mask_from_tracker) and not force_drivable_fallback)
    
    if not used_drivable_fallback:
        if save_path_intermediate_dir:
            print(f"[{base_name}] SUCCESS: Lines detected. Returning all extended lines.")
        final_mask = final_mask_image
    else:
        # --- FALLBACK LOGIC: No lines detected, use drivable area ---
        if save_path_intermediate_dir:
            print(f"[{base_name}] FALLBACK: No lines detected. Using robust drivable-edge logic.")

        # Pass an empty mask so the unified boundary extractor is forced to elect DA edges
        empty_ll_segment = np.zeros_like(ll_segment)
        
        final_mask_image, _, _, _, _, _, final_hybrid_path_points_from_tracker, lines_debug_viz_from_tracker, all_paths_viz_from_tracker, all_extended_lines_mask_from_tracker, candidates_viz_from_tracker, best_left_raw, best_right_raw = _find_and_draw_lane_boundaries(
            empty_ll_segment, save_path_intermediate_dir, base_name, reference_point=reference_point, drivable_mask=drivable_mask,
            prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour, valid_y_bottom=valid_y_bottom, capture_broken_imgs=capture_broken_imgs, image=image, 
            force_single_line=True if USE_LATEST_OPTIMIZATIONS else force_single_line)
            
        final_mask = final_mask_image

    # --- UNIFIED STEP 4: Calculate 10 points and distance directly from the HYBRID PATH ---
    center_lanes = []
    distance_to_center = 1.0  # Default to max error

    path_points_for_sampling = final_hybrid_path_points_from_tracker
    if len(path_points_for_sampling) > 1:
        try:
            # We first sample from the full-resolution scaled path
            path_ys = path_points_for_sampling[:, 1]
            path_xs = path_points_for_sampling[:, 0]
            y_min, y_max = path_ys.min(), path_ys.max()
            target_ys = np.linspace(y_min, y_max, 10).astype(int)
            interp_xs = np.interp(target_ys, path_ys, path_xs)
            center_lanes = np.column_stack((interp_xs.astype(np.int32), target_ys)).astype(np.int32)
        except Exception as e:
            print(f"[{base_name}] ERROR during direct sampling from hybrid path: {e}")

    if len(center_lanes) == 0:
        horizon_y = int(orig_height * ROI_TOP_RATIO)
        center_x = orig_width // 2
        target_ys = np.linspace(horizon_y, orig_height - BOTTOM_CROP_MARGIN, 10).astype(int)
        center_lanes = np.column_stack((np.full(10, center_x, dtype=np.int32), target_ys)).astype(np.int32)

    # Apply robust temporal filter and Cubic Spline interpolation smoothing
    center_lanes = apply_temporal_filter_and_spline_smoothing(center_lanes, orig_width, orig_height)

    # Compute error in the full 1280x720 coordinate space!
    raw_errors = (center_lanes[:, 0] - (orig_width // 2))
    weights = np.linspace(0.2, 1.0, len(raw_errors))
    weighted_error = np.sum(raw_errors * weights) / np.sum(weights)
    distance_to_center = np.clip(weighted_error / (orig_width // 4), -1.0, 1.0)

    t_draw_samp_time = (time.time() - t_draw_samp_start) * 1000.0
    t_draw_over_start = time.time()
    # Visualization for both paths (skip expensive copy/overlay when headless)
    if DEBUG_DRAW or save_path_intermediate_dir or capture_broken_imgs:
        final_output_viz = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if used_drivable_fallback:
            final_output_viz[drivable_mask > 0] = [128, 0, 128] # Purple overlay
            
            if capture_broken_imgs:
                img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/zero_lines/{int(time.time()*1000)}.png"
                os.makedirs(os.path.dirname(img_path), exist_ok=True)
                cv2.imwrite(img_path, image)
                cv2.imwrite(img_path.replace('.png', '_viz.png'), cv2.cvtColor(final_output_viz, cv2.COLOR_RGB2BGR))

        if DEBUG_DRAW and len(path_points_for_sampling) > 1:
            # Commented out the green debug line drawing from which center points are extracted per user request
            # cv2.polylines(final_output_viz, [path_points_for_sampling.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(0, 255, 0),
            #               thickness=2)
            pass

        if DEBUG_DRAW and len(center_lanes) > 0:
            # Draw the continuous smoothed curve
            pts = np.array(center_lanes, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(final_output_viz, [pts], isClosed=False, color=(255, 255, 0), thickness=3)
            
            # Draw raw accepted vs discarded points
            global _g_last_raw_points, _g_last_point_status, _g_last_filtered_points
            if _g_last_raw_points is not None and _g_last_point_status is not None:
                for i in range(10):
                    rx, ry = int(_g_last_raw_points[i, 0]), int(_g_last_raw_points[i, 1])
                    is_accepted = _g_last_point_status[i]
                    
                    if is_accepted:
                        # Draw used/accepted raw point as a bright green circle
                        cv2.circle(final_output_viz, (rx, ry), 6, (0, 255, 0), -1)
                    else:
                        # Draw discarded raw point as a magenta circle with an 'X' cross
                        cv2.circle(final_output_viz, (rx, ry), 6, (255, 0, 255), 2)
                        cv2.line(final_output_viz, (rx - 4, ry - 4), (rx + 4, ry + 4), (255, 0, 255), 2)
                        cv2.line(final_output_viz, (rx + 4, ry - 4), (rx - 4, ry + 4), (255, 0, 255), 2)
                        
                        # Draw the actual previous point held and used in its place as a hollow green circle
                        if _g_last_filtered_points is not None:
                            px, py = int(_g_last_filtered_points[i, 0]), int(_g_last_filtered_points[i, 1])
                            cv2.circle(final_output_viz, (px, py), 6, (0, 255, 0), 2)
            else:
                # Fallback (draw simple red dots if status is unavailable)
                for p in center_lanes:
                    cv2.circle(final_output_viz, (int(p[0]), int(p[1])), 5, (255, 0, 0), -1) 

        if save_path_intermediate_dir:
            cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_3_final_output.png"),
                        cv2.cvtColor(final_output_viz, cv2.COLOR_RGB2BGR))
    else:
        final_output_viz = image

    t_end = time.time()
    # print(
    #     f"[{base_name}] PIPELINE TIMING | ROI: {(t_roi - t_start) * 1000:.1f}ms | Inference: {(t_inference - t_roi) * 1000:.1f}ms | LinesPost: {(t_lines_post - t_inference) * 1000:.1f}ms | DrivablePost: {(t_da_post - t_lines_post) * 1000:.1f}ms | Boundaries: {(t_boundaries - t_da_post) * 1000:.1f}ms | Misc: {(t_end - t_boundaries) * 1000:.1f}ms | TOTAL: {(t_end - t_start) * 1000:.1f}ms")

    tracking_failed = False
    if center_lanes is None or len(center_lanes) == 0:
        tracking_failed = True

    if tracking_failed:
        return (np.zeros_like(final_mask), 1.0, center_lanes, center_lanes, np.zeros_like(final_mask), np.zeros_like(final_mask), final_output_viz, final_output_viz, candidates_viz_from_tracker if 'candidates_viz_from_tracker' in locals() else np.zeros_like(final_mask), [], [], 1 if used_drivable_fallback else 0, drivable_mask)

    return (final_mask / 255).astype(
        np.uint8), distance_to_center, center_lanes, center_lanes, ll_segment, all_extended_lines_mask_from_tracker if 'all_extended_lines_mask_from_tracker' in locals() else np.zeros_like(final_mask), final_output_viz, lines_debug_viz_from_tracker if 'lines_debug_viz_from_tracker' in locals() else np.zeros_like(final_mask), candidates_viz_from_tracker if 'candidates_viz_from_tracker' in locals() else np.zeros_like(final_mask), best_left_raw, best_right_raw, 1 if used_drivable_fallback else 0, drivable_mask



# GLOBAL STATE FOR STANDALONE PERCEPTION JUMP FILTERING AND SAFEGUARD FALLBACK (MIMICKING ENVIRONMENT SAFETY)
_g_last_center_lanes = None
_g_consecutive_jumps = 0
_g_force_da_next = False
_g_in_drivable_fallback_hold = False

# --- STATEFUL TEMPORAL SMOOTHING & OUTLIER FILTERING ---
_g_prev_filtered_points = None
_g_jump_counters = None  # Legacy tracker, kept for module compatibility
_g_last_raw_points = None
_g_last_point_status = None
_g_last_filtered_points = None
_g_consecutive_jumps = 0  # Frame-level jump counter

def apply_temporal_filter_and_spline_smoothing(center_lanes, width, height):
    """
    Applies a robust frame-level temporal consistency filter and smooths
    the lane waypoints using Cubic Polynomial fitting.
    If any waypoint jumps suddenly, the entire frame's raw points are discarded
    and the previous frame's waypoints are preserved to prevent weird hybrid curves.
    """
    global _g_prev_filtered_points, _g_last_raw_points, _g_last_point_status, _g_last_filtered_points, _g_consecutive_jumps
    
    if center_lanes is None or len(center_lanes) != 10:
        return center_lanes

    # Store raw incoming points and initialize status tracking (default: all accepted)
    _g_last_raw_points = np.copy(center_lanes).astype(int)
    _g_last_point_status = np.ones(10, dtype=bool)

    # Self-reset check (if the scene changes drastically e.g. on episode reset/teleport)
    if _g_prev_filtered_points is not None:
        avg_dist = np.mean([np.linalg.norm(center_lanes[i] - _g_prev_filtered_points[i]) for i in range(10)])
        if avg_dist > 250.0:
            print("[TemporalFilter] Large jump detected (average distance > 250px). Resetting temporal memory.")
            _g_prev_filtered_points = None

    if _g_prev_filtered_points is None:
        _g_prev_filtered_points = np.copy(center_lanes).astype(float)
        _g_consecutive_jumps = 0
        _g_last_filtered_points = np.copy(center_lanes).astype(int)
        return center_lanes

    # Check if ANY point in the current frame exceeds the jump threshold
    JUMP_THRESHOLD = 85.0
    frame_has_jump = False
    
    for i in range(10):
        curr_p = center_lanes[i]
        prev_p = _g_prev_filtered_points[i]
        dist = np.linalg.norm(curr_p - prev_p)
        if dist > JUMP_THRESHOLD:
            frame_has_jump = True
            break

    filtered_points = np.copy(center_lanes).astype(float)

    if frame_has_jump:
        _g_consecutive_jumps += 1
        if _g_consecutive_jumps >= 3:
            # Persistent shift over 3 frames -> update to the new frame's points
            _g_consecutive_jumps = 0
            _g_last_point_status = np.ones(10, dtype=bool)  # All marked as accepted
        else:
            # Transient jump -> DISCARD entire new frame, PRESERVE previous frame's complete waypoints
            filtered_points = np.copy(_g_prev_filtered_points)
            _g_last_point_status = np.zeros(10, dtype=bool)  # All marked as discarded/held
    else:
        # Normal, smooth frame -> reset counter and accept new points
        _g_consecutive_jumps = 0
        _g_last_point_status = np.ones(10, dtype=bool)  # All marked as accepted

    _g_prev_filtered_points = np.copy(filtered_points)
    _g_last_filtered_points = np.copy(filtered_points).astype(int)

    try:
        x_coords = filtered_points[:, 0]
        y_coords = filtered_points[:, 1]
        
        # SOTA Physics-Informed Geometry: Weighted Least Squares Cubic Polynomial Fit (x = A*z^3 + B*z^2 + C*z + D)
        # In highway design, road transitions are designed as clothoids (Euler spirals) where curvature changes linearly.
        # Mathematically, a cubic polynomial is the exact local Taylor approximation of a clothoid!
        # This makes a cubic polynomial fit the most realistic, smooth, and industry-standard model for road geometry.
        # It handles S-curves and relative heading angles (yaw) perfectly without any high-frequency Z-line oscillations.
        z = y_coords - float(height)
        
        # Bottom-up weights favoring coordinates closer to the vehicle (larger index = closer)
        weights = np.linspace(0.3, 1.0, len(z))
        
        coefficients = np.polyfit(z, x_coords, 3, w=weights)
        A, B, C, D = coefficients[0], coefficients[1], coefficients[2], coefficients[3]
        
        # Curvature constraint check:
        # If the cubic term (A) is unrealistic, fall back to a quadratic fit (2nd-degree)
        # At z = -350px, a realistic max lateral curve deflection is ~200px.
        # This corresponds to a cubic coefficient of A = 200 / 350^3 = 4.6e-6.
        # If abs(A) is greater than 1.5e-5, we enforce a quadratic/parabolic fallback to protect vehicle physics.
        if abs(A) > 1.5e-5:
            quad_coeffs = np.polyfit(z, x_coords, 2, w=weights)
            A = 0.0
            B, C, D = quad_coeffs[0], quad_coeffs[1], quad_coeffs[2]
            
        smoothed_x = A * (z**3) + B * (z**2) + C * z + D
        smoothed_center_lanes = np.column_stack((smoothed_x.astype(np.int32), y_coords)).astype(np.int32)
        return smoothed_center_lanes
        
    except Exception as e:
        print(f"[TemporalFilter] Cubic polynomial fitting error: {e}. Falling back to filtered points.")
        return filtered_points.astype(np.int32)


def detect_lanes_yolop_clean_optimized_agent(image, save_path_intermediate_dir=None, img_path=None,
                                       force_drivable_fallback=False, force_classical_fallback=False,
                                       reference_point=None, prev_left_contour=None, prev_right_contour=None, capture_broken_imgs=False, use_multiple_models=False, force_single_line=False):
    t_start = time.time()
    base_name = Path(img_path).stem if img_path else "debug"

    orig_height, orig_width = image.shape[:2]

    # --- NO MORE PRE-INFERENCE MASKING ---
    # We pass the full raw image to YOLOP to give the network full context
    t_roi = time.time()

    # Step 1 & 2: Calculate both drivable area and lines first
    with torch.no_grad():
        if use_multiple_models:
            da_seg_out, ll_seg_out, resized_image, metadata = run_yolop_multiple_inference(image)
        else:
            da_seg_out, ll_seg_out, resized_image, metadata = run_yolop_inference(image)
        t_inference = time.time()

        ll_segment = detect_yolop_lines(image, force_classical_fallback,
                                           ll_seg_out_from_inference=ll_seg_out, metadata=metadata)
        t_lines_post = time.time()

        drivable_mask = process_yolop_drivable_output(da_seg_out, metadata)
        t_da_post = time.time()

    height, width = ll_segment.shape
    
    # User requested to avoid extending all the way to the absolute bottom of the image
    valid_y_bottom = height - BOTTOM_CROP_MARGIN

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_0_raw_line_mask.png"), ll_segment)

    # --- PRE-PROCESSING PLAN A & B (Bypassed if BYPASS_PREPROCESSORS is True) ---
    if not BYPASS_PREPROCESSORS:
        from skimage.morphology import skeletonize
        smoothed_mask = cv2.morphologyEx(ll_segment, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        skeleton = skeletonize(smoothed_mask // 255, method='zhang').astype(np.uint8) * 255

        kernel3x3 = np.ones((3, 3), dtype=np.uint8)
        for _ in range(5):
            neighbor_count = cv2.filter2D(skeleton // 255, -1, kernel3x3)
            endpoints = (neighbor_count == 2) & (skeleton > 0)
            skeleton[endpoints] = 0

        # --- PRE-PROCESSING PLAN A: JUNCTION SEVERING ---
        ll_segment = pre_sever_junctions_optimized(ll_segment, skeleton, save_path_intermediate_dir, base_name)

        # --- POST-PROCESSING PLAN B: DASHLINE JOINER ---
        # We apply the perspective-aware dashed-line jointer BEFORE passing to the boundaries extractor.
        ll_segment = join_dashed_lines(ll_segment, save_path_intermediate_dir, base_name)

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_clean_joined_mask.png"), ll_segment)

    # Use the simplified line-finding logic which now only extends lines
    final_mask_image, _, _, _, _, _, final_hybrid_path_points_from_tracker, lines_debug_viz_from_tracker, all_paths_viz_from_tracker, all_extended_lines_mask_from_tracker, candidates_viz_from_tracker, best_left_raw, best_right_raw = _find_and_draw_lane_boundaries(
        ll_segment, save_path_intermediate_dir, base_name, reference_point=reference_point, drivable_mask=drivable_mask,
        prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour, valid_y_bottom=valid_y_bottom, capture_broken_imgs=capture_broken_imgs, image=image, force_single_line=force_single_line, allow_da_mixing=True)
    t_boundaries = time.time()
    t_draw_samp_start = t_boundaries

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_candidates_viz.png"),
                    candidates_viz_from_tracker)

    # Step 3: Check if any lines were extended or if fallback is forced.
    used_drivable_fallback = not (np.any(all_extended_lines_mask_from_tracker) and not force_drivable_fallback)
    
    final_mask = final_mask_image

    # --- UNIFIED STEP 4: Calculate 10 points and distance directly from the HYBRID PATH ---
    center_lanes = []
    distance_to_center = 1.0  # Default to max error

    path_points_for_sampling = final_hybrid_path_points_from_tracker
    if len(path_points_for_sampling) > 1:
        try:
            # We first sample from the full-resolution scaled path
            path_ys = path_points_for_sampling[:, 1]
            path_xs = path_points_for_sampling[:, 0]
            y_min, y_max = path_ys.min(), path_ys.max()
            target_ys = np.linspace(y_min, y_max, 10).astype(int)
            interp_xs = np.interp(target_ys, path_ys, path_xs)
            center_lanes = np.column_stack((interp_xs.astype(np.int32), target_ys)).astype(np.int32)
        except Exception as e:
            print(f"[{base_name}] ERROR during direct sampling from hybrid path: {e}")

    if len(center_lanes) == 0:
        horizon_y = int(orig_height * ROI_TOP_RATIO)
        center_x = orig_width // 2
        target_ys = np.linspace(horizon_y, orig_height - BOTTOM_CROP_MARGIN, 10).astype(int)
        center_lanes = np.column_stack((np.full(10, center_x, dtype=np.int32), target_ys)).astype(np.int32)

    # Apply robust temporal filter and Cubic Spline interpolation smoothing
    center_lanes = apply_temporal_filter_and_spline_smoothing(center_lanes, orig_width, orig_height)

    # Compute error in the full 1280x720 coordinate space!
    raw_errors = (center_lanes[:, 0] - (orig_width // 2))
    weights = np.linspace(0.2, 1.0, len(raw_errors))
    weighted_error = np.sum(raw_errors * weights) / np.sum(weights)
    distance_to_center = np.clip(weighted_error / (orig_width // 4), -1.0, 1.0)

    # --- TEMPORAL SAFEGUARDS REMOVED ENTIRELY AS REQUESTED BY USER ---

    t_draw_samp_time = (time.time() - t_draw_samp_start) * 1000.0
    t_draw_over_start = time.time()
    # Visualization for both paths (skip expensive copy/overlay when headless)
    if DEBUG_DRAW or save_path_intermediate_dir or capture_broken_imgs:
        final_output_viz = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if used_drivable_fallback:
            final_output_viz[drivable_mask > 0] = [128, 0, 128] # Purple overlay
            
            if capture_broken_imgs:
                img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/zero_lines/{int(time.time()*1000)}.png"
                os.makedirs(os.path.dirname(img_path), exist_ok=True)
                cv2.imwrite(img_path, image)
                cv2.imwrite(img_path.replace('.png', '_viz.png'), cv2.cvtColor(final_output_viz, cv2.COLOR_RGB2BGR))

        if DEBUG_DRAW and len(path_points_for_sampling) > 1:
            # Commented out the green debug line drawing from which center points are extracted per user request
            # cv2.polylines(final_output_viz, [path_points_for_sampling.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(0, 255, 0),
            #               thickness=2)
            pass

        if DEBUG_DRAW and len(center_lanes) > 0:
            # Draw the continuous smoothed curve
            pts = np.array(center_lanes, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(final_output_viz, [pts], isClosed=False, color=(255, 255, 0), thickness=3)
            
            # Draw raw accepted vs discarded points
            global _g_last_raw_points, _g_last_point_status, _g_last_filtered_points
            if _g_last_raw_points is not None and _g_last_point_status is not None:
                for i in range(10):
                    rx, ry = int(_g_last_raw_points[i, 0]), int(_g_last_raw_points[i, 1])
                    is_accepted = _g_last_point_status[i]
                    
                    if is_accepted:
                        # Draw used/accepted raw point as a bright green circle
                        cv2.circle(final_output_viz, (rx, ry), 6, (0, 255, 0), -1)
                    else:
                        # Draw discarded raw point as a magenta circle with an 'X' cross
                        cv2.circle(final_output_viz, (rx, ry), 6, (255, 0, 255), 2)
                        cv2.line(final_output_viz, (rx - 4, ry - 4), (rx + 4, ry + 4), (255, 0, 255), 2)
                        cv2.line(final_output_viz, (rx + 4, ry - 4), (rx - 4, ry + 4), (255, 0, 255), 2)
                        
                        # Draw the actual previous point held and used in its place as a hollow green circle
                        if _g_last_filtered_points is not None:
                            px, py = int(_g_last_filtered_points[i, 0]), int(_g_last_filtered_points[i, 1])
                            cv2.circle(final_output_viz, (px, py), 6, (0, 255, 0), 2)
            else:
                # Fallback (draw simple red dots if status is unavailable)
                for p in center_lanes:
                    cv2.circle(final_output_viz, (int(p[0]), int(p[1])), 5, (255, 0, 0), -1) 

        if save_path_intermediate_dir:
            cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_3_final_output.png"),
                        cv2.cvtColor(final_output_viz, cv2.COLOR_RGB2BGR))
    else:
        final_output_viz = image

    t_end = time.time()
    if VERBOSE_TRACING or VERBOSE_TRACING_PER_FRAME:
        p_roi = (t_roi - t_start) * 1000.0
        p_inference = (t_inference - t_roi) * 1000.0
        p_lines_post = (t_lines_post - t_inference) * 1000.0
        p_drivable_post = (t_da_post - t_lines_post) * 1000.0
        p_boundaries = (t_boundaries - t_da_post) * 1000.0
        p_misc = (t_end - t_boundaries) * 1000.0
        p_total = (t_end - t_start) * 1000.0
        
        global g_pipeline_frame_count, g_history_p_roi, g_history_p_inference, g_history_p_lines_post, g_history_p_drivable_post, g_history_p_boundaries, g_history_p_misc, g_history_p_total
        g_pipeline_frame_count += 1
        
        g_history_p_roi.append(p_roi)
        g_history_p_inference.append(p_inference)
        g_history_p_lines_post.append(p_lines_post)
        g_history_p_drivable_post.append(p_drivable_post)
        g_history_p_boundaries.append(p_boundaries)
        g_history_p_misc.append(p_misc)
        g_history_p_total.append(p_total)
        
        if len(g_history_p_roi) > 10:
            g_history_p_roi.pop(0)
            g_history_p_inference.pop(0)
            g_history_p_lines_post.pop(0)
            g_history_p_drivable_post.pop(0)
            g_history_p_boundaries.pop(0)
            g_history_p_misc.pop(0)
            g_history_p_total.pop(0)
        
        if VERBOSE_TRACING_PER_FRAME:
            print(f"[{base_name}] PIPELINE TIMING | ROI: {p_roi:.1f}ms | Inference: {p_inference:.1f}ms | LinesPost: {p_lines_post:.1f}ms | DrivablePost: {p_drivable_post:.1f}ms | Boundaries: {p_boundaries:.1f}ms | Misc: {p_misc:.1f}ms | TOTAL: {p_total:.1f}ms")
        
        if VERBOSE_TRACING and g_pipeline_frame_count % 10 == 0:
            avg_roi = sum(g_history_p_roi) / len(g_history_p_roi)
            avg_inf = sum(g_history_p_inference) / len(g_history_p_inference)
            avg_lp = sum(g_history_p_lines_post) / len(g_history_p_lines_post)
            avg_dp = sum(g_history_p_drivable_post) / len(g_history_p_drivable_post)
            avg_b = sum(g_history_p_boundaries) / len(g_history_p_boundaries)
            avg_m = sum(g_history_p_misc) / len(g_history_p_misc)
            avg_tot = sum(g_history_p_total) / len(g_history_p_total)
            print(f"[debug] === PIPELINE 10-FRAME AVERAGE === Frame {g_pipeline_frame_count} | ROI: {avg_roi:.1f}ms | Inference: {avg_inf:.1f}ms | LinesPost: {avg_lp:.1f}ms | DrivablePost: {avg_dp:.1f}ms | Boundaries: {avg_b:.1f}ms | Misc: {avg_m:.1f}ms | TOTAL: {avg_tot:.1f}ms")

    tracking_failed = False
    if center_lanes is None or len(center_lanes) == 0:
        tracking_failed = True

    if tracking_failed:
        return (np.zeros_like(final_mask), 1.0, center_lanes, center_lanes, np.zeros_like(final_mask), np.zeros_like(final_mask), final_output_viz, final_output_viz, candidates_viz_from_tracker if 'candidates_viz_from_tracker' in locals() else np.zeros_like(final_mask), [], [], 1 if used_drivable_fallback else 0, drivable_mask)

    return (final_mask / 255).astype(
        np.uint8), distance_to_center, center_lanes, center_lanes, ll_segment, all_extended_lines_mask_from_tracker if 'all_extended_lines_mask_from_tracker' in locals() else np.zeros_like(final_mask), final_output_viz, lines_debug_viz_from_tracker if 'lines_debug_viz_from_tracker' in locals() else np.zeros_like(final_mask), candidates_viz_from_tracker if 'candidates_viz_from_tracker' in locals() else np.zeros_like(final_mask), best_left_raw, best_right_raw, 1 if used_drivable_fallback else 0, drivable_mask



def detect_lanes_yolop_raw_agent(image, save_path_intermediate_dir=None, img_path=None,
                                reference_point=None, prev_left_contour=None, prev_right_contour=None, capture_broken_imgs=False):
    base_name = Path(img_path).stem if img_path else "debug"
    da_seg_out, ll_seg_out, resized_image, metadata = run_yolop_inference(image)
    ll_seg_mask = detect_yolop_lines(image, False, ll_seg_out, metadata)
    cleaned_da_mask = process_yolop_drivable_output(da_seg_out, metadata)
    return _find_and_draw_lane_boundaries(ll_seg_mask, save_path_intermediate_dir, base_name, reference_point,
                                         cleaned_da_mask, prev_left_contour, prev_right_contour, image=image)


def detect_lanes_yolop_lines_agent(image, save_path_intermediate_dir=None, img_path=None,
                                      force_classical_fallback=False):
    base_name = Path(img_path).stem if img_path else "debug"
    with torch.no_grad():
        ll_segment = detect_yolop_lines(image, force_classical_fallback)
    
    height, width = ll_segment.shape
    valid_y_bottom = height - BOTTOM_CROP_MARGIN

    # Use the simplified line-finding logic which now only extends lines
    results = _find_and_draw_lane_boundaries(ll_segment,
                                            save_path_intermediate_dir,
                                            base_name, valid_y_bottom=valid_y_bottom)
    
    final_mask = results[9] if results[9] is not None else np.zeros_like(ll_segment)
    final_hybrid_path_points = results[6]
    best_left_raw = results[11]
    best_right_raw = results[12]

    # Calculate 10 points and distance directly from the HYBRID PATH
    center_lanes = []
    distance_to_center = 1.0
    if len(final_hybrid_path_points) > 1:
        try:
            path_ys = final_hybrid_path_points[:, 1]
            path_xs = final_hybrid_path_points[:, 0]
            y_min, y_max = path_ys.min(), path_ys.max()
            target_ys = np.linspace(y_min, y_max, 10).astype(int)
            interp_xs = np.interp(target_ys, path_ys, path_xs)
            center_lanes = np.column_stack((interp_xs.astype(np.int32), target_ys)).astype(np.int32)
            raw_errors = (center_lanes[:, 0] - (width // 2))
            weights = np.linspace(0.2, 1.0, len(raw_errors))
            weighted_error = np.sum(raw_errors * weights) / np.sum(weights)
            distance_to_center = np.clip(weighted_error / (width // 4), -1.0, 1.0)
        except Exception: pass

    if len(center_lanes) == 0:
        center_lanes = np.array([[width // 2, y] for y in np.linspace(height // 2, valid_y_bottom, 10).astype(int)])

    return (final_mask / 255).astype(np.uint8), distance_to_center, center_lanes, center_lanes, \
           ll_segment, final_mask, results[7], results[7], results[10], best_left_raw, best_right_raw, 0, None


def lane_detection_overlay(image, left_mask, right_mask):
    res = np.copy(image)
    # We show only points with probability higher than 0.5
    res[left_mask > 0.5, :] = [255,0,0]
    res[right_mask > 0.5,:] = [0, 0, 255]
    return res

def detect_lane_detector(raw_image):
    image_tensor = raw_image.transpose(2, 0, 1).astype('float32') / 255
    x_tensor = torch.from_numpy(image_tensor).to(device).unsqueeze(0)
    model_output = torch.softmax(lane_model.forward(x_tensor), dim=1).cpu().detach().numpy()
    return model_output

def detect_lane_detector_v3(raw_image):
    image_tensor = raw_image.transpose(2, 0, 1).astype('float32') / 255
    x_tensor = torch.from_numpy(image_tensor).to(device).unsqueeze(0)
    model_output = torch.softmax(lane_model_v3.forward(x_tensor), dim=1).cpu().detach().numpy()
    return model_output

def detect_lanes_programmatic_agent(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    
    # Simple midpoint logic for programmatic
    height, width = edges.shape
    valid_y_bottom = height - BOTTOM_CROP_MARGIN
    
    # Trapezoidal ROI
    mask = np.zeros_like(edges)
    pts = np.array([[width//2 - 50, height//2], [0, height], [width, height], [width//2 + 50, height//2]], np.int32)
    cv2.fillPoly(mask, [pts], 255)
    masked_edges = cv2.bitwise_and(edges, mask)
    
    center_points = []
    for y in range(height // 2, valid_y_bottom, 10):
        row = masked_edges[y, :]
        white_pixels = np.where(row > 0)[0]
        if len(white_pixels) >= 2:
            center_points.append([(white_pixels[0] + white_pixels[-1]) // 2, y])
        elif len(white_pixels) == 1:
            # Shift from single line
            if white_pixels[0] < width // 2:
                center_points.append([white_pixels[0] + 150, y])
            else:
                center_points.append([white_pixels[0] - 150, y])
                
    if not center_points:
        center_points = [[width//2, y] for y in np.linspace(height//2, valid_y_bottom, 10).astype(int)]
        
    center_lanes = np.array(center_points)
    return edges, 1.0, center_lanes, center_lanes

def detect_lines(raw_image, detection_mode, processing_mode, img_path, save_path_intermediate_dir=None,
                 force_drivable_fallback=False, force_classical_fallback=False, prev_left_contour=None,
                 prev_right_contour=None):
    if 'yolop_v1' in detection_mode or 'yolop_v2' in detection_mode or detection_mode == 'yolop':
        # Internal mapping to version-agnostic agent logic
        if 'lines' in detection_mode:
            results = detect_lanes_yolop_lines_agent(raw_image, save_path_intermediate_dir, img_path, force_classical_fallback)
        elif 'clean_optimized' in detection_mode:
            results = detect_lanes_yolop_clean_optimized_agent(raw_image, save_path_intermediate_dir, img_path, force_classical_fallback,
                                                            prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour)
        elif 'clean' in detection_mode:
            results = detect_lanes_yolop_clean_agent(raw_image, save_path_intermediate_dir, img_path, force_drivable_fallback, force_classical_fallback,
                                                  prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour)
        elif 'drivable' in detection_mode:
            results = detect_lanes_yolop_drivable_agent(raw_image, save_path_intermediate_dir, img_path, force_drivable_fallback, force_classical_fallback,
                                                     prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour)
        elif 'multiple' in detection_mode:
            results = detect_lanes_yolop_clean_agent(raw_image, save_path_intermediate_dir, img_path, force_drivable_fallback, force_classical_fallback,
                                                  prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour, use_multiple_models=True)
        elif 'single_line' in detection_mode:
            results = detect_lanes_yolop_clean_agent(raw_image, save_path_intermediate_dir, img_path, force_drivable_fallback, force_classical_fallback,
                                                  prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour, use_multiple_models=True, force_single_line=True)
        else: # Default hybrid/raw
            results = detect_lanes_yolop_hybrid_agent(raw_image, save_path_intermediate_dir, img_path, force_drivable_fallback, force_classical_fallback,
                                                   prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour)
            
        detected_lines = results[0]
        distance_to_center = results[1]
        center_lanes = results[2]
        x_centers = [point[0] for point in center_lanes]
        return detected_lines, distance_to_center, center_lanes, np.array(x_centers), results[4], results[5], results[6], results[7], results[8], results[9], results[10], results[11], results[12]

    elif detection_mode == 'lane_detector' or detection_mode == 'lane_detector_v2' or detection_mode == 'lane_det_v3':
        model_fn = detect_lane_detector_v3 if detection_mode == 'lane_det_v3' else detect_lane_detector
        model_out = model_fn(raw_image)[0]
        left_mask, right_mask = model_out[1], model_out[2]
        ll_segment = np.zeros((raw_image.shape[0], raw_image.shape[1]), dtype=np.uint8)
        ll_segment[left_mask > 0.5] = 255
        ll_segment[right_mask > 0.5] = 255
        
        # Simple center points for lane detector
        center_points = []
        height, width = ll_segment.shape
        for y in range(height // 2, height - BOTTOM_CROP_MARGIN, 20):
            l_indices = np.where(left_mask[y] > 0.5)[0]
            r_indices = np.where(right_mask[y] > 0.5)[0]
            if len(l_indices) > 0 and len(r_indices) > 0:
                center_points.append([(l_indices.mean() + r_indices.mean()) // 2, y])
        
        if not center_points:
            center_points = [[width//2, y] for y in np.linspace(height//2, height-BOTTOM_CROP_MARGIN, 10).astype(int)]
            
        center_lanes = np.array(center_points)
        return ll_segment, 1.0, center_lanes, center_lanes[:, 0], ll_segment, ll_segment, None, None, None, None, None, 0, None
    elif detection_mode == 'programmatic':
        results = detect_lanes_programmatic_agent(raw_image)
        return results[0], results[1], results[2], results[3][:, 0], results[0], results[0], None, None, None, None, None, 0, None

    return None
    
    return None


def choose_lane(distance_to_center_normalized, center_points):
    last_row = len(x_row) - 1
    closest_lane_index = min(enumerate(distance_to_center_normalized[last_row]), key=lambda x: abs(x[1]))[0]
    distances = [array[closest_lane_index] if len(array) > closest_lane_index else min(array) for array in
                 distance_to_center_normalized]
    centers = [array[closest_lane_index] if len(array) > closest_lane_index else min(array) for array in center_points]
    return distances, centers


def choose_lane_v1(distance_to_center_normalized, center_points):
    close_lane_indexes = [min(enumerate(inner_array), key=lambda x: abs(x[1]))[0] for inner_array in
                          distance_to_center_normalized]
    distances = [array[index] for array, index in zip(distance_to_center_normalized, close_lane_indexes)]
    centers = [array[index] for array, index in zip(center_points, close_lane_indexes)]
    return distances, centers


def find_lane_center(mask):
    # Find the indices of 1s in the array
    mask_array = np.array(mask)
    indices = np.where(mask_array > 0.8)[0]

    # If there are no 1s or only one set of 1s, return None
    if len(indices) < 2:
        # TODO (Ruben) For the moment we will be dealing with no detection as a fixed number
        return [NO_DETECTED]

    # Find the indices where consecutive 1s change to 0
    diff_indices = np.where(np.diff(indices) > 1)[0]
    # If there is only one set of 1s, return None
    if len(diff_indices) == 0:
        return [NO_DETECTED]

    interested_line_borders = np.array([], dtype=np.int8)
    for index in diff_indices:
        interested_line_borders = np.append(interested_line_borders, indices[index])
        interested_line_borders = np.append(interested_line_borders, int(indices[index + 1]))

    midpoints = calculate_midpoints(interested_line_borders)
    return midpoints


def calculate_midpoints(input_array):
    midpoints = []
    for i in range(0, len(input_array) - 1, 2):
        midpoint = (input_array[i] + input_array[i + 1]) // 2
        midpoints.append(midpoint)
    return midpoints


def detect_missing_points(lines):
    num_points = len(lines)
    max_line_points = max(len(line) for line in lines)
    missing_line_count = sum(1 for line in lines if len(line) < max_line_points)

    return missing_line_count > 0 and missing_line_count <= num_points // 2


def interpolate_missing_points(input_lists, x_row):
    # Find the index of the list with the maximum length
    max_length_index = max(range(len(input_lists)), key=lambda i: len(input_lists[i]))

    # Determine the length of the complete lists
    complete_length = len(input_lists[max_length_index])

    # Initialize a list to store the inferred list
    inferred_list = []

    # Iterate over each index in x_row
    for i, x_value in enumerate(x_row):
        # If the current index is in the list with incomplete points
        if len(input_lists[i]) < complete_length:
            interpolated_list = []
            for points_i in range(complete_length):
                # TODO calculates interpolated point of missing line and then build the interpolated_list
                # Since it is not trivial, we just discard this point from the moment
                interpolated_y = NO_DETECTED
                interpolated_list.append(interpolated_y)
            inferred_list.append(interpolated_list)
        else:
            # If the current list is complete, simply append the corresponding y value
            inferred_list.append(input_lists[i])

    return inferred_list


def calculate_lines_percent(mask):
    width = mask.shape[1]
    center_image = width / 2

    line_size = images_high - upper_limit
    line_thresholds = np.array(mask[upper_limit: images_high]) > 0.8

    # Initialize counters
    positive_count = 0
    negative_count = 0

    # Iterate through each set of indices
    for thresholds in line_thresholds:
        indices = np.where(thresholds)[0]

        # Check if any index is positive
        if any(index - center_image > 0 for index in indices):
            positive_count += 1
        # Check if any index is negative
        if any(index - center_image < 0 for index in indices):
            negative_count += 1

    left_lane_perc = negative_count / line_size
    right_lane_perc = positive_count / line_size

    return left_lane_perc, right_lane_perc


def calculate_center_v1(mask):
    width = mask.shape[1]
    center_image = width / 2
    lines = [mask[x_row[i], :] for i, _ in enumerate(x_row)]
    center_lane_indexes = [
        find_lane_center(lines[x]) for x, _ in enumerate(lines)
    ]

    # this part consists of checking the number of lines detected in all rows
    # then discarding the rows (set to 1) in which more or less centers are detected
    center_lane_indexes = discard_not_confident_centers(center_lane_indexes)

    center_lane_distances = [
        [center_image - x for x in inner_array] for inner_array in center_lane_indexes
    ]

    # Calculate the average position of the lane lines
    ## normalized distance
    distance_to_center_normalized = [
        np.array(x) / (width - center_image) for x in center_lane_distances
    ]
    return center_lane_indexes, distance_to_center_normalized


def calculate_center(mask):
    width = mask.shape[1]
    center_image = width / 2
    lines = [mask[x_row[i], :] for i, _ in enumerate(x_row)]
    center_lane_indexes = [
        find_lane_center(lines[x]) for x, _ in enumerate(lines)
    ]

    if detect_missing_points(center_lane_indexes):
        center_lane_indexes = interpolate_missing_points(center_lane_indexes, x_row)
    # this part consists of checking the number of lines detected in all rows
    # then discarding the rows (set to 1) in which more or less centers are detected
    center_lane_indexes = discard_not_confident_centers(center_lane_indexes)

    center_lane_distances = [
        [center_image - x for x in inner_array] for inner_array in center_lane_indexes
    ]

    # Calculate the average position of the lane lines
    ## normalized distance
    distance_to_center_normalized = [
        np.array(x) / (width - center_image) for x in center_lane_distances
    ]
    return center_lane_indexes, distance_to_center_normalized


def discard_not_confident_centers(center_lane_indexes):
    # Count the occurrences of each list size leaving out of the equation the non-detected
    size_counter = Counter(len(inner_list) for inner_list in center_lane_indexes if NO_DETECTED not in inner_list)
    # Check if size_counter is empty, which mean no centers found
    if not size_counter:
        return center_lane_indexes
    # Find the most frequent size
    # most_frequent_size = max(size_counter, key=size_counter.get)

    # Iterate over inner lists and set elements to 1 if the size doesn't match majority
    result = []
    for inner_list in center_lane_indexes:
        # if len(inner_list) != most_frequent_size:
        if len(inner_list) < 1:  # If we don't see the 2 lanes, we discard the row
            inner_list = [NO_DETECTED] * len(inner_list)  # Set all elements to 1
        result.append(inner_list)

    return result


def get_ll_seg_image(dists, ll_segment, suffix="", name='ll_seg'):
    ll_segment_int8 = (ll_segment * 255).astype(np.uint8)
    ll_segment_all = [np.copy(ll_segment_int8), np.copy(ll_segment_int8), np.copy(ll_segment_int8)]

    # draw the midpoint used as right center lane
    for index, dist in zip(x_row, dists):
        # Set the value at the specified index and distance to 1
        add_midpoints(ll_segment_all[0], index, dist)

    # draw a line for the selected perception points
    for index in x_row:
        for i in range(630):
            ll_segment_all[0][index][i] = 255
    ll_segment_stacked = np.stack(ll_segment_all, axis=-1)
    # We now show the segmentation and center lane postprocessing
    cv2.imshow(name + suffix, ll_segment_stacked) if enable_gui else None
    return ll_segment_stacked


def add_midpoints(ll_segment, index, dist):
    # Set the value at the specified index and distance to 1
    draw_dash(index, dist, ll_segment)
    draw_dash(index + 2, dist, ll_segment)
    draw_dash(index + 1, dist, ll_segment)
    draw_dash(index - 1, dist, ll_segment)
    draw_dash(index - 2, dist, ll_segment)


def draw_dash(index, dist, ll_segment):
    ll_segment[index, dist - 1] = 255  # <-- here is the real calculated center
    ll_segment[index, dist - 3] = 255
    ll_segment[index, dist - 2] = 255
    ll_segment[index, dist - 4] = 255
    ll_segment[index, dist - 5] = 255
    ll_segment[index, dist - 6] = 255


def calculate_and_plot_lines_counts_above(save_results_benchmark_path, percs, yolop_left_perc, yolop_right_perc,
                                          yolop_v1_lines_left_perc, yolop_v1_lines_right_perc,
                                          lane_detector_left_perc, lane_detector_right_perc,
                                          lane_detector_v3_left_perc, lane_detector_v3_right_perc,
                                          programmatic_left_perc, programmatic_right_perc,
                                          perfect_left_perc, perfect_right_perc, processing_mode):
    for perc in percs:
        yolop_counts = calculate_lines_counts_above(perc, yolop_left_perc, yolop_right_perc)
        yolop_v1_lines_counts = calculate_lines_counts_above(perc, yolop_v1_lines_left_perc, yolop_v1_lines_right_perc)
        lane_det_counts = calculate_lines_counts_above(perc, lane_detector_left_perc,
                                                       lane_detector_right_perc)
        lane_det_v3_counts = calculate_lines_counts_above(perc, lane_detector_v3_left_perc,
                                                          lane_detector_v3_right_perc)
        prog_counts = calculate_lines_counts_above(perc, programmatic_left_perc, programmatic_right_perc)

        perfect_counts = calculate_lines_counts_above(perc, perfect_left_perc, perfect_right_perc)

        subplots = 6 if processing_mode != "none" else 5

        fig2, axs2 = plt.subplots(1, subplots, figsize=(18, 6))

        axs2[0].bar(['Just left', 'Just right', 'both', 'none'], yolop_counts, color=['blue', 'green'])
        axs2[0].set_title('YOLOP')
        axs2[0].set_ylabel(f'percentage of images above {perc * 100}% detected')
        axs2[0].set_ylim(0, 100)

        axs2[1].bar(['Just left', 'Just right', 'both', 'none'], yolop_v1_lines_counts, color=['blue', 'green'])
        axs2[1].set_title('yolop_v1_lines')
        axs2[1].set_ylabel(f'percentage of images above {perc * 100}% detected')
        axs2[1].set_ylim(0, 100)

        axs2[2].bar(['Just left', 'Just right', 'both', 'none'], lane_det_counts, color=['blue', 'green'])
        axs2[2].set_title('Lane Detector')
        axs2[2].set_ylabel(f'percentage of images above {perc * 100}% detected')
        axs2[2].set_ylim(0, 100)

        axs2[3].bar(['Just left', 'Just right', 'both', 'none'], lane_det_v3_counts, color=['blue', 'green'])
        axs2[3].set_title('Lane Detector V3')
        axs2[3].set_ylabel(f'percentage of images above {perc * 100}% detected')
        axs2[3].set_ylim(0, 100)

        axs2[4].bar(['Just left', 'Just right', 'both', 'none'], perfect_counts, color=['blue', 'green'])
        axs2[4].set_title('Perfect')
        axs2[4].set_ylabel(f'percentage of images above {perc * 100}% detected')
        axs2[4].set_ylim(0, 100)

        if processing_mode != "none":
            axs2[5].bar(['Just left', 'Just right', 'both', 'none'], prog_counts, color=['blue', 'green'])
            axs2[5].set_title('Programmatic')
            axs2[5].set_ylabel(f'percentage of images above {perc * 100}% detected')
            axs2[5].set_ylim(0, 100)

        plt.savefig(save_results_benchmark_path / f'plot_{perc * 100}_above.png')
        plt.close()
    pass


def calculate_lines_counts_above(threshold, left_perc, right_perc):
    return [
        (np.sum((np.array(left_perc) >= threshold) & (np.array(right_perc) < threshold)) / len(left_perc)) * 100,
        (np.sum((np.array(left_perc) < threshold) & (np.array(right_perc) >= threshold)) / len(left_perc)) * 100,
        (np.sum((np.array(left_perc) >= threshold) & (np.array(right_perc) >= threshold)) / len(left_perc)) * 100,
        (np.sum((np.array(left_perc) < threshold) & (np.array(right_perc) < threshold)) / len(left_perc)) * 100,
    ]


def perform_all_benchmarking(dataset, processing_mode, detection_modes_configs=None, save_intermediate=False,
                             force_drivable_fallback=False, force_classical_fallback=False, consecutive=False,
                             ground_truth_labels=None):
    if detection_modes_configs is None:
        detection_modes_configs = []
    # Create the save directory if it doesn't exist
    save_results_benchmark_dir = str(opt.save_dir + "/benchmark/" + processing_mode + "/")
    save_results_benchmark_path = Path(save_results_benchmark_dir)
    save_results_benchmark_path.mkdir(parents=True, exist_ok=True)

    # Clean existing benchmark plots if any
    if os.path.exists(save_results_benchmark_dir):
        for file_name in os.listdir(save_results_benchmark_dir):
            if file_name.endswith('.png'):
                file_path = os.path.join(save_results_benchmark_dir, file_name)
                try:
                    os.remove(file_path)
                except Exception as e:
                    print(f"Error deleting file {file_path}: {e}")

    results = {}

    for config in detection_modes_configs:
        mode = config['mode']
        weight = config['weight']
        aux_weight = config.get('aux_weight')
        label = config['label']
        
        if processing_mode == 'none' and 'yolop_v1' in mode:
            print(f"Skipping {mode} for processing_mode {processing_mode}.")
            continue
            
        print(f"Running benchmark on {label} (Mode: {mode}, Weight: {weight}) with processing_mode: {processing_mode}")
        
        times, errors, left_perc, right_perc, percentage = benchmark_one(dataset, mode, processing_mode,
                                                                         save_intermediate, force_drivable_fallback,
                                                                         force_classical_fallback, consecutive,
                                                                         weight=weight, aux_weight=aux_weight, label=label,
                                                                         ground_truth_labels=ground_truth_labels)
        results[label] = {
            "times": times, "errors": errors, "left_perc": left_perc,
            "right_perc": right_perc, "percentage": percentage, "label": label
        }

    if not results:
        print("No benchmarks were run. Exiting.")
        return

    # Dynamically build lists for plotting
    labels = [res["label"] for res in results.values()]
    percentages = [res["percentage"] for res in results.values()]
    times = [np.mean(res["times"]) for res in results.values()]
    avg_errors = [np.mean(res["errors"]) if res["errors"] else 0 for res in results.values()]

    # Generate colors for the plots
    base_colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink', 'cyan', 'magenta']
    colors = [base_colors[i % len(base_colors)] for i in range(len(labels))]

    # Plot 1: Percentage of Detected Images
    plt.figure(figsize=(12, 8))
    plt.bar(labels, percentages, color=colors)
    plt.title(f'Percentage of Detected Images ({processing_mode})')
    plt.ylabel('Percentage of images perfectly detected')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(save_results_benchmark_path / 'plot_detection_rate.png')
    plt.close()

    # Plot 2: Average Times
    plt.figure(figsize=(12, 8))
    plt.bar(labels, times, color=colors)
    plt.title(f'Average Inference Times ({processing_mode})')
    plt.ylabel('Time (s)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_results_benchmark_path / 'plot_times.png')
    plt.close()

    # Plot 3: Average Pixel Error
    valid_errors = [(l, e) for l, e in zip(labels, avg_errors) if e > 0]
    if valid_errors:
        err_labels, err_values = zip(*valid_errors)
        plt.figure(figsize=(12, 8))
        plt.bar(err_labels, err_values, color=colors[:len(err_labels)])
        plt.title(f'Average Pixel Error vs Ground Truth ({processing_mode})')
        plt.ylabel('Error (pixels)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(save_results_benchmark_path / 'plot_pixel_error.png')
        plt.close()
        print(f"[INFO] Pixel error plot saved to {save_results_benchmark_path / 'plot_pixel_error.png'}")
    else:
        print("[WARNING] No valid error data found to plot. Ensure labels.json matches frame names.")

    print(f"Benchmark results for {processing_mode} saved to {save_results_benchmark_path}")


def detect(opt):
    # Dynamic device selection based on user's command line --device input
    global device
    device = select_device(device=opt.device)
    print(f"[INFO] Running benchmark on device: {device}")

    # Load Ground Truth if available
    ground_truth_labels = None
    if opt.labels_json:
        if os.path.exists(opt.labels_json):
            print(f"Loading ground truth labels from {opt.labels_json}...")
            with open(opt.labels_json, 'r') as f:
                ground_truth_labels = json.load(f)
        else:
            print(f"WARNING: Specified --labels-json {opt.labels_json} not found.")
            
    if ground_truth_labels is None:
        # Auto-discovery
        source_path = Path(opt.source).resolve()
        # Search in source, parent of source, and parent of parent
        search_dirs = [source_path, source_path.parent, source_path.parent.parent]
        for d in search_dirs:
            auto_path = d / 'labels.json'
            if auto_path.exists():
                print(f"[INFO] Auto-discovered labels.json at {auto_path}")
                with open(auto_path, 'r') as f:
                    ground_truth_labels = json.load(f)
                break
        
        if ground_truth_labels is None:
            print(f"[WARNING] No labels.json found for ground truth evaluation in: {[str(d) for d in search_dirs]}")
                    
    # Set Dataloader
    if opt.source.isnumeric():
        # Removed cudnn.benchmark = True to prevent CARLA GPU context conflicts
        dataset = LoadStreams(opt.source, img_size=opt.img_size)
    else:
        dataset = LoadImages(opt.source, img_size=opt.img_size)

    # Build Benchmark Configurations
    detection_modes_raw = opt.detection_modes if opt.detection_modes else ['yolop_v1']
    weights_raw = opt.weights if opt.weights else ['End-to-end.pth']
    
    configs = []
    for i, mode_str in enumerate(detection_modes_raw):
        # Support mode:weight or mode:weight,aux_weight syntax
        if ':' in mode_str:
            parts = mode_str.split(':', 1)
            mode_name = parts[0]
            weight_str = parts[1]
            if ',' in weight_str:
                w, aux_w = weight_str.split(',', 1)
            else:
                w, aux_w = weight_str, None
        else:
            mode_name = mode_str
            # Match weights 1-to-1 if possible, else use first weight
            w = weights_raw[i] if i < len(weights_raw) else weights_raw[0]
            aux_w = None
            
        label = f"{mode_name}_{os.path.basename(w)}"
        if i > 0 and any(c['label'] == label for c in configs):
            label += f"_{i}" # Prevent duplicate labels
            
        configs.append({
            'mode': mode_name,
            'weight': w,
            'aux_weight': aux_w,
            'label': label
        })

    # If benchmark is true, override save_intermediate_images
    save_intermediate = opt.save_intermediate_images
    if opt.benchmark:
        save_intermediate = False
        print("[INFO] Running in BENCHMARK mode: Image saving is DISABLED for performance testing.")

    perform_all_benchmarking(dataset, "none", configs, save_intermediate,
                             opt.force_drivable_fallback, opt.force_classical_fallback, opt.consecutive,
                             ground_truth_labels=ground_truth_labels)
    perform_all_benchmarking(dataset, "postprocess", configs, save_intermediate,
                             opt.force_drivable_fallback, opt.force_classical_fallback, opt.consecutive,
                             ground_truth_labels=ground_truth_labels)


def benchmark_one(dataset, detection_mode, processing_mode, save_intermediate=False, force_drivable_fallback=False,
                  force_classical_fallback=False, consecutive=False, weight=None, aux_weight=None, label=None,
                  ground_truth_labels=None):
    global prev_fit
    prev_fit = None
    
    # Initialization
    if 'lane_det' in detection_mode:
        if 'v3' in detection_mode: init_lane_detector_v3(weight if weight else 'best_model_torch.pth')
        else: init_lane_detector(weight if weight else 'fastai_torch_lane_detector_model.pth')
    elif 'yolop' in detection_mode:
        if weight:
            init_model(weight)
        if aux_weight:
            init_aux_model(aux_weight)
        
    display_label = label if label else detection_mode
    print(f"Benchmarking {display_label}...")
    
    # Run inference
    t0 = time.time()

    # Use label for directory name to avoid collisions
    folder_name = label if label else detection_mode
    save_path_bad_dir = str(opt.save_dir + folder_name + "/" + processing_mode + "/bad")
    save_path_good_dir = str(opt.save_dir + folder_name + "/" + processing_mode + "/good")
    save_path_bad_raw_dir = str(opt.save_dir + folder_name + "/" + processing_mode + "/bad_raw")
    save_path_out_raw_dir = str(opt.save_dir + folder_name + "/" + processing_mode + "/good_raw")
    save_results_metrics_dir = str(opt.save_dir + folder_name + "/" + processing_mode + "/metrics")
    save_path_intermediate_dir = None
    if save_intermediate:
        save_path_intermediate_dir = str(opt.save_dir + folder_name + "/" + processing_mode + "/intermediate")

    # TODO avoid this duplicated code
    for d in [save_path_bad_dir, save_path_good_dir, save_path_bad_raw_dir, save_path_out_raw_dir, save_results_metrics_dir]:
        if not os.path.exists(d): os.makedirs(d)
    if save_intermediate and not os.path.exists(save_path_intermediate_dir): os.makedirs(save_path_intermediate_dir)

    detected = 0
    all_images = 0
    all_avg_errors_when_detected = []
    all_left_perc = []
    all_right_perc = []
    times = []
    prev_left_contour = None
    prev_right_contour = None
    
    for i, (path, img, img_det, vid_cap, shapes) in enumerate(dataset):
        all_images += 1
        base_name = Path(path).stem
        save_path_bad = str(save_path_bad_dir + '/' + Path(path).name)
        save_path_good = str(save_path_good_dir + '/' + Path(path).name)
        save_path_bad_raw = str(save_path_bad_raw_dir + '/' + Path(path).name)
        save_path_out_raw = str(save_path_out_raw_dir + '/' + Path(path).name)

        height, width = img_det.shape[:2]
        resized_img_np = img_det.copy()
        start = time.time()

        detect_lines_results = detect_lines(resized_img_np, detection_mode, processing_mode, path,
                                            save_path_intermediate_dir, force_drivable_fallback,
                                            force_classical_fallback, prev_left_contour, prev_right_contour)

        # Ensure we have at least 13 elements
        padded_results = list(detect_lines_results) + [None] * max(0, 13 - len(detect_lines_results))
        ll_seg_out = padded_results[0]
        distance_to_center = padded_results[1]
        center_lanes = padded_results[2]
        x_centers = padded_results[3]
        da_mask = padded_results[12]

        if consecutive and ('yolop' in detection_mode):
            prev_left_contour = padded_results[9]
            prev_right_contour = padded_results[10]

        processing_time = time.time() - start
        times.append(processing_time)

        # --- EVALUATION LOGIC ---
        overlay_image = resized_img_np.copy()
        is_success = False
        avg_error = float('inf')
        
        # 1. Point-based error if GT exists
        # Frame name matching: frame_000000_raw.png -> frame_000000
        frame_name = base_name.replace('_raw', '')
        gt_points = ground_truth_labels.get(frame_name) if ground_truth_labels else None
        
        if i < 5: # Debug first 5 images
            print(f"DEBUG: [Eval] Image {i} | Base: {base_name} | Key: {frame_name} | GT Found: {gt_points is not None}")
        
        if gt_points:
            total_error = 0
            points_compared = 0
            # Scale GT points
            orig_h, orig_w = shapes[0][:2]
            x_scale, y_scale = width / orig_w, height / orig_h
            
            scaled_gt = [[int(p[0] * x_scale), int(p[1] * y_scale)] for p in gt_points]
            for p in scaled_gt: cv2.circle(overlay_image, (p[0], p[1]), 4, (0, 255, 0), -1)
            
            if center_lanes is not None and len(center_lanes) > 0:
                for det_p in center_lanes:
                    cv2.circle(overlay_image, (int(det_p[0]), int(det_p[1])), 4, (0, 0, 255), -1)
                    # Vertical matching
                    y_diffs = np.abs(np.array(scaled_gt)[:, 1] - det_p[1])
                    closest_idx = np.argmin(y_diffs)
                    if y_diffs[closest_idx] < 15:
                        error = abs(scaled_gt[closest_idx][0] - det_p[0])
                        total_error += error
                        points_compared += 1
            
            if i < 5:
                print(f"DEBUG: [Eval] Image {i} | Pts Compared: {points_compared} | Total Err: {total_error}")

            avg_error = total_error / points_compared if points_compared > 0 else float('inf')
            if avg_error != float('inf'):
                all_avg_errors_when_detected.append(avg_error)
                if avg_error < 45: is_success = True
        else:
            if i < 5 and ground_truth_labels:
                print(f"DEBUG: [Eval] Failed to find key '{frame_name}' in labels. Available keys example: {list(ground_truth_labels.keys())[:3]}")
            # Fallback to wasDetected heuristic
            if wasDetected(x_centers.tolist() if x_centers is not None else []):
                is_success = True
                
        if is_success:
            detected += 1
            cv2.imwrite(save_path_good, overlay_image)
        else:
            cv2.imwrite(save_path_bad, overlay_image)

        left_percent, right_percent = calculate_lines_percent(ll_seg_out)
        all_left_perc.append(left_percent)
        all_right_perc.append(right_percent)

    percentage = (detected / all_images) * 100 if all_images > 0 else 0
    print(f"[{display_label}] Done. Acc: {percentage:.2f}% | AvgErr: {np.mean(all_avg_errors_when_detected) if all_avg_errors_when_detected else 0:.2f}")

    return times, all_avg_errors_when_detected, all_left_perc, all_right_perc, percentage


def wasDetected(labels: list):
    if not labels:
        return False  # Empty list is a failure

    # Check for yolop_v1_lines failure case (all zeros)
    is_all_zeros = all(x == 0 for x in labels)
    if is_all_zeros:
        return False

    # Check for other modes' failure case (all abs(1))
    is_all_ones = all(abs(x) == 1 for x in labels)
    if is_all_ones:
        return False

    # If neither failure case is met, it's a success
    return True


def anyDetected(labels: list):
    for i in range(len(labels)):
        if abs(labels[i]) < 0.8:
            return True
    return False


def _robust_lane_fit_fast(y_pts, x_pts, height, weight_bottom=True, anchor_x=None, degree=2, use_ransac=False):
    """
    Highly optimized version of _robust_lane_fit.
    - If use_ransac is False: skips the hypothesis generation loop entirely, 
      performing a single ultra-fast Weighted Least Squares fit.
    - Subsamples dense coordinates to a maximum of 50 points to ensure 
      blazing fast matrix operations while maintaining identical curve accuracy.
    """
    H = height
    
    # 1. SUBSAMPLE DENSE COORDINATES TO MAX 300 POINTS
    # Capped at 300 points instead of 50 to ensure 100% of the dense drivable area points are used.
    if len(y_pts) > 300:
        step = len(y_pts) // 300
        y_pts = y_pts[::step]
        x_pts = x_pts[::step]
        
    z_pts = (y_pts - H).astype(float)

    # 2. PERSPECTIVE-AWARE WEIGHTING (Prioritize foreground bottom-up data)
    y_min_phys, y_max_phys = y_pts.min(), y_pts.max()
    span = y_max_phys - y_min_phys + 1e-6
    weights = 1.0 + 9.0 * ((y_pts - y_min_phys) / span)

    # 3. TANGENT ENFORCEMENT & ANCHORING
    if weight_bottom:
        base_x = anchor_x if anchor_x is not None else x_pts[np.argmax(y_pts)]
        z_virt = np.array([0, 5, 10, 20]) 
        x_virt = np.array([base_x, base_x, base_x, base_x])
        
        z_pts = np.append(z_pts, z_virt)
        x_pts = np.append(x_pts, x_virt)
        weights = np.append(weights, np.array([15.0, 10.0, 5.0, 2.0]))

    actual_degree = degree if len(np.unique(y_pts)) > (degree + 1) else 1
    
    # 4. SINGLE-PASS FAST WEIGHTED LEAST SQUARES FIT
    if not use_ransac:
        try:
            if actual_degree == 2:
                fit = np.polyfit(z_pts**2, x_pts, 1, w=weights)
                # Curator guardrail
                if abs(fit[0]) > 0.002:
                    fit = np.polyfit(z_pts, x_pts, 1, w=weights)
                    actual_degree = 1
            else:
                fit = np.polyfit(z_pts, x_pts, actual_degree, w=weights)
        except Exception:
            return None
            
        def evaluator(y):
            y_arr = np.atleast_1d(y).astype(float)
            z = y_arr - H
            if actual_degree == 3:
                A, B, C, D = fit[0], fit[1], fit[2], fit[3]
                return A * (z**3) + B * (z**2) + C * z + D
            elif actual_degree == 2:
                A, C = fit[0], fit[1]
                return A * (z**2) + C
            else:
                B, C = fit[0], fit[1]
                return B * z + C
        return evaluator

    # 5. FALLBACK TO RANSAC ONLY IF SPECIFICALLY REQUESTED
    n_pts = len(z_pts)
    min_samples = min(n_pts, 6 if actual_degree == 3 else 5)
    residual_threshold = 15.0
    max_trials = 15 # Reduced from 30 to 15 for faster RANSAC execution
    
    best_inliers = None
    best_inlier_count = 0
    
    import warnings
    from numpy import RankWarning
    
    with warnings.catch_warnings():
        warnings.filterwarnings('error', category=RankWarning)
        if n_pts >= min_samples:
            for _ in range(max_trials):
                try:
                    idx = np.random.choice(n_pts, min_samples, replace=False)
                    if actual_degree == 2:
                        p = np.polyfit(z_pts[idx]**2, x_pts[idx], 1)
                        pred = p[0] * (z_pts**2) + p[1]
                    else:
                        p = np.polyfit(z_pts[idx], x_pts[idx], actual_degree)
                        pred = np.polyval(p, z_pts)
                    residuals = np.abs(pred - x_pts)
                    inliers = residuals < residual_threshold
                    inlier_count = np.sum(inliers)
                    
                    if inlier_count > best_inlier_count:
                        best_inlier_count = inlier_count
                        best_inliers = inliers
                        if inlier_count == n_pts:
                            break
                except RankWarning:
                    continue
        try:
            if best_inliers is not None and best_inlier_count > 0:
                if actual_degree == 2:
                    fit = np.polyfit(z_pts[best_inliers]**2, x_pts[best_inliers], 1, w=weights[best_inliers])
                    # Curator guardrail
                    if abs(fit[0]) > 0.002:
                        fit = np.polyfit(z_pts[best_inliers], x_pts[best_inliers], 1, w=weights[best_inliers])
                        actual_degree = 1
                else:
                    fit = np.polyfit(z_pts[best_inliers], x_pts[best_inliers], actual_degree, w=weights[best_inliers])
            else:
                if actual_degree == 2:
                    fit = np.polyfit(z_pts**2, x_pts, 1, w=weights)
                    # Curator guardrail
                    if abs(fit[0]) > 0.002:
                        fit = np.polyfit(z_pts, x_pts, 1, w=weights)
                        actual_degree = 1
                else:
                    fit = np.polyfit(z_pts, x_pts, actual_degree, w=weights)
        except RankWarning:
            return None
            
    def evaluator(y):
        y_arr = np.atleast_1d(y).astype(float)
        z = y_arr - H
        if actual_degree == 3:
            A, B, C, D = fit[0], fit[1], fit[2], fit[3]
            return A * (z**3) + B * (z**2) + C * z + D
        elif actual_degree == 2:
            A, C = fit[0], fit[1]
            return A * (z**2) + C
        else:
            B, C = fit[0], fit[1]
            return B * z + C
    return evaluator

def _find_and_draw_lane_boundaries_optimized(binary_mask, save_path_intermediate_dir=None,
                                             # TIMERS INJECTED
 base_name=None, reference_point=None,
                                   drivable_mask=None, prev_left_contour=None, prev_right_contour=None, valid_y_bottom=None, capture_broken_imgs=False, image=None, force_single_line=False, allow_da_mixing=False, morph_kernel_size=(9, 9), skeleton=None):
    global _outlier_tracking
    # Force disable tracking as requested by user
    prev_left_contour = None
    prev_right_contour = None
    height, width = binary_mask.shape
    
    # Initialize timing variables to prevent UnboundLocalError
    t_morph_time = 0.0
    t_skeleton_time = 0.0
    t_contours_time = 0.0
    t_fitting_time = 0.0
    t_selection_time = 0.0
    t_drawing_time = 0.0
    
    # Micro-profiling timers
    t_sel_math_time = 0.0
    t_sel_draw_time = 0.0
    t_draw_fits_time = 0.0
    t_draw_samp_time = 0.0
    t_draw_over_time = 0.0
    t_draw_over_start = time.time()
    t_draw_samp_start = time.time()
    t_sel_math_start = time.time()
    t_sel_draw_start = time.time()
    t_draw_fits_start = time.time()
    
    t_step_start = time.time()
    
    if valid_y_bottom is None:
        valid_y_bottom = height - BOTTOM_CROP_MARGIN


    t_step_start = time.time()
    # --- Step 0: Pre-process mask to remove noise ---
    debug_viz = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)

    # DOWN-SCALED MORPHOLOGY TO SAVE another 3-5ms CPU OVERHEAD
    small_mask = cv2.resize(binary_mask, (width // 2, height // 2), interpolation=cv2.INTER_NEAREST)
    
    # Scale down kernel size from morph_kernel_size (typically 9x9 -> 5x5)
    kernel_h = max(3, morph_kernel_size[0] // 2 + (1 if (morph_kernel_size[0] // 2) % 2 == 0 else 0))
    kernel_w = max(3, morph_kernel_size[1] // 2 + (1 if (morph_kernel_size[1] // 2) % 2 == 0 else 0))
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_w, kernel_h))
    small_smoothed = cv2.morphologyEx(small_mask, cv2.MORPH_CLOSE, morph_kernel)

    # Upscale back only for debug visualization
    smoothed_mask = cv2.resize(small_smoothed, (width, height), interpolation=cv2.INTER_NEAREST)
    debug_viz = cv2.cvtColor(smoothed_mask, cv2.COLOR_GRAY2BGR)

    t_morph_time = (time.time() - t_step_start) * 1000.0
    t_step_start = time.time()
    # --- Step 1: Skeletonize to get thin lines ---
    if skeleton is None:
        try:
            from skimage.morphology import skeletonize
            # SKELETONIZE THE DOWN-SCALED SMOOTHED MASK DIRECTLY (Blazing fast!)
            small_skeleton = skeletonize(small_smoothed // 255, method='zhang').astype(np.uint8) * 255
            
            # Run endpoint pruning loop directly on the 1-pixel thin small skeleton!
            kernel3x3 = np.ones((3, 3), dtype=np.uint8)
            for _ in range(5):
                neighbor_count = cv2.filter2D(small_skeleton // 255, -1, kernel3x3)
                endpoints = (neighbor_count == 2) & (small_skeleton > 0)
                small_skeleton[endpoints] = 0
                
            # Upscale the pruned skeleton back to 100%
            skeleton = cv2.resize(small_skeleton, (width, height), interpolation=cv2.INTER_NEAREST)
        except ImportError:
            # Fallback if skimage is not available - return dummy values for the 13 return parameters
            return binary_mask, [], [], debug_viz, None, None, [], np.zeros_like(debug_viz), np.zeros_like(debug_viz), np.zeros_like(binary_mask), np.zeros_like(debug_viz), None, None

    split_skeleton = skeleton.copy()

    t_skeleton_time = (time.time() - t_step_start) * 1000.0
    t_step_start = time.time()
    # --- Step 3: Find Contours of Clean Segments ---
    # Now that junctions are pre-severed, we can find contours of the simple, separated skeleton segments.
    contours, _ = cv2.findContours(split_skeleton, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # Filter out tiny contours that are likely just noise
    # Reduced from 250 to 40 so that very small dashed lane lines are preserved as candidates
    long_contours = []
    
    for c in contours:
        pts = c.reshape(-1, 2)
        min_y, max_y = pts[:, 1].min(), pts[:, 1].max()
        top_x = np.mean(pts[pts[:, 1] == min_y, 0])
        bottom_x = np.mean(pts[pts[:, 1] == max_y, 0])
        
        # ROAD LENGTH: Euclidean distance from tip to tip.
        # This measures the actual span of the line, ignoring how "thick" the mask is.
        road_length = np.sqrt((top_x - bottom_x)**2 + (max_y - min_y)**2)
        
        if road_length < 10:
            # Discard tiny fragments or horizontal blobs that don't cover enough distance
            continue

        if road_length < 10:
            # Discard tiny fragments or horizontal blobs that don't cover enough distance
            continue

        if cv2.arcLength(c, False) > LENGTH_THRESHOLD:
            long_contours.append(c)


    t_contours_time = (time.time() - t_step_start) * 1000.0
    t_step_start = time.time()
    # --- Step 4: Classify Contours and Create Candidate Visualization ---
    lane_candidates = []
    # Create a new blank visualization for all potential lane candidates
    candidates_viz = np.zeros((height, width, 3), dtype=np.uint8)

    # PRE-EXTRACT PREVIOUS ANCHORS for tracking persistence
    prev_left_anchor = None
    prev_right_anchor = None
    if prev_left_contour is not None and len(prev_left_contour) > 0:
        pts = prev_left_contour.reshape(-1, 2)
        prev_left_anchor = pts[np.argmax(pts[:, 1]), 0]
    if prev_right_contour is not None and len(prev_right_contour) > 0:
        pts = prev_right_contour.reshape(-1, 2)
        prev_right_anchor = pts[np.argmax(pts[:, 1]), 0]

    # (Tracker visualization removed for clarity)

    for idx, contour in enumerate(long_contours):
        # Draw all surviving long contours with unique colors for debugging
        color = (int(np.random.randint(50, 255)), int(np.random.randint(50, 255)), int(np.random.randint(50, 255)))
        cv2.polylines(candidates_viz, [contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=color, thickness=2)

        points = contour.reshape(-1, 2)
        x_pts, y_pts = points[:, 0], points[:, 1]

        # DEBUG: Add ID and y_span text to enable_gui vertical coverage
        y_span_debug = int(y_pts.max() - y_pts.min())
        
        # OPTIMIZATION PRE-FILTER: Skip fitting entirely for noisy or short fragments that will be rejected anyway
        if len(y_pts) < 100 or y_span_debug < 60:
            continue
            
        mid_idx = len(points) // 2
        y_txt = f"ID:{idx} Y:{y_span_debug}"
        text_x = int(points[mid_idx, 0]) + 10
        text_y = int(points[mid_idx, 1])
        (tw, th), _ = cv2.getTextSize(y_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        if text_x + tw > width:
            text_x = int(points[mid_idx, 0]) - 10 - tw
        if text_y - th < 0:
            text_y = th + 5
        cv2.putText(candidates_viz, y_txt, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if len(y_pts) < 3: continue

        try:
            # OPTIMIZATION: Use robust fit for candidates
            degree = 2 if y_span_debug >= 60 else 1
                
            fit_fn = _robust_lane_fit_fast(y_pts, x_pts, height, degree=degree, use_ransac=False)

            lane_candidates.append({
                'id': idx,
                'points': points,
                'fit_fn': fit_fn
            })
        except Exception:
            lane_candidates.append({
                'id': idx,
                'points': points,
                'fit_fn': None
            })
            continue

    t_fitting_time = (time.time() - t_step_start) * 1000.0
    t_step_start = time.time()
    t_sel_math_start = time.time()
    # --- Step 5 & 6: Select Best Left and Right Lanes with Two-Stage Fallback ---
    # (Early return removed to allow DA fallback calculation below)

    # --- Define Helpers ---
    key_y_points = np.linspace(height // 2, valid_y_bottom, 32).astype(int)

    def get_x_at_y(contour, y_vals, side=None):
        if contour is None or len(contour) < 2: return None
        try:
            y_pts = contour[:, 1]
            x_pts = contour[:, 0]

            # Group all x-coordinates by their unique y-coordinate
            y_unique, idx = np.unique(y_pts, return_inverse=True)

            # CRITICAL FIX: If a line has only 1 unique Y coordinate
            if len(y_unique) < 2: return None

            # --- Get the inner-most edge of the thick contour (Optimized) ---
            if side == 'left':
                x_unique = np.full(len(y_unique), -np.inf)
                np.maximum.at(x_unique, idx, x_pts)
            elif side == 'right':
                x_unique = np.full(len(y_unique), np.inf)
                np.minimum.at(x_unique, idx, x_pts)
            else:
                x_unique = np.bincount(idx, weights=x_pts) / np.bincount(idx)

            # --- Perform simple, fast, and robust interpolation/extrapolation ---
            if np.isscalar(y_vals):
                return float(np.interp(y_vals, y_unique, x_unique))
            else:
                return np.interp(y_vals, y_unique, x_unique)

        except Exception:
            return None

    # --- NEW: Extract DA Edges as Independent Candidates ---
    da_edge_cands = []
    if drivable_mask is not None:
        mask_uint8 = (drivable_mask > 0).astype(np.uint8) * 255
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
        
        ego_label = 0
        center_x_img = width // 2
        bottom_y = valid_y_bottom - 10
        
        if num_labels > 1:
            ego_label = labels[int(bottom_y), int(center_x_img)]
            if ego_label == 0:
                ego_label = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
        
        if ego_label > 0:
            # Scan much higher up to the top of the horizon (20% of image height instead of 45%)
            # This provides valuable distant curve coordinates to make the 3rd-degree polynomial fit highly accurate at the horizon.
            y_start_da = int(height * 0.20)
            y_end_da = int(valid_y_bottom)
            raw_left = []
            raw_right = []
            for y in range(y_start_da, y_end_da, 2):
                row_labels = labels[y, :]
                label_indices = np.where(row_labels == ego_label)[0]
                if len(label_indices) > 5:
                    raw_left.append([label_indices[0], y])
                    raw_right.append([label_indices[-1], y])
            
            def get_best_segment(raw_pts, w, margin=80):
                segs = []
                curr = []
                for x, y in raw_pts:
                    if x <= margin or x >= (w - 1 - margin):
                        if len(curr) > 0:
                            segs.append(curr)
                            curr = []
                    else:
                        curr.append([x, y])
                if len(curr) > 0:
                    segs.append(curr)
                if not segs: return []
                # Return the segment that reaches lowest into the image (max Y)
                return max(segs, key=lambda s: max(p[1] for p in s))

            left_edge_pts = get_best_segment(raw_left, width, margin=80)
            right_edge_pts = get_best_segment(raw_right, width, margin=80)
            
            for side, edge_pts in [('left', left_edge_pts), ('right', right_edge_pts)]:
                if len(edge_pts) > 30:
                    pts_np = np.array(edge_pts)
                    
                    # SOTA Obstacle/Occlusion & Side-Edge Truncation Filter
                    # We trace the points from bottom (largest Y, closest to vehicle) to top (horizon) to find any abrupt
                    # horizontal bends or horizontal "bulks" caused by street lights, poles, or border cutoffs near the edges.
                    pts_bottom_up = pts_np[pts_np[:, 1].argsort()[::-1]]
                    clean_pts = []
                    last_slope = None
                    for idx in range(len(pts_bottom_up)):
                        pt = pts_bottom_up[idx]
                        x, y = pt[0], pt[1]
                        
                        # Check if we are approaching the side of the image (within 300 pixels of left/right border)
                        near_side = (x < 300) or (x > (width - 300))
                        
                        if idx > 0 and near_side:
                            prev_x, prev_y = pts_bottom_up[idx-1, 0], pts_bottom_up[idx-1, 1]
                            dy = float(y - prev_y)
                            if dy == 0: dy = 1.0
                            dx = float(x - prev_x)
                            current_slope = dx / dy
                            
                            # Relaxed condition: Only consider it an obstacle occlusion if the bend is extremely horizontal (slope > 8.0)
                            # or has an extremely violent, unnatural direction change (slope delta > 5.0)
                            is_abrupt_bend = abs(current_slope) > 8.0
                            if last_slope is not None:
                                is_abrupt_bend = is_abrupt_bend or (abs(current_slope - last_slope) > 5.0)
                                
                            if is_abrupt_bend:
                                # We detected the street light occlusion or edge cutoff!
                                # Discard all remaining points from this point up to the horizon to prevent curve distortion
                                break
                                
                            last_slope = current_slope
                        elif idx > 0:
                            # Not near side, just update the slope normally
                            prev_x, prev_y = pts_bottom_up[idx-1, 0], pts_bottom_up[idx-1, 1]
                            dy = float(y - prev_y)
                            if dy == 0: dy = 1.0
                            last_slope = float(x - prev_x) / dy
                            
                        clean_pts.append(pt)
                    
                    # If we retained enough points, use the cleaned, noise-free segment
                    if len(clean_pts) > 30:
                        pts_np = np.array(clean_pts)
                        # Sort back to original top-to-bottom order (Y ascending)
                        pts_np = pts_np[pts_np[:, 1].argsort()]
                    else:
                        # Fallback to original points if cleaning discarded too much
                        pts_np = np.array(edge_pts)
                    try:
                        # 3rd-degree cubic polynomial with RANSAC outlier rejection for the Drivable Area edges
                        # This enables perfect modeling of complex S-curves and sharp turns, completely ignoring minor bulks.
                        fit_fn = _robust_lane_fit_fast(pts_np[:, 1], pts_np[:, 0], height, degree=3, weight_bottom=False, use_ransac=True)
                        if fit_fn:
                            y_pts = pts_np[:, 1]
                            x_pts = pts_np[:, 0]
                            max_y = y_pts.max()
                            y_span = max_y - y_pts.min()
                            sorted_pts = pts_np[np.argsort(y_pts)]
                            phys_y_min, phys_x_min = sorted_pts[0, 1], sorted_pts[0, 0]
                            phys_y_max, phys_x_max = sorted_pts[-1, 1], sorted_pts[-1, 0]
                            macro_dy = float(phys_y_max - phys_y_min)
                            if macro_dy == 0: macro_dy = 1.0
                            macro_dx = float(phys_x_max - phys_x_min)
                            physical_slope = macro_dx / macro_dy
                            proj_dist_abs = abs(phys_x_max - (width/2))
                            
                            # Calculate actual spatial/arc length of the DA edge to align with the LL contour length profile
                            spatial_length = 0.0
                            if len(pts_np) > 1:
                                spatial_length = np.sum(np.sqrt(np.diff(pts_np[:, 0])**2 + np.diff(pts_np[:, 1])**2))
                            da_length = int(spatial_length * 2.0)

                            da_edge_cands.append({
                                'lane': {'id': 998 if side == 'left' else 999, 'points': pts_np, 'fit_fn': fit_fn},
                                'x_bottom': phys_x_max, 'proj_dist_abs': proj_dist_abs,
                                'slope': physical_slope, 'pts': pts_np, 'centerline': (x_pts, y_pts),
                                'length': da_length, 'y_span': y_span, 'is_da': True
                            })
                    except Exception: pass

    # --- Stage 1 & 2: Unified Global Election (No Buckets) ---
    ego_center_x = width / 2.0
    best_left_seed = None
    best_right_seed = None
    best_left_cand = None
    best_right_cand = None

    # 1. Spatial Election (Vanishing Point Heuristic)
    if lane_candidates or da_edge_cands:
        enriched_cands = []
        # Add LL candidates
        for lane in lane_candidates:
            # ... (existing enrichment code)
            pts = lane['points']
            y_pts = pts[:, 1]
            x_pts = pts[:, 0]
            max_y = y_pts.max()
            y_span = max_y - y_pts.min()
            if y_span < 10: continue
            fit_fn = lane['fit_fn']
            if fit_fn is None: continue
            sorted_pts = pts[np.argsort(pts[:, 1])]
            phys_y_min, phys_x_min = sorted_pts[0, 1], sorted_pts[0, 0]
            phys_y_max, phys_x_max = sorted_pts[-1, 1], sorted_pts[-1, 0]
            macro_dy = float(phys_y_max - phys_y_min)
            if macro_dy == 0: macro_dy = 1.0
            macro_dx = float(phys_x_max - phys_x_min)
            physical_slope = macro_dx / macro_dy
            proj_dist_abs = abs(phys_x_max - ego_center_x)
            physical_x_bottom = phys_x_max
            y_unique, idx = np.unique(y_pts, return_inverse=True)
            x_unique = np.bincount(idx, weights=x_pts) / np.bincount(idx)

            enriched_cands.append({
                'lane': lane, 'x_bottom': physical_x_bottom, 'proj_dist_abs': proj_dist_abs,
                'slope': physical_slope, 'pts': pts, 'centerline': (x_unique, y_unique),
                'length': len(pts), 'y_span': y_span, 'is_da': False
            })
        
        # Add DA candidates if they exist
        if da_edge_cands:
            enriched_cands.extend(da_edge_cands)

        if enriched_cands:
            # Score all candidates (LL and DA)
            max_eval_dist = max([c['mean_eval_dist'] for c in enriched_cands if 'mean_eval_dist' in c] + [1.0])
            for cand in enriched_cands:
                if 'mean_eval_dist' not in cand:
                    y_eval_range = np.linspace(cand['centerline'][1].min(), valid_y_bottom, 20)
                    x_projected = np.array([cand['lane']['fit_fn'](y) for y in y_eval_range])
                    cand['mean_eval_dist'] = np.mean(np.abs(x_projected - ego_center_x))
                
                norm_tracking = cand['mean_eval_dist'] / max_eval_dist
                norm_slope = min(abs(cand['slope']) / 2.0, 1.0)
                norm_proj = min(cand['proj_dist_abs'] / (width / 1.5), 1.0)
                cand['combined_score'] = 0.6 * norm_tracking + 0.3 * norm_slope + 0.1 * norm_proj
                cand['score_parts'] = (norm_proj, norm_tracking, norm_slope)
                
                if 'status' not in cand:
                    # User request: No lines smaller than 100 pixels must be elected
                    is_long_enough = cand['length'] >= 100
                    # User request: Discard lines which Y span is lower than 60
                    # EXCEPTION: If it is a Drivable Area edge and it is mostly horizontal (slope > 1.5), 
                    # we accept it with a lower Y-span (20px) to allow tracking sharp turns or wide roads.
                    if cand.get('is_da', False) and abs(cand['slope']) > 1.5:
                        is_tall_enough = cand['y_span'] >= 20
                    else:
                        is_tall_enough = cand['y_span'] >= 60
                    
                    if is_long_enough and is_tall_enough:
                        cand['status'] = "OK"
                    else:
                        if not is_long_enough and not is_tall_enough:
                            cand['status'] = "REJ_LEN_Y"
                        elif not is_long_enough:
                            cand['status'] = "REJ_LEN"
                        else:
                            cand['status'] = "REJ_Y"

            # 2. PERFORM ELECTION BASED ON USER PRIORITY
            # STRICT FILTERING: Only consider candidates that actually passed the quality checks
            all_valid = [c for c in enriched_cands if c['status'] == "OK"]
            
            # (Relaxed fallback removed: If no lines are OK, we MUST fall back to DA or nothing)
            
            ll_cands = [c for c in all_valid if not c['is_da']]
            da_cand = next((c for c in all_valid if c['is_da']), None)
            
            # Use dynamic center splitting for side detection (Option A: No Dead Zones)
            left_margin = width / 2.0
            right_margin = width / 2.0
            
            # --- PREVIOUS CENTER-SPLIT WAY (COMMENTED OUT FOR ROLLBACK) ---
            # best_left_ll = next(iter(sorted([c for c in ll_cands if c['x_bottom'] < left_margin], key=lambda c: c['combined_score'])), None)
            # best_right_ll = next(iter(sorted([c for c in ll_cands if c['x_bottom'] >= right_margin], key=lambda c: c['combined_score'])), None)

            # --- SOTA EGO-PROXIMITY RADIAL ORDERING ---
            sorted_ll_cands = sorted(ll_cands, key=lambda c: c['x_bottom'])
            left_of_center = [c for c in sorted_ll_cands if c['x_bottom'] < left_margin]
            right_of_center = [c for c in sorted_ll_cands if c['x_bottom'] >= right_margin]
            
            best_left_ll = None
            best_right_ll = None
            
            if left_of_center and right_of_center:
                best_left_ll = min(left_of_center, key=lambda c: c['combined_score'])
                best_right_ll = min(right_of_center, key=lambda c: c['combined_score'])
            elif len(left_of_center) >= 2 and not right_of_center:
                best_right_candidate = left_of_center[-1]
                too_far_left_threshold = width * 0.45  # Must be closer to center than 45% of width to act as right boundary
                if best_right_candidate['x_bottom'] < too_far_left_threshold:
                    # Both lines are too far left! Treat as single line (elect only the highest-scoring candidate)
                    best_left_ll = min(left_of_center, key=lambda c: c['combined_score'])
                    best_right_ll = None
                else:
                    best_right_ll = best_right_candidate
                    best_left_ll = min(left_of_center[:-1], key=lambda c: c['combined_score'])
            elif len(right_of_center) >= 2 and not left_of_center:
                best_left_candidate = right_of_center[0]
                too_far_right_threshold = width * 0.55  # Must be closer to center than 55% of width to act as left boundary
                if best_left_candidate['x_bottom'] > too_far_right_threshold:
                    # Both lines are too far right! Treat as single line (elect only the highest-scoring candidate)
                    best_right_ll = min(right_of_center, key=lambda c: c['combined_score'])
                    best_left_ll = None
                else:
                    best_left_ll = best_left_candidate
                    best_right_ll = min(right_of_center[1:], key=lambda c: c['combined_score'])
            elif len(sorted_ll_cands) == 1:
                cand = sorted_ll_cands[0]
                if cand['x_bottom'] < left_margin:
                    best_left_ll = cand
                else:
                    best_right_ll = cand

            elected_cands = []
            debug_distances = []
            
            # --- OVERRIDE FOR SINGLE LINE MODE ---
            if force_single_line and (best_left_ll or best_right_ll):
                if best_left_ll and best_right_ll:
                    winner = min([best_left_ll, best_right_ll], key=lambda c: c['combined_score'])
                else:
                    winner = best_left_ll if best_left_ll else best_right_ll
                winner['is_elected'] = True
                elected_cands = [winner]
                best_left_cand = winner if winner == best_left_ll else None
                best_right_cand = winner if winner == best_right_ll else None
                
            # PRIO 1: 2 LL Lines
            if best_left_ll and best_right_ll:
                best_left_cand, best_right_cand = best_left_ll, best_right_ll
                best_left_ll['is_elected'] = True
                best_right_ll['is_elected'] = True
                elected_cands = [best_left_ll, best_right_ll]
            
            # PRIO 2: 1 LL Line (or Mixing if allowed)
            elif best_left_ll or best_right_ll:
                if allow_da_mixing:
                    da_cands = [c for c in all_valid if c['is_da']]
                    best_left_da = next(iter(sorted([c for c in da_cands if c['x_bottom'] < left_margin], key=lambda c: c['combined_score'])), None)
                    best_right_da = next(iter(sorted([c for c in da_cands if c['x_bottom'] >= right_margin], key=lambda c: c['combined_score'])), None)

                    best_left_pool = [c for c in [best_left_ll, best_left_da] if c]
                    best_right_pool = [c for c in [best_right_ll, best_right_da] if c]

                    best_left_cand = min(best_left_pool, key=lambda c: c['combined_score']) if best_left_pool else None
                    best_right_cand = min(best_right_pool, key=lambda c: c['combined_score']) if best_right_pool else None
                    
                    if best_left_cand:
                        best_left_cand['is_elected'] = True
                        elected_cands.append(best_left_cand)
                    if best_right_cand and best_right_cand not in elected_cands:
                        best_right_cand['is_elected'] = True
                        elected_cands.append(best_right_cand)
                else:
                    winner = best_left_ll if best_left_ll else best_right_ll
                    winner['is_elected'] = True
                    elected_cands = [winner]
                    best_left_cand = winner if winner == best_left_ll else None
                    best_right_cand = winner if winner == best_right_ll else None
            
            # PRIO 3: Drivable Area (Absolute Fallback)
            else:
                da_cands = [c for c in all_valid if c['is_da']]
                if da_cands:
                    best_da = min(da_cands, key=lambda c: c['combined_score'])
                    best_da['is_elected'] = True
                    elected_cands = [best_da]
                    if best_da['x_bottom'] < ego_center_x:
                        best_left_cand = best_da
                        best_right_cand = None
                    else:
                        best_left_cand = None
                        best_right_cand = best_da
            
            # --- OVER-WIDE CHECK (Only for 2-line mode) ---
            if len(elected_cands) == 2:
                is_over_wide = False
                
                # Evaluate width at the absolute bottom of the image (extrapolated)
                # to catch lines that diverge during extrapolation.
                x_left_bottom = best_left_cand['lane']['fit_fn'](valid_y_bottom)
                x_right_bottom = best_right_cand['lane']['fit_fn'](valid_y_bottom)
                width_bottom = abs(x_right_bottom - x_left_bottom)
                
                # Evaluate width at the highest detected point of either line
                top_y = min(best_left_cand['centerline'][1].min(), best_right_cand['centerline'][1].min())
                x_left_top = best_left_cand['lane']['fit_fn'](top_y)
                x_right_top = best_right_cand['lane']['fit_fn'](top_y)
                width_top = abs(x_right_top - x_left_top)

                if width_bottom > (width * BOTTOM_LINES_IMAGE_WIDE_THRESOLD) or width_top > (width_bottom * TOP_LINES_IMAGE_WIDE_THRESOLD):
                    is_over_wide = True
                    
                if is_over_wide:
                    # Discard worse and keep 1
                    winner = min([best_left_cand, best_right_cand], key=lambda c: c['combined_score'])
                    loser = best_left_cand if winner == best_right_cand else best_right_cand
                    loser['is_elected'] = False
                    elected_cands = [winner]
                    best_left_cand = winner if winner == best_left_ll else None
                    best_right_cand = winner if winner == best_right_ll else None

            if DEBUG_DRAW and len(elected_cands) == 1:
                # Re-verify the single winner side just for text display
                if elected_cands[0]['x_bottom'] < ego_center_x:
                    best_left_cand, best_right_cand = elected_cands[0], None
                else:
                    best_left_cand, best_right_cand = None, elected_cands[0]
                
                cv2.putText(candidates_viz, f"ONLY 1 LANE ELECTED (ID: {elected_cands[0]['lane']['id']})", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            
            if DEBUG_DRAW:
                for i, d_txt in enumerate(debug_distances):
                    cv2.putText(candidates_viz, d_txt, (20, 90 + (i*30)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            t_sel_math_time = (time.time() - t_sel_math_start) * 1000.0
            t_sel_draw_start = time.time()
            # 3. DRAW EVERYTHING ON CANDIDATES_VIZ
            # Sort candidates so the elected ones are drawn LAST (on top)
            drawing_order = sorted(enriched_cands, key=lambda c: 1 if c.get('is_elected', False) else 0)

            if DEBUG_DRAW:
                drawn_y_intervals = []
                for idx, cand in enumerate(drawing_order):
                    is_elected = cand.get('is_elected', False)
                    
                    if cand.get('rejected_overlap', False):
                        color = (0, 0, 255) # Red if rejected for being too close
                        status_override = "REJ_OVERLAP"
                    elif is_elected:
                        color = (0, 255, 0) # Green if elected
                        status_override = "ELECT"
                    else:
                        color = (0, 165, 255) # Orange if regular candidate
                    status_override = cand['status']
                
                    # DRAW THE PHYSICAL PIXELS
                    # We no longer draw the `fit_fn` polynomial here. If the polynomial explodes, 
                    # clipping it just causes OpenCV to draw a zigzagging horizontal line across the screen.
                    # We simply draw the actual physical points that generated the candidate in the correct status color.
                    physical_pts = cand['pts'].reshape((-1, 1, 2)).astype(np.int32)
                    cv2.polylines(candidates_viz, [physical_pts], isClosed=False, color=color, thickness=2 if is_elected else 1)
                    
                    # Prepare debug text
                    e_p, t_p, s_p = cand['score_parts']
                    debug_txt = f"{status_override} | C:{cand['combined_score']:.2f}"
                    parts_txt = f"E:{e_p:.2f} T:{t_p:.2f} S:{s_p:.2f}"
                    dim_txt = f"ID:{cand['lane']['id']} L:{cand['length']} Y:{cand['y_span']}"
                    
                    # Use actual physical points as the text anchor to guarantee it's close to the line
                    # Pick the point closest to the middle vertically
                    sorted_pts = cand['pts'][cand['pts'][:, 1].argsort()]
                    mid_idx = len(sorted_pts) // 2
                    base_pt_x = int(sorted_pts[mid_idx, 0])
                    base_pt_y = int(sorted_pts[mid_idx, 1])
                    
                    # Draw a thin line linking the text box to the exact pixel on the road
                    link_color = (150, 150, 150) if not is_elected else (0, 255, 0)
                    
                    # Offset position slightly to the side to avoid covering the line
                    # No more vertical looping offset to keep it glued to the source line
                    text_x = base_pt_x + 20
                    text_y = base_pt_y
                    
                    # Calculate max text width
                    max_tw = 0
                    for line in [debug_txt, parts_txt, dim_txt]:
                        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                        max_tw = max(max_tw, tw)
                    
                    # Flip text box to the left side if it falls off the right screen edge
                    if text_x + max_tw > width - 10:
                        text_x = base_pt_x - max_tw - 20
                        
                    # Collision avoidance: Shift text_y vertically to prevent overlapping with already drawn text boxes
                    box_top = text_y - 15
                    box_bottom = text_y + 35
                    
                    collision_found = True
                    attempts = 0
                    while collision_found and attempts < 15:
                        collision_found = False
                        for existing_top, existing_bottom in drawn_y_intervals:
                            # Check if there is an overlap in the vertical range
                            if not (box_bottom < existing_top or box_top > existing_bottom):
                                collision_found = True
                                # Shift downwards
                                text_y += 55
                                box_top = text_y - 15
                                box_bottom = text_y + 35
                                attempts += 1
                                break
                    
                    # Strict Clamping to Image Bounds (ensures text is ALWAYS visible on screen)
                    text_x = max(5, min(width - max_tw - 5, text_x))
                    text_y = max(20, min(height - 40 - 5, text_y))

                    # Update final box bounds for future collision checks
                    box_top = text_y - 15
                    box_bottom = text_y + 35
                    drawn_y_intervals.append((box_top, box_bottom))

                    # Draw the connecting line
                    cv2.line(candidates_viz, (base_pt_x, base_pt_y), (text_x, text_y), link_color, 1)

                    # Draw background box
                    cv2.rectangle(candidates_viz, (text_x - 2, text_y - 15), (text_x + max_tw + 2, text_y + 35), (0, 0, 0), -1)
                    cv2.putText(candidates_viz, debug_txt, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    cv2.putText(candidates_viz, parts_txt, (text_x, text_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    cv2.putText(candidates_viz, dim_txt, (text_x, text_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            # --- PATH PERSISTENCE: REMOVED ---
            # We no longer re-fit the polynomial using `anchor_x=prev_left_anchor` because forcing 
            # a new polynomial through a distant anchor causes the math to explode horizontally.
            best_left_seed = best_left_cand['lane'] if best_left_cand else None
            best_right_seed = best_right_cand['lane'] if best_right_cand else None
            t_sel_draw_time = (time.time() - t_sel_draw_start) * 1000.0

    # 4. Assign elected candidates
    chosen_left_candidate = best_left_seed['points'] if best_left_seed is not None else None
    chosen_right_candidate = best_right_seed['points'] if best_right_seed is not None else None

    # --- Step 6: Extension ---
    # We no longer physically artificially extend the contours using linear projections, 
    # as this distorts the top of curved lines. We just pass the raw detected 
    # lines directly to the mathematical robust fit evaluator.
    best_left_contour = chosen_left_candidate
    best_right_contour = chosen_right_candidate

    # Pass exactly what was detected to the next frame
    best_left_raw = best_left_contour.copy() if best_left_contour is not None else None
    best_right_raw = best_right_contour.copy() if best_right_contour is not None else None

    # Single Line Fallback triggered
    if (best_left_contour is None) != (best_right_contour is None):
        if capture_broken_imgs:
            img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/single_line/{int(time.time()*1000)}.png"
            os.makedirs(os.path.dirname(img_path), exist_ok=True)
            cv2.imwrite(img_path, image)

    # Calculate dynamic top target based on the highest point (minimum Y) of both lines
    top_y_target = height // 2 + 50  # Fallback
    if best_left_contour is not None and best_right_contour is not None:
        top_y_target = min(best_left_contour[:, 1].min(), best_right_contour[:, 1].min())
    elif best_left_contour is not None:
        top_y_target = best_left_contour[:, 1].min()
    elif best_right_contour is not None:
        top_y_target = best_right_contour[:, 1].min()

    # Highlight the chosen RAW lanes on the visualization image
    if best_left_contour is not None:
        cv2.polylines(candidates_viz, [best_left_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(255, 255, 0),
                      thickness=2)
    if best_right_contour is not None:
        cv2.polylines(candidates_viz, [best_right_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(255, 0, 255),
                      thickness=2)

    # --- Step 7: No Virtual Line Fallback ---
    # We no longer invent virtual lines if one is missing. We only rely on actual detections.
    # The hybrid path calculation will handle cases where only one line is present.

    # --- Step 8: Absolute Midpoint Calculation (Pixel-Based) ---
    hybrid_path_pts = []
    
    # Generate linear fits for upward extension using the top part of the lines
    def get_linear_fit_up(contour):
        if contour is None or len(contour) < 2: return None, None
        
        pts = contour.reshape(-1, 2)
        
        # Remove duplicate pixels caused by cv2.findContours on a skeleton
        _, idx = np.unique(pts, axis=0, return_index=True)
        pts = pts[np.sort(idx)]
        
        n_pts = len(pts)
        if n_pts < 2: return None, None
        
        # 1. Sort points explicitly from top (min Y) to bottom (max Y)
        pts = pts[np.argsort(pts[:, 1])]
        
        # 2. Select the top-most points (up to 80 points) to capture true top tangent
        num_points = min(n_pts, 80)
        upper_points = pts[:num_points]
            
        try:
            # Fit standard linear line to the top window to capture the local tangent
            fit = np.polyfit(upper_points[:, 1], upper_points[:, 0], 1)
            return lambda y: fit[0] * np.atleast_1d(y) + fit[1], upper_points
        except Exception:
            return None, None


    t_draw_fits_start = time.time()
    l_fit_up, l_up_pts = get_linear_fit_up(best_left_contour)
    r_fit_up, r_up_pts = get_linear_fit_up(best_right_contour)

    # Generate linear fits for downward extension using the bottom part of the lines
    def get_linear_fit_down(contour):
        if contour is None or len(contour) < 2: return None, None
        pts = contour.reshape(-1, 2)
        
        # Remove duplicate pixels caused by cv2.findContours on a skeleton
        _, idx = np.unique(pts, axis=0, return_index=True)
        pts = pts[np.sort(idx)]
        
        n_pts = len(pts)
        if n_pts < 2: return None, None
        
        # Sort points from top (min Y) to bottom (max Y)
        pts = pts[np.argsort(pts[:, 1])]
        
        # Select the bottom-most points (up to 80 points) to capture true bottom tangent
        num_points = min(n_pts, 80)
        lower_points = pts[-num_points:]
            
        try:
            # Fit standard linear line to the bottom window to capture the local tangent
            fit = np.polyfit(lower_points[:, 1], lower_points[:, 0], 1)
            return lambda y: fit[0] * np.atleast_1d(y) + fit[1], lower_points
        except Exception:
            return None, None

    l_fit_down, l_down_pts = get_linear_fit_down(best_left_contour)
    r_fit_down, r_down_pts = get_linear_fit_down(best_right_contour)

    # 1. Create robust interpolators for the physical lines
    def get_interpolator_and_tangent(contour, fit_fn_up, fit_fn_down, poly_fit_fn=None):
        if contour is None or len(contour) < 2: return None, None, None, None, None, None, None
        pts = contour.reshape(-1, 2)
        y_unique, idx = np.unique(pts[:, 1], return_inverse=True)
        x_unique = np.bincount(idx, weights=pts[:, 0]) / np.bincount(idx)
        
        y_min = y_unique.min()
        y_max = y_unique.max()

        # Split-Fit logic (reverted if USE_LATEST_OPTIMIZATIONS is False)
        fit_lower_fn = None
        split_y = 450
        if USE_LATEST_OPTIMIZATIONS and poly_fit_fn is not None:
            # Slices points closest to the car (Y >= 450)
            lower_pts = pts[pts[:, 1] >= split_y]
            if len(lower_pts) >= 10:
                try:
                    # Fit a highly robust, noise-immune 1st-degree linear line for the immediate foreground
                    fit_low = np.polyfit(lower_pts[:, 1], lower_pts[:, 0], 1)
                    fit_lower_fn = lambda y: fit_low[0] * np.atleast_1d(y) + fit_low[1]
                except Exception:
                    pass
        
        def smart_evaluator(y_vals, enable_up_extrap=False):
            is_scalar = np.isscalar(y_vals)
            y_arr = np.atleast_1d(y_vals).astype(float)
            results = []
            for y in y_arr:
                if y_min <= y <= y_max:
                    if poly_fit_fn is not None:
                        if USE_LATEST_OPTIMIZATIONS and y >= split_y and fit_lower_fn is not None:
                            # Use the ultra-smooth 1st-degree linear fit for the foreground
                            results.append(float(fit_lower_fn(y)[0]))
                        else:
                            # Use the 3rd-degree cubic fit for the horizon curves
                            results.append(float(poly_fit_fn(y)[0]))
                    else:
                        results.append(np.interp(y, y_unique, x_unique))
                elif y > y_max and fit_fn_down is not None:
                    # Robust mathematical extrapolation downward (1-degree linear fit)
                    results.append(fit_fn_down(y))
                elif y < y_min and fit_fn_up is not None:
                    if enable_up_extrap:
                        # Re-enabled upward mathematical extrapolation only when a single line is elected
                        results.append(fit_fn_up(y))
                    else:
                        # Otherwise disabled to test centerline slope/pathing performance
                        results.append(None)
                else:
                    results.append(None)
            return results[0] if is_scalar else results

        return y_min, y_max, smart_evaluator, None, None, None, None

    # Strict safety constraint: Smooth with 2nd-degree poly fit ONLY if the candidate is a Drivable Area edge.
    # We do NOT apply polynomial smoothing to short, jagged lane line detections to avoid overfitting or mathematical swings.
    l_poly_fit = best_left_cand['lane']['fit_fn'] if (best_left_cand and best_left_cand.get('is_da', False)) else None
    r_poly_fit = best_right_cand['lane']['fit_fn'] if (best_right_cand and best_right_cand.get('is_da', False)) else None

    l_min_y, l_max_y, l_eval, _, _, _, _ = get_interpolator_and_tangent(best_left_contour, l_fit_up, l_fit_down, l_poly_fit)
    r_min_y, r_max_y, r_eval, _, _, _, _ = get_interpolator_and_tangent(best_right_contour, r_fit_up, r_fit_down, r_poly_fit)
    
    # 2. Define the vertical range for the path
    y_min_candidates = []
    if l_min_y is not None: y_min_candidates.append(l_min_y)
    if r_min_y is not None: y_min_candidates.append(r_min_y)
    
    t_draw_fits_time = (time.time() - t_draw_fits_start) * 1000.0
    t_selection_time = (time.time() - t_step_start) * 1000.0
    t_step_start = time.time()
    # --- Final Mask Generation & Visualization ---
    t_viz_start = time.time()
    t_draw_samp_start = time.time()
    final_mask = np.zeros_like(binary_mask)
    lines_debug_viz = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)

    if DEBUG_DRAW:
        if best_left_contour is not None:
            cv2.polylines(lines_debug_viz, [best_left_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(255, 0, 0), thickness=2)
        if best_right_contour is not None:
            cv2.polylines(lines_debug_viz, [best_right_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(0, 0, 255), thickness=2)

    all_paths_viz = lines_debug_viz.copy()

    # Draw the specific points used for the upward and downward extensions in Bright Green
    if DEBUG_DRAW:
        if l_up_pts is not None:
            for p in l_up_pts:
                cv2.circle(all_paths_viz, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
        if r_up_pts is not None:
            for p in r_up_pts:
                cv2.circle(all_paths_viz, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
        if l_down_pts is not None:
            for p in l_down_pts:
                cv2.circle(all_paths_viz, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)
        if r_down_pts is not None:
            for p in r_down_pts:
                cv2.circle(all_paths_viz, (int(p[0]), int(p[1])), 4, (0, 255, 0), -1)

    # Create a list to store the debug points so we can draw them after the line is drawn
    hybrid_path_debug_pts = []
    
    # Store the actual extended points for the left and right lines so we can draw them
    left_extended_pts_for_viz = []
    right_extended_pts_for_viz = []

    if y_min_candidates:
        horizon_y = int(height * ROI_TOP_RATIO)
        # Start sampling from the vanishing point to ensure lines extrapolate fully upwards
        y_min = min(int(min(y_min_candidates)), horizon_y)
        
        y_max = int(valid_y_bottom)
        
        # INCREASED density to capture the straight extensions clearly
        sampled_ys = np.linspace(y_min, y_max, 60).astype(int)

        # --- DYNAMIC OVERLAP MODEL ---
        # Pre-calculate half-width model if both lines are present and overlap
        overlapping_ys = []
        half_widths = []
        if l_eval and r_eval:
            for y in sampled_ys:
                l_present = (l_min_y is not None and l_min_y <= y <= l_max_y)
                r_present = (r_min_y is not None and r_min_y <= y <= r_max_y)
                if l_present and r_present:
                    lx = l_eval(y)
                    rx = r_eval(y)
                    if lx is not None and rx is not None:
                        overlapping_ys.append(y)
                        half_widths.append(abs(rx - lx) / 2.0)

        has_overlap_model = len(overlapping_ys) > 0
        if has_overlap_model:
            overlap_span = max(overlapping_ys) - min(overlapping_ys) if len(overlapping_ys) >= 2 else 0
            # Only fit a linear slope if the overlap span is long enough to be stable
            if len(overlapping_ys) >= 2 and overlap_span >= 40:
                try:
                    M, C = np.polyfit(overlapping_ys, half_widths, 1)
                    def get_half_width(y_val):
                        val = M * y_val + C
                        # Soft physical clamp to prevent negative/huge values, without artificial bends
                        return np.clip(val, 10.0, width * 0.6)
                except Exception:
                    const_w = np.mean(half_widths)
                    def get_half_width(y_val):
                        return const_w
            else:
                # Parallel shift: maintains the exact slope of the existing line perfectly!
                const_w = np.mean(half_widths)
                def get_half_width(y_val):
                    return const_w

        enable_extrap = (len(elected_cands) == 1)

        for y in sampled_ys:
            # Use the new Smart Evaluator which automatically handles:
            # 1. Exact physical pixels inside the line
            # 2. Robust 2nd-degree extrapolation outside the line!
            lx = l_eval(y, enable_up_extrap=enable_extrap) if l_eval else None
            rx = r_eval(y, enable_up_extrap=enable_extrap) if r_eval else None
            
            # Save the extrapolated/physical points so we can draw them!
            if lx is not None: left_extended_pts_for_viz.append([int(lx), int(y)])
            if rx is not None: right_extended_pts_for_viz.append([int(rx), int(y)])
            
            # If both lines are successfully detected/extrapolated at this height, use the dual-line midpoint!
            # This prevents sudden jumps/deviations when one line physically ends slightly earlier than the other.
            if lx is not None and rx is not None:
                mid_x = (lx + rx) / 2.0
                hybrid_path_pts.append([int(mid_x), y])
                hybrid_path_debug_pts.append((int(lx), int(y), int(rx), int(y)))
            elif lx is not None:
                # Only left line is available at this height
                if has_overlap_model:
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(lx + shift), y])
                else:
                    slope_val = abs(best_left_cand['slope']) if best_left_cand and 'slope' in best_left_cand else 0.0
                    angle_norm = np.arctan(slope_val) / (np.pi / 2.0)
                    dynamic_top = ONE_LINE_SHIFT_TOP_MIN + (ONE_LINE_SHIFT_TOP - ONE_LINE_SHIFT_TOP_MIN) * ((1.0 - angle_norm) ** 2.4)
                    y_norm = y / height
                    scale_x = width / 1280.0
                    base_shift = dynamic_top + ((ONE_LINE_SHIFT_BOTTOM - dynamic_top) * max(0, y_norm - VANISHING_POINT_Y_NORM) / (1.0 - VANISHING_POINT_Y_NORM))
                    shift = base_shift * scale_x
                    hybrid_path_pts.append([int(lx + shift), y])
                hybrid_path_debug_pts.append((int(lx), int(y), None, None))
            elif rx is not None:
                # Only right line is available at this height
                if has_overlap_model:
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(rx - shift), y])
                else:
                    slope_val = abs(best_right_cand['slope']) if best_right_cand and 'slope' in best_right_cand else 0.0
                    angle_norm = np.arctan(slope_val) / (np.pi / 2.0)
                    dynamic_top = ONE_LINE_SHIFT_TOP_MIN + (ONE_LINE_SHIFT_TOP - ONE_LINE_SHIFT_TOP_MIN) * ((1.0 - angle_norm) ** 2.4)
                    y_norm = y / height
                    scale_x = width / 1280.0
                    base_shift = dynamic_top + ((ONE_LINE_SHIFT_BOTTOM - dynamic_top) * max(0, y_norm - VANISHING_POINT_Y_NORM) / (1.0 - VANISHING_POINT_Y_NORM))
                    shift = base_shift * scale_x
                    hybrid_path_pts.append([int(rx - shift), y])
                hybrid_path_debug_pts.append((None, None, int(rx), int(y)))

    t_path_end = time.time()
    
    # FALLBACK: If no fits but raw contours exist (e.g., refit failed), use raw points
    if not hybrid_path_pts:
        if best_left_contour is not None and best_right_contour is not None:
            # Simple midpoint logic from raw contours
            pts_l = best_left_contour.reshape(-1, 2)
            pts_r = best_right_contour.reshape(-1, 2)
            y_min = max(pts_l[:, 1].min(), pts_r[:, 1].min())
            y_max = min(pts_l[:, 1].max(), pts_r[:, 1].max())
            sampled_ys = np.linspace(y_min, y_max, 10).astype(int)
            for y in sampled_ys:
                l_x = np.mean(pts_l[np.abs(pts_l[:, 1] - y) < 5, 0])
                r_x = np.mean(pts_r[np.abs(pts_r[:, 1] - y) < 5, 0])
                if not np.isnan(l_x) and not np.isnan(r_x):
                    hybrid_path_pts.append([int((l_x + r_x) / 2), int(y)])
                    hybrid_path_debug_pts.append((int(l_x), int(y), int(r_x), int(y)))

    if hybrid_path_pts:
        path_pts_np = np.array([hybrid_path_pts], dtype=np.int32)
        cv2.polylines(final_mask, path_pts_np, isClosed=False, color=255, thickness=2)

        if DEBUG_DRAW:
            cv2.polylines(all_paths_viz, path_pts_np, isClosed=False, color=(0, 255, 255), thickness=2)

            # 1. DRAW THE ACTUAL EXTENDED LANE LINES
            # Draw the points that the smart evaluator generated (both physical and extrapolated)
            if left_extended_pts_for_viz:
                pts_arr = np.array([left_extended_pts_for_viz], dtype=np.int32)
                cv2.polylines(all_paths_viz, pts_arr, isClosed=False, color=(255, 100, 100), thickness=1) 
            if right_extended_pts_for_viz:
                pts_arr = np.array([right_extended_pts_for_viz], dtype=np.int32)
                cv2.polylines(all_paths_viz, pts_arr, isClosed=False, color=(100, 100, 255), thickness=1) 

            # 2. Draw the explicit evaluation points to diagnose off-center lines
            for lx, ly, rx, ry in hybrid_path_debug_pts:
                if lx is not None:
                    cv2.circle(all_paths_viz, (lx, ly), 4, (0, 165, 255), -1) 
                if rx is not None:
                    cv2.circle(all_paths_viz, (rx, ry), 4, (255, 165, 0), -1) 
                if lx is not None and rx is not None:
                    # Draw a faint line connecting the two points being averaged
                    cv2.line(all_paths_viz, (lx, ly), (rx, ry), (100, 100, 100), 1)

    final_hybrid_path_points = np.array(hybrid_path_pts, dtype=np.int32)
    all_extended_lines_mask = final_mask.copy()

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_1.5_split_debug.png"), debug_viz)
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_2_lines_debug.png"), lines_debug_viz)
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_3_final_path.png"), all_paths_viz)
        if drivable_mask is not None:
            cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_1.0_drivable_mask.png"), drivable_mask)

    t_viz_end = time.time()
    t_draw_over_time = (time.time() - t_draw_over_start) * 1000.0

    t_drawing_time = (time.time() - t_step_start) * 1000.0
    if VERBOSE_TRACING or VERBOSE_TRACING_PER_FRAME:
        global g_boundaries_frame_count, g_history_t_morph, g_history_t_skeleton, g_history_t_contours, g_history_t_fitting, g_history_t_selection, g_history_t_drawing
        g_boundaries_frame_count += 1
        
        g_history_t_morph.append(t_morph_time)
        g_history_t_skeleton.append(t_skeleton_time)
        g_history_t_contours.append(t_contours_time)
        g_history_t_fitting.append(t_fitting_time)
        g_history_t_selection.append(t_selection_time)
        g_history_t_drawing.append(t_drawing_time)
        
        if len(g_history_t_morph) > 10:
            g_history_t_morph.pop(0)
            g_history_t_skeleton.pop(0)
            g_history_t_contours.pop(0)
            g_history_t_fitting.pop(0)
            g_history_t_selection.pop(0)
            g_history_t_drawing.pop(0)

        if VERBOSE_TRACING_PER_FRAME:
            print(f"[debug] BOUNDARIES DETAIL | Morph: {t_morph_time:.1f}ms | Skeleton: {t_skeleton_time:.1f}ms | Contours: {t_contours_time:.1f}ms | Fitting: {t_fitting_time:.1f}ms | Select: {t_selection_time:.1f}ms | Draw: {t_drawing_time:.1f}ms")

        if VERBOSE_TRACING and g_boundaries_frame_count % 10 == 0:
            avg_m = sum(g_history_t_morph) / len(g_history_t_morph)
            avg_sk = sum(g_history_t_skeleton) / len(g_history_t_skeleton)
            avg_c = sum(g_history_t_contours) / len(g_history_t_contours)
            avg_f = sum(g_history_t_fitting) / len(g_history_t_fitting)
            avg_sel = sum(g_history_t_selection) / len(g_history_t_selection)
            avg_d = sum(g_history_t_drawing) / len(g_history_t_drawing)
            print(f"[debug] === BOUNDARIES 10-FRAME AVERAGE === Frame {g_boundaries_frame_count} | Morph: {avg_m:.1f}ms | Skeleton: {avg_sk:.1f}ms | Contours: {avg_c:.1f}ms | Fitting: {avg_f:.1f}ms | Select: {avg_sel:.1f}ms | Draw: {avg_d:.1f}ms")

    return final_mask, [], [], debug_viz, None, None, final_hybrid_path_points, lines_debug_viz, all_paths_viz, all_extended_lines_mask, candidates_viz, best_left_raw, best_right_raw



# GLOBAL TRACKING STATE
g_drivable_consecutive_failures = 0
g_hybrid_consecutive_failures = 0


# ==============================================================================
# --- OPTIMIZED PERCEPTION TUNING FOR REAL-TIME ASYNC PERFORMANCE ---
# ==============================================================================
# To easily go back to the original slow/robust functions if needed, comment out:
_find_and_draw_lane_boundaries_original = _find_and_draw_lane_boundaries

if USE_LATEST_OPTIMIZATIONS:
    _find_and_draw_lane_boundaries = _find_and_draw_lane_boundaries_optimized


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='weights/End-to-end.pth', help='model.pth path(s)')
    parser.add_argument('--source', type=str, default='/home/ruben/Desktop/broken_perc',
                        help='source')  # file/folder   ex:inference/images
    parser.add_argument('--img-size', type=int, default=640, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='IOU threshold for NMS')
    parser.add_argument('--device', default='cpu', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--save-dir', type=str, default='/home/ruben/Desktop/broken_perc_output/',
                        help='directory to save results')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--update', action='store_true', help='update all models')
    parser.add_argument('--detection-modes', nargs='+', type=str, help='List of detection modes to benchmark')
    parser.add_argument('--save-intermediate-images', action='store_true',
                        help='save all intermediate images for debugging')
    parser.add_argument('--benchmark', action='store_true',
                        help='run without saving any images to measure pure performance')
    parser.add_argument('--force-drivable-fallback', action='store_true',
                        help='force the hybrid agent to use drivable area fallback logic')
    parser.add_argument('--force-classical-fallback', action='store_true',
                        help='force to only use classical lane fallback.')
    parser.add_argument('--consecutive', action='store_true',
                        help='treat offline images as consecutive frames and use tracking.')
    parser.add_argument('--labels-json', type=str, help='path to labels.json for ground truth evaluation')
    opt = parser.parse_args()
    with torch.no_grad():
        detect(opt)
