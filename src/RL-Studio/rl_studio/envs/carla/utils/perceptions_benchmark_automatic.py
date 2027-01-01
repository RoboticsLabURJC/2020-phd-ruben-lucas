from __future__ import annotations

from typing import Optional, Tuple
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
from dataclasses import dataclass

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
CAPTURE_MISSING_LINES = False

ORIG_W = 1280
ORIG_H = 720
FOV = 90

FX = ORIG_W / (2.0 * np.tan(np.radians(FOV / 2.0)))  # Exactly 640.0 px
FY = FX                                               # 640.0 px
CX = ORIG_W / 2.0                                     # 640.0 px
CY = ORIG_H / 2.0                                     # 360.0 px

K_CAMERA = np.array([
    [FX,  0.0, CX],
    [0.0, FY,  CY],
    [0.0, 0.0, 1.0]
], dtype=np.float32)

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
ROI_TOP_RATIO_BEV = 0.50
MIN_Y_SPAN_FOR_CURVE = 150

# Defaulted to 240 from followlane_carla_sb_3 configuration
YOLOP_ROI_Y = 0

def set_yolop_roi_y(roi_y):
    global YOLOP_ROI_Y
    YOLOP_ROI_Y = max(0, int(roi_y))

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
        "ONE_LINE_SHIFT_TOP": 25,  # Compressed vanishing point shift due to wide 110 FOV
        "ONE_LINE_SHIFT_BOTTOM": 220,  # Compressed bottom lane shift (half of ~600px total lane width)
        "VANISHING_POINT_Y_NORM": 0.48  # Higher camera (2.5m) and steeper pitch (-10.0) lowers horizon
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
CENTER_IS_CURRENT = False
_TEMPORAL_DA_SHIFT_STATE = {'left': None, 'right': None}
active_camera_config = CameraConfig.OLD_CAM
_COLLECT_DIAGNOSTICS = False
_LAST_FRAME_DIAGNOSTICS = {}


def reset_center_is_current_state():
    """Resets temporal single-DA shift anchors for center_is_current mode (call on episode reset)."""
    _TEMPORAL_DA_SHIFT_STATE['left'] = None
    _TEMPORAL_DA_SHIFT_STATE['right'] = None


def _compute_single_boundary_shift(y, y_max, height, width, cand, eval_fn, side, enable_extrap, center_is_current=None):
    use_center_is_current = CENTER_IS_CURRENT if center_is_current is None else bool(center_is_current)
    slope_val = abs(cand['slope']) if cand and 'slope' in cand else 0.0
    angle_norm = np.arctan(slope_val) / (np.pi / 2.0)
    dynamic_top = ONE_LINE_SHIFT_TOP_MIN + (ONE_LINE_SHIFT_TOP - ONE_LINE_SHIFT_TOP_MIN) * (
        (1.0 - angle_norm) ** 2.4
    )
    y_norm = y / height

    if use_center_is_current and cand is not None:
        x_bottom = eval_fn(y_max, enable_up_extrap=enable_extrap) if eval_fn is not None else None
        if x_bottom is None and 'x_bottom' in cand:
            x_bottom = cand['x_bottom']
        if x_bottom is not None:
            ego_center_x = width / 2.0
            shift_bottom = (ego_center_x - float(x_bottom)) if side == 'left' else (float(x_bottom) - ego_center_x)
            if shift_bottom > 10.0:
                shift_bottom = min(shift_bottom, width * 0.85)
                y_max_norm = y_max / height
                denom = max(1e-3, y_max_norm - VANISHING_POINT_Y_NORM)
                t = np.clip((y_norm - VANISHING_POINT_Y_NORM) / denom, 0.0, 1.0)
                top_ratio = np.clip(float(ONE_LINE_SHIFT_TOP) / max(1.0, float(ONE_LINE_SHIFT_BOTTOM)), 0.25, 0.95)
                return float(shift_bottom * (top_ratio + (1.0 - top_ratio) * t))

    scale_x = width / 1280.0
    base_shift = dynamic_top + (
        (ONE_LINE_SHIFT_BOTTOM - dynamic_top) * max(0, y_norm - VANISHING_POINT_Y_NORM) / (
            1.0 - VANISHING_POINT_Y_NORM
        )
    )
    return float(base_shift * scale_x)


def _compute_inward_normal_path(sampled_ys, y_max, height, width, cand, eval_fn, side, enable_extrap, drivable_mask=None, locked_shift_bottom=None):
    """
    Computes a single-boundary centerline with perspective-tapered horizontal shift plus a
    bounded inward vertical drop when the boundary curves sharply horizontally (e.g., 90-degree turns).
    - For single LL boundaries: uses fixed calibrated ONE_LINE_SHIFT_BOTTOM so the centerline stays
      anchored to the lane and never drifts with the car.
    - For single DA boundaries: uses temporal locked_shift_bottom when available (or locks the initial
      offset from ego_center_x) so off-lane drift produces true lateral error instead of chasing the car.
    - When drivable_mask is provided, keeps shifted points inside the drivable road with a margin from
      the opposite curb so sharp-turn paths never cut across sidewalks.
    """
    pts_b = []
    for y in sampled_ys:
        bx = eval_fn(y, enable_up_extrap=enable_extrap) if eval_fn is not None else None
        if bx is not None:
            pts_b.append((float(bx), float(y)))
    if len(pts_b) < 2:
        return None

    pts_arr = np.array(pts_b, dtype=np.float64)
    ego_center_x = width / 2.0

    x_bottom = eval_fn(y_max, enable_up_extrap=enable_extrap) if eval_fn is not None else None
    if x_bottom is None:
        x_bottom = pts_arr[-1, 0]
    x_bottom = float(x_bottom)

    is_da_cand = bool(cand.get('is_da', False)) if cand is not None else True
    y_vp = height * VANISHING_POINT_Y_NORM
    denom = max(1.0, float(y_max) - y_vp)
    top_ratio = float(np.clip(float(ONE_LINE_SHIFT_TOP) / max(1.0, float(ONE_LINE_SHIFT_BOTTOM)), 0.18, 0.95))

    max_da_shift = max(width * 0.48, ONE_LINE_SHIFT_BOTTOM * (width / 1280.0) * 1.8)
    if not is_da_cand:
        shift_bottom = float(ONE_LINE_SHIFT_BOTTOM * (width / 1280.0))
    elif locked_shift_bottom is not None and float(locked_shift_bottom) > 10.0:
        shift_bottom = float(min(float(locked_shift_bottom), max_da_shift))
    else:
        # Compute bottom shift from the lowest in-frame point so flat off-screen extrapolation does not distort it
        in_frame = pts_arr[(pts_arr[:, 0] >= 0.0) & (pts_arr[:, 0] <= float(width))]
        if len(in_frame) > 0:
            ref_x, ref_y = float(in_frame[-1, 0]), float(in_frame[-1, 1])
            t_ref = float(np.clip((ref_y - y_vp) / denom, 0.15, 1.0))
            scale_ref = top_ratio + (1.0 - top_ratio) * t_ref
            raw_ref_shift = (ego_center_x - ref_x) if side == 'left' else (ref_x - ego_center_x)
            shift_bottom = raw_ref_shift / max(scale_ref, 0.18)
        else:
            shift_bottom = (ego_center_x - x_bottom) if side == 'left' else (x_bottom - ego_center_x)
        if shift_bottom <= 10.0:
            return None
        shift_bottom = float(min(shift_bottom, max_da_shift))
        _TEMPORAL_DA_SHIFT_STATE[side] = shift_bottom

    da_bool = (drivable_mask > 0) if drivable_mask is not None else None

    def _find_run(mask_1d, idx, search_dir=0):
        n_m = len(mask_1d)
        if n_m == 0:
            return None
        idx = int(np.clip(idx, 0, n_m - 1))
        if not mask_1d[idx]:
            if search_dir < 0:
                trues = np.where(mask_1d[:idx])[0]
                if len(trues) == 0:
                    return None
                idx = int(trues[-1])
            elif search_dir > 0:
                trues = np.where(mask_1d[idx + 1:])[0]
                if len(trues) == 0:
                    return None
                idx = idx + 1 + int(trues[0])
            else:
                lo = max(0, idx - 4)
                hi = min(n_m, idx + 5)
                trues = np.where(mask_1d[lo:hi])[0]
                if len(trues) == 0:
                    return None
                idx = lo + int(trues[np.argmin(np.abs((lo + trues) - idx))])
        neg_left = np.where(~mask_1d[:idx])[0]
        start = int(neg_left[-1]) + 1 if len(neg_left) > 0 else 0
        neg_right = np.where(~mask_1d[idx + 1:])[0]
        end = (idx + int(neg_right[0])) if len(neg_right) > 0 else (n_m - 1)
        return start, end

    ego_margin_ratio = 0.20
    if da_bool is not None:
        y_ref = int(np.clip(int(y_max), 0, height - 1))
        anchor_x = (x_bottom + shift_bottom) if side == 'left' else (x_bottom - shift_bottom)
        anchor_x_clamped = float(np.clip(anchor_x, 0.0, float(width - 1)))
        bot_run = _find_run(da_bool[y_ref, :], int(round(anchor_x_clamped)), search_dir=0)
        if bot_run is not None:
            run_l, run_r = bot_run
            if side == 'right' and run_l > 0:
                road_w_bot = max(1.0, x_bottom - float(run_l))
                ego_margin_ratio = float(np.clip((anchor_x_clamped - float(run_l)) / road_w_bot, 0.12, 0.25))
            elif side == 'left' and run_r < width - 1:
                road_w_bot = max(1.0, float(run_r) - x_bottom)
                ego_margin_ratio = float(np.clip((float(run_r) - anchor_x_clamped) / road_w_bot, 0.12, 0.25))

    path_pts = []
    debug_pts = []
    n_b = len(pts_arr)
    for i in range(n_b):
        bx, by = pts_arr[i, 0], pts_arr[i, 1]
        i0 = max(0, i - 4)
        i1 = min(n_b - 1, i + 4)
        dx = pts_arr[i1, 0] - pts_arr[i0, 0]
        dy = pts_arr[i1, 1] - pts_arr[i0, 1]
        seg_len = np.hypot(dx, dy)
        if seg_len < 1e-6:
            tx, ty = 0.0, 1.0
        else:
            tx, ty = dx / seg_len, dy / seg_len

        ny_raw = float(np.clip(tx if side == 'right' else -tx, 0.0, 1.0))
        ny = float(np.clip((ny_raw - 0.78) / 0.22, 0.0, 1.0))

        t = float(np.clip((by - y_vp) / denom, 0.0, 1.0))
        # Taper all the way toward vanishing point on straight roads (ny ~ 0) to prevent L-shape hooks,
        # while keeping full top_ratio on sharp horizontal curves (ny ~ 1)
        top_ratio_eff = 0.04 + (top_ratio - 0.04) * ny
        base_shift = shift_bottom * (top_ratio_eff + (1.0 - top_ratio_eff) * t)
        nx_scale = 1.0 - 0.65 * ny
        shift_x = base_shift * nx_scale

        # Bounded vertical inward drop proportional to horizontal bend (zero on straight roads,
        # zero at y = y_max so bottom stays anchored at (width/2, y_max))
        drop_y = 0.35 * ny * min(base_shift, 380.0) * (1.0 - 0.65 * t)

        sx = (bx + shift_x) if side == 'left' else (bx - shift_x)
        sy = min(float(y_max), by + drop_y)

        # When the boundary has exited the side of the frame (off-screen linear extrapolation),
        # bound outward lateral swing so a flat off-screen guardrail slope does not drag bottom points out of the ego lane
        if len(path_pts) > 0:
            prev_sx, prev_sy = float(path_pts[-1][0]), float(path_pts[-1][1])
            dy_step = max(1.0, sy - prev_sy)
            if side == 'right' and bx > float(width):
                max_sx_step = prev_sx + 0.55 * dy_step
                if sx > max_sx_step:
                    sx = max_sx_step
            elif side == 'left' and bx < 0.0:
                min_sx_step = prev_sx - 0.55 * dy_step
                if sx < min_sx_step:
                    sx = min_sx_step

        if da_bool is not None:
            # Vertical containment: if drop_y pushed (sx, sy) below a horizontal road curb, clamp upward
            if drop_y > 1.0 and 0 <= int(round(sx)) < width:
                cx = int(round(sx))
                col_run = _find_run(da_bool[:, cx], int(round(by)), search_dir=0)
                if col_run is not None:
                    da_top, da_bot = col_run
                    if da_bot < height - 1:
                        span_y = max(1.0, float(da_bot - da_top))
                        max_sy = float(da_bot) - ego_margin_ratio * span_y
                        if sy > max_sy:
                            sy = max(float(da_top), max_sy)

            # Horizontal containment: never cross the opposite drivable curb on row sy
            ry = int(np.clip(round(sy), 0, height - 1))
            if side == 'right':
                row_run = _find_run(da_bool[ry, :], int(np.clip(round(bx), 0, width - 1)), search_dir=-1)
                if row_run is not None and row_run[0] > 0:
                    da_l = float(row_run[0])
                    span_x = max(1.0, bx - da_l)
                    min_sx = da_l + ego_margin_ratio * span_x
                    if sx < min_sx:
                        sx = min_sx
            else:
                row_run = _find_run(da_bool[ry, :], int(np.clip(round(bx), 0, width - 1)), search_dir=1)
                if row_run is not None and row_run[1] < width - 1:
                    da_r = float(row_run[1])
                    span_x = max(1.0, da_r - bx)
                    max_sx = da_r - ego_margin_ratio * span_x
                    if sx > max_sx:
                        sx = max_sx

        path_pts.append([int(sx), int(sy)])
        if side == 'left':
            debug_pts.append((int(bx), int(by), None, None))
        else:
            debug_pts.append((None, None, int(bx), int(by)))

    if len(path_pts) >= 3:
        for idx_u in range(len(path_pts) - 3, -1, -1):
            if path_pts[idx_u][1] < y_vp + 0.30 * denom:
                prev_dx = float(path_pts[idx_u + 1][0] - path_pts[idx_u + 2][0])
                cur_dx = float(path_pts[idx_u][0] - path_pts[idx_u + 1][0])
                max_dx = max(55.0, 1.7 * abs(prev_dx))
                if abs(cur_dx) > max_dx:
                    path_pts[idx_u][0] = int(round(path_pts[idx_u + 1][0] + np.sign(cur_dx) * max_dx))

    if len(path_pts) < 2:
        return None

    order = np.argsort([p[1] for p in path_pts])
    path_pts = [path_pts[idx] for idx in order]
    debug_pts = [debug_pts[idx] for idx in order]
    return path_pts, debug_pts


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
BOTTOM_LINES_IMAGE_WIDE_THRESOLD = 0.50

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

# --- IPM (INVERSE PERSPECTIVE MAPPING / BIRD'S-EYE VIEW) MATRICES & PROJECTION ---
# Camera parameters: 1280x720, FOV 110 deg, pitch -15 deg, height 2.5m
# Ground plane projection removes perspective convergence so lane lines stay parallel
BEV_W = 400
BEV_H = 600
MAX_RELIABLE_BEV_DIST_M = 25.0  # Maximum forward ground distance (meters) where IPM homography is reliable
BEV_MIN_RELIABLE_Y = 221        # BEV Y coordinate corresponding to X = 25.0m (-14.975 * 25 + 595.5 = 221)
BEV_A_LONG = -14.97500006
BEV_B_LONG = 595.50749938
BEV_PX_PER_METER_LAT = 40.0
BEV_EGO_CENTER_X = BEV_W / 2.0  # 200.0 px
BEV_LAT_NORM_METERS = 4.0       # +/- 4.0m (~1 full lane + margin) -> [-1.0, 1.0]

# 10 fixed longitudinal anchors from 2.0m to 25.0m ahead
BEV_ANCHOR_X_M = np.linspace(2.0, MAX_RELIABLE_BEV_DIST_M, 10, dtype=np.float32)
BEV_ANCHOR_Y_PX = (BEV_A_LONG * BEV_ANCHOR_X_M + BEV_B_LONG).astype(np.float32)  # [565.6 .. 221.1]

_g_last_bev_metric_obs = None  # Stores (norm_lat_offsets_10, norm_valid_range_scalar)

def get_last_bev_metric_obs():
    """Returns (lat_offsets_norm [10], valid_range_norm [float]) in [-1, 1] and [0, 1]."""
    global _g_last_bev_metric_obs
    if _g_last_bev_metric_obs is None:
        return np.zeros(10, dtype=np.float32), 0.0
    return _g_last_bev_metric_obs

# --- OPENPILOT (SUPERCOMBO) INTEGRATION ---
try:
    import onnxruntime as ort
except ImportError:
    ort = None

openpilot_session = None
_g_op_prev_yuv = None
_g_op_gru_state = None
_g_op_traffic_conv = np.array([[1.0, 0.0]], dtype=np.float32)  # [1, 0] = Right-hand traffic
_g_op_desire = np.zeros((1, 8), dtype=np.float32)

# Openpilot's canonical 33 longitudinal distances (0m to 192m, quadratic spacing)
OP_X_IDXS = 192.0 * (np.arange(33, dtype=np.float32) / 32.0) ** 2
OP_IDX_N = 33


def reset_openpilot_state():
    """Call this on CARLA episode reset or when switching offline clips."""
    global _g_op_prev_yuv, _g_op_gru_state
    _g_op_prev_yuv = None
    _g_op_gru_state = np.zeros((1, 512), dtype=np.float32)


def init_openpilot_model(weight_path="supercombo.onnx"):
    global openpilot_session, current_weight_path, current_model_type
    if openpilot_session is not None and current_weight_path == weight_path:
        return
    if ort is None:
        raise ImportError("onnxruntime is required for openpilot mode: pip install onnxruntime-gpu")

    actual_path = weight_path
    if not os.path.exists(actual_path):
        rl_studio_base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        for p in [
            os.path.join(rl_studio_base, "envs/carla/utils/openpilot/weights", os.path.basename(weight_path)),
            os.path.join("envs/carla/utils/openpilot/weights", os.path.basename(weight_path)),
        ]:
            if os.path.exists(p):
                actual_path = p
                break

    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device.type != 'cpu' else ['CPUExecutionProvider']
    openpilot_session = ort.InferenceSession(actual_path, providers=providers)
    reset_openpilot_state()
    current_weight_path = weight_path
    current_model_type = 'openpilot'
    print(f"[INFO] Loaded Openpilot supercombo from {actual_path} on {openpilot_session.get_providers()[0]}")


def _bgr_to_openpilot_yuv(bgr_img, source_fov_deg=120.0, pitch_deg=-1.0, target_fov_deg=31.4):
    """
    Crops CARLA BGR image to match Openpilot's medmodel intrinsics (f=910 at 512x256 -> 31.4 deg FOV,
    horizon aligned at cy=128) and packs YUV420 in [0,0], [1,0], [0,1], [1,1], U, V channel order.
    """
    h, w = bgr_img.shape[:2]
    f_src = (w / 2.0) / np.tan(np.radians(source_fov_deg / 2.0))
    horizon_y_src = (h / 2.0) + f_src * np.tan(np.radians(pitch_deg))

    crop_w = 2.0 * f_src * np.tan(np.radians(target_fov_deg / 2.0))
    crop_h = crop_w * (256.0 / 512.0)

    x0 = int(round((w - crop_w) / 2.0))
    y0 = int(round(horizon_y_src - crop_h / 2.0))
    x1 = int(round(x0 + crop_w))
    y1 = int(round(y0 + crop_h))

    pad_top = max(0, -y0)
    if pad_top > 0:
        bgr_img = cv2.copyMakeBorder(bgr_img, pad_top, 0, 0, 0, cv2.BORDER_REPLICATE)
        y0 += pad_top
        y1 += pad_top

    cropped = bgr_img[max(0, y0):min(bgr_img.shape[0], y1), max(0, x0):min(bgr_img.shape[1], x1)]
    resized = cv2.resize(cropped, (512, 256), interpolation=cv2.INTER_AREA)
    yuv = cv2.cvtColor(resized, cv2.COLOR_BGR2YUV_I420)

    y_plane = yuv[:256, :]
    u_plane = yuv[256:320, :].reshape(128, 256)
    v_plane = yuv[320:384, :].reshape(128, 256)

    return np.stack([
        y_plane[0::2, 0::2],
        y_plane[1::2, 0::2],
        y_plane[0::2, 1::2],
        y_plane[1::2, 1::2],
        u_plane,
        v_plane,
    ], axis=0)  # (6, 128, 256) uint8


def detect_lanes_openpilot_agent(image, save_path_intermediate_dir=None, img_path=None, source_fov_deg=120.0):
    global _g_op_prev_yuv, _g_op_gru_state, _g_last_bev_debug_img, _g_last_bev_metric_obs

    if openpilot_session is None:
        init_openpilot_model("supercombo.onnx")

    base_name = Path(img_path).stem if img_path else "debug"
    orig_h, orig_w = image.shape[:2]

    curr_yuv = _bgr_to_openpilot_yuv(image, source_fov_deg=source_fov_deg)
    if _g_op_prev_yuv is None:
        _g_op_prev_yuv = curr_yuv.copy()
        _g_op_gru_state = np.zeros((1, 512), dtype=np.float32)

    # Concatenate [t-1, t] -> (1, 12, 128, 256)
    input_imgs = np.concatenate([_g_op_prev_yuv, curr_yuv], axis=0)[None, ...]
    _g_op_prev_yuv = curr_yuv

    if 'float' in openpilot_session.get_inputs()[0].type:
        input_imgs = input_imgs.astype(np.float32)

    outputs = openpilot_session.run(None, {
        'input_imgs': input_imgs,
        'desire': _g_op_desire,
        'traffic_convention': _g_op_traffic_conv,
        'initial_state': _g_op_gru_state,
    })[0]

    raw_out = outputs[0]
    _g_op_gru_state = raw_out[-512:].reshape(1, 512).astype(np.float32)

    # Parse speed-independent geometric lane_lines head (slice 4955..5483: 4 lines x 2 [mean/std] x 33 pts x 2 [y, z])
    ll_raw = raw_out[4955 : 4955 + 528].reshape(4, 2, OP_IDX_N, 2)
    near_left_y = ll_raw[1, 0, :, 0]
    near_right_y = ll_raw[2, 0, :, 0]
    center_y_m = 0.5 * (near_left_y + near_right_y)

    # Sample 10 evenly spaced forward distances inside your 2m..22m corridor
    target_x_m = np.linspace(2.0, MAX_RELIABLE_BEV_DIST_M, 10)
    target_y_m = np.interp(target_x_m, OP_X_IDXS, center_y_m)

    lat_norm = np.clip(target_y_m / BEV_LAT_NORM_METERS, -1.0, 1.0).astype(np.float32)
    _g_last_bev_metric_obs = (lat_norm, 1.0)

    # Convert metric (X_forward, Y_right) -> BEV pixels -> 2D camera (u, v)
    x_bev = 40.0 * target_y_m + (BEV_W / 2.0)
    y_bev = BEV_A_LONG * target_x_m + BEV_B_LONG
    bev_pts = np.column_stack((x_bev, y_bev)).astype(np.float32)

    cam_pts = project_points_to_camera(bev_pts)
    cam_pts[:, 0] = np.clip(cam_pts[:, 0], 0, orig_w - 1)
    cam_pts[:, 1] = np.clip(cam_pts[:, 1], 0, orig_h - 1)
    center_lanes = cam_pts.astype(np.int32)

    raw_errors = center_lanes[:, 0] - (orig_w // 2)
    weights = np.linspace(0.2, 1.0, len(raw_errors))
    distance_to_center = float(np.clip((np.sum(raw_errors * weights) / np.sum(weights)) / (orig_w // 4), -1.0, 1.0))

    bev_debug_img = np.zeros((BEV_H, BEV_W, 3), dtype=np.uint8)
    cv2.line(bev_debug_img, (BEV_W // 2, 0), (BEV_W // 2, BEV_H), (80, 80, 80), 1)
    for bx, by in bev_pts.astype(int):
        if 0 <= bx < BEV_W and 0 <= by < BEV_H:
            cv2.circle(bev_debug_img, (bx, by), 4, (0, 255, 255), -1)
    _g_last_bev_debug_img = bev_debug_img

    final_output_viz = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    cv2.polylines(final_output_viz, [center_lanes.reshape(-1, 1, 2)], False, (0, 255, 255), 3)
    for pt in center_lanes:
        cv2.circle(final_output_viz, (int(pt[0]), int(pt[1])), 5, (255, 0, 0), -1)

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_openpilot_bev.png"), bev_debug_img)
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_openpilot_2d.png"),
                    cv2.cvtColor(final_output_viz, cv2.COLOR_RGB2BGR))

    empty_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    return (empty_mask, distance_to_center, center_lanes, center_lanes, empty_mask,
            empty_mask, final_output_viz, final_output_viz, final_output_viz,
            None, None, 0, empty_mask, bev_debug_img, final_output_viz, None, None)

# Exact Analytical IPM Homography derived from physical CARLA camera calibration:
# Resolution 1280x720, FOV 120 deg, pitch -1.0 deg, location (x=0.3m, y=0.0m, z=2.5m)
# Guarantees that parallel lane lines remain mathematically 100% parallel (constant 140px width)
# across all distances from X=2m (bumper) to X=25m (reliable horizon).
def compute_ipm_matrices(fov_deg, pitch_deg=-1.0, cam_z=2.5, cam_x=0.3, W=1280.0, H=720.0, max_dist_m=MAX_RELIABLE_BEV_DIST_M):
    """
    Analytically compute the camera-to-BEV homography matrix (M_IPM), its inverse (M_IPM_INV),
    and the reliable horizon cutoff line (HORIZON_CAM_Y_MIN) at forward distance max_dist_m for any given FOV.
    """
    fov_rad = np.radians(float(fov_deg))
    f = (W / 2.0) / np.tan(fov_rad / 2.0)
    cu = W / 2.0
    cv = H / 2.0
    K = np.array([
        [f, 0.0, cu],
        [0.0, f, cv],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    theta = np.radians(float(pitch_deg))
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # Road (vehicle ground) to camera coordinate transformation (ground Z=0, cam mounted at cam_z)
    M_road2cam = np.array([
        [0.0, 1.0, 0.0],
        [sin_t, 0.0, cam_z * cos_t],
        [cos_t, 0.0, -cam_z * sin_t]
    ], dtype=np.float64)

    H_cam2road = np.linalg.inv(K @ M_road2cam)
    H_cam2road /= H_cam2road[2, 2]

    # Road coordinates to BEV pixel grid: 40 px/meter laterally, ~15 px/meter longitudinally
    a_long = -14.97500006
    b_long = 595.50749938
    M_road2bev = np.array([
        [0.0, 40.0, 200.0],
        [a_long, 0.0, b_long],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    m_ipm = M_road2bev @ H_cam2road
    m_ipm /= m_ipm[2, 2]

    m_ipm_inv = np.linalg.inv(m_ipm)
    m_ipm_inv /= m_ipm_inv[2, 2]

    # Reliable projection cutoff in camera pixel space at forward ground distance X = max_dist_m (25.0m)
    # Beyond ~25m, 1 camera vertical pixel stretches over >0.70m longitudinally in BEV, causing noisy smearing.
    y_cam_max = float(max_dist_m) * sin_t + cam_z * cos_t
    z_cam_max = float(max_dist_m) * cos_t - cam_z * sin_t
    v_reliable_cutoff = cv + f * (y_cam_max / z_cam_max)
    horizon_y_min = int(np.ceil(v_reliable_cutoff))

    return m_ipm.astype(np.float32), m_ipm_inv.astype(np.float32), horizon_y_min


def init_ipm_for_fov(fov_deg, pitch_deg=-1.0, cam_z=2.5, cam_x=0.3, W=1280.0, H=720.0, max_dist_m=MAX_RELIABLE_BEV_DIST_M):
    """
    Configures and updates global IPM homography matrices and horizon cutoff dynamically for a given FOV.
    """
    global M_IPM, M_IPM_INV, HORIZON_CAM_Y_MIN
    M_IPM, M_IPM_INV, HORIZON_CAM_Y_MIN = compute_ipm_matrices(fov_deg, pitch_deg, cam_z, cam_x, W, H, max_dist_m=max_dist_m)
    return M_IPM, M_IPM_INV, HORIZON_CAM_Y_MIN


M_IPM = np.array([
    [-2.82888286e-01, -5.65690401e-01,  3.81048503e+02],
    [ 0.00000000e+00, -1.68621270e+00,  6.35299755e+02],
    [ 0.00000000e+00, -2.82845200e-03,  1.00000000e+00]
], dtype=np.float32)

# (We are not using left/right cameras anymore since FOV is 120)
M_IPM_LEFT = None
M_IPM_RIGHT = None

M_IPM_INV = np.array([
    [ 2.32075232e-01, -1.07353555e+00,  5.93584954e+02],
    [ 0.00000000e+00, -5.93044993e-01,  3.76761339e+02],
    [ 0.00000000e+00, -1.67739930e-03,  1.00000000e+00]
], dtype=np.float32)

HORIZON_CAM_Y_MIN = 391  # Reliable 25m ground cutoff for 120 FOV, pitch -1.0 deg, location (x=0.3, z=2.5)

def project_points_to_bev(pts):
    """Transform points from 1280x720 camera coordinates into BEV space with horizon gating."""
    if pts is None or len(pts) == 0:
        return np.empty((0, 2), dtype=np.float32)
    pts_arr = np.array(pts, dtype=np.float32).reshape(-1, 2)

    # Drop any points at or above horizon before homography to prevent negative denominator wrap-around
    valid_cam = pts_arr[:, 1] >= HORIZON_CAM_Y_MIN
    if not np.any(valid_cam):
        return np.empty((0, 2), dtype=np.float32)

    pts_valid = pts_arr[valid_cam].reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(pts_valid, M_IPM).reshape(-1, 2)

    # Filter points that land outside legitimate forward ground space (enforce reliable BEV horizon)
    in_bounds = (transformed[:, 1] >= BEV_MIN_RELIABLE_Y) & (transformed[:, 1] <= BEV_H + 10) & \
                (transformed[:, 0] >= -100) & (transformed[:, 0] <= BEV_W + 100)
    return transformed[in_bounds]


def project_points_to_camera(pts):
    """Transform points from BEV space back into 1280x720 camera coordinates."""
    if pts is None or len(pts) == 0:
        return np.empty((0, 2), dtype=np.float32)
    pts_arr = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(pts_arr, M_IPM_INV)
    return transformed.reshape(-1, 2)


_g_last_bev_da_debug_img = None

def get_last_bev_da_debug_image():
    global _g_last_bev_da_debug_img
    return _g_last_bev_da_debug_img

def get_last_bev_debug_image():
    global _g_last_bev_debug_img
    return _g_last_bev_debug_img

def set_last_bev_debug_image(img):
    global _g_last_bev_debug_img
    _g_last_bev_debug_img = img


def extract_inner_spine_points(pts_array, ref_center_fn=None, default_center_x=200.0, max_line_width_px=10.0):
    """
    Extracts a strictly single-valued, physics-informed spine x = f(y) from a 2D point cloud.
    When lines branch, fork at entry/exit ramps, or hook backwards, multiple points exist at the
    same vertical coordinate y. This function clusters lateral points at each row y and selects the
    cluster closest to the lane center (with bottom-up persistence), discarding outer ramps and
    backwards-hooking artifacts.
    """
    if pts_array is None or len(pts_array) == 0:
        return np.empty((0, 2), dtype=np.float64)

    unique_ys = np.unique(pts_array[:, 1])
    if len(unique_ys) == 0:
        return np.empty((0, 2), dtype=np.float64)

    # Sort descending by y (bottom-up: starting from closest to the ego vehicle)
    sorted_ys = np.sort(unique_ys)[::-1]

    spine_ys = []
    spine_xs = []
    prev_x = None

    for uy in sorted_ys:
        xs = pts_array[pts_array[:, 1] == uy, 0].astype(np.float64)
        if len(xs) == 0:
            continue

        c_ref = float(ref_center_fn(uy)) if ref_center_fn is not None else float(default_center_x)

        if (np.max(xs) - np.min(xs)) <= max_line_width_px:
            # Single normal line stripe width: clean average
            chosen_x = float(np.mean(xs))
        else:
            # Multiple lines, bifurcation (entry/exit ramp), or wide gore area
            sorted_x = np.sort(xs)
            diffs = np.diff(sorted_x)
            split_indices = np.where(diffs > 4.5)[0] + 1
            clusters = np.split(sorted_x, split_indices)

            best_cluster = None
            best_score = float('inf')

            for cl in clusters:
                cl_mean = float(np.mean(cl))
                dist_to_center = abs(cl_mean - c_ref)
                continuity_penalty = 0.0
                if prev_x is not None:
                    continuity_penalty = abs(cl_mean - prev_x) * 1.5

                score = dist_to_center + continuity_penalty
                if score < best_score:
                    best_score = score
                    best_cluster = cl

            if best_cluster is not None and len(best_cluster) > 0:
                chosen_x = float(np.mean(best_cluster))
            else:
                # Solid wide paint with no gap: pick the inner edge facing the lane center
                if c_ref > np.mean(xs):
                    # Left boundary: inner edge is the rightmost edge
                    chosen_x = float(np.max(xs) - 3.0)
                else:
                    # Right boundary: inner edge is the leftmost edge
                    chosen_x = float(np.min(xs) + 3.0)

        spine_ys.append(float(uy))
        spine_xs.append(chosen_x)
        prev_x = chosen_x

    # Return sorted by ascending y (top-down as expected by polyfit and chaining)
    spine_ys = np.array(spine_ys[::-1], dtype=np.float64)
    spine_xs = np.array(spine_xs[::-1], dtype=np.float64)
    return np.column_stack((spine_xs, spine_ys))

class TemporalLaneTracker:
    """Smooths BEV centerline x-coordinates across frames and tracks live metric lane width."""
    def __init__(self, alpha: float = 0.65, default_lane_width_px: float = 140.0):
        self.alpha = alpha
        self.prev_xs: Optional[np.ndarray] = None
        self.prev_ys: Optional[np.ndarray] = None
        self.est_lane_width_px: float = default_lane_width_px

    def update_width(self, observed_width: float) -> None:
        if 90.0 <= observed_width <= 190.0:
            self.est_lane_width_px = 0.85 * self.est_lane_width_px + 0.15 * observed_width

    def smooth_centerline(self, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        if self.prev_xs is None or self.prev_ys is None or len(self.prev_xs) != len(xs):
            self.prev_ys = ys.copy()
            self.prev_xs = xs.copy()
            return xs
        if self.prev_ys[0] > self.prev_ys[-1]:
            aligned_prev_xs = np.interp(ys, self.prev_ys[::-1], self.prev_xs[::-1])
        else:
            aligned_prev_xs = np.interp(ys, self.prev_ys, self.prev_xs)
        smoothed_xs = self.alpha * xs + (1.0 - self.alpha) * aligned_prev_xs
        self.prev_ys = ys.copy()
        self.prev_xs = smoothed_xs.copy()
        return smoothed_xs


def _arc_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts.astype(np.float64), axis=0), axis=1)))


def compute_center_points_ipm(
    ll_segment: np.ndarray,
    drivable_mask: Optional[np.ndarray] = None,
    orig_width: int = 1280,
    orig_height: int = 720,
    final_hybrid_path_points: Optional[np.ndarray] = None,
    save_path_intermediate_dir: Optional[str] = None,
    base_name: Optional[str] = None,
    ll_segment_left: Optional[np.ndarray] = None,
    ll_segment_right: Optional[np.ndarray] = None,
    tracker: Optional[TemporalLaneTracker] = None,
) -> Tuple[Optional[np.ndarray], np.ndarray, Optional[np.ndarray], np.ndarray]:
    global _g_last_bev_da_debug_img, _g_last_bev_lane_mask

    ego_bev_center_x = BEV_W / 2.0  # 200.0 px
    expected_lane_width = tracker.est_lane_width_px if tracker is not None else 140.0  # ~3.5m in CARLA

    # =========================================================================
    # 0. CAMERA MASK HORIZON GATING & PERSPECTIVE WARP
    # =========================================================================
    def prep_and_warp(cam_mask: Optional[np.ndarray], homography: np.ndarray) -> Optional[np.ndarray]:
        if cam_mask is None:
            return None
        binary_ll = (cam_mask > 0).astype(np.uint8) * 255
        binary_ll[:HORIZON_CAM_Y_MIN, :] = 0
        warped = cv2.warpPerspective(binary_ll, homography, (BEV_W, BEV_H), flags=cv2.INTER_LINEAR)
        return (warped > 80).astype(np.uint8) * 255

    bev_binary = prep_and_warp(ll_segment, M_IPM)
    if bev_binary is None:
        bev_binary = np.zeros((BEV_H, BEV_W), dtype=np.uint8)

    for side_mask, side_H in ((ll_segment_left, M_IPM_LEFT), (ll_segment_right, M_IPM_RIGHT)):
        warped_side = prep_and_warp(side_mask, side_H)
        if warped_side is not None:
            bev_binary = cv2.bitwise_or(bev_binary, warped_side)

    dash_bridge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 25))
    clean_bev = cv2.morphologyEx(bev_binary, cv2.MORPH_CLOSE, dash_bridge_kernel)
    clean_bev[:BEV_MIN_RELIABLE_Y, :] = 0

    if BEV_H > 60:
        clean_bev[BEV_H - 60:, int(ego_bev_center_x - 25):int(ego_bev_center_x + 25)] = 0

    # =========================================================================
    # 1. DRIVABLE AREA EXTRACTION (CURVE-SAFE + VEHICLE-DENT AWARE)
    # =========================================================================
    da_left_edge_bev = None
    da_right_edge_bev = None
    da_valid_ys = None
    da_left_xs = None
    da_right_xs = None
    bev_da_debug_img = np.zeros((BEV_H, BEV_W, 3), dtype=np.uint8)

    if drivable_mask is not None and np.any(drivable_mask > 0):
        da_mask_clean = (drivable_mask > 0).astype(np.uint8) * 255
        da_mask_clean[:HORIZON_CAM_Y_MIN, :] = 0
        da_bev = cv2.warpPerspective(da_mask_clean, M_IPM, (BEV_W, BEV_H), flags=cv2.INTER_NEAREST)
        da_bev[:BEV_MIN_RELIABLE_Y, :] = 0

        bev_da_debug_img[da_bev > 0] = (80, 0, 80)

        num_labels_da, labels_da, stats_da, _ = cv2.connectedComponentsWithStats(da_bev, connectivity=8)
        ego_lbl = 0
        if num_labels_da > 1:
            ego_lbl = int(labels_da[BEV_H - 25, int(ego_bev_center_x)])
            if ego_lbl == 0:
                ego_lbl = int(np.argmax(stats_da[1:, cv2.CC_STAT_AREA]) + 1)

        if ego_lbl > 0:
            da_ego_binary = (labels_da == ego_lbl).astype(np.uint8)
            bev_da_debug_img[da_ego_binary > 0] = (140, 20, 140)

            # 2px vertical step down to BEV_H - 4 so horizontal foreground curbs on sharp turns get dense points
            bev_y_indices = np.arange(BEV_MIN_RELIABLE_Y, BEV_H - 4, 2)
            da_roi = da_ego_binary[bev_y_indices, :]
            row_counts = np.count_nonzero(da_roi, axis=1)
            valid_da_rows = np.where(row_counts > 10)[0]

            if len(valid_da_rows) >= 6:
                da_valid_ys = bev_y_indices[valid_da_rows]
                da_left_xs = np.argmax(da_roi[valid_da_rows], axis=1)
                da_right_xs = (BEV_W - 1) - np.argmax(da_roi[valid_da_rows, ::-1], axis=1)

                # Draw all raw DA edge points in red
                for x_raw, y_raw in zip(da_left_xs, da_valid_ys):
                    cv2.circle(bev_da_debug_img, (int(x_raw), int(y_raw)), 1, (0, 0, 255), -1)
                for x_raw, y_raw in zip(da_right_xs, da_valid_ys):
                    cv2.circle(bev_da_debug_img, (int(x_raw), int(y_raw)), 1, (0, 0, 255), -1)

                def sanitize_vehicle_dent(r_idx: np.ndarray, xs: np.ndarray, ys: np.ndarray, is_left: bool):
                    """
                    Preserves smooth straight & sharp-curve curbs, while trimming or rejecting
                    jagged/concave inward cutouts caused by leading or parked vehicles.
                    """
                    if len(r_idx) < 12:
                        # Short border-exiting turn curbs: never over-fit or shave them!
                        return r_idx, "OK"

                    r_xs = xs[r_idx].astype(np.float64)
                    r_ys = ys[r_idx].astype(np.float64)
                    y_span_r = float(r_ys[-1] - r_ys[0])
                    if y_span_r < 30.0:
                        return r_idx, "OK"

                    # 1. Check if the run has a concave vehicle pocket using a 2-pass outer quadratic envelope.
                    #    Quadratic (deg=2) naturally follows real road curves without shaving them!
                    w_env = np.ones_like(r_xs)
                    for _ in range(3):
                        p_env = np.polyfit(r_ys, r_xs, 2, w=w_env)
                        # Clamp quadratic curvature to physically plausible road curvature (<= 0.0055)
                        if abs(p_env[0]) > 0.0055:
                            p_env_lin = np.polyfit(r_ys, r_xs, 1, w=w_env)
                            p_env = np.array([0.0, p_env_lin[0], p_env_lin[1]])
                        pred_x = np.polyval(p_env, r_ys)
                        # Positive inward_dent = boundary bends INWARD toward road center (like a car silhouette)
                        inward_dent = (r_xs - pred_x) if is_left else (pred_x - r_xs)
                        w_env = np.where(inward_dent > 8.0, 0.05, 1.0)

                    # Trim points that dent inward > 14px from the smooth outer curve (salvages clean curb!)
                    keep = inward_dent <= 14.0
                    if not np.all(keep):
                        sp = np.where(~keep)[0]
                        sub_runs = [
                            sr[keep[sr]]
                            for sr in np.split(np.arange(len(r_idx)), sp + 1)
                            if len(sr[keep[sr]]) >= 5
                        ]
                        if not sub_runs:
                            return np.array([], dtype=int), "CAR_DENT"
                        best_sr = max(sub_runs, key=lambda sr: _arc_length(np.column_stack((r_xs[sr], r_ys[sr]))))
                        r_idx = r_idx[best_sr]
                        r_xs = xs[r_idx].astype(np.float64)
                        r_ys = ys[r_idx].astype(np.float64)

                    # 2. Pure-car silhouette check (when 100% of visible DA_R is just a curved car bumper/side):
                    #    A car silhouette hooks sharply inward AND back outward (non-monotonic C-shape with high
                    #    quadratic curvature toward ego + jagged tire/bumper steps).
                    if len(r_idx) >= 10 and (r_ys[-1] - r_ys[0]) >= 45.0:
                        p_q = np.polyfit(r_ys, r_xs, 2)
                        fit_res = float(np.mean(np.abs(np.polyval(p_q, r_ys) - r_xs)))
                        d2x = np.abs(np.diff(r_xs, n=2))
                        # Spike count: tire/bumper corners produce sharp 2nd-derivative spikes (> 6px)
                        corner_spikes = int(np.sum(d2x > 6.0))
                        # For DA_L (left), a C-shaped car bulge into the road has p_q[0] < -0.005;
                        # For DA_R (right), a C-shaped car bulge into the road has p_q[0] > +0.005.
                        inward_bulge_curv = (-p_q[0]) if is_left else p_q[0]

                        if (inward_bulge_curv > 0.0055 and fit_res > 2.8) or (fit_res > 5.5 and corner_spikes >= 2):
                            return np.array([], dtype=int), f"CAR_SILH(r={fit_res:.1f})"

                    return r_idx, "OK"

                def extract_da_edge(xs: np.ndarray, ys: np.ndarray, is_left: bool):
                    valid_mask = (xs > 8) & (xs < (BEV_W - 8))

                    # Split ONLY on image borders OR extreme single-row discontinuities (> 28px jump in 2px y,
                    # e.g. jumping straight onto a car roof/bumper), NEVER on smooth steep curves!
                    jump_break = np.zeros(len(xs), dtype=bool)
                    if len(xs) > 1:
                        dxs = np.abs(np.diff(xs.astype(np.float64)))
                        dys = np.abs(np.diff(ys.astype(np.float64)))
                        jump_break[1:] = (dys <= 4.0) & (dxs > 28.0)

                    clean_mask = valid_mask & (~jump_break)
                    splits = np.where(~clean_mask)[0]
                    runs = np.split(np.arange(len(xs)), splits + 1)
                    runs = [r[valid_mask[r]] for r in runs if len(r[valid_mask[r]]) >= 3]
                    if not runs:
                        return None, 0, 0.0, False, "NO_RUN"

                    best_pts = None
                    best_arc = -1.0
                    best_bexit = False
                    last_why = "SHORT"

                    for r_raw in runs:
                        r, why = sanitize_vehicle_dent(r_raw, xs, ys, is_left=is_left)
                        if len(r) < 3:
                            last_why = why
                            continue

                        pts = np.column_stack((xs[r], ys[r]))
                        arc_len = _arc_length(pts)

                        # Check border exit on either the sanitized run or its original anchor
                        hit_border = (
                            (r[0] > 0 and not valid_mask[r[0] - 1])
                            or (r[-1] < len(xs) - 1 and not valid_mask[r[-1] + 1])
                        )
                        near_ego = pts[-1, 1] >= (BEV_H - 75)
                        border_exit = bool(hit_border and near_ego)

                        min_pts = 3 if border_exit else 12
                        min_arc = 18.0 if border_exit else 50.0

                        if len(pts) >= min_pts and arc_len >= min_arc:
                            if arc_len > best_arc:
                                best_arc = arc_len
                                best_pts = pts
                                best_bexit = border_exit
                        else:
                            last_why = f"SHORT(p={len(pts)},a={int(arc_len)})"

                    if best_pts is not None:
                        return best_pts, len(best_pts), best_arc, best_bexit, "OK"
                    return None, 0, 0.0, False, last_why

                da_left_edge_bev, l_pts_n, l_arc, l_bexit, l_why = extract_da_edge(
                    da_left_xs, da_valid_ys, is_left=True
                )
                da_right_edge_bev, r_pts_n, r_arc, r_bexit, r_why = extract_da_edge(
                    da_right_xs, da_valid_ys, is_left=False
                )

                if da_left_edge_bev is not None:
                    for px, py in da_left_edge_bev.astype(int):
                        cv2.circle(bev_da_debug_img, (px, py), 2, (0, 255, 0), -1)
                else:
                    cv2.putText(
                        bev_da_debug_img,
                        f"L_REJ:{l_why}",
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.36,
                        (0, 0, 255),
                        1,
                    )

                if da_right_edge_bev is not None:
                    for px, py in da_right_edge_bev.astype(int):
                        cv2.circle(bev_da_debug_img, (px, py), 2, (0, 255, 0), -1)
                else:
                    cv2.putText(
                        bev_da_debug_img,
                        f"R_REJ:{r_why}",
                        (max(10, BEV_W - 210), 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.36,
                        (0, 0, 255),
                        1,
                    )

    if DEBUG_DRAW or save_path_intermediate_dir:
        cv2.line(bev_da_debug_img, (int(ego_bev_center_x), 0), (int(ego_bev_center_x), BEV_H), (255, 255, 255), 1)
        _g_last_bev_da_debug_img = bev_da_debug_img
        if save_path_intermediate_dir and base_name:
            cv2.imwrite(
                os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_1.5_drivable_area_bev.png"),
                bev_da_debug_img,
            )
        bev_debug_img = cv2.cvtColor(clean_bev, cv2.COLOR_GRAY2BGR)
    else:
        bev_debug_img = None

    def get_bev_lane_center_x(target_y: float) -> float:
        if da_valid_ys is not None and len(da_valid_ys) >= 8 and len(da_left_xs) == len(da_valid_ys):
            da_centers = 0.5 * (da_left_xs.astype(np.float64) + da_right_xs.astype(np.float64))
            return float(np.interp(target_y, da_valid_ys, da_centers, left=ego_bev_center_x, right=ego_bev_center_x))
        return float(ego_bev_center_x)

    def fit_physically_valid_poly(ys: np.ndarray, xs: np.ndarray):
        """Fits x = f(y) in BEV space with wide slope support for sharp horizontal turns."""
        if len(np.unique(ys)) < 2:
            return np.array([0.0, 0.0, float(np.mean(xs))], dtype=np.float64), 0.0

        y_span_fit = float(ys[-1] - ys[0])
        span = max(y_span_fit, 1.0)
        norm_w = 1.0 + 3.0 * (((ys - ys[0]) / span) ** 2)

        lin_fit = np.polyfit(ys, xs, 1, w=norm_w)
        lin_slope = float(np.clip(lin_fit[0], -6.50, 6.50))
        lin_intercept = float(np.average(xs, weights=norm_w) - lin_slope * np.average(ys, weights=norm_w))
        lin_poly = np.array([0.0, lin_slope, lin_intercept], dtype=np.float64)
        lin_res = float(np.mean(np.abs(np.polyval(lin_poly, ys) - xs)))

        if y_span_fit >= 40.0 and len(ys) >= 10:
            try:
                quad_fit = np.polyfit(ys, xs, 2, w=norm_w)
                quad_res = float(np.mean(np.abs(np.polyval(quad_fit, ys) - xs)))
                slope_bot = 2.0 * quad_fit[0] * ys[-1] + quad_fit[1]
                slope_top = 2.0 * quad_fit[0] * ys[0] + quad_fit[1]
                if (
                    abs(quad_fit[0]) <= 0.0065
                    and abs(slope_bot) <= 4.50
                    and abs(slope_top) <= 5.50
                    and lin_res > 1.2
                    and (lin_res - quad_res) > 0.35
                ):
                    return quad_fit, quad_res
            except Exception:
                pass

        return lin_poly, lin_res

    def build_chain_dict(pts_array: np.ndarray, chain_id, is_da: bool = False):
        if is_da:
            order = np.argsort(pts_array[:, 1])
            edge_pts = pts_array[order].astype(np.float64)
        else:
            edge_pts = extract_inner_spine_points(
                pts_array,
                ref_center_fn=get_bev_lane_center_x,
                default_center_x=ego_bev_center_x,
                max_line_width_px=10.0,
            )
            if len(edge_pts) < 2:
                unique_ys = np.unique(pts_array[:, 1])
                edge_xs = np.array(
                    [np.mean(pts_array[pts_array[:, 1] == uy, 0]) for uy in unique_ys], dtype=np.float64
                )
                edge_ys = unique_ys.astype(np.float64)
                edge_pts = np.column_stack((edge_xs, edge_ys))

        edge_xs = edge_pts[:, 0]
        edge_ys = edge_pts[:, 1]
        y_span_val = float(edge_ys[-1] - edge_ys[0])
        arc_len_val = _arc_length(edge_pts)
        poly, fit_res = fit_physically_valid_poly(edge_ys, edge_xs)
        k_end = min(4, len(edge_xs))
        y_min_v = float(edge_ys[0])
        y_max_v = float(edge_ys[-1])
        slope_top = float(np.clip(2.0 * poly[0] * y_min_v + poly[1], -6.0, 6.0))
        slope_bot = float(np.clip(2.0 * poly[0] * y_max_v + poly[1], -6.0, 6.0))
        return {
            "id": chain_id,
            "pts": edge_pts,
            "poly": poly,
            "fit_res": fit_res,
            "y_min": y_min_v,
            "y_max": y_max_v,
            "y_mid": float(np.mean(edge_ys)),
            "x_mid": float(np.mean(edge_xs)),
            "x_top": float(np.mean(edge_xs[:k_end])),
            "x_bot": float(np.mean(edge_xs[-k_end:])),
            "slope_top": slope_top,
            "slope_bot": slope_bot,
            "y_span": y_span_val,
            "arc_len": arc_len_val,
            "is_da": is_da,
        }

    def can_merge_segments(c_a: dict, c_b: dict):
        if c_a["y_mid"] >= c_b["y_mid"]:
            c_low, c_high = c_a, c_b
        else:
            c_low, c_high = c_b, c_a

        y_overlap = min(c_low["y_max"], c_high["y_max"]) - max(c_low["y_min"], c_high["y_min"])
        y_gap = max(c_low["y_min"], c_high["y_min"]) - min(c_low["y_max"], c_high["y_max"])

        if y_gap > 260.0:
            return None, float("inf")

        if y_overlap > 10.0:
            ov_ys = np.linspace(max(c_low["y_min"], c_high["y_min"]), min(c_low["y_max"], c_high["y_max"]), 5)
            lat_diff = float(np.mean(np.abs(np.polyval(c_low["poly"], ov_ys) - np.polyval(c_high["poly"], ov_ys))))
            if lat_diff > 26.0:
                return None, float("inf")
            hermite_err = lat_diff
        else:
            y_mid_gap = 0.5 * (c_low["y_min"] + c_high["y_max"])
            dy_gap = c_high["y_max"] - c_low["y_min"]
            chord_slope = (c_high["x_bot"] - c_low["x_top"]) / dy_gap if abs(dy_gap) >= 4.0 else 0.0
            if abs(chord_slope) > 4.50:
                return None, float("inf")

            w_low = float(np.clip((c_low["arc_len"] - 6.0) / 22.0, 0.25, 1.0))
            w_high = float(np.clip((c_high["arc_len"] - 6.0) / 22.0, 0.25, 1.0))
            s_low = w_low * c_low["slope_top"] + (1.0 - w_low) * chord_slope
            s_high = w_high * c_high["slope_bot"] + (1.0 - w_high) * chord_slope

            pred_low = c_low["x_top"] + s_low * (y_mid_gap - c_low["y_min"])
            pred_high = c_high["x_bot"] + s_high * (y_mid_gap - c_high["y_max"])
            hermite_err = abs(pred_low - pred_high)

            if hermite_err > (34.0 + 0.12 * max(0.0, y_gap)):
                return None, float("inf")

        comb_pts = np.vstack((c_low["pts"], c_high["pts"]))
        merged_cand = build_chain_dict(comb_pts, c_low["id"], is_da=False)
        res_low = float(np.mean(np.abs(np.polyval(merged_cand["poly"], c_low["pts"][:, 1]) - c_low["pts"][:, 0])))
        res_high = float(np.mean(np.abs(np.polyval(merged_cand["poly"], c_high["pts"][:, 1]) - c_high["pts"][:, 0])))

        if res_low <= 11.0 and res_high <= 11.0:
            cost = (res_low + res_high) + 0.35 * hermite_err + 0.04 * max(0.0, y_gap)
            return merged_cand, cost

        return None, float("inf")

    num_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(clean_bev, connectivity=8)
    raw_segments = []

    # 2A. Extract raw segments gated by arc-length (preserves horizontal sharp-turn lines)
    for cnt_idx in range(1, num_labels):
        if stats_cc[cnt_idx, cv2.CC_STAT_AREA] < 6:
            continue
        x0 = int(stats_cc[cnt_idx, cv2.CC_STAT_LEFT])
        y0 = int(stats_cc[cnt_idx, cv2.CC_STAT_TOP])
        w0 = int(stats_cc[cnt_idx, cv2.CC_STAT_WIDTH])
        h0 = int(stats_cc[cnt_idx, cv2.CC_STAT_HEIGHT])
        ys_local, xs_local = np.where(labels[y0:y0 + h0, x0:x0 + w0] == cnt_idx)
        cnt_pts = np.column_stack((xs_local + x0, ys_local + y0))

        spine_pts = extract_inner_spine_points(
            cnt_pts,
            ref_center_fn=get_bev_lane_center_x,
            default_center_x=ego_bev_center_x,
            max_line_width_px=10.0,
        )
        if len(spine_pts) < 3:
            unique_ys = np.unique(cnt_pts[:, 1])
            if len(unique_ys) < 2:
                continue
            spine_xs = np.array([np.mean(cnt_pts[cnt_pts[:, 1] == uy, 0]) for uy in unique_ys], dtype=np.float64)
            spine_pts = np.column_stack((spine_xs, unique_ys.astype(np.float64)))

        if _arc_length(spine_pts) < 20.0:
            continue

        if np.mean(spine_pts[:, 0]) < 4 or np.mean(spine_pts[:, 0]) > (BEV_W - 4):
            continue

        raw_segments.append(build_chain_dict(spine_pts, cnt_idx, is_da=False))

    # 2B. Iterative Bottom-Up Chain Clustering
    chains = sorted(raw_segments, key=lambda s: s["y_max"], reverse=True)
    merged_any = True
    while merged_any and len(chains) > 1:
        merged_any = False
        for i in range(len(chains)):
            c_low = chains[i]
            best_j = -1
            best_cost = float("inf")
            best_merged = None

            for j in range(len(chains)):
                if i == j or c_low["y_mid"] < chains[j]["y_mid"]:
                    continue
                merged_cand, cost = can_merge_segments(c_low, chains[j])
                if merged_cand is not None and cost < best_cost:
                    best_cost = cost
                    best_j = j
                    best_merged = merged_cand

            if best_j >= 0:
                chains[i] = best_merged
                chains.pop(best_j)
                merged_any = True
                break

    def interp_line_pts(cand: dict, y_targets: np.ndarray) -> np.ndarray:
        pts = cand["pts"]
        y_pts = pts[:, 1]
        x_pts = pts[:, 0]
        y_unq, unq_idx = np.unique(y_pts, return_inverse=True)
        if len(y_unq) < 2:
            return np.full_like(y_targets, float(np.mean(x_pts)), dtype=np.float64)
        x_unq = np.bincount(unq_idx, weights=x_pts) / np.bincount(unq_idx)

        poly = cand.get("poly", None)
        if poly is None or len(poly) < 2:
            poly, _ = fit_physically_valid_poly(y_unq.astype(np.float64), x_unq.astype(np.float64))

        xs = np.interp(y_targets, y_unq, x_unq)

        min_y = float(y_unq[0])
        max_y = float(y_unq[-1])
        mask_top = y_targets < min_y
        mask_bot = y_targets > max_y

        x_top_anchor = float(x_unq[0])
        x_bot_anchor = float(x_unq[-1])

        # --- TOP EXTENSION: Local Top-Points Constant-Curvature Arc ---
        if np.any(mask_top):
            dy_top = y_targets[mask_top] - min_y
            n_top = min(12, len(y_unq))
            if n_top >= 4:
                top_ys = y_unq[:n_top].astype(np.float64)
                top_xs = x_unq[:n_top].astype(np.float64)
                top_lin = np.polyfit(top_ys, top_xs, 1)
                local_slope_top = float(np.clip(top_lin[0], -6.0, 6.0))

                local_curvature = 0.0
                if n_top >= 6 and (top_ys[-1] - top_ys[0]) >= 20.0:
                    try:
                        top_quad = np.polyfit(top_ys, top_xs, 2)
                        if abs(top_quad[0]) <= 0.0045:
                            local_curvature = float(top_quad[0])
                    except Exception:
                        pass
                elif poly is not None and len(poly) == 3 and abs(poly[0]) <= 0.0040:
                    local_curvature = float(poly[0])

                xs[mask_top] = x_top_anchor + local_slope_top * dy_top + local_curvature * (dy_top ** 2)
            else:
                slope_at_top = (
                    float(np.clip(2.0 * poly[0] * min_y + poly[1], -6.0, 6.0))
                    if (poly is not None and len(poly) == 3)
                    else 0.0
                )
                xs[mask_top] = x_top_anchor + slope_at_top * dy_top

        # --- BOTTOM EXTENSION: Steep-Turn Aware Hood Tangent ---
        if np.any(mask_bot):
            dy_bot = y_targets[mask_bot] - max_y
            n_bot = min(10, len(y_unq))
            if n_bot >= 3:
                bot_lin = np.polyfit(y_unq[-n_bot:].astype(np.float64), x_unq[-n_bot:].astype(np.float64), 1)
                slope_at_bot = float(np.clip(bot_lin[0], -5.0, 5.0))
                xs[mask_bot] = x_bot_anchor + slope_at_bot * dy_bot
            elif poly is not None and len(poly) == 3:
                slope_at_bot = float(np.clip(2.0 * poly[0] * max_y + poly[1], -5.0, 5.0))
                xs[mask_bot] = x_bot_anchor + slope_at_bot * dy_bot
            else:
                xs[mask_bot] = x_bot_anchor

        return xs

    # 2C. Build unified candidate boundary list (Painted Chains + First-Class DA Edges down to 3 pts)
    bev_lines = []
    for ch in chains:
        if ch["arc_len"] < 20.0 or len(ch["pts"]) < 3:
            continue
        bev_lines.append({
            "pts": ch["pts"].astype(np.int32),
            "poly": ch["poly"],
            "y_min": ch["y_min"],
            "y_max": ch["y_max"],
            "y_span": ch["y_span"],
            "arc_len": ch["arc_len"],
            "is_da": False,
            "contour_id": f"L{ch['id']}",
            "discard_reason": "OTHER_LANE",
            "confidence": float(len(ch["pts"])) * max(ch["arc_len"], 25.0),
        })

    for da_pts, da_id in ((da_left_edge_bev, "DA_L"), (da_right_edge_bev, "DA_R")):
        if da_pts is not None and len(da_pts) >= 3:
            da_ch = build_chain_dict(da_pts, da_id, is_da=True)
            bev_lines.append({
                "pts": da_ch["pts"].astype(np.int32),
                "poly": da_ch["poly"],
                "y_min": da_ch["y_min"],
                "y_max": da_ch["y_max"],
                "y_span": da_ch["y_span"],
                "arc_len": da_ch["arc_len"],
                "is_da": True,
                "contour_id": da_id,
                "discard_reason": "DA_CAND",
                "confidence": 0.65 * float(len(da_pts)) * max(da_ch["arc_len"], 25.0),
            })

    # =========================================================================
    # 3. ROBUST CORRIDOR ELECTION (CURVE-SAFE + PARALLELISM WEIGHTED)
    # =========================================================================
    best_l = None
    best_r = None

    def lines_cross_each_other(cand_a: dict, cand_b: dict) -> bool:
        y_overlap_start = max(cand_a["y_min"], cand_b["y_min"])
        y_overlap_end = min(cand_a["y_max"], cand_b["y_max"])
        if y_overlap_end - y_overlap_start < 15:
            test_ys = np.linspace(
                max(min(cand_a["y_min"], cand_b["y_min"]), float(BEV_MIN_RELIABLE_Y)),
                min(max(cand_a["y_max"], cand_b["y_max"]), BEV_H - 20.0),
                12,
            )
        else:
            test_ys = np.linspace(y_overlap_start, y_overlap_end, 15)
        diff = interp_line_pts(cand_a, test_ys) - interp_line_pts(cand_b, test_ys)
        return bool((np.min(diff) * np.max(diff)) < 0)

    candidate_pairs = []
    for i, l_cand in enumerate(bev_lines):
        for j, r_cand in enumerate(bev_lines):
            if i == j:
                continue
            if l_cand["is_da"] and r_cand["is_da"]:
                continue
            if l_cand["contour_id"] == "DA_R" or r_cand["contour_id"] == "DA_L":
                continue

            eval_y_min = max(min(l_cand["y_min"], r_cand["y_min"]) - 15.0, float(BEV_MIN_RELIABLE_Y))
            eval_y_max = min(max(l_cand["y_max"], r_cand["y_max"]) + 15.0, BEV_H - 10.0)
            eval_ys = np.linspace(eval_y_min, eval_y_max, 15)

            lx = interp_line_pts(l_cand, eval_ys)
            rx = interp_line_pts(r_cand, eval_ys)
            widths = rx - lx

            if np.mean(widths) <= 35.0 or np.min(widths) <= 15.0:
                continue

            # Evaluate width consistency strictly inside true detected y-overlap (never penalize turn extrapolations!)
            ov_y0 = max(l_cand["y_min"], r_cand["y_min"])
            ov_y1 = min(l_cand["y_max"], r_cand["y_max"])
            width_std_penalty = 0.0
            if (ov_y1 - ov_y0) >= 35.0 and (l_cand["is_da"] or r_cand["is_da"]):
                ov_ys = np.linspace(ov_y0, ov_y1, 10)
                ov_widths = interp_line_pts(r_cand, ov_ys) - interp_line_pts(l_cand, ov_ys)
                ov_std = float(np.std(ov_widths))
                if ov_std > 28.0:
                    # Residual obstacle dent collapsing lane width inside direct overlap
                    continue
                width_std_penalty = ov_std * 0.8

            mean_w = float(np.mean(widths))
            width_err = abs(mean_w - expected_lane_width)

            y_ego_ref = min(max(eval_y_max, 450.0), BEV_H - 25.0)
            lx_ego = float(interp_line_pts(l_cand, np.array([y_ego_ref]))[0])
            rx_ego = float(interp_line_pts(r_cand, np.array([y_ego_ref]))[0])
            corridor_center_ego = 0.5 * (lx_ego + rx_ego)
            center_offset = abs(corridor_center_ego - ego_bev_center_x)

            # Soft straddle bonus (preserves sharp-turn recovery without hard-dropping curved corridors)
            ego_straddle_bonus = -45.0 if (lx_ego - 25.0 <= ego_bev_center_x <= rx_ego + 25.0) else 25.0

            pair_score = (
                (width_err * 1.5)
                + width_std_penalty
                + (center_offset * 0.6)
                + ego_straddle_bonus
                - (l_cand["confidence"] + r_cand["confidence"]) * 0.001
            )
            candidate_pairs.append((pair_score, l_cand, r_cand, mean_w))

    if candidate_pairs:
        candidate_pairs.sort(key=lambda x: x[0])
        _, best_l, best_r, observed_w = candidate_pairs[0]
        best_l["discard_reason"] = "ELECTED_DA_L" if best_l["is_da"] else "ELECTED_LEFT"
        best_r["discard_reason"] = "ELECTED_DA_R" if best_r["is_da"] else "ELECTED_RIGHT"
        if tracker is not None and not best_l["is_da"] and not best_r["is_da"]:
            tracker.update_width(observed_w)
    else:
        valid_standalone = [
            l for l in bev_lines if l["arc_len"] >= 20.0 and l["contour_id"] != "DA_L"
        ]
        sorted_lines = sorted(valid_standalone, key=lambda l: l["confidence"], reverse=True)
        if sorted_lines:
            primary = sorted_lines[0]
            if primary["contour_id"] == "DA_R":
                best_r = primary
                best_r["discard_reason"] = "FALLBACK_DA_R"
            else:
                actual_bot_x = float(primary["pts"][-1, 0])
                local_road_center = get_bev_lane_center_x(primary["y_max"])
                if actual_bot_x < local_road_center:
                    best_l = primary
                    best_l["discard_reason"] = "FALLBACK_LEFT"
                else:
                    best_r = primary
                    best_r["discard_reason"] = "FALLBACK_RIGHT"
        elif da_left_edge_bev is not None:
            da_l_only = [l for l in bev_lines if l["contour_id"] == "DA_L"]
            if da_l_only:
                best_l = da_l_only[0]
                best_l["discard_reason"] = "FALLBACK_DA_L"

    # 3B. Post-Election Collinear & Curvilinear Dash Absorption
    remaining_bev_lines = []
    for other in bev_lines:
        if other is best_l or other is best_r or other.get("is_da", False):
            remaining_bev_lines.append(other)
            continue
        other_chain = build_chain_dict(other["pts"], other["contour_id"], is_da=False)

        if best_l is not None and not best_l.get("is_da", False):
            best_l_chain = build_chain_dict(best_l["pts"], best_l["contour_id"], is_da=False)
            merged_l_cand, _ = can_merge_segments(best_l_chain, other_chain)
            if merged_l_cand is not None:
                trial_l = dict(
                    best_l,
                    pts=merged_l_cand["pts"].astype(np.int32),
                    poly=merged_l_cand["poly"],
                    y_min=merged_l_cand["y_min"],
                    y_max=merged_l_cand["y_max"],
                    y_span=merged_l_cand["y_span"],
                    arc_len=merged_l_cand["arc_len"],
                )
                if best_r is None or not lines_cross_each_other(trial_l, best_r):
                    best_l.update(trial_l)
                    continue

        if best_r is not None and not best_r.get("is_da", False):
            best_r_chain = build_chain_dict(best_r["pts"], best_r["contour_id"], is_da=False)
            merged_r_cand, _ = can_merge_segments(best_r_chain, other_chain)
            if merged_r_cand is not None:
                trial_r = dict(
                    best_r,
                    pts=merged_r_cand["pts"].astype(np.int32),
                    poly=merged_r_cand["poly"],
                    y_min=merged_r_cand["y_min"],
                    y_max=merged_r_cand["y_max"],
                    y_span=merged_r_cand["y_span"],
                    arc_len=merged_r_cand["arc_len"],
                )
                if best_l is None or not lines_cross_each_other(best_l, trial_r):
                    best_r.update(trial_r)
                    continue

        remaining_bev_lines.append(other)
    bev_lines = remaining_bev_lines

    # =========================================================================
    # DYNAMIC HORIZON BOUNDS & LANE CORRIDOR MASK
    # =========================================================================
    dynamic_bev_far_y = float(BEV_MIN_RELIABLE_Y + 15)
    if da_valid_ys is not None and len(da_valid_ys) >= 6:
        dynamic_bev_far_y = float(np.clip(np.min(da_valid_ys), float(BEV_MIN_RELIABLE_Y), 440.0))

    dynamic_cam_min_y = max(orig_height * ROI_TOP_RATIO_BEV, float(HORIZON_CAM_Y_MIN + 5))
    if drivable_mask is not None and np.any(drivable_mask > 0):
        da_row_counts = np.count_nonzero(drivable_mask, axis=1)
        valid_cam_rows = np.where(da_row_counts >= 60)[0]
        if len(valid_cam_rows) > 0:
            dynamic_cam_min_y = max(float(valid_cam_rows.min()), float(HORIZON_CAM_Y_MIN + 5))

    bev_lane_mask = np.zeros((BEV_H, BEV_W), dtype=np.uint8)
    if best_l is not None and best_r is not None:
        corridor_ys = np.linspace(BEV_H - 20, dynamic_bev_far_y, 100, dtype=np.float32)
        corridor_left_xs = interp_line_pts(best_l, corridor_ys) + 5.0
        corridor_right_xs = interp_line_pts(best_r, corridor_ys) - 5.0
        corridor_widths = corridor_right_xs - corridor_left_xs

        if (
            np.all(np.isfinite(corridor_left_xs))
            and np.all(np.isfinite(corridor_right_xs))
            and np.all(corridor_widths >= 70.0)
            and np.all(corridor_widths <= 210.0)
        ):
            left_poly_pts = np.column_stack((corridor_left_xs, corridor_ys))
            right_poly_pts = np.column_stack((corridor_right_xs, corridor_ys))
            corridor_polygon = np.vstack((left_poly_pts, right_poly_pts[::-1]))
            corridor_polygon[:, 0] = np.clip(corridor_polygon[:, 0], 0, BEV_W - 1)
            corridor_polygon[:, 1] = np.clip(corridor_polygon[:, 1], 0, BEV_H - 1)
            cv2.fillPoly(bev_lane_mask, [corridor_polygon.astype(np.int32)], 255)

    _g_last_bev_lane_mask = bev_lane_mask.copy()

    # =========================================================================
    # DRAW ALL CANDIDATES & ELECTED BOUNDARIES ON BEV DEBUG CANVAS
    # =========================================================================
    if bev_debug_img is not None:
        cv2.line(bev_debug_img, (0, BEV_MIN_RELIABLE_Y), (BEV_W, BEV_MIN_RELIABLE_Y), (50, 50, 90), 1)
        y_ext_samples = np.linspace(BEV_H - 10, BEV_MIN_RELIABLE_Y, 60)

        for l in bev_lines:
            is_left = best_l is not None and l["contour_id"] == best_l["contour_id"]
            is_right = best_r is not None and l["contour_id"] == best_r["contour_id"]

            if is_left:
                col_pts, col_ext = (255, 120, 0), (255, 160, 50)
            elif is_right:
                col_pts, col_ext = (0, 165, 255), (50, 180, 255)
            else:
                col_pts, col_ext = (120, 120, 120), (70, 70, 70)

            for p in l["pts"]:
                if 0 <= p[0] < BEV_W and 0 <= p[1] < BEV_H:
                    cv2.circle(bev_debug_img, (int(p[0]), int(p[1])), 1, col_pts, -1)

            xs_ext = interp_line_pts(l, y_ext_samples)
            step = 1 if (is_left or is_right) else 3
            for ex, ey in zip(xs_ext.astype(int)[::step], y_ext_samples.astype(int)[::step]):
                if 0 <= ex < BEV_W and 0 <= ey < BEV_H:
                    bev_debug_img[ey, ex] = col_ext

            mid_idx = len(l["pts"]) // 2
            tag_x, tag_y = int(l["pts"][mid_idx, 0]), int(l["pts"][mid_idx, 1])
            arc_int = int(l.get("arc_len", 0))
            tag_text = f"{l['contour_id']}[{arc_int}px y:{int(l['y_min'])}-{int(l['y_max'])}]:{l.get('discard_reason', '')}"
            tag_col = (0, 255, 0) if (is_left or is_right) else (140, 140, 200)
            cv2.putText(
                bev_debug_img,
                tag_text,
                (min(max(tag_x - 45, 5), BEV_W - 170), tag_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.28,
                tag_col,
                1,
                cv2.LINE_AA,
            )

    # =========================================================================
    # 4. FORMULATE & SMOOTH METRIC CENTER PATH
    # =========================================================================
    dense_bev_pts = None
    raw_bev_center_pts = None
    bev_y_samples = np.linspace(BEV_H - 20, dynamic_bev_far_y, 50)

    if best_l is not None and best_r is not None:
        lx_ext = interp_line_pts(best_l, bev_y_samples)
        rx_ext = interp_line_pts(best_r, bev_y_samples)
        center_xs = 0.5 * (lx_ext + rx_ext)
        if tracker is not None:
            center_xs = tracker.smooth_centerline(bev_y_samples, center_xs)
        dense_bev_pts = np.column_stack((center_xs, bev_y_samples)).astype(np.float32)

        overlap_y_min = max(best_l["y_min"], best_r["y_min"])
        overlap_y_max = min(best_l["y_max"], best_r["y_max"])
        if overlap_y_max > overlap_y_min + 15:
            sample_ys_raw = np.linspace(overlap_y_min, overlap_y_max, 25)
            raw_bev_center_pts = np.column_stack((
                0.5 * (interp_line_pts(best_l, sample_ys_raw) + interp_line_pts(best_r, sample_ys_raw)),
                sample_ys_raw,
            )).astype(np.float32)

    elif best_l is not None or best_r is not None:
        half_lane_px = 0.5 * (tracker.est_lane_width_px if tracker is not None else expected_lane_width)
        if best_l is not None:
            center_xs = interp_line_pts(best_l, bev_y_samples) + half_lane_px
        else:
            center_xs = interp_line_pts(best_r, bev_y_samples) - half_lane_px
        if tracker is not None:
            center_xs = tracker.smooth_centerline(bev_y_samples, center_xs)
        dense_bev_pts = np.column_stack((center_xs, bev_y_samples)).astype(np.float32)

    elif final_hybrid_path_points is not None and len(final_hybrid_path_points) >= 4:
        cam_pts_bev = project_points_to_bev(final_hybrid_path_points)
        if len(cam_pts_bev) >= 4:
            raw_bev_center_pts = cam_pts_bev.copy()
            p = np.polyfit(cam_pts_bev[:, 1], cam_pts_bev[:, 0], 2)
            bev_x_samples = np.polyval(p, bev_y_samples)
            if tracker is not None:
                bev_x_samples = tracker.smooth_centerline(bev_y_samples, bev_x_samples)
            dense_bev_pts = np.column_stack((bev_x_samples, bev_y_samples)).astype(np.float32)

    raw_cam_center_pts = None
    if raw_bev_center_pts is not None and len(raw_bev_center_pts) > 0:
        raw_cam_proj = project_points_to_camera(raw_bev_center_pts.astype(np.float32))
        valid_raw_cam = (
            (raw_cam_proj[:, 1] >= dynamic_cam_min_y)
            & (raw_cam_proj[:, 1] <= orig_height)
            & (raw_cam_proj[:, 0] >= -50)
            & (raw_cam_proj[:, 0] <= orig_width + 50)
        )
        raw_cam_center_pts = raw_cam_proj[valid_raw_cam].astype(np.int32)

    # Draw Center Path (Cyan Dots) & Reproject to 2D Camera Frame
    global _g_last_bev_metric_obs
    # Draw Center Path (Cyan Dots) & Reproject to 2D Camera Frame
    if dense_bev_pts is not None and len(dense_bev_pts) >= 4:
        if bev_debug_img is not None:
            for pt in dense_bev_pts:
                px, py = int(pt[0]), int(pt[1])
                if 0 <= px < BEV_W and 0 <= py < BEV_H:
                    cv2.circle(bev_debug_img, (px, py), 2, (255, 255, 0), -1)

        dense_cam_pts = project_points_to_camera(dense_bev_pts)
        cam_y_min_target = dynamic_cam_min_y
        cam_y_max_target = orig_height - BOTTOM_CROP_MARGIN

        valid_mask = (
                (dense_cam_pts[:, 1] >= cam_y_min_target)
                & (dense_cam_pts[:, 1] <= (cam_y_max_target + 20))
                & (dense_cam_pts[:, 0] >= -100)
                & (dense_cam_pts[:, 0] <= orig_width + 100)
        )

        valid_cam = dense_cam_pts[valid_mask]
        if len(valid_cam) >= 4:
            effective_top_y = max(cam_y_min_target, float(valid_cam[:, 1].min()))
            # Top-to-Bottom ordering: index 0 = horizon, index 9 = near bumper
            target_ys = np.linspace(effective_top_y, cam_y_max_target, 10).astype(np.float32)
            valid_cam_sorted = valid_cam[valid_cam[:, 1].argsort()[::-1]]
            interp_xs = np.interp(target_ys, valid_cam_sorted[:, 1][::-1], valid_cam_sorted[:, 0][::-1])
            reprojected_center_lanes = np.column_stack((interp_xs.astype(np.int32), target_ys.astype(np.int32)))
            return reprojected_center_lanes, bev_debug_img, raw_cam_center_pts, bev_da_debug_img

    return None, bev_debug_img, raw_cam_center_pts, bev_da_debug_img

def detect_lanes_yolop_bev_agent(image, save_path_intermediate_dir=None, img_path=None,
                                             force_drivable_fallback=False, force_classical_fallback=False,
                                             reference_point=None, prev_left_contour=None, prev_right_contour=None,
                                             capture_broken_imgs=False, use_multiple_models=False, force_single_line=False,
                                             image_left=None, image_right=None):
    t_start = time.time()
    base_name = Path(img_path).stem if img_path else "debug"

    orig_height, orig_width = image.shape[:2]
    t_roi = time.time()

    # Step 1 & 2: Calculate both drivable area and lines
    with torch.no_grad():
        if use_multiple_models:
            da_seg_out, ll_seg_out, resized_image, metadata = run_yolop_multiple_inference(image)
        else:
            da_seg_out, ll_seg_out, resized_image, metadata = run_yolop_inference(image)
        t_inference = time.time()

        ll_segment = detect_yolop_lines(image, force_classical_fallback,
                                        ll_seg_out_from_inference=ll_seg_out, metadata=metadata)

        ll_segment_left = None
        if image_left is not None:
            _, ll_seg_out_left, _, meta_left = run_yolop_inference(image_left)
            ll_segment_left = detect_yolop_lines(image_left, force_classical_fallback, ll_seg_out_from_inference=ll_seg_out_left, metadata=meta_left)

        ll_segment_right = None
        if image_right is not None:
            _, ll_seg_out_right, _, meta_right = run_yolop_inference(image_right)
            ll_segment_right = detect_yolop_lines(image_right, force_classical_fallback, ll_seg_out_from_inference=ll_seg_out_right, metadata=meta_right)

        t_lines_post = time.time()

        drivable_mask = process_yolop_drivable_output(da_seg_out, metadata)
        t_da_post = time.time()

    height, width = ll_segment.shape
    valid_y_bottom = height - BOTTOM_CROP_MARGIN

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_0_raw_line_mask.png"), ll_segment)
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_clean_joined_mask.png"), ll_segment)

    final_mask_image = ll_segment
    final_hybrid_path_points_from_tracker = None
    candidates_viz_from_tracker = None
    da_cam_view_viz = None

    if save_path_intermediate_dir:
        final_mask_image = ll_segment.copy()
        lines_debug_viz_from_tracker = np.zeros_like(image)
        all_extended_lines_mask_from_tracker = np.zeros_like(ll_segment)
        candidates_viz_from_tracker = image.copy()

        # -----------------------------------------------------------------
        # 2D CAMERA PERSPECTIVE DRIVABLE AREA OVERLAY
        # -----------------------------------------------------------------
        da_cam_view_viz = image.copy()
        if drivable_mask is not None and np.any(drivable_mask > 0):
            da_tint = image.copy()
            da_tint[drivable_mask > 0] = (0, 180, 0)
            cv2.addWeighted(da_tint, 0.45, da_cam_view_viz, 0.55, 0, da_cam_view_viz)

            da_contours, _ = cv2.findContours((drivable_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                              cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(da_cam_view_viz, da_contours, -1, (0, 255, 255), 2)

        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_1.6_drivable_area_cam_2d.png"),
                    da_cam_view_viz)
    t_boundaries = time.time()

    used_drivable_fallback = False
    final_mask = final_mask_image

    # Step 4: Calculate 10 points and distance via IPM Homography (Bird's-Eye View)
    center_lanes = []
    distance_to_center = 1.0

    ipm_center_lanes, bev_debug_img, raw_cam_center_pts, bev_da_debug_img = compute_center_points_ipm(
        ll_segment, drivable_mask=drivable_mask,
        orig_width=orig_width, orig_height=orig_height,
        final_hybrid_path_points=final_hybrid_path_points_from_tracker,
        save_path_intermediate_dir=save_path_intermediate_dir,
        base_name=base_name,
        ll_segment_left=ll_segment_left,
        ll_segment_right=ll_segment_right
    )

    global _g_last_valid_agent_centers, _g_agent_dropout_count

    if ipm_center_lanes is not None and len(ipm_center_lanes) == 10:
        center_lanes = ipm_center_lanes
        _g_last_valid_agent_centers = np.array(ipm_center_lanes).copy()
        _g_agent_dropout_count = 0

    # Hold last valid centers up to 5 frames; after that, report explicit failure (-1)
    perception_lost = False
    if len(center_lanes) == 0:
        if _g_last_valid_agent_centers is not None and _g_agent_dropout_count < 5:
            _g_agent_dropout_count += 1
            center_lanes = np.array(_g_last_valid_agent_centers).copy()
        else:
            perception_lost = True
            center_lanes = np.full((10, 2), -1, dtype=np.int32)

    global _g_last_bev_debug_img
    _g_last_bev_debug_img = bev_debug_img

    if save_path_intermediate_dir and bev_debug_img is not None:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_1.8_bev_projection.png"), bev_debug_img)

    if not perception_lost:
        # Temporal filter and Cubic Spline smoothing
        center_lanes = apply_temporal_filter_and_spline_smoothing(center_lanes, orig_width, orig_height)

        # Compute lateral distance to center (index 0 = horizon -> weight 0.2, index 9 = bumper -> weight 1.0)
        raw_errors = (center_lanes[:, 0] - (orig_width // 2))
        weights = np.linspace(0.2, 1.0, len(raw_errors))
        weighted_error = np.sum(raw_errors * weights) / np.sum(weights)
        distance_to_center = float(np.clip(weighted_error / (orig_width // 4), -1.0, 1.0))
    else:
        distance_to_center = 1.0

    if DEBUG_DRAW or save_path_intermediate_dir or used_drivable_fallback:
        final_output_viz = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        final_output_viz = image[:, :, ::-1]

    if used_drivable_fallback:
        final_output_viz[drivable_mask > 0] = [128, 0, 128]
        if capture_broken_imgs:
            img_save = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/zero_lines/{int(time.time()*1000)}.png"
            os.makedirs(os.path.dirname(img_save), exist_ok=True)
            cv2.imwrite(img_save, image)
            cv2.imwrite(img_save.replace('.png', '_viz.png'), cv2.cvtColor(final_output_viz, cv2.COLOR_RGB2BGR))

    if DEBUG_DRAW and raw_cam_center_pts is not None and len(raw_cam_center_pts) > 0:
        for rp in raw_cam_center_pts:
            rx, ry = int(rp[0]), int(rp[1])
            if 0 <= rx < orig_width and 0 <= ry < orig_height:
                cv2.circle(final_output_viz, (rx, ry), 5, (0, 0, 0), -1)
                cv2.circle(final_output_viz, (rx, ry), 3, (139, 69, 19), -1)

    if DEBUG_DRAW and not perception_lost and len(center_lanes) > 0:
        pts = np.array(center_lanes, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(final_output_viz, [pts], isClosed=False, color=(255, 255, 0), thickness=3)

        global _g_last_raw_points, _g_last_point_status, _g_last_filtered_points
        if _g_last_raw_points is not None and _g_last_point_status is not None:
            for i in range(10):
                rx, ry = int(_g_last_raw_points[i, 0]), int(_g_last_raw_points[i, 1])
                is_accepted = _g_last_point_status[i]
                if is_accepted:
                    cv2.circle(final_output_viz, (rx, ry), 6, (0, 255, 0), -1)
                else:
                    cv2.circle(final_output_viz, (rx, ry), 6, (255, 0, 255), 2)
                    cv2.line(final_output_viz, (rx - 4, ry - 4), (rx + 4, ry + 4), (255, 0, 255), 2)
                    cv2.line(final_output_viz, (rx + 4, ry - 4), (rx - 4, ry + 4), (255, 0, 255), 2)
                    if _g_last_filtered_points is not None:
                        px, py = int(_g_last_filtered_points[i, 0]), int(_g_last_filtered_points[i, 1])
                        cv2.circle(final_output_viz, (px, py), 6, (0, 255, 0), 2)
        else:
            for p in center_lanes:
                cv2.circle(final_output_viz, (int(p[0]), int(p[1])), 5, (255, 0, 0), -1)

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_3_final_output.png"),
                    cv2.cvtColor(final_output_viz, cv2.COLOR_RGB2BGR))

    t_end = time.time()
    detect_lanes_yolop_bev_agent.last_timings = {
        "yolop_inference_ms": (t_inference - t_roi) * 1000.0,
        "lines_post_ms": (t_lines_post - t_inference) * 1000.0,
        "drivable_post_ms": (t_da_post - t_lines_post) * 1000.0,
        "centerlane_extraction_ms": (t_end - t_da_post) * 1000.0,
        "perception_total_ms": (t_end - t_start) * 1000.0,
    }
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

    tracking_failed = (center_lanes is None or len(center_lanes) == 0 or perception_lost)

    if tracking_failed:
        return (np.zeros_like(final_mask), 1.0, center_lanes, center_lanes, np.zeros_like(final_mask),
                np.zeros_like(final_mask), final_output_viz, final_output_viz,
                candidates_viz_from_tracker,
                1 if used_drivable_fallback else 0, drivable_mask, bev_da_debug_img,
                da_cam_view_viz, ll_segment_left, ll_segment_right)

    return ((final_mask / 255).astype(np.uint8), distance_to_center, center_lanes, center_lanes, ll_segment,
            all_extended_lines_mask_from_tracker if 'all_extended_lines_mask_from_tracker' in locals() else np.zeros_like(
                final_mask),
            final_output_viz,
            lines_debug_viz_from_tracker if 'lines_debug_viz_from_tracker' in locals() else np.zeros_like(final_mask),
            candidates_viz_from_tracker,
            1 if used_drivable_fallback else 0, drivable_mask, bev_da_debug_img,
            da_cam_view_viz, ll_segment_left, ll_segment_right)


def detect_lanes_yolop_clean_optimized_agent(image, save_path_intermediate_dir=None, img_path=None,
                                             force_drivable_fallback=False, force_classical_fallback=False,
                                             reference_point=None, prev_left_contour=None, prev_right_contour=None,
                                             capture_broken_imgs=False, use_multiple_models=False,
                                             force_single_line=False, center_is_current=None):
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
        if ENABLE_JUNCTION_SEVERING:
            from skimage.morphology import skeletonize
            small_mask = cv2.resize(ll_segment, (width // 2, height // 2), interpolation=cv2.INTER_NEAREST)
            sh_s, sw_s = small_mask.shape
            s_rows = np.flatnonzero(np.any(small_mask, axis=1))
            if len(s_rows) > 0:
                sy0 = max(0, int(s_rows[0]) - 10)
                sy1 = min(sh_s, int(s_rows[-1]) + 11)
                s_cols = np.flatnonzero(np.any(small_mask[sy0:sy1], axis=0))
                sx0 = max(0, int(s_cols[0]) - 10)
                sx1 = min(sw_s, int(s_cols[-1]) + 11)
                small_roi = cv2.morphologyEx(
                    small_mask[sy0:sy1, sx0:sx1],
                    cv2.MORPH_CLOSE,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                )
                skel_roi = skeletonize(small_roi // 255, method='zhang').astype(np.uint8) * 255
                kernel3x3 = np.ones((3, 3), dtype=np.uint8)
                for _ in range(5):
                    neighbor_count = cv2.filter2D(skel_roi // 255, -1, kernel3x3)
                    endpoints = (neighbor_count == 2) & (skel_roi > 0)
                    skel_roi[endpoints] = 0
                small_skeleton = np.zeros_like(small_mask)
                small_skeleton[sy0:sy1, sx0:sx1] = skel_roi
            else:
                small_skeleton = np.zeros_like(small_mask)

            # --- PRE-PROCESSING PLAN A: JUNCTION SEVERING ---
            ll_segment = pre_sever_junctions_optimized(ll_segment, small_skeleton, save_path_intermediate_dir, base_name)

        # --- POST-PROCESSING PLAN B: DASHLINE JOINER ---
        # We apply the perspective-aware dashed-line jointer BEFORE passing to the boundaries extractor.
        ll_segment = join_dashed_lines(ll_segment, save_path_intermediate_dir, base_name)

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_clean_joined_mask.png"), ll_segment)

    # Use the simplified line-finding logic which now only extends lines
    final_mask_image, _, _, _, _, _, final_hybrid_path_points_from_tracker, lines_debug_viz_from_tracker, all_paths_viz_from_tracker, all_extended_lines_mask_from_tracker, candidates_viz_from_tracker, best_left_raw, best_right_raw = _find_and_draw_lane_boundaries(
        ll_segment, save_path_intermediate_dir, base_name, reference_point=reference_point, drivable_mask=drivable_mask,
        prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour, valid_y_bottom=valid_y_bottom,
        capture_broken_imgs=capture_broken_imgs, image=image, force_single_line=force_single_line, allow_da_mixing=True,
        center_is_current=center_is_current)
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

            # Compute error in the full 1280x720 coordinate space!
            raw_errors = (center_lanes[:, 0] - (orig_width // 2))
            weights = np.linspace(0.2, 1.0, len(raw_errors))
            weighted_error = np.sum(raw_errors * weights) / np.sum(weights)
            distance_to_center = np.clip(weighted_error / (orig_width // 4), -1.0, 1.0)
        except Exception as e:
            print(f"[{base_name}] ERROR during direct sampling from hybrid path: {e}")

    if len(center_lanes) == 0:
        horizon_y = int(orig_height * ROI_TOP_RATIO)
        center_x = orig_width // 2
        target_ys = np.linspace(horizon_y, orig_height - BOTTOM_CROP_MARGIN, 10).astype(int)
        center_lanes = np.column_stack((np.full(10, center_x, dtype=np.int32), target_ys)).astype(np.int32)
        distance_to_center = 1.0

    # --- TEMPORAL SAFEGUARDS REMOVED ENTIRELY AS REQUESTED BY USER ---

    t_draw_samp_time = (time.time() - t_draw_samp_start) * 1000.0
    t_draw_over_start = time.time()
    # Visualization for both paths (skip expensive copy/overlay when headless)
    if DEBUG_DRAW or save_path_intermediate_dir or capture_broken_imgs:
        final_output_viz = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if used_drivable_fallback:
            final_output_viz[drivable_mask > 0] = [128, 0, 128]  # Purple overlay

            if capture_broken_imgs:
                img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/zero_lines/{int(time.time() * 1000)}.png"
                os.makedirs(os.path.dirname(img_path), exist_ok=True)
                cv2.imwrite(img_path, image)
                cv2.imwrite(img_path.replace('.png', '_viz.png'), cv2.cvtColor(final_output_viz, cv2.COLOR_RGB2BGR))

        if DEBUG_DRAW and len(path_points_for_sampling) > 1:
            # Commented out the green debug line drawing from which center points are extracted per user request
            # cv2.polylines(final_output_viz, [path_points_for_sampling.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=(0, 255, 0),
            #               thickness=2)
            pass

        if DEBUG_DRAW and len(center_lanes) > 0:
            for p in center_lanes:
                cv2.circle(final_output_viz, (int(p[0]), int(p[1])), 5, (255, 0, 0), -1)

        if save_path_intermediate_dir:
            cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_hybrid_3_final_output.png"),
                        final_output_viz)
    else:
        final_output_viz = image

    t_end = time.time()
    detect_lanes_yolop_clean_optimized_agent.last_timings = {
        "yolop_inference_ms": (t_inference - t_roi) * 1000.0,
        "lines_post_ms": (t_lines_post - t_inference) * 1000.0,
        "drivable_post_ms": (t_da_post - t_lines_post) * 1000.0,
        "centerlane_extraction_ms": (t_end - t_da_post) * 1000.0,
        "perception_total_ms": (t_end - t_start) * 1000.0,
    }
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
            print(
                f"[{base_name}] PIPELINE TIMING | ROI: {p_roi:.1f}ms | Inference: {p_inference:.1f}ms | LinesPost: {p_lines_post:.1f}ms | DrivablePost: {p_drivable_post:.1f}ms | Boundaries: {p_boundaries:.1f}ms | Misc: {p_misc:.1f}ms | TOTAL: {p_total:.1f}ms")

        if VERBOSE_TRACING and g_pipeline_frame_count % 10 == 0:
            avg_roi = sum(g_history_p_roi) / len(g_history_p_roi)
            avg_inf = sum(g_history_p_inference) / len(g_history_p_inference)
            avg_lp = sum(g_history_p_lines_post) / len(g_history_p_lines_post)
            avg_dp = sum(g_history_p_drivable_post) / len(g_history_p_drivable_post)
            avg_b = sum(g_history_p_boundaries) / len(g_history_p_boundaries)
            avg_m = sum(g_history_p_misc) / len(g_history_p_misc)
            avg_tot = sum(g_history_p_total) / len(g_history_p_total)
            print(
                f"[debug] === PIPELINE 10-FRAME AVERAGE === Frame {g_pipeline_frame_count} | ROI: {avg_roi:.1f}ms | Inference: {avg_inf:.1f}ms | LinesPost: {avg_lp:.1f}ms | DrivablePost: {avg_dp:.1f}ms | Boundaries: {avg_b:.1f}ms | Misc: {avg_m:.1f}ms | TOTAL: {avg_tot:.1f}ms")

    tracking_failed = False
    if center_lanes is None or len(center_lanes) == 0:
        tracking_failed = True

    if tracking_failed:
        return (np.zeros_like(final_mask), 1.0, center_lanes, center_lanes, np.zeros_like(final_mask),
                np.zeros_like(final_mask), final_output_viz, final_output_viz,
                candidates_viz_from_tracker if 'candidates_viz_from_tracker' in locals() else np.zeros_like(final_mask),
                [], [], 1 if used_drivable_fallback else 0, drivable_mask)

    return np.minimum(final_mask, 1), distance_to_center, center_lanes, center_lanes, ll_segment, all_extended_lines_mask_from_tracker if 'all_extended_lines_mask_from_tracker' in locals() else np.zeros_like(
        final_mask), final_output_viz, lines_debug_viz_from_tracker if 'lines_debug_viz_from_tracker' in locals() else np.zeros_like(
        final_mask), candidates_viz_from_tracker if 'candidates_viz_from_tracker' in locals() else np.zeros_like(
        final_mask), best_left_raw, best_right_raw, 1 if used_drivable_fallback else 0, drivable_mask



_g_last_bev_debug_img = None

def get_last_bev_debug_image():
    """Return the most recent Bird's-Eye View (BEV / IPM) projection debug image."""
    global _g_last_bev_debug_img
    return _g_last_bev_debug_img

# SET TO TRUE TO BYPASS EXPENSIVE PREPROCESSORS FOR BLAZING FAST REAL-TIME ASYNC PERFORMANCE
BYPASS_PREPROCESSORS = False
# SET TO FALSE TO BYPASS 33ms REDUNDANT FULL-RES SKELETONIZATION AND JUNCTION SEVERING
ENABLE_JUNCTION_SEVERING = True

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
    elif weight_path.startswith('openpilot:') or weight_path.endswith('.onnx'):
        init_openpilot_model(weight_path.replace('openpilot:', '', 1))
        return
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

# TODO It is not feasible for online. Since it is calling predict thrice. Optimize
# global variable for temporal smoothing
prev_fit = None

# def soften_overbright_lanes(image, white_threshold=100):
#     gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#
#     # Find very bright pixels
#     mask = gray > white_threshold
#
#     result = image.copy()
#
#     # Reduce brightness slightly instead of eroding
#     result[mask] = result[mask] * 0.5
#     # result[mask] = np.power(result[mask] / 255.0, 1.2) * 255.0
#
#     return result.astype(np.uint8)

def preprocess_for_yolop(
    raw_image,
    shadow_sigma=60,
    shadow_strength=0.65,
    clahe_clip=1.2,
    clahe_grid=(8, 8),
    return_unscaled=False
):
    orig_h, orig_w = raw_image.shape[:2]

    # 1. Resize to intermediate 640x360 size for extremely fast processing (4x fewer pixels)
    img_resized = cv2.resize(raw_image, (640, 360), interpolation=cv2.INTER_LINEAR)

    # 2. Very mild denoise
    img_resized = cv2.GaussianBlur(img_resized, (3, 3), 0)

    # 3. LAB
    lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    L_float = L.astype(np.float32)

    # 4. Estimate broad illumination on a heavily downscaled version for speed
    # Target size is 40x22 pixels
    scale_factor = 16
    h, w = L_float.shape
    h_small, w_small = int(h / scale_factor), int(w / scale_factor)
    L_small = cv2.resize(L_float, (w_small, h_small), interpolation=cv2.INTER_LINEAR)

    # Scale sigma down. Since we resized raw_image (width 1280 to 640), effective sigma is shadow_sigma / 2.
    # On the 16x downscaled small image, it is further scaled down.
    sigma_small = (shadow_sigma / 2.0) / scale_factor
    illumination_small = cv2.GaussianBlur(
        L_small,
        (0, 0),
        sigmaX=sigma_small
    )
    illumination = cv2.resize(illumination_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 5. Illumination normalization
    L_norm = cv2.divide(
        L_float,
        illumination + 1.0,
        scale=128.0
    )

    L_norm = np.clip(
        L_norm,
        0,
        255
    ).astype(np.uint8)

    # 6. Blend original and corrected image
    L = cv2.addWeighted(
        L,
        1.0 - shadow_strength,
        L_norm,
        shadow_strength,
        0
    )

    # 7. CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=clahe_clip,
        tileGridSize=clahe_grid
    )

    L = clahe.apply(L)

    # 8. Back to BGR
    preprocessed_resized = cv2.cvtColor(
        cv2.merge([L, A, B]),
        cv2.COLOR_LAB2BGR
    )

    if return_unscaled:
        return preprocessed_resized

    # 9. Resize back to original dimensions for downstream consistency
    return cv2.resize(preprocessed_resized, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

def preprocess_image_for_yolop(raw_image, target_size=(640, 640), original_shape=None):
    """
    Restores EXACT 'auto=True' Letterboxing from the retraining pipeline.
    """
    h, w = raw_image.shape[:2]

    if original_shape is not None:
        # Bypassed upscale-downscale loop fast path
        orig_h, orig_w = original_shape
        r = min(target_size[0] / orig_h, target_size[1] / orig_w)
        new_unpad_w = w
        new_unpad_h = h
    else:
        orig_h, orig_w = h, w
        # Scale ratio (new / old)
        r = min(target_size[0] / orig_h, target_size[1] / orig_w)

        # Compute unpadded dimensions
        new_unpad_w = int(round(orig_w * r))
        new_unpad_h = int(round(orig_h * r))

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
    if original_shape is None:
        if (orig_w, orig_h) != (new_unpad_w, new_unpad_h):
            resized_bgr = cv2.resize(raw_image, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized_bgr = raw_image
    else:
        resized_bgr = raw_image

    # Convert to RGB
    resized_content = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

    # Add border
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))

    canvas = cv2.copyMakeBorder(resized_content, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

    metadata = {
        "scale": r,
        "offset": (int(left), int(top), int(right), int(bottom)),
        "original_shape": (orig_h, orig_w)
    }

    # --- ARCHITECTURE SPECIFIC TRANSFORM ---
    t_u8 = torch.from_numpy(canvas).to(device, non_blocking=(device.type != 'cpu'))
    img_tensor = t_u8.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32).mul_(1.0 / 255.0)
    if current_model_type == 'v2':
        # Simple 0-1 scaling for V2
        pass
    else:
        # ImageNet normalization for V1
        global _yolop_norm_mean, _yolop_norm_std, _yolop_norm_key
        norm_key = (device, torch.float32)
        if globals().get('_yolop_norm_key') != norm_key:
            _yolop_norm_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            _yolop_norm_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
            _yolop_norm_key = norm_key
        img_tensor.sub_(_yolop_norm_mean).div_(_yolop_norm_std)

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

def run_yolop_inference(raw_image):

    # ---------------------------------------------------------
    # Select model
    # ---------------------------------------------------------
    if current_model_type == 'v2':
        if yolop_v2_model is None:
            init_model("yolopv2.pt")

        model = yolop_v2_model

    else:
        if yolop_lines_model is None:
            init_model("End-to-end.pth")

        model = yolop_lines_model

    # ---------------------------------------------------------
    # Apply configurable ROI_Y before inputting to YOLOP
    # ---------------------------------------------------------
    if YOLOP_ROI_Y > 0:
        raw_image_input = raw_image.copy()
        raw_image_input[:min(YOLOP_ROI_Y, raw_image.shape[0]), :] = 0
    else:
        raw_image_input = raw_image

    # ---------------------------------------------------------
    # Standard YOLOP preprocessing (Proper Letterbox Resize)
    # ---------------------------------------------------------
    resized_image, preprocessed_image, metadata = preprocess_image_for_yolop(raw_image_input)

    # ---------------------------------------------------------
    # Inference
    # ---------------------------------------------------------
    with torch.no_grad():

        model_device = preprocessed_image.device if device is None else device

        if preprocessed_image.device != model_device:
            preprocessed_image = preprocessed_image.to(model_device)

        # CPU safety
        if model_device.type == 'cpu':
            model.float()
            preprocessed_image = preprocessed_image.float()

        outputs = model(preprocessed_image)

        # -----------------------------------------------------
        # Handle V1 / V2 output structures
        # -----------------------------------------------------
        if isinstance(outputs, tuple):

            # YOLOPv2 JIT format
            if isinstance(outputs[0], tuple):
                da_seg_out = outputs[1]
                ll_seg_out = outputs[2]

            # Legacy YOLOP format
            else:
                model_out, _ = outputs
                da_seg_out = model_out[1]
                ll_seg_out = model_out[2]

        # Standard V1 list format
        else:
            da_seg_out = outputs[1]
            ll_seg_out = outputs[2]

    return (
        da_seg_out,
        ll_seg_out,
        resized_image,
        metadata
    )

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

    # --- ARCHITECTURE SPECIFIC DA LOGIC ---
    if n_channels == 2: # 2-channel (V1)
        da_margin_low = (da_seg_cropped[:, 1:2, :, :].float() - da_seg_cropped[:, 0:1, :, :].float())
    else: # 1-channel (V2)
        da_margin_low = da_seg_cropped.float()

    # Interpolate back to exact original resolution on the logits (smooth bilinear)
    da_seg_mask = torch.nn.functional.interpolate(
        da_margin_low,
        size=(orig_h, orig_w),
        mode='bilinear',
        align_corners=False
    )

    # Squeeze and convert to numpy for OpenCV operations
    # Threshold to create a binary mask (torch.max equivalent is > 0.5)
    binary_mask = (da_seg_mask[0, 0] > 0.0).to(torch.uint8).mul_(255).cpu().numpy()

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

    # --- ARCHITECTURE SPECIFIC LANE LOGIC ---
    if ll_seg_out.shape[1] == 2: # 2-channel logic (V1)
        ll_margin_low = (ll_seg_out[:, 1:2, :, :].float() - ll_seg_out[:, 0:1, :, :].float())
    else: # 1-channel logic (V2)
        ll_margin_low = ll_seg_out.float()

    # Perform Interpolation
    ll_seg_mask = torch.nn.functional.interpolate(
        ll_margin_low,
        size=(target_h, target_w),
        mode='bilinear',
        align_corners=False
    )

    # Threshold to create a binary mask (torch.max equivalent is > 0.5)
    binary_mask = (ll_seg_mask[0, 0] > 0.0).to(torch.uint8).mul_(255).cpu().numpy()

    # --- Morphological Operations ---
    kernel_close = np.ones((5, 5), np.uint8)
    yolo_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_close)

    # --- Advanced Stain Filter for Shadow Artifact Rejection ---
    # Find all disconnected components (contours) in the binary mask
    global _g_filter_noise
    if _g_filter_noise:
        contours, _ = cv2.findContours(yolo_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cleaned_mask = np.zeros_like(yolo_mask)
        
        for c in contours:
            area = cv2.contourArea(c)
            x_rect, y_b, w_rect, h_b = cv2.boundingRect(c)
            aspect_ratio = float(h_b) / max(1.0, float(w_rect))
            
            # 1. Filter out very small noise particles (less than 60 pixels area)
            if area < 60:
                continue
                
            # 2. Filter out wide, circular "stains" (aspect ratio near 1.0, but large area)
            # Real lane lines are thin and stretched (high aspect ratio). Shadow stains are wide blobs.
            if area > 300 and aspect_ratio < 0.60:
                # This is a large, wide shadow blob or stain -> completely reject!
                continue
                
            # Draw valid, clean lane contours back onto the mask
            cv2.drawContours(cleaned_mask, [c], -1, 255, -1)
            
        yolo_mask = cleaned_mask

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


def _robust_lane_fit_fast(y_pts, x_pts, height, weight_bottom=True, anchor_x=None, degree=2, use_ransac=False):
    """
    Fits x = f(z) where z = y - height.
    Prioritizes points closest to the vehicle bumper (large y, z near 0)
    and eliminates artificial vertical constraints to accurately track true road entry angle.
    """
    H = height
    if len(y_pts) > 300:
        step = len(y_pts) // 300
        y_pts = y_pts[::step]
        x_pts = x_pts[::step]

    z_pts = (y_pts - H).astype(float)

    # 1. FOREGROUND-PRIORITIZED WEIGHTING:
    # Points near bumper (large y, z near 0) have high SNR and govern immediate vehicle steering.
    # Weight increases quadratically toward the bumper.
    y_min, y_max = y_pts.min(), y_pts.max()
    span = max(y_max - y_min, 1e-3)
    norm_y = (y_pts - y_min) / span  # 0.0 at top/horizon, 1.0 at bumper
    weights = 1.0 + 5.0 * (norm_y ** 2)

    # 2. OPTIONAL ANCHORING:
    if weight_bottom and anchor_x is not None:
        z_pts = np.append(z_pts, [0.0])
        x_pts = np.append(x_pts, [anchor_x])
        weights = np.append(weights, [10.0])

    actual_degree = degree if len(np.unique(y_pts)) > (degree + 1) else 1

    # Fast single-pass weighted least squares
    if not use_ransac:
        try:
            fit = np.polyfit(z_pts, x_pts, actual_degree, w=weights)
        except Exception:
            return None

        def evaluator(y):
            y_arr = np.atleast_1d(y).astype(float)
            z = y_arr - H
            if actual_degree == 3:
                return fit[0]*(z**3) + fit[1]*(z**2) + fit[2]*z + fit[3]
            elif actual_degree == 2:
                return fit[0]*(z**2) + fit[1]*z + fit[2]
            else:
                return fit[0]*z + fit[1]
        return evaluator

    # RANSAC path if requested
    n_pts = len(z_pts)
    min_samples = min(n_pts, 5)
    best_inliers, best_inlier_count = None, 0

    for _ in range(15):
        try:
            idx = np.random.choice(n_pts, min_samples, replace=False)
            p = np.polyfit(z_pts[idx], x_pts[idx], actual_degree)
            pred = np.polyval(p, z_pts)
            inliers = np.abs(pred - x_pts) < 15.0
            cnt = np.sum(inliers)
            if cnt > best_inlier_count:
                best_inlier_count = cnt
                best_inliers = inliers
                if cnt == n_pts:
                    break
        except Exception:
            continue

    try:
        if best_inliers is not None and best_inlier_count > 0:
            fit = np.polyfit(z_pts[best_inliers], x_pts[best_inliers], actual_degree, w=weights[best_inliers])
        else:
            fit = np.polyfit(z_pts, x_pts, actual_degree, w=weights)
    except Exception:
        return None

    def evaluator(y):
        y_arr = np.atleast_1d(y).astype(float)
        z = y_arr - H
        if actual_degree == 3:
            return fit[0]*(z**3) + fit[1]*(z**2) + fit[2]*z + fit[3]
        elif actual_degree == 2:
            return fit[0]*(z**2) + fit[1]*z + fit[2]
        else:
            return fit[0]*z + fit[1]
    return evaluator

def _robust_lane_fit(y_pts, x_pts, height, weight_bottom=True, anchor_x=None, degree=2):
    """
    Fits x = A(dy^2) + B(dy) + C where dy = (y - height).
    Uses Tip-Weighted RANSAC to ensure the direction and curvature of the
    lane tips are preserved during mathematical extrapolation.
    """
    H = height
    z_pts = (y_pts - H).astype(float)

    # 1. PERSPECTIVE-AWARE WEIGHTING (CRITICAL for distant curves)
    # Top points (distant) represent more real-world distance. We weight them
    # exponentially more to capture curvature near the vanishing point.
    y_min_phys, y_max_phys = y_pts.min(), y_pts.max()
    span = y_max_phys - y_min_phys + 1e-6
    # Linearly increase weight from 1.0 at the bottom to 10.0 at the top
    weights = 1.0 + 9.0 * (1.0 - (y_pts - y_min_phys) / span)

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
                        continue  # Skip bad hypotheses

            # Final weighted fit on the best inliers
            try:
                if best_inliers is not None and best_inlier_count > 0:
                    fit = np.polyfit(z_pts[best_inliers], x_pts[best_inliers], actual_degree, w=weights[best_inliers])
                else:
                    fit = np.polyfit(z_pts, x_pts, actual_degree, w=weights)
            except RankWarning:
                return None  # Unreliable line, trigger fallback

        def evaluator(y):
            y_arr = np.atleast_1d(y).astype(float)
            z = y_arr - H
            if actual_degree == 2:
                A, B, C = fit[0], fit[1], fit[2]
                if abs(A) > 0.005:
                    out = B * z + C
                    return out if not np.isscalar(y) else float(out[0] if isinstance(out, np.ndarray) else out)
                out = A * (z ** 2) + B * z + C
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
    skel_height, skel_width = skeleton.shape
    scale_x = width / float(skel_width)
    scale_y = height / float(skel_height)
    is_half_res = (skel_height < height) or (skel_width < width)

    min_cc_area = 40 if is_half_res else 100
    y_step = 2 if is_half_res else 4
    min_leg_gap = 12 if is_half_res else 25
    border_margin = 12 if is_half_res else 25

    roi_y_start = int(skel_height * 0.2)
    roi_skeleton = skeleton[roi_y_start:, :]

    raw_junction_points = []
    kernel3x3 = np.ones((3, 3), dtype=np.uint8)

    # 1. Topological
    neighbor_count = cv2.filter2D(roi_skeleton // 255, -1, kernel3x3)
    roi_topological = np.argwhere((neighbor_count >= 4) & (roi_skeleton > 0))
    for y, x in roi_topological:
        raw_junction_points.append({'y': y + roi_y_start, 'x': x, 'radius': 25})

    # 2. U/V Peaks
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(roi_skeleton, connectivity=8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < min_cc_area: continue
        x_min, y_min = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]
        w_box, h_box = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        label_roi = (labels[y_min:y_min + h_box, x_min:x_min + w_box] == i)
        pts_y, pts_x = np.where(label_roi)
        pts_y += y_min
        pts_x += x_min
        unique_y = np.unique(pts_y)
        has_multiple_legs = False
        split_y = None
        split_x = None
        for y_val in unique_y[::y_step]:  # OPTIMIZED 10x subsampling
            xs_at_y = np.sort(pts_x[pts_y == y_val])
            if len(xs_at_y) > 1:
                diffs = np.diff(xs_at_y)
                max_gap_idx = int(np.argmax(diffs))
                if diffs[max_gap_idx] > min_leg_gap:
                    has_multiple_legs = True
                    split_y = int(y_val)
                    split_x = int((xs_at_y[max_gap_idx] + xs_at_y[max_gap_idx + 1]) // 2)
                    break
        if has_multiple_legs:
            peak_y = int(np.min(pts_y))
            peak_x = int(np.mean(pts_x[pts_y == peak_y]))
            raw_junction_points.append({'y': peak_y + roi_y_start, 'x': peak_x, 'radius': 28})
            if split_y is not None and split_y > peak_y:
                raw_junction_points.append({'y': split_y + roi_y_start, 'x': split_x, 'radius': 28})

    junction_points = []
    for jp in raw_junction_points:
        x, y = jp['x'], jp['y']
        if x > border_margin and x < skel_width - border_margin and y < skel_height - border_margin:
            junction_points.append(jp)

    severed_thick_mask = binary_mask.copy()
    for jp in junction_points:
        x = int(round(jp['x'] * scale_x))
        y = int(round(jp['y'] * scale_y))
        cut_radius = jp.get('radius', 25)
        cv2.circle(severed_thick_mask, (x, y), cut_radius, 0, -1)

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
        raw_junction_points.append({'y': y + roi_y_start, 'x': x, 'radius': 25})
        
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
        split_y = None
        split_x = None
        for y_val in unique_y[::4]: # OPTIMIZED 10x subsampling
            xs_at_y = np.sort(pts_x[pts_y == y_val])
            if len(xs_at_y) > 1:
                diffs = np.diff(xs_at_y)
                max_gap_idx = int(np.argmax(diffs))
                if diffs[max_gap_idx] > 25:
                    has_multiple_legs = True
                    split_y = int(y_val)
                    split_x = int((xs_at_y[max_gap_idx] + xs_at_y[max_gap_idx + 1]) // 2)
                    break
        if has_multiple_legs:
            peak_y = int(np.min(pts_y))
            peak_x = int(np.mean(pts_x[pts_y == peak_y]))
            raw_junction_points.append({'y': peak_y + roi_y_start, 'x': peak_x, 'radius': 28})
            if split_y is not None and split_y > peak_y:
                raw_junction_points.append({'y': split_y + roi_y_start, 'x': split_x, 'radius': 28})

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
        cut_radius = jp.get('radius', 25)
        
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

def join_dashed_lines_bev(
    binary_mask,
    save_path_intermediate_dir=None,
    base_name=None,
    min_length=50,
):
    """
    Stitch compatible dashed line segments into continuous lines.

    Parameters
    ----------
    binary_mask : np.ndarray
        Binary/grayscale mask. Non-zero pixels are treated as foreground.
    save_path_intermediate_dir : str, optional
        Directory for debug output.
    base_name : str, optional
        Base filename for debug output.
    min_length : float, default=50
        Minimum component endpoint-to-endpoint length to be considered.

    Returns
    -------
    np.ndarray
        Binary mask with compatible dashed segments connected.
    """

    import os
    import cv2
    import numpy as np

    # ------------------------------------------------------------------
    # 1. Normalize input
    # ------------------------------------------------------------------
    if binary_mask is None:
        raise ValueError("binary_mask cannot be None")

    if binary_mask.ndim != 2:
        raise ValueError(
            f"binary_mask must be a 2D array, got shape {binary_mask.shape}"
        )

    height, width = binary_mask.shape

    # Ensure OpenCV-friendly binary uint8 image.
    mask = (binary_mask > 0).astype(np.uint8) * 255

    merged_mask = mask.copy()

    # ------------------------------------------------------------------
    # 2. Debug setup
    # ------------------------------------------------------------------
    debug_img = None
    evaluated_connections = []

    if save_path_intermediate_dir and base_name:
        os.makedirs(save_path_intermediate_dir, exist_ok=True)
        debug_img = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    # ------------------------------------------------------------------
    # 3. Extract connected components
    # ------------------------------------------------------------------
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    dashes = []

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])

        if area < 40:
            continue

        left = int(stats[i, cv2.CC_STAT_LEFT])
        top = int(stats[i, cv2.CC_STAT_TOP])
        w_box = int(stats[i, cv2.CC_STAT_WIDTH])
        h_box = int(stats[i, cv2.CC_STAT_HEIGHT])

        if h_box < 25:
            continue

        # Reject very horizontal artifacts such as stop lines/crosswalks.
        if w_box > h_box * 4.0:
            continue

        # --------------------------------------------------------------
        # Get component pixels from local ROI.
        # This avoids scanning the entire label image.
        # --------------------------------------------------------------
        roi = labels[top:top + h_box, left:left + w_box]

        y_local, x_local = np.where(roi == i)

        if len(y_local) < 2:
            continue

        x = x_local + left
        y = y_local + top

        # --------------------------------------------------------------
        # Find approximate endpoints.
        #
        # The original implementation used min/max Y only. That can
        # produce very unstable vectors for curved/thick components.
        #
        # Here we find the two pixels with the greatest separation
        # along the component's principal axis.
        # --------------------------------------------------------------
        pts = np.column_stack((x, y)).astype(np.float32)

        mean = pts.mean(axis=0)

        centered = pts - mean

        if len(pts) >= 2:
            cov = np.cov(centered, rowvar=False)

            # Handle degenerate covariance safely.
            if np.ndim(cov) == 0:
                principal = np.array([0.0, 1.0], dtype=np.float32)
            else:
                eigenvalues, eigenvectors = np.linalg.eigh(cov)
                principal = eigenvectors[:, np.argmax(eigenvalues)]
        else:
            principal = np.array([0.0, 1.0], dtype=np.float32)

        principal_norm = np.linalg.norm(principal)

        if principal_norm < 1e-6:
            continue

        principal /= principal_norm

        projections = centered @ principal

        p1 = pts[np.argmin(projections)]
        p2 = pts[np.argmax(projections)]

        # Orient endpoint vector upward in image coordinates.
        # Image Y increases downward.
        if p1[1] < p2[1]:
            top_point = p1
            bottom_point = p2
        else:
            top_point = p2
            bottom_point = p1

        x_top, y_top = float(top_point[0]), float(top_point[1])
        x_bottom, y_bottom = float(bottom_point[0]), float(bottom_point[1])

        vec_x = x_top - x_bottom
        vec_y = y_top - y_bottom

        length = float(np.hypot(vec_x, vec_y))

        if length < min_length:
            continue

        direction = np.array(
            [vec_x / length, vec_y / length],
            dtype=np.float32,
        )

        cx = float(centroids[i][0])
        cy = float(centroids[i][1])

        dash = {
            "id": i,

            "x_top": x_top,
            "y_top": y_top,
            "x_bottom": x_bottom,
            "y_bottom": y_bottom,

            "cx": cx,
            "cy": cy,

            "dir_vec": direction,
            "length": length,

            "stats": stats[i].copy(),
        }

        dashes.append(dash)

    # ------------------------------------------------------------------
    # 4. Sort bottom -> top
    # ------------------------------------------------------------------
    dashes.sort(key=lambda d: d["cy"], reverse=True)

    # ------------------------------------------------------------------
    # 5. Track dashed lines
    # ------------------------------------------------------------------
    tracks = []

    MAX_LATERAL_OFFSET = 35.0

    for dash in dashes:

        best_track = None
        best_score = -float("inf")

        best_alignment = None
        best_dash_alignment = None
        best_jump_dist = None
        best_lateral_offset = None
        best_max_dist = None

        for track in tracks:

            last_dash = track[-1]

            # ----------------------------------------------------------
            # The new dash must be above the previous dash.
            # ----------------------------------------------------------
            if dash["y_bottom"] >= last_dash["y_top"]:
                continue

            # ----------------------------------------------------------
            # Vector from the end of previous dash to start of new dash.
            # ----------------------------------------------------------
            jump_x = dash["x_bottom"] - last_dash["x_top"]
            jump_y = dash["y_bottom"] - last_dash["y_top"]

            jump_dist = float(np.hypot(jump_x, jump_y))

            if jump_dist < 1e-6:
                continue

            jump_vec = np.array(
                [jump_x / jump_dist, jump_y / jump_dist],
                dtype=np.float32,
            )

            # ----------------------------------------------------------
            # Perspective-aware maximum gap.
            #
            # Larger gaps are allowed farther down the image where
            # perspective makes markings appear larger/further apart.
            # ----------------------------------------------------------
            max_dist = max(
                50.0,
                400.0 * (last_dash["y_top"] / max(height, 1)),
            )

            if jump_dist >= max_dist:
                continue

            # ----------------------------------------------------------
            # Lateral displacement relative to previous dash.
            #
            # Direction = (tx, ty)
            # Normal    = (-ty, tx)
            # ----------------------------------------------------------
            tx, ty = last_dash["dir_vec"]

            lateral_offset = abs(
                jump_x * (-ty) +
                jump_y * tx
            )

            if lateral_offset > MAX_LATERAL_OFFSET:
                continue

            # ----------------------------------------------------------
            # Alignment between previous dash and gap.
            # ----------------------------------------------------------
            alignment = float(
                np.dot(last_dash["dir_vec"], jump_vec)
            )

            min_alignment = (
                0.75 +
                0.10 * (jump_dist / max_dist)
            )

            if alignment <= min_alignment:
                continue

            # ----------------------------------------------------------
            # Alignment between new dash and gap.
            # ----------------------------------------------------------
            dash_alignment = float(
                np.dot(dash["dir_vec"], jump_vec)
            )

            if dash_alignment <= 0.70:
                continue

            # ----------------------------------------------------------
            # Score candidate.
            # ----------------------------------------------------------
            distance_factor = max(
                0.0,
                1.0 - jump_dist / max_dist
            )

            lateral_factor = max(
                0.0,
                1.0 - lateral_offset / MAX_LATERAL_OFFSET
            )

            score = (
                alignment
                * dash_alignment
                * distance_factor
                * lateral_factor
            )

            if score > best_score:
                best_score = score
                best_track = track

                best_alignment = alignment
                best_dash_alignment = dash_alignment
                best_jump_dist = jump_dist
                best_lateral_offset = lateral_offset
                best_max_dist = max_dist

        # --------------------------------------------------------------
        # Add to existing track or start new track.
        # --------------------------------------------------------------
        if best_track is not None:

            previous_dash = best_track[-1]

            best_track.append(dash)

            if debug_img is not None:
                evaluated_connections.append({
                    "x1": int(previous_dash["cx"]),
                    "y1": int(previous_dash["cy"]),
                    "x2": int(dash["cx"]),
                    "y2": int(dash["cy"]),
                    "id1": previous_dash["id"],
                    "id2": dash["id"],
                    "a1": best_alignment,
                    "a2": best_dash_alignment,
                    "dist": best_jump_dist,
                    "max_dist": best_max_dist,
                    "lateral": best_lateral_offset,
                    "score": best_score,
                })

        else:
            tracks.append([dash])

    # ------------------------------------------------------------------
    # 6. Actually stitch the tracks into the output mask
    # ------------------------------------------------------------------
    #
    # This is the part missing from the original implementation.
    #
    # We connect:
    #
    #       bottom endpoint
    #              |
    #              |
    #              |
    #       top endpoint
    #
    # of consecutive dashes with a thick line.
    #
    # Thickness is estimated from the dash itself so the connection
    # doesn't become an unnaturally thin 1px line.
    # ------------------------------------------------------------------
    for track in tracks:

        if len(track) < 2:
            continue

        for i in range(len(track) - 1):

            lower = track[i]
            upper = track[i + 1]

            p1 = (
                int(round(lower["x_top"])),
                int(round(lower["y_top"])),
            )

            p2 = (
                int(round(upper["x_bottom"])),
                int(round(upper["y_bottom"])),
            )

            # Estimate line thickness from component dimensions.
            lower_stats = lower["stats"]
            upper_stats = upper["stats"]

            lower_width = float(
                lower_stats[cv2.CC_STAT_WIDTH]
            )
            upper_width = float(
                upper_stats[cv2.CC_STAT_WIDTH]
            )

            thickness = int(
                max(
                    2,
                    round(
                        0.5 *
                        (
                            min(lower_width, upper_width)
                        )
                    ),
                )
            )

            # Don't let a large bounding box produce a huge connector.
            thickness = min(thickness, 12)

            cv2.line(
                merged_mask,
                p1,
                p2,
                255,
                thickness=thickness,
                lineType=cv2.LINE_AA,
            )

    # ------------------------------------------------------------------
    # 7. Re-binarize after anti-aliased line drawing
    # ------------------------------------------------------------------
    merged_mask = np.where(
        merged_mask > 0,
        255,
        0,
    ).astype(np.uint8)

    # ------------------------------------------------------------------
    # 8. Debug visualization
    # ------------------------------------------------------------------
    if debug_img is not None:

        # Draw accepted connections.
        for connection in evaluated_connections:

            p1 = (
                connection["x1"],
                connection["y1"],
            )

            p2 = (
                connection["x2"],
                connection["y2"],
            )

            cv2.line(
                debug_img,
                p1,
                p2,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                debug_img,
                f"{connection['id1']}->{connection['id2']}",
                p2,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Draw component IDs and directions.
        for dash in dashes:

            cx = int(round(dash["cx"]))
            cy = int(round(dash["cy"]))

            x2 = int(
                round(
                    cx +
                    dash["dir_vec"][0] * 25
                )
            )

            y2 = int(
                round(
                    cy +
                    dash["dir_vec"][1] * 25
                )
            )

            cv2.circle(
                debug_img,
                (cx, cy),
                3,
                (0, 0, 255),
                -1,
            )

            cv2.arrowedLine(
                debug_img,
                (cx, cy),
                (x2, y2),
                (255, 0, 0),
                2,
                tipLength=0.25,
            )

            cv2.putText(
                debug_img,
                f"D{dash['id']}",
                (cx + 4, cy - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        debug_path = os.path.join(
            save_path_intermediate_dir,
            f"{base_name}_clean_dashed_logic.png",
        )

        cv2.imwrite(debug_path, debug_img)

        # Also save the resulting stitched mask.
        merged_path = os.path.join(
            save_path_intermediate_dir,
            f"{base_name}_joined_mask.png",
        )

        cv2.imwrite(
            merged_path,
            merged_mask,
        )

    return merged_mask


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
    for i in range(1, num_labels):  # Skip background (0)
        area = stats[i, cv2.CC_STAT_AREA]
        h_box = stats[i, cv2.CC_STAT_HEIGHT]
        w_box = stats[i, cv2.CC_STAT_WIDTH]
        left_box = stats[i, cv2.CC_STAT_LEFT]
        top_box = stats[i, cv2.CC_STAT_TOP]

        # Retrieve coordinates, using either optimized local ROI scan or original full-scan sorting
        if USE_LATEST_OPTIMIZATIONS:
            # Get pixels for this component using an optimized local ROI scan
            roi = labels[top_box: top_box + h_box, left_box: left_box + w_box]
            y_local, x_local = np.where(roi == i)

            if len(y_local) == 0:
                continue

            # Instead of sorting the entire array, find the indices of minimum and maximum Y values (O(N) vs O(N log N))
            min_idx = np.argmin(y_local)
            max_idx = np.argmax(y_local)

            # y_min is top of screen, y_max is bottom
            y_min, x_min = y_local[min_idx] + top_box, x_local[min_idx] + left_box
            y_max, x_max = y_local[max_idx] + top_box, x_local[max_idx] + left_box
            ys_comp = y_local + top_box
            xs_comp = x_local + left_box
        else:
            # --- ORIGINAL SLOW WAY (REVERT COMPATIBILITY) ---
            # Retrieve components using full image scan
            y_coords, x_coords = np.where(labels == i)
            sorted_indices = np.argsort(y_coords)
            y_sorted = y_coords[sorted_indices]
            x_sorted = x_coords[sorted_indices]
            y_min, x_min = y_sorted[0], x_sorted[0]
            y_max, x_max = y_sorted[-1], x_sorted[-1]
            ys_comp = y_sorted
            xs_comp = x_sorted

        entry_y_cutoff = y_max - max(10.0, 0.4 * (y_max - y_min))
        entry_mask = ys_comp >= entry_y_cutoff
        if np.any(entry_mask):
            ey_pts = ys_comp[entry_mask]
            ex_pts = xs_comp[entry_mask]
            e_top = ey_pts <= (ey_pts.min() + 2)
            e_bot = ey_pts >= (ey_pts.max() - 2)
            entry_vec_y = float(np.mean(ey_pts[e_top]) - np.mean(ey_pts[e_bot]))
            entry_vec_x = float(np.mean(ex_pts[e_top]) - np.mean(ex_pts[e_bot]))
        else:
            entry_vec_y, entry_vec_x = float(y_min - y_max), float(x_min - x_max)

        exit_y_cutoff = y_min + max(10.0, 0.4 * (y_max - y_min))
        exit_mask = ys_comp <= exit_y_cutoff
        if np.any(exit_mask):
            xy_pts = ys_comp[exit_mask]
            xx_pts = xs_comp[exit_mask]
            x_top = xy_pts <= (xy_pts.min() + 2)
            x_bot = xy_pts >= (xy_pts.max() - 2)
            exit_vec_y = float(np.mean(xy_pts[x_top]) - np.mean(xy_pts[x_bot]))
            exit_vec_x = float(np.mean(xx_pts[x_top]) - np.mean(xx_pts[x_bot]))
        else:
            exit_vec_y, exit_vec_x = float(y_min - y_max), float(x_min - x_max)

        centroid_y, centroid_x = centroids[i][1], centroids[i][0]

        # Direction vector (pointing UP: negative Y)
        vec_y = y_min - y_max
        vec_x = x_min - x_max
        length = np.hypot(vec_x, vec_y)

        if area < 40:
            discarded_dashes.append(
                {'i': i, 'reason': 'Area<40', 'stats': stats[i], 'cx': centroid_x, 'cy': centroid_y})
            continue  # Filter noise

        min_h_box = 16 if centroid_y < height * 0.62 else 25
        if h_box < min_h_box:
            discarded_dashes.append(
                {'i': i, 'reason': f'ySpan<{min_h_box}', 'stats': stats[i], 'cx': centroid_x, 'cy': centroid_y})
            continue  # Filter out lines that are too vertically short to be reliable directional dashes

        # Relaxed threshold: Only filter out EXTREMELY flat artifacts (like stop lines).
        # A multiplier of 4.0 allows sharp, horizontal curves to safely pass this check.
        if w_box > h_box * 4.0:
            discarded_dashes.append(
                {'i': i, 'reason': 'Horizontal', 'stats': stats[i], 'cx': centroid_x, 'cy': centroid_y})
            continue  # Filter out horizontal noise (e.g., crosswalks, stop lines, random artifacts)

        persp_scale = np.clip(
            (centroid_y - height * VANISHING_POINT_Y_NORM) / max(1.0, height * (1.0 - VANISHING_POINT_Y_NORM)),
            0.4, 1.0
        )
        eff_min_length = max(20.0, min_length * persp_scale)
        if length < eff_min_length:
            discarded_dashes.append(
                {'i': i, 'reason': f'Len<{int(eff_min_length)}', 'stats': stats[i], 'cx': centroid_x, 'cy': centroid_y})
            continue  # Exclude segments shorter than this threshold from joining logic

        if length > 0:
            dir_vec = np.array([vec_x / length, vec_y / length])
        else:
            dir_vec = np.array([0.0, -1.0])  # Default UP

        entry_len = np.hypot(entry_vec_x, entry_vec_y)
        if entry_len > 1.0:
            entry_dir_vec = np.array([entry_vec_x / entry_len, entry_vec_y / entry_len])
        else:
            entry_dir_vec = dir_vec

        exit_len = np.hypot(exit_vec_x, exit_vec_y)
        if exit_len > 1.0:
            exit_dir_vec = np.array([exit_vec_x / exit_len, exit_vec_y / exit_len])
        else:
            exit_dir_vec = dir_vec

        dashes.append({
            'id': i,
            'y_min': y_min, 'x_min': x_min,
            'y_max': y_max, 'x_max': x_max,
            'cy': centroid_y, 'cx': centroid_x,
            'dir_vec': dir_vec,
            'entry_dir_vec': entry_dir_vec,
            'exit_dir_vec': exit_dir_vec,
            'length': length,
            'stats': stats[i]
        })

        if debug_img is not None:
            # Draw dash bounding box
            color = (int(np.random.randint(50, 255)), int(np.random.randint(50, 255)), int(np.random.randint(50, 255)))
            cv2.rectangle(debug_img, (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP]),
                          (stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH],
                           stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]), color, 2)
            cv2.putText(debug_img, f"D{i}", (int(centroid_x), int(centroid_y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1)
            # Draw vector
            end_pt = (int(centroid_x + dir_vec[0] * 20), int(centroid_y + dir_vec[1] * 20))
            cv2.arrowedLine(debug_img, (int(centroid_x), int(centroid_y)), end_pt, (0, 255, 0), 2)

    # Step 3: Perspective-Aware Spatial Tracking
    # Sort from bottom to top
    dashes.sort(key=lambda d: d['cy'], reverse=True)
    valid_dash_ids = {d['id'] for d in dashes}

    tracks = []
    for dash in dashes:
        added_to_track = False

        # Debug metrics for tuning
        best_alignment = -1.0
        best_dash_alignment = -1.0
        best_jump_dist = float('inf')

        best_track = None
        best_track_score = float('inf')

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
            persp_max_dist = max(55.0, 220.0 * (last_dash['y_min'] / height))
            len_cap = max(80.0, 3.5 * max(last_dash['length'], dash['length']))
            max_dist = min(persp_max_dist, len_cap)

            # Cosine similarity 1: Track Vector to Jump Vector
            track_vec = last_dash.get('exit_dir_vec', last_dash['dir_vec'])
            alignment = float(np.dot(track_vec, jump_vec))

            # Cosine similarity 2: New Dash Vector to Jump Vector
            dash_entry_vec = dash.get('entry_dir_vec', dash['dir_vec'])
            dash_alignment = max(
                float(np.dot(dash['dir_vec'], jump_vec)),
                float(np.dot(dash_entry_vec, jump_vec))
            )
            mutual_alignment = max(
                float(np.dot(track_vec, dash_entry_vec)),
                float(np.dot(track_vec, dash['dir_vec']))
            )

            if alignment > best_alignment:
                best_alignment = alignment
                best_dash_alignment = dash_alignment
                best_jump_dist = jump_dist

            min_alignment = 0.80 + 0.12 * (jump_dist / max_dist)
            min_dash_alignment = 0.82 if jump_dist > 80.0 else 0.75
            min_mutual_alignment = 0.75 if jump_dist > 80.0 else 0.68

            if jump_dist >= max_dist or alignment <= min_alignment or dash_alignment <= min_dash_alignment or mutual_alignment <= min_mutual_alignment:
                continue

            # Bidirectional collinearity check (lateral offset from projected rays)
            perp_from_track = abs(jump_x * (-track_vec[1]) + jump_y * track_vec[0])
            perp_from_dash = abs(jump_x * (-dash_entry_vec[1]) + jump_y * dash_entry_vec[0])
            max_perp = min(35.0, max(26.0, 0.35 * jump_dist))
            if max(perp_from_track, perp_from_dash) > max_perp:
                continue

            # Reject bridges that cross another existing lane/component
            crosses_other = False
            for t_step in np.linspace(0.15, 0.85, 20):
                sx = int(round(last_dash['x_min'] + t_step * jump_x))
                sy = int(round(last_dash['y_min'] + t_step * jump_y))
                if 0 <= sy < height and 0 <= sx < width:
                    lbl = labels[sy, sx]
                    if lbl != 0 and lbl != last_dash['id'] and lbl != dash['id'] and lbl in valid_dash_ids:
                        crosses_other = True
                        break
            if crosses_other:
                continue

            track_score = jump_dist * (2.0 - alignment) * (2.0 - dash_alignment) * (2.0 - mutual_alignment)
            if track_score < best_track_score:
                best_track_score = track_score
                best_track = track

        if best_track is not None:
            best_track.append(dash)
            dash['joined'] = True
            added_to_track = True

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
                          (st[cv2.CC_STAT_LEFT] + st[cv2.CC_STAT_WIDTH], st[cv2.CC_STAT_TOP] + st[cv2.CC_STAT_HEIGHT]),
                          (0, 0, 255), 2)
            cv2.putText(debug_img, disc['reason'], (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

        # 2. Draw valid dashes
        for dash in dashes:
            cx, cy = int(dash['cx']), int(dash['cy'])
            is_j = dash.get('joined', False)
            color = (0, 255, 0) if is_j else (0, 255, 255)  # Green if joined, Yellow if Alone

            if is_j:
                label = f"D{dash['id']}"
            else:
                align = dash.get('best_alignment', -1)
                d_align = dash.get('best_dash_alignment', -1)
                dist = dash.get('best_dist', 999)
                label = f"D{dash['id']}_ALONE (A1:{align:.2f} A2:{d_align:.2f} D:{dist:.0f})"

            st = dash['stats']
            cv2.rectangle(debug_img, (st[cv2.CC_STAT_LEFT], st[cv2.CC_STAT_TOP]),
                          (st[cv2.CC_STAT_LEFT] + st[cv2.CC_STAT_WIDTH], st[cv2.CC_STAT_TOP] + st[cv2.CC_STAT_HEIGHT]),
                          color, 2)
            cv2.putText(debug_img, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # Draw vector
            end_pt = (int(cx + dash['dir_vec'][0] * 20), int(cy + dash['dir_vec'][1] * 20))
            cv2.arrowedLine(debug_img, (cx, cy), end_pt, (0, 255, 0), 2)

    # Draw connections
    for track in tracks:
        if len(track) > 1:
            for i in range(len(track) - 1):
                d1 = track[i]
                d2 = track[i + 1]
                cv2.line(merged_mask, (int(d1['x_min']), int(d1['y_min'])), (int(d2['x_max']), int(d2['y_max'])), 255,
                         4)
                if debug_img is not None:
                    cv2.line(debug_img, (int(d1['x_min']), int(d1['y_min'])), (int(d2['x_max']), int(d2['y_max'])),
                             (0, 165, 255), 2)

    # Step 4: Bottom Extrapolation
    for track in tracks:
        bottom_dash = track[0]  # Track 0 is the bottom-most because we sorted
        top_dash = track[-1]

        total_spatial_length = np.hypot(top_dash['x_min'] - bottom_dash['x_max'],
                                        top_dash['y_min'] - bottom_dash['y_max'])

        if total_spatial_length > 100 and bottom_dash['y_max'] > height * 0.7:
            # Reverse vector to point DOWN
            down_vec = -bottom_dash['dir_vec']

            if down_vec[1] > 0:  # Pointing downwards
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

    # 2. PERSPECTIVE-AWARE WEIGHTING
    y_min_phys, y_max_phys = y_pts.min(), y_pts.max()
    span = y_max_phys - y_min_phys + 1e-6
    weights = 1.0 + 9.0 * (1.0 - (y_pts - y_min_phys) / span)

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
                A, B, C = fit[0], fit[1], fit[2]
                return A * (z**2) + B * z + C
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
                fit = np.polyfit(z_pts[best_inliers], x_pts[best_inliers], actual_degree, w=weights[best_inliers])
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
            A, B, C = fit[0], fit[1], fit[2]
            return A * (z**2) + B * z + C
        else:
            B, C = fit[0], fit[1]
            return B * z + C
    return evaluator


def _find_and_draw_lane_boundaries(binary_mask, save_path_intermediate_dir=None, base_name=None, reference_point=None,
                                   drivable_mask=None, prev_left_contour=None, prev_right_contour=None,
                                   valid_y_bottom=None, capture_broken_imgs=False, image=None, force_single_line=False,
                                   allow_da_mixing=False, morph_kernel_size=(9, 9), center_is_current=None):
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
    do_debug_viz = bool(DEBUG_DRAW or save_path_intermediate_dir)
    # --- Step 0: Pre-process mask to remove noise ---
    debug_viz = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR) if do_debug_viz else None

    # Smooth the mask to close tiny internal holes that cause "spurs" (fake branches).
    # We use a custom kernel size passed from our centralized perception strategy
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, morph_kernel_size)
    b_rows = np.flatnonzero(np.any(binary_mask, axis=1))
    pad_m = max(morph_kernel_size[0], morph_kernel_size[1]) + 8
    if len(b_rows) > 0:
        by0 = max(0, int(b_rows[0]) - pad_m)
        by1 = min(height, int(b_rows[-1]) + pad_m + 1)
        b_cols = np.flatnonzero(np.any(binary_mask[by0:by1], axis=0))
        bx0 = max(0, int(b_cols[0]) - pad_m)
        bx1 = min(width, int(b_cols[-1]) + pad_m + 1)
        smoothed_roi = cv2.morphologyEx(binary_mask[by0:by1, bx0:bx1], cv2.MORPH_CLOSE, morph_kernel)
    else:
        by0 = by1 = bx0 = bx1 = 0
        smoothed_roi = None

    # Update debug_viz to show what smoothed_mask looks like
    if do_debug_viz:
        smoothed_mask = np.zeros_like(binary_mask)
        if smoothed_roi is not None:
            smoothed_mask[by0:by1, bx0:bx1] = smoothed_roi
        debug_viz = cv2.cvtColor(smoothed_mask, cv2.COLOR_GRAY2BGR)

    t_morph_time = (time.time() - t_step_start) * 1000.0
    t_step_start = time.time()
    # --- Step 1: Skeletonize to get thin lines ---
    try:
        from skimage.morphology import skeletonize
        skeleton = np.zeros_like(binary_mask)
        if smoothed_roi is not None:
            skel_roi = skeletonize(smoothed_roi // 255, method='zhang').astype(np.uint8) * 255
            kernel3x3 = np.ones((3, 3), dtype=np.uint8)
            for _ in range(5):
                neighbor_count = cv2.filter2D(skel_roi // 255, -1, kernel3x3)
                endpoints = (neighbor_count == 2) & (skel_roi > 0)
                skel_roi[endpoints] = 0
            skeleton[by0:by1, bx0:bx1] = skel_roi
    except ImportError:
        # Fallback if skimage is not available - return dummy values for the 13 return parameters
        return binary_mask, [], [], debug_viz, None, None, [], np.zeros_like(debug_viz), np.zeros_like(
            debug_viz), np.zeros_like(binary_mask), np.zeros_like(debug_viz), None, None

    split_skeleton = skeleton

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
        road_length = np.sqrt((top_x - bottom_x) ** 2 + (max_y - min_y) ** 2)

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
    candidates_viz = np.zeros((height, width, 3), dtype=np.uint8) if do_debug_viz else None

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
        if do_debug_viz:
            # Draw all surviving long contours with unique colors for debugging
            color = (int(np.random.randint(50, 255)), int(np.random.randint(50, 255)), int(np.random.randint(50, 255)))
            cv2.polylines(candidates_viz, [contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=color,
                          thickness=2)

        points = contour.reshape(-1, 2)
        x_pts, y_pts = points[:, 0], points[:, 1]

        # DEBUG: Add ID and y_span text to enable_gui vertical coverage
        y_span_debug = int(y_pts.max() - y_pts.min())

        # OPTIMIZATION PRE-FILTER: Skip fitting entirely for noisy or short fragments that will be rejected anyway
        if len(y_pts) < 100 or y_span_debug < 60:
            continue

        if do_debug_viz:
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
        y_start_da = int(height * 0.20)
        da_sub = drivable_mask[y_start_da:, :]
        mask_uint8 = da_sub if da_sub.dtype == np.uint8 else ((da_sub > 0).astype(np.uint8) * 255)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)

        ego_label = 0
        center_x_img = width // 2
        bottom_y = valid_y_bottom - 10 - y_start_da

        if num_labels > 1 and 0 <= int(bottom_y) < mask_uint8.shape[0]:
            ego_label = labels[int(bottom_y), int(center_x_img)]
            if ego_label == 0:
                ego_label = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1

        if ego_label > 0:
            # Scan much higher up to the top of the horizon (20% of image height instead of 45%)
            # This provides valuable distant curve coordinates to make the 3rd-degree polynomial fit highly accurate at the horizon.
            y_end_da = int(valid_y_bottom) - y_start_da
            raw_left = []
            raw_right = []
            x_min_ego = int(stats[ego_label, cv2.CC_STAT_LEFT])
            y_min_ego = int(stats[ego_label, cv2.CC_STAT_TOP])
            w_ego = int(stats[ego_label, cv2.CC_STAT_WIDTH])
            h_ego = int(stats[ego_label, cv2.CC_STAT_HEIGHT])
            y0 = ((max(0, y_min_ego) + 1) // 2) * 2
            y1 = min(y_end_da, y_min_ego + h_ego)
            if y0 < y1 and w_ego > 5:
                ego_roi = (labels[y0:y1:2, x_min_ego:x_min_ego + w_ego] == ego_label)
                valid_idx = np.flatnonzero(ego_roi.sum(axis=1) > 5)
                if len(valid_idx) > 0:
                    valid_roi = ego_roi[valid_idx]
                    ys_valid = y_start_da + y0 + valid_idx * 2
                    left_xs = np.argmax(valid_roi, axis=1) + x_min_ego
                    right_xs = (w_ego - 1 - np.argmax(valid_roi[:, ::-1], axis=1)) + x_min_ego
                    raw_left = [[int(x), int(y)] for x, y in zip(left_xs, ys_valid)]
                    raw_right = [[int(x), int(y)] for x, y in zip(right_xs, ys_valid)]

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
                            prev_x, prev_y = pts_bottom_up[idx - 1, 0], pts_bottom_up[idx - 1, 1]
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
                            prev_x, prev_y = pts_bottom_up[idx - 1, 0], pts_bottom_up[idx - 1, 1]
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
                            proj_dist_abs = abs(phys_x_max - (width / 2))
                            proj_x_bottom = float(phys_x_max + physical_slope * max(0.0, float(valid_y_bottom) - float(phys_y_max)))

                            # Calculate actual spatial/arc length of the DA edge to align with the LL contour length profile
                            spatial_length = 0.0
                            if len(pts_np) > 1:
                                spatial_length = np.sum(
                                    np.sqrt(np.diff(pts_np[:, 0]) ** 2 + np.diff(pts_np[:, 1]) ** 2))
                            da_length = int(spatial_length * 2.0)

                            da_edge_cands.append({
                                'lane': {'id': 998 if side == 'left' else 999, 'points': pts_np, 'fit_fn': fit_fn},
                                'x_bottom': phys_x_max, 'proj_x_bottom': proj_x_bottom, 'proj_dist_abs': proj_dist_abs,
                                'slope': physical_slope, 'pts': pts_np, 'centerline': (x_pts, y_pts),
                                'length': da_length, 'y_span': y_span, 'is_da': True
                            })
                    except Exception:
                        pass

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
            proj_x_bottom = float(phys_x_max + physical_slope * max(0.0, float(valid_y_bottom) - float(phys_y_max)))
            if float(x_pts.max()) < ego_center_x - 60.0 or (float(x_pts.max()) <= ego_center_x + 15.0 and physical_slope > 0.8 and float(phys_y_max) < height * 0.82):
                proj_x_bottom = min(proj_x_bottom, ego_center_x - 1.0)
            elif float(x_pts.min()) > ego_center_x + 60.0 or (float(x_pts.min()) >= ego_center_x - 15.0 and physical_slope < -0.8 and float(phys_y_max) < height * 0.82):
                proj_x_bottom = max(proj_x_bottom, ego_center_x + 1.0)
            y_unique, idx = np.unique(y_pts, return_inverse=True)
            x_unique = np.bincount(idx, weights=x_pts) / np.bincount(idx)

            enriched_cands.append({
                'lane': lane, 'x_bottom': physical_x_bottom, 'proj_x_bottom': proj_x_bottom, 'proj_dist_abs': proj_dist_abs,
                'slope': physical_slope, 'pts': pts, 'centerline': (x_unique, y_unique),
                'length': len(pts), 'y_span': y_span, 'is_da': False
            })

        # Add DA candidates if they exist
        if da_edge_cands:
            enriched_cands.extend(da_edge_cands)

        if enriched_cands:
            # Score all candidates (LL and DA)
            for cand in enriched_cands:
                if 'mean_eval_dist' not in cand:
                    y_eval_range = np.linspace(cand['centerline'][1].min(), valid_y_bottom, 20)
                    x_projected = np.array([cand['lane']['fit_fn'](y) for y in y_eval_range])
                    cand['mean_eval_dist'] = np.mean(np.abs(x_projected - ego_center_x))

            max_eval_dist = max([c['mean_eval_dist'] for c in enriched_cands if 'mean_eval_dist' in c] + [1.0])
            y_vp_score = height * VANISHING_POINT_Y_NORM
            road_h_score = max(1.0, float(valid_y_bottom) - y_vp_score)
            for cand in enriched_cands:
                norm_tracking = cand['mean_eval_dist'] / max_eval_dist
                norm_slope = min(abs(cand['slope']) / 2.0, 1.0)
                norm_proj = min(cand['proj_dist_abs'] / (width / 1.5), 1.0)
                span_cov = float(np.clip(cand['y_span'] / (road_h_score * 0.65), 0.0, 1.0))
                bot_gap = float(np.clip((float(valid_y_bottom) - float(cand['centerline'][1].max())) / road_h_score, 0.0, 1.0))
                ungrounded_pen = 0.5 * (1.0 - span_cov) + 0.5 * bot_gap
                outside_da_pen = 0.0
                if drivable_mask is not None and not cand.get('is_da', False) and len(cand['pts']) > 0:
                    c_pts = cand['pts']
                    step_da = max(1, len(c_pts) // 30)
                    s_pts = c_pts[::step_da]
                    in_da_cnt = 0
                    for px_d, py_d in s_pts:
                        iy = int(np.clip(py_d, 0, height - 1))
                        ix0 = int(np.clip(px_d - 12, 0, width - 1))
                        ix1 = int(np.clip(px_d + 13, 1, width))
                        if np.any(drivable_mask[iy, ix0:ix1] > 0):
                            in_da_cnt += 1
                    outside_da_pen = 1.0 - (float(in_da_cnt) / max(1, len(s_pts)))
                cand['outside_da_pen'] = outside_da_pen
                cand['combined_score'] = 0.6 * norm_tracking + 0.3 * norm_slope + 0.1 * norm_proj + 0.35 * ungrounded_pen + 0.45 * outside_da_pen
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

                    is_curled_noise = False
                    if not cand.get('is_da', False) and cand['y_span'] < 200:
                        cx_u, cy_u = cand['centerline']
                        if len(cx_u) >= 6:
                            mid_idx = len(cx_u) // 2
                            dx_upper = float(cx_u[mid_idx] - cx_u[0])
                            dx_lower = float(cx_u[-1] - cx_u[mid_idx])
                            if (dx_upper * dx_lower < 0) and min(abs(dx_upper), abs(dx_lower)) > 25.0:
                                is_curled_noise = True

                    if is_long_enough and is_tall_enough and not is_curled_noise:
                        cand['status'] = "OK"
                    else:
                        if is_curled_noise:
                            cand['status'] = "REJ_CURL"
                        elif not is_long_enough and not is_tall_enough:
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
            sorted_ll_cands = sorted(ll_cands, key=lambda c: c.get('proj_x_bottom', c['x_bottom']))
            left_of_center = [c for c in sorted_ll_cands if c.get('proj_x_bottom', c['x_bottom']) < left_margin]
            right_of_center = [c for c in sorted_ll_cands if c.get('proj_x_bottom', c['x_bottom']) >= right_margin]

            best_left_ll = None
            best_right_ll = None

            if left_of_center and right_of_center:
                best_left_ll = min(left_of_center, key=lambda c: c['combined_score'])
                best_right_ll = min(right_of_center, key=lambda c: c['combined_score'])
            elif len(left_of_center) >= 2 and not right_of_center:
                best_right_candidate = left_of_center[-1]
                too_far_left_threshold = width * 0.45  # Must be closer to center than 45% of width to act as right boundary
                if best_right_candidate.get('proj_x_bottom', best_right_candidate['x_bottom']) < too_far_left_threshold:
                    # Both lines are too far left! Treat as single line (elect only the highest-scoring candidate)
                    best_left_ll = min(left_of_center, key=lambda c: c['combined_score'])
                    best_right_ll = None
                else:
                    best_right_ll = best_right_candidate
                    best_left_ll = min(left_of_center[:-1], key=lambda c: c['combined_score'])
            elif len(right_of_center) >= 2 and not left_of_center:
                best_left_candidate = right_of_center[0]
                too_far_right_threshold = width * 0.55  # Must be closer to center than 55% of width to act as left boundary
                if best_left_candidate.get('proj_x_bottom', best_left_candidate['x_bottom']) > too_far_right_threshold:
                    # Both lines are too far right! Treat as single line (elect only the highest-scoring candidate)
                    best_right_ll = min(right_of_center, key=lambda c: c['combined_score'])
                    best_left_ll = None
                else:
                    best_left_ll = best_left_candidate
                    best_right_ll = min(right_of_center[1:], key=lambda c: c['combined_score'])
            elif len(sorted_ll_cands) == 1:
                cand = sorted_ll_cands[0]
                if cand.get('proj_x_bottom', cand['x_bottom']) < left_margin:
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
                    best_left_da = next(iter(sorted([c for c in da_cands if c['x_bottom'] < left_margin],
                                                    key=lambda c: c['combined_score'])), None)
                    best_right_da = next(iter(sorted([c for c in da_cands if c['x_bottom'] >= right_margin],
                                                     key=lambda c: c['combined_score'])), None)

                    best_left_pool = [c for c in [best_left_ll, best_left_da] if c]
                    best_right_pool = [c for c in [best_right_ll, best_right_da] if c]

                    best_left_cand = min(best_left_pool, key=lambda c: c['combined_score']) if best_left_pool else None
                    best_right_cand = min(best_right_pool,
                                          key=lambda c: c['combined_score']) if best_right_pool else None

                    use_center_is_current = CENTER_IS_CURRENT if center_is_current is None else bool(center_is_current)
                    if use_center_is_current and best_left_cand and best_right_cand:
                        if best_left_cand.get('is_da', False) != best_right_cand.get('is_da', False):
                            da_cand = best_left_cand if best_left_cand.get('is_da', False) else best_right_cand
                            ll_cand = best_right_cand if da_cand is best_left_cand else best_left_cand
                            if ll_cand.get('y_span', 0) < 100 and ll_cand.get('y_span', 0) < da_cand.get('y_span', 0) * 0.5:
                                if ll_cand is best_left_cand:
                                    best_left_cand = None
                                else:
                                    best_right_cand = None

                    if use_center_is_current and ((best_left_cand is not None) != (best_right_cand is not None)):
                        sole_cand = best_left_cand if best_left_cand is not None else best_right_cand
                        if (not sole_cand.get('is_da', False)) and sole_cand.get('y_span', 0) < 90 and sole_cand.get('length', 0) < 250 and da_cands:
                            best_long_da = max(da_cands, key=lambda c: c['length'])
                            if best_long_da.get('y_span', 0) >= sole_cand.get('y_span', 0) * 1.8 and best_long_da.get('length', 0) >= sole_cand.get('length', 0) * 3.0:
                                if best_long_da.get('proj_x_bottom', best_long_da['x_bottom']) < ego_center_x:
                                    best_left_cand, best_right_cand = best_long_da, None
                                else:
                                    best_left_cand, best_right_cand = None, best_long_da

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
                if len(da_cands) >= 2:
                    longest_da = max(da_cands, key=lambda c: c['length'])
                    filtered_da = [
                        c for c in da_cands
                        if not (c['length'] < longest_da['length'] * 0.35 or c['centerline'][1].min() > height * 0.72)
                    ]
                    if filtered_da:
                        da_cands = filtered_da
                if da_cands:
                    best_da = min(da_cands, key=lambda c: c['combined_score'])
                    best_da['is_elected'] = True
                    elected_cands = [best_da]
                    if best_da.get('proj_x_bottom', best_da['x_bottom']) < ego_center_x:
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
                l_ys = best_left_cand['centerline'][1]
                r_ys = best_right_cand['centerline'][1]
                bot_y_l = min(float(valid_y_bottom), float(l_ys.max()))
                bot_y_r = min(float(valid_y_bottom), float(r_ys.max()))

                # Evaluate width at the highest detected point of either line
                top_y_l = float(l_ys.min())
                top_y_r = float(r_ys.min())
                has_vertical_overlap = max(top_y_l, top_y_r) < min(bot_y_l, bot_y_r)
                if has_vertical_overlap:
                    bot_y = min(bot_y_l, bot_y_r)
                    top_y = max(top_y_l, top_y_r)
                    x_left_bottom = float(np.atleast_1d(best_left_cand['lane']['fit_fn'](bot_y))[0])
                    x_right_bottom = float(np.atleast_1d(best_right_cand['lane']['fit_fn'](bot_y))[0])
                    x_left_top = float(np.atleast_1d(best_left_cand['lane']['fit_fn'](top_y))[0])
                    x_right_top = float(np.atleast_1d(best_right_cand['lane']['fit_fn'](top_y))[0])
                else:
                    bot_y = max(bot_y_l, bot_y_r)
                    top_y = min(top_y_l, top_y_r)
                    x_left_bottom = float(np.atleast_1d(best_left_cand['lane']['fit_fn'](bot_y_l))[0])
                    x_right_bottom = float(np.atleast_1d(best_right_cand['lane']['fit_fn'](bot_y_r))[0])
                    x_left_top = float(np.atleast_1d(best_left_cand['lane']['fit_fn'](np.clip(top_y, top_y_l, bot_y_l)))[0])
                    x_right_top = float(np.atleast_1d(best_right_cand['lane']['fit_fn'](np.clip(top_y, top_y_r, bot_y_r)))[0])
                width_bottom = abs(x_right_bottom - x_left_bottom)
                width_top = abs(x_right_top - x_left_top)

                y_vp = height * VANISHING_POINT_Y_NORM
                bot_scale = np.clip(
                    (float(bot_y) - y_vp) / max(1.0, float(valid_y_bottom) - y_vp),
                    0.25, 1.0
                )
                expected_ratio = np.clip(
                    (float(top_y) - y_vp) / max(1.0, float(bot_y) - y_vp),
                    0.15, 1.0
                )
                allowed_top_ratio = min(1.05, max(TOP_LINES_IMAGE_WIDE_THRESOLD, expected_ratio * 1.6))
                same_dir_curve = (
                    (best_left_cand['slope'] * best_right_cand['slope'] > 0)
                    and width_bottom < (width * 0.35)
                    and width_top < (width * 0.25)
                )
                if width_bottom > (width * BOTTOM_LINES_IMAGE_WIDE_THRESOLD * bot_scale) or (
                        (not same_dir_curve) and width_top > (width_bottom * allowed_top_ratio)):
                    is_over_wide = True

                if is_over_wide:
                    rescued_pair = None
                    if left_of_center and right_of_center and (len(left_of_center) > 1 or len(right_of_center) > 1):
                        alt_pairs = [
                            (lc, rc) for lc in left_of_center for rc in right_of_center
                            if not (lc is best_left_cand and rc is best_right_cand)
                        ]
                        alt_pairs.sort(key=lambda pair: pair[0]['combined_score'] + pair[1]['combined_score'])
                        for lc, rc in alt_pairs:
                            a_lys, a_rys = lc['centerline'][1], rc['centerline'][1]
                            a_byl, a_byr = min(float(valid_y_bottom), float(a_lys.max())), min(float(valid_y_bottom), float(a_rys.max()))
                            a_tyl, a_tyr = float(a_lys.min()), float(a_rys.min())
                            if max(a_tyl, a_tyr) < min(a_byl, a_byr):
                                a_by, a_ty = min(a_byl, a_byr), max(a_tyl, a_tyr)
                                a_xlb = float(np.atleast_1d(lc['lane']['fit_fn'](a_by))[0])
                                a_xrb = float(np.atleast_1d(rc['lane']['fit_fn'](a_by))[0])
                                a_xlt = float(np.atleast_1d(lc['lane']['fit_fn'](a_ty))[0])
                                a_xrt = float(np.atleast_1d(rc['lane']['fit_fn'](a_ty))[0])
                            else:
                                a_by, a_ty = max(a_byl, a_byr), min(a_tyl, a_tyr)
                                a_xlb = float(np.atleast_1d(lc['lane']['fit_fn'](a_byl))[0])
                                a_xrb = float(np.atleast_1d(rc['lane']['fit_fn'](a_byr))[0])
                                a_xlt = float(np.atleast_1d(lc['lane']['fit_fn'](np.clip(a_ty, a_tyl, a_byl)))[0])
                                a_xrt = float(np.atleast_1d(rc['lane']['fit_fn'](np.clip(a_ty, a_tyr, a_byr)))[0])
                            a_wb, a_wt = abs(a_xrb - a_xlb), abs(a_xrt - a_xlt)
                            a_bs = np.clip((float(a_by) - y_vp) / max(1.0, float(valid_y_bottom) - y_vp), 0.25, 1.0)
                            a_er = np.clip((float(a_ty) - y_vp) / max(1.0, float(a_by) - y_vp), 0.15, 1.0)
                            a_atr = min(1.05, max(TOP_LINES_IMAGE_WIDE_THRESOLD, a_er * 1.6))
                            a_sdc = (lc['slope'] * rc['slope'] > 0) and a_wb < (width * 0.35) and a_wt < (width * 0.25)
                            if not (a_wb > (width * BOTTOM_LINES_IMAGE_WIDE_THRESOLD * a_bs) or ((not a_sdc) and a_wt > (a_wb * a_atr))):
                                rescued_pair = (lc, rc, a_wb, a_wt)
                                break
                    if rescued_pair is not None:
                        best_left_cand['is_elected'] = False
                        best_right_cand['is_elected'] = False
                        best_left_cand, best_right_cand, width_bottom, width_top = rescued_pair
                        best_left_cand['is_elected'] = True
                        best_right_cand['is_elected'] = True
                        elected_cands = [best_left_cand, best_right_cand]
                        is_over_wide = False
                    else:
                        # Discard worse and keep 1
                        winner = min([best_left_cand, best_right_cand], key=lambda c: c['combined_score'])
                        loser = best_left_cand if winner == best_right_cand else best_right_cand
                        loser['is_elected'] = False
                        elected_cands = [winner]
                        prev_left, prev_right = best_left_cand, best_right_cand
                        best_left_cand = winner if winner is prev_left else None
                        best_right_cand = winner if winner is prev_right else None

            if len(elected_cands) == 1:
                # Re-verify the single winner side just for text display
                if elected_cands[0].get('proj_x_bottom', elected_cands[0]['x_bottom']) < ego_center_x:
                    best_left_cand, best_right_cand = elected_cands[0], None
                else:
                    best_left_cand, best_right_cand = None, elected_cands[0]

                if do_debug_viz:
                    cv2.putText(candidates_viz, f"ONLY 1 LANE ELECTED (ID: {elected_cands[0]['lane']['id']})", (20, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

            if do_debug_viz:
                for i, d_txt in enumerate(debug_distances):
                    cv2.putText(candidates_viz, d_txt, (20, 90 + (i * 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 1)

            t_sel_math_time = (time.time() - t_sel_math_start) * 1000.0
            t_sel_draw_start = time.time()
            # 3. DRAW EVERYTHING ON CANDIDATES_VIZ
            # Sort candidates so the elected ones are drawn LAST (on top)
            if do_debug_viz:
                drawing_order = sorted(enriched_cands, key=lambda c: 1 if c.get('is_elected', False) else 0)
                drawn_y_intervals = []
                for idx, cand in enumerate(drawing_order):
                    is_elected = cand.get('is_elected', False)

                    if cand.get('rejected_overlap', False):
                        color = (0, 0, 255)  # Red if rejected for being too close
                        status_override = "REJ_OVERLAP"
                    elif is_elected:
                        color = (0, 255, 0)  # Green if elected
                        status_override = "ELECT"
                    else:
                        color = (0, 165, 255)  # Orange if regular candidate
                    status_override = cand['status']

                    # DRAW THE PHYSICAL PIXELS
                    # We no longer draw the `fit_fn` polynomial here. If the polynomial explodes,
                    # clipping it just causes OpenCV to draw a zigzagging horizontal line across the screen.
                    # We simply draw the actual physical points that generated the candidate in the correct status color.
                    physical_pts = cand['pts'].reshape((-1, 1, 2)).astype(np.int32)
                    cv2.polylines(candidates_viz, [physical_pts], isClosed=False, color=color,
                                  thickness=2 if is_elected else 1)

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
                    cv2.rectangle(candidates_viz, (text_x - 2, text_y - 15), (text_x + max_tw + 2, text_y + 35),
                                  (0, 0, 0), -1)
                    cv2.putText(candidates_viz, debug_txt, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    cv2.putText(candidates_viz, parts_txt, (text_x, text_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color,
                                1)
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
            img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/single_line/{int(time.time() * 1000)}.png"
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
    if do_debug_viz:
        if best_left_contour is not None:
            cv2.polylines(candidates_viz, [best_left_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False,
                          color=(255, 255, 0),
                          thickness=2)
        if best_right_contour is not None:
            cv2.polylines(candidates_viz, [best_right_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False,
                          color=(255, 0, 255),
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
                    pred_low = fit_low[0] * lower_pts[:, 1] + fit_low[1]
                    split_jump = abs(float(fit_low[0] * split_y + fit_low[1]) - float(poly_fit_fn(split_y)[0]))
                    if float(np.mean(np.abs(pred_low - lower_pts[:, 0]))) < 4.0 and split_jump < 6.0:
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
                    if enable_up_extrap and poly_fit_fn is None:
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
    r_poly_fit = best_right_cand['lane']['fit_fn'] if (
                best_right_cand and best_right_cand.get('is_da', False)) else None

    l_min_y, l_max_y, l_eval, _, _, _, _ = get_interpolator_and_tangent(best_left_contour, l_fit_up, l_fit_down,
                                                                        l_poly_fit)
    r_min_y, r_max_y, r_eval, _, _, _, _ = get_interpolator_and_tangent(best_right_contour, r_fit_up, r_fit_down,
                                                                        r_poly_fit)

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
    if do_debug_viz:
        lines_debug_viz = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)
        if best_left_contour is not None:
            cv2.polylines(lines_debug_viz, [best_left_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False,
                          color=(255, 0, 0), thickness=2)
        if best_right_contour is not None:
            cv2.polylines(lines_debug_viz, [best_right_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False,
                          color=(0, 0, 255), thickness=2)
        all_paths_viz = lines_debug_viz.copy()
    else:
        lines_debug_viz = None
        all_paths_viz = None

    # Draw the specific points used for the upward and downward extensions in Bright Green
    if do_debug_viz:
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
        detected_top_y = int(min(y_min_candidates))
        y_min = detected_top_y if detected_top_y <= int(height * 0.58) else min(detected_top_y, horizon_y)
        y_min = max(y_min, int(height * VANISHING_POINT_Y_NORM))
        if drivable_mask is not None:
            row_has_da = np.any(drivable_mask > 0, axis=1)
            if np.any(row_has_da):
                da_top_y = int(np.argmax(row_has_da))
                y_min = max(y_min, da_top_y)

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

        use_center_is_current = CENTER_IS_CURRENT if center_is_current is None else bool(center_is_current)
        if use_center_is_current and has_overlap_model and l_eval is not None and r_eval is not None:
            y_vp_lock = height * VANISHING_POINT_Y_NORM
            denom_lock = max(1.0, float(y_max) - y_vp_lock)
            top_ratio_lock = float(np.clip(float(ONE_LINE_SHIFT_TOP) / max(1.0, float(ONE_LINE_SHIFT_BOTTOM)), 0.18, 0.95))
            da_sorted = sorted([c for c in all_valid if c.get('is_da', False)], key=lambda c: c['combined_score'])
            updated_l, updated_r = False, False
            max_da_shift_lock = max(width * 0.48, ONE_LINE_SHIFT_BOTTOM * (width / 1280.0) * 1.8)
            for da_c in da_sorted:
                try:
                    da_xs, da_ys = da_c['centerline'][0], da_c['centerline'][1]
                    in_f = (da_xs >= 0) & (da_xs <= width) & (da_ys <= y_max)
                    if np.any(in_f):
                        idx_ref = int(np.argmax(da_ys[in_f]))
                        ref_x = float(da_xs[in_f][idx_ref])
                        ref_y = float(da_ys[in_f][idx_ref])
                    else:
                        ref_x = float(da_c['x_bottom'])
                        ref_y = float(min(y_max, da_ys.max()))
                    if ref_y < height * 0.58:
                        continue
                    lx_ref = l_eval(ref_y, enable_up_extrap=False)
                    rx_ref = r_eval(ref_y, enable_up_extrap=False)
                    if lx_ref is None or rx_ref is None:
                        continue
                    mid_ref = 0.5 * (float(lx_ref) + float(rx_ref))
                    t_ref = float(np.clip((ref_y - y_vp_lock) / denom_lock, 0.15, 1.0))
                    scale_ref = top_ratio_lock + (1.0 - top_ratio_lock) * t_ref
                    norm_shift = abs(ref_x - mid_ref) / max(scale_ref, 0.18)
                except Exception:
                    continue
                if norm_shift > max_da_shift_lock * 1.25:
                    continue
                if not updated_l and ref_x < mid_ref and norm_shift > 10.0:
                    _TEMPORAL_DA_SHIFT_STATE['left'] = float(min(norm_shift, max_da_shift_lock))
                    updated_l = True
                elif not updated_r and ref_x > mid_ref and norm_shift > 10.0:
                    _TEMPORAL_DA_SHIFT_STATE['right'] = float(min(norm_shift, max_da_shift_lock))
                    updated_r = True
                if updated_l and updated_r:
                    break

        used_normal_path = False
        if use_center_is_current and not has_overlap_model and ((l_eval is not None) != (r_eval is not None)):
            single_side = 'left' if l_eval is not None else 'right'
            single_eval = l_eval if l_eval is not None else r_eval
            single_cand = best_left_cand if l_eval is not None else best_right_cand
            normal_res = _compute_inward_normal_path(
                sampled_ys, y_max, height, width, single_cand, single_eval, single_side, enable_extrap,
                drivable_mask=drivable_mask,
                locked_shift_bottom=_TEMPORAL_DA_SHIFT_STATE[single_side]
            )
            if normal_res is not None:
                hybrid_path_pts, hybrid_path_debug_pts = normal_res
                for y in sampled_ys:
                    lx_v = l_eval(y, enable_up_extrap=enable_extrap) if l_eval else None
                    rx_v = r_eval(y, enable_up_extrap=enable_extrap) if r_eval else None
                    if lx_v is not None: left_extended_pts_for_viz.append([int(lx_v), int(y)])
                    if rx_v is not None: right_extended_pts_for_viz.append([int(rx_v), int(y)])
                used_normal_path = True

        for y in ([] if used_normal_path else sampled_ys):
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
                l_past_bot = has_overlap_model and (l_max_y is not None) and (y > l_max_y + 15) and (r_max_y is not None) and (y <= r_max_y + 15)
                r_past_bot = has_overlap_model and (r_max_y is not None) and (y > r_max_y + 15) and (l_max_y is not None) and (y <= l_max_y + 15)
                if l_past_bot or (has_overlap_model and lx >= rx - 20 and r_max_y is not None and y <= r_max_y + 15):
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(rx - shift), y])
                    hybrid_path_debug_pts.append((None, None, int(rx), int(y)))
                elif r_past_bot or (has_overlap_model and lx >= rx - 20 and l_max_y is not None and y <= l_max_y + 15):
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(lx + shift), y])
                    hybrid_path_debug_pts.append((int(lx), int(y), None, None))
                else:
                    mid_x = (lx + rx) / 2.0
                    hybrid_path_pts.append([int(mid_x), y])
                    hybrid_path_debug_pts.append((int(lx), int(y), int(rx), int(y)))
            elif lx is not None:
                # Only left line is available at this height
                if has_overlap_model:
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(lx + shift), y])
                else:
                    shift = _compute_single_boundary_shift(
                        y, y_max, height, width, best_left_cand, l_eval, 'left', enable_extrap,
                        center_is_current=center_is_current
                    )
                    hybrid_path_pts.append([int(lx + shift), y])
                hybrid_path_debug_pts.append((int(lx), int(y), None, None))
            elif rx is not None:
                # Only right line is available at this height
                if has_overlap_model:
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(rx - shift), y])
                else:
                    shift = _compute_single_boundary_shift(
                        y, y_max, height, width, best_right_cand, r_eval, 'right', enable_extrap,
                        center_is_current=center_is_current
                    )
                    hybrid_path_pts.append([int(rx - shift), y])
                hybrid_path_debug_pts.append((None, None, int(rx), int(y)))

    t_path_end = time.time()

    if _COLLECT_DIAGNOSTICS:
        _LAST_FRAME_DIAGNOSTICS.clear()
        _LAST_FRAME_DIAGNOSTICS.update({
            "n_elected": len(elected_cands) if 'elected_cands' in locals() else 0,
            "elected_ids": [c['lane']['id'] for c in elected_cands] if 'elected_cands' in locals() else [],
            "over_wide": bool(is_over_wide) if 'is_over_wide' in locals() else False,
            "w_bot": round(float(width_bottom), 1) if 'width_bottom' in locals() else None,
            "w_top": round(float(width_top), 1) if 'width_top' in locals() else None,
            "used_normal_path": bool(used_normal_path) if 'used_normal_path' in locals() else False,
            "cands": [
                {
                    "id": c['lane']['id'],
                    "da": bool(c.get('is_da', False)),
                    "st": c.get('status', '?'),
                    "el": bool(c.get('is_elected', False)),
                    "len": int(c.get('length', 0)),
                    "ys": int(c.get('y_span', 0)),
                    "ymin": int(c['centerline'][1].min()),
                    "ymax": int(c['centerline'][1].max()),
                    "xb": round(float(c.get('x_bottom', 0.0)), 1),
                    "pxb": round(float(c.get('proj_x_bottom', c.get('x_bottom', 0.0))), 1),
                    "sl": round(float(c.get('slope', 0.0)), 2),
                    "oda": round(float(c.get('outside_da_pen', 0.0)), 2),
                    "sc": round(float(c.get('combined_score', 0.0)), 2),
                }
                for c in (enriched_cands if 'enriched_cands' in locals() else [])
                if c.get('status') == 'OK' or c.get('is_elected', False)
            ],
        })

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

        if do_debug_viz:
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
    all_extended_lines_mask = final_mask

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
        print(
            f"[debug] BOUNDARIES DETAIL | Morph: {t_morph_time:.1f}ms | Skeleton: {t_skeleton_time:.1f}ms | Contours: {t_contours_time:.1f}ms | Fitting: {t_fitting_time:.1f}ms | Select: {t_selection_time:.1f}ms | Draw: {t_drawing_time:.1f}ms")
    return final_mask, [], [], debug_viz, None, None, final_hybrid_path_points, lines_debug_viz, all_paths_viz, all_extended_lines_mask, candidates_viz, best_left_raw, best_right_raw

# ==============================================================================
_g_last_center_lanes = None
_g_last_valid_agent_centers = None
_g_agent_dropout_count = 0
_g_last_valid_gt_centers = None
_g_gt_dropout_count = 0
_g_consecutive_jumps = 0
_g_force_da_next = False
_g_in_drivable_fallback_hold = False

_g_filter_noise = False  # Set dynamically by followlane_carla_sb_3.py
_g_smooth_output = False  # Set dynamically by followlane_carla_sb_3.py

_g_prev_filtered_points = None
_g_jump_counters = None  # Legacy tracker, kept for module compatibility
_g_last_raw_points = None
_g_last_point_status = None
_g_last_filtered_points = None


def apply_temporal_filter_and_spline_smoothing(center_lanes, width, height):
    global _g_prev_filtered_points, _g_last_raw_points, _g_last_point_status, _g_last_filtered_points, _g_consecutive_jumps, _g_smooth_output

    if not _g_smooth_output:
        return center_lanes

    if center_lanes is None or len(center_lanes) != 10:
        return center_lanes

    _g_last_raw_points = np.copy(center_lanes).astype(int)
    _g_last_point_status = np.ones(10, dtype=bool)

    # Reset memory if overall displacement jumps or scene resets
    if _g_prev_filtered_points is not None:
        avg_dist = np.mean([np.linalg.norm(center_lanes[i] - _g_prev_filtered_points[i]) for i in range(10)])
        y_top_shift = abs(center_lanes[-1, 1] - _g_prev_filtered_points[-1, 1])
        if avg_dist > 250.0 or y_top_shift > 75.0:
            _g_prev_filtered_points = None

    if _g_prev_filtered_points is None:
        _g_prev_filtered_points = np.copy(center_lanes).astype(float)
        _g_consecutive_jumps = 0
        _g_last_filtered_points = np.copy(center_lanes).astype(int)
        return center_lanes

    JUMP_THRESHOLD = 8.0
    frame_has_jump = False

    for i in range(10):
        curr_p = center_lanes[i]
        prev_p = _g_prev_filtered_points[i]
        if np.linalg.norm(curr_p - prev_p) > JUMP_THRESHOLD:
            frame_has_jump = True
            break

    filtered_points = np.copy(center_lanes).astype(float)

    if frame_has_jump:
        _g_consecutive_jumps += 1
        if _g_consecutive_jumps >= 3:
            _g_consecutive_jumps = 0
            _g_last_point_status = np.ones(10, dtype=bool)
        else:
            # When holding points on a jump, update Y to match current frame horizon
            filtered_points = np.copy(_g_prev_filtered_points)
            filtered_points[:, 1] = center_lanes[:, 1]
            _g_last_point_status = np.zeros(10, dtype=bool)
    else:
        _g_consecutive_jumps = 0
        _g_last_point_status = np.ones(10, dtype=bool)

    _g_prev_filtered_points = np.copy(filtered_points)
    _g_last_filtered_points = np.copy(filtered_points).astype(int)

    try:
        x_coords = filtered_points[:, 0]
        y_coords = filtered_points[:, 1]
        z = y_coords - float(height)

        if os.environ.get("USE_BELL_WEIGHTS", "false") == "true":
            weights = np.array([0.4, 0.6, 0.9, 1.0, 1.0, 1.0, 0.9, 0.7, 0.3, 0.1])
        else:
            weights = np.linspace(0.3, 1.0, len(z))

        coefficients = np.polyfit(z, x_coords, 3, w=weights)
        A, B, C, D = coefficients[0], coefficients[1], coefficients[2], coefficients[3]

        if abs(A) > 1.5e-5:
            quad_coeffs = np.polyfit(z, x_coords, 2, w=weights)
            A = 0.0
            B, C, D = quad_coeffs[0], quad_coeffs[1], quad_coeffs[2]

        smoothed_x = A * (z**3) + B * (z**2) + C * z + D
        smoothed_center_lanes = np.column_stack((smoothed_x.astype(np.int32), y_coords.astype(np.int32)))
        return smoothed_center_lanes

    except Exception as e:
        print(f"[TemporalFilter] Spline error: {e}. Falling back to filtered points.")
        return filtered_points.astype(np.int32)


def extract_masks_from_semantic_image(semantic_image):
    """
    Extracts binary lane markings mask and drivable road mask from the CARLA
    semantic segmentation camera image.
    Supports:
      1. CityScapesPalette image in RGB or BGR/BGRA channel order:
         - Lane markings: RGB (157, 234, 50) or BGR (50, 234, 157)
         - Road / Drivable: RGB (128, 64, 128) or BGR (128, 64, 128)
      2. Raw CARLA semantic tag IDs (Tag 6 = Lane markings, Tag 7 = Road).
    Returns:
      ll_segment (uint8, 0 or 255), da_seg (uint8, 0 or 255)
    """
    if semantic_image is None:
        return None, None

    if len(semantic_image.shape) == 3 and semantic_image.shape[2] >= 3:
        ch0 = semantic_image[:, :, 0]
        ch1 = semantic_image[:, :, 1]
        ch2 = semantic_image[:, :, 2]

        # Case A: RGB order (R=157, G=234, B=50)
        lane_mask_rgb = (
            (np.abs(ch0.astype(np.int16) - 157) <= 15) &
            (np.abs(ch1.astype(np.int16) - 234) <= 15) &
            (np.abs(ch2.astype(np.int16) - 50) <= 15)
        )
        # Case B: BGR order (B=50, G=234, R=157)
        lane_mask_bgr = (
            (np.abs(ch0.astype(np.int16) - 50) <= 15) &
            (np.abs(ch1.astype(np.int16) - 234) <= 15) &
            (np.abs(ch2.astype(np.int16) - 157) <= 15)
        )
        lane_mask_color = lane_mask_rgb | lane_mask_bgr

        # Road in CityScapes: R=128, G=64, B=128 (identical in RGB and BGR)
        road_mask_color = (
            (np.abs(ch0.astype(np.int16) - 128) <= 15) &
            (np.abs(ch1.astype(np.int16) - 64) <= 15) &
            (np.abs(ch2.astype(np.int16) - 128) <= 15)
        )

        # Check for raw tag in first channel (or B/R)
        lane_mask_tag = (ch0 == 6) | (ch2 == 6)
        road_mask_tag = (ch0 == 7) | (ch2 == 7)

        ll_mask = (lane_mask_color | lane_mask_tag).astype(np.uint8) * 255
        da_mask = (road_mask_color | road_mask_tag).astype(np.uint8) * 255
    else:
        tag_channel = semantic_image if len(semantic_image.shape) == 2 else semantic_image[:, :, 0]
        ll_mask = (tag_channel == 6).astype(np.uint8) * 255
        da_mask = (tag_channel == 7).astype(np.uint8) * 255

    return ll_mask, da_mask


def detect_lanes_semantic_gt_agent(image, save_path_intermediate_dir=None, img_path=None, **kwargs):
    """
    Offline perception agent for ground-truth semantic segmentation images.
    Extracts lane and drivable area masks, projects them into BEV space, and fits lane centers.
    """
    base_name = Path(img_path).stem if img_path else "debug"
    orig_height, orig_width = image.shape[:2]

    ll_segment, da_seg = extract_masks_from_semantic_image(image)
    if ll_segment is None:
        ll_segment = np.zeros((orig_height, orig_width), dtype=np.uint8)
    if da_seg is None:
        da_seg = np.zeros((orig_height, orig_width), dtype=np.uint8)

    ipm_center_lanes, bev_debug_img, raw_cam_center_pts, bev_da_debug_img = compute_center_points_ipm(
        ll_segment,
        drivable_mask=da_seg,
        orig_width=orig_width,
        orig_height=orig_height,
        save_path_intermediate_dir=save_path_intermediate_dir,
        base_name=base_name
    )

    global _g_last_valid_gt_centers, _g_gt_dropout_count

    if ipm_center_lanes is not None and len(ipm_center_lanes) == 10:
        center_lanes = ipm_center_lanes
        _g_last_valid_gt_centers = np.array(ipm_center_lanes).copy()
        _g_gt_dropout_count = 0
    elif _g_last_valid_gt_centers is not None and _g_gt_dropout_count < 5:
        _g_gt_dropout_count += 1
        center_lanes = np.array(_g_last_valid_gt_centers).copy()
    else:
        center_x = orig_width // 2
        target_ys = np.linspace(orig_height - 40, orig_height // 2, 10).astype(int)
        center_lanes = np.column_stack((np.full(10, center_x, dtype=np.int32), target_ys)).astype(np.int32)

    global _g_last_bev_debug_img
    _g_last_bev_debug_img = bev_debug_img.copy() if bev_debug_img is not None else None

    raw_errors = (center_lanes[:, 0] - (orig_width // 2))
    weights = np.linspace(0.2, 1.0, len(raw_errors))
    distance_to_center = float(np.clip((np.sum(raw_errors * weights) / np.sum(weights)) / (orig_width // 4), -1.0, 1.0))

    overlay_base = cv2.cvtColor(ll_segment, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 or image.shape[2] == 1 else image.copy()
    paths_image = overlay_base.copy()
    paths_image[ll_segment > 0] = [0, 255, 255]
    for pt in center_lanes:
        cv2.circle(paths_image, (int(pt[0]), int(pt[1])), 5, (255, 0, 255), -1)

    if save_path_intermediate_dir:
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_semantic_lines.png"), ll_segment)
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_semantic_da.png"), da_seg)
        if bev_debug_img is not None:
            cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_bev_projection.png"), bev_debug_img)
        cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_reprojected_2d.png"), paths_image)

        # Draw LiDAR corridor projection in 2D image coordinates to verify alignment with center points
        try:
            bev_pts = project_points_to_bev(center_lanes)
            if len(bev_pts) >= 3:
                x_bev = bev_pts[:, 0]
                y_bev = bev_pts[:, 1]
                x_road = (595.50749938 - y_bev) / 14.97500006
                x_lidar = x_road - 1.0
                y_lidar = (x_bev - 200.0) / 40.0

                valid_metric = (x_lidar >= 1.5) & (x_lidar <= 45.0) & (np.abs(y_lidar) <= 3.5)
                x_filt = x_lidar[valid_metric]
                y_filt = y_lidar[valid_metric]

                if len(x_filt) >= 3:
                    sort_idx = np.argsort(x_filt)
                    x_filt = x_filt[sort_idx]
                    y_filt = y_filt[sort_idx]

                    weights_lidar = 1.0 / np.sqrt(np.clip(x_filt, 1.5, 45.0))
                    lin_fit = np.polyfit(x_filt, y_filt, 1, w=weights_lidar)
                    lane_poly = np.array([0.0, lin_fit[0], lin_fit[1]], dtype=np.float64)
                    lin_res = float(np.mean(np.abs(np.polyval(lane_poly, x_filt) - y_filt)))

                    x_span = float(x_filt[-1] - x_filt[0])
                    if x_span >= 10.0 and len(x_filt) >= 5 and lin_res > 0.12:
                        try:
                            quad_fit = np.polyfit(x_filt, y_filt, 2, w=weights_lidar)
                            quad_res = float(np.mean(np.abs(np.polyval(quad_fit, x_filt) - y_filt)))
                            if abs(quad_fit[0]) <= 0.0035 and (lin_res - quad_res) > 0.06:
                                lane_poly = quad_fit
                        except Exception:
                            pass

                    # Sample corridor in metric LiDAR space: center, left boundary (-half_width), right boundary (+half_width)
                    x_samples = np.linspace(max(2.5, x_filt[0]), min(40.0, x_filt[-1]), 40)
                    y_center_samples = lane_poly[0] * (x_samples ** 2) + lane_poly[1] * x_samples + lane_poly[2]
                    half_widths = np.minimum(1.45, 1.25 + 0.005 * x_samples)

                    # Convert back to BEV pixel coordinates
                    # x_road = x_lidar + 1.0 => y_bev = 595.5075 - 14.975 * x_road
                    # y_road = y_lidar => x_bev = 40.0 * y_road + 200.0
                    def metric_to_cam2d(x_m, y_m):
                        x_r = x_m + 1.0
                        y_r = y_m
                        u_b = 40.0 * y_r + 200.0
                        v_b = 595.50749938 - 14.97500006 * x_r
                        pts_b = np.column_stack((u_b, v_b)).astype(np.float32)
                        return project_points_to_camera(pts_b)

                    cam_center = metric_to_cam2d(x_samples, y_center_samples)
                    cam_left = metric_to_cam2d(x_samples, y_center_samples - half_widths)
                    cam_right = metric_to_cam2d(x_samples, y_center_samples + half_widths)

                    corridor_vis = paths_image.copy()
                    
                    # Draw corridor boundaries (cyan lines)
                    pts_left = cam_left.astype(np.int32).reshape((-1, 1, 2))
                    pts_right = cam_right.astype(np.int32).reshape((-1, 1, 2))
                    pts_center = cam_center.astype(np.int32).reshape((-1, 1, 2))

                    cv2.polylines(corridor_vis, [pts_left], False, (255, 255, 0), 2, cv2.LINE_AA)
                    cv2.polylines(corridor_vis, [pts_right], False, (255, 255, 0), 2, cv2.LINE_AA)
                    cv2.polylines(corridor_vis, [pts_center], False, (0, 165, 255), 2, cv2.LINE_AA)

                    # Overlay calculated center points (magenta) for direct alignment comparison
                    for pt in center_lanes:
                        cv2.circle(corridor_vis, (int(pt[0]), int(pt[1])), 5, (255, 0, 255), -1)

                    cv2.imwrite(os.path.join(save_path_intermediate_dir, f"{base_name}_lidar_corridor_2d.png"), corridor_vis)
        except Exception as e:
            pass

    return (
        (ll_segment / 255).astype(np.uint8),
        distance_to_center,
        center_lanes,
        None,
        ll_segment,
        overlay_base,
        paths_image,
        None,
        None,
        None,
        None,
        0,
        da_seg
    )


def detect_lines(raw_image, detection_mode='yolop_v1_clean_optimized', processing_mode='none', img_path=None,
                 save_path_intermediate_dir=None, force_drivable_fallback=False, force_classical_fallback=False,
                 prev_left_contour=None, prev_right_contour=None):
    if detection_mode in ['ground_truth_segmentation', 'semantic_gt', 'semantic_segmentation', 'gt_segmentation']:
        results = detect_lanes_semantic_gt_agent(
            raw_image, save_path_intermediate_dir=save_path_intermediate_dir, img_path=img_path
        )
    elif 'openpilot' in str(detection_mode).lower():
        results = detect_lanes_openpilot_agent(
            raw_image, save_path_intermediate_dir=save_path_intermediate_dir, img_path=img_path
        )
    else:
        results = detect_lanes_yolop_clean_optimized_agent(
            raw_image, save_path_intermediate_dir=save_path_intermediate_dir, img_path=img_path,
            force_drivable_fallback=force_drivable_fallback, force_classical_fallback=force_classical_fallback,
            prev_left_contour=prev_left_contour, prev_right_contour=prev_right_contour
        )
    detected_lines = results[0]
    distance_to_center = results[1]
    center_lanes = results[2]
    x_centers = [point[0] for point in center_lanes] if center_lanes is not None and len(center_lanes) > 0 else []
    if detection_mode in ['ground_truth_segmentation', 'semantic_gt', 'semantic_segmentation', 'gt_segmentation'] or 'openpilot' in str(detection_mode).lower():
        return detected_lines, distance_to_center, center_lanes, np.array(x_centers), results[4], results[5], results[6], results[7], results[8], results[9], results[10], results[11], results[12]
    return detected_lines, distance_to_center, center_lanes, np.array(x_centers), results[4], results[5], results[6], results[7], results[8], None, None, results[9], results[10]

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
    global device, CENTER_IS_CURRENT, _COLLECT_DIAGNOSTICS
    device = select_device(device=opt.device)
    print(f"[INFO] Running benchmark on device: {device}")
    if hasattr(opt, 'camera_config') and opt.camera_config:
        set_camera_config(CameraConfig[opt.camera_config])
    if getattr(opt, 'center_is_current', False):
        CENTER_IS_CURRENT = True
        reset_center_is_current_state()
    if getattr(opt, 'dump_diagnostics', None):
        _COLLECT_DIAGNOSTICS = True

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

    # perform_all_benchmarking(dataset, "none", configs, save_intermediate,
    #                          opt.force_drivable_fallback, opt.force_classical_fallback, opt.consecutive,
    #                          ground_truth_labels=ground_truth_labels)
    perform_all_benchmarking(dataset, "postprocess", configs, save_intermediate,
                             opt.force_drivable_fallback, opt.force_classical_fallback, opt.consecutive,
                             ground_truth_labels=ground_truth_labels)


def benchmark_one(dataset, detection_mode, processing_mode, save_intermediate=False, force_drivable_fallback=False,
                  force_classical_fallback=False, consecutive=False, weight=None, aux_weight=None, label=None,
                  ground_truth_labels=None):
    global prev_fit
    prev_fit = None
    
    # Initialization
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
    diag_records = []
    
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

        if not opt.consecutive and CENTER_IS_CURRENT:
            reset_center_is_current_state()
        if _COLLECT_DIAGNOSTICS:
            _LAST_FRAME_DIAGNOSTICS.clear()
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
        if gt_points is None and ground_truth_labels:
            suffix = f"_{frame_name}"
            gt_points = next((v for k, v in ground_truth_labels.items() if k.endswith(suffix)), None)
        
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

        if _COLLECT_DIAGNOSTICS:
            gt_max_err = None
            gt_pts_compared = 0
            if gt_points and center_lanes is not None and len(center_lanes) > 0:
                orig_h_d, orig_w_d = shapes[0][:2]
                xs_d, ys_d = width / orig_w_d, height / orig_h_d
                s_gt = np.array([[p[0] * xs_d, p[1] * ys_d] for p in gt_points], dtype=np.float64)
                errs = []
                for det_p in center_lanes:
                    yd = np.abs(s_gt[:, 1] - det_p[1])
                    ci = int(np.argmin(yd))
                    if yd[ci] < 15:
                        errs.append(abs(float(s_gt[ci, 0]) - float(det_p[0])))
                gt_pts_compared = len(errs)
                if errs:
                    gt_max_err = round(float(max(errs)), 1)
            out_da_ratio = None
            max_dx_jump = None
            path_bot_err = None
            above_vp = False
            n_path = len(center_lanes) if center_lanes is not None else 0
            if n_path > 0:
                pts_p = np.array(center_lanes, dtype=np.float64)
                order_p = np.argsort(pts_p[:, 1])
                pts_p = pts_p[order_p]
                path_bot_err = round(abs(float(pts_p[-1, 0]) - width / 2.0), 1)
                above_vp = bool(float(pts_p[0, 1]) < height * VANISHING_POINT_Y_NORM - 5.0)
                if n_path >= 2:
                    max_dx_jump = round(float(np.max(np.abs(np.diff(pts_p[:, 0])))), 1)
                if da_mask is not None:
                    dh, dw = da_mask.shape[:2]
                    out_cnt = 0
                    for px_p, py_p in pts_p:
                        iy = int(np.clip(round(py_p * dh / height), 0, dh - 1))
                        ix = int(np.clip(round(px_p * dw / width), 0, dw - 1))
                        if da_mask[iy, ix] == 0:
                            out_cnt += 1
                    out_da_ratio = round(float(out_cnt) / n_path, 2)
            diag_records.append({
                "image": base_name,
                "gt_mae": round(float(avg_error), 1) if avg_error != float('inf') else None,
                "gt_max_err": gt_max_err,
                "gt_pts": gt_pts_compared,
                "n_path": n_path,
                "out_da_ratio": out_da_ratio,
                "max_dx_jump": max_dx_jump,
                "bot_err": path_bot_err,
                "above_vp": above_vp,
                "frame": dict(_LAST_FRAME_DIAGNOSTICS),
            })

    if _COLLECT_DIAGNOSTICS and getattr(opt, 'dump_diagnostics', None):
        diag_path = os.path.expanduser(opt.dump_diagnostics)
        os.makedirs(os.path.dirname(os.path.abspath(diag_path)), exist_ok=True)
        with open(diag_path, 'w') as f_diag:
            json.dump(diag_records, f_diag, indent=1)
        print(f"[INFO] Diagnostics dumped for {len(diag_records)} images -> {diag_path}")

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




def _find_and_draw_lane_boundaries_optimized(binary_mask, save_path_intermediate_dir=None,
                                             # TIMERS INJECTED
                                             base_name=None, reference_point=None,
                                             drivable_mask=None, prev_left_contour=None, prev_right_contour=None,
                                             valid_y_bottom=None, capture_broken_imgs=False, image=None,
                                             force_single_line=False, allow_da_mixing=False, morph_kernel_size=(9, 9),
                                             skeleton=None, center_is_current=None):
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
    do_debug_viz = bool(DEBUG_DRAW or save_path_intermediate_dir)
    # --- Step 0: Pre-process mask to remove noise ---
    debug_viz = None

    # DOWN-SCALED MORPHOLOGY TO SAVE another 3-5ms CPU OVERHEAD
    small_mask = cv2.resize(binary_mask, (width // 2, height // 2), interpolation=cv2.INTER_NEAREST)

    # Scale down kernel size from morph_kernel_size (typically 9x9 -> 5x5)
    kernel_h = max(3, morph_kernel_size[0] // 2 + (1 if (morph_kernel_size[0] // 2) % 2 == 0 else 0))
    kernel_w = max(3, morph_kernel_size[1] // 2 + (1 if (morph_kernel_size[1] // 2) % 2 == 0 else 0))
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_w, kernel_h))
    small_smoothed = cv2.morphologyEx(small_mask, cv2.MORPH_CLOSE, morph_kernel)

    # Upscale back only for debug visualization
    if do_debug_viz:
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
            fallback_viz = debug_viz if debug_viz is not None else cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR)
            return binary_mask, [], [], fallback_viz, None, None, [], np.zeros_like(fallback_viz), np.zeros_like(
                fallback_viz), np.zeros_like(binary_mask), np.zeros_like(fallback_viz), None, None

    split_skeleton = skeleton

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
        road_length = np.sqrt((top_x - bottom_x) ** 2 + (max_y - min_y) ** 2)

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
    candidates_viz = np.zeros((height, width, 3), dtype=np.uint8) if do_debug_viz else None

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
        if do_debug_viz:
            # Draw all surviving long contours with unique colors for debugging
            color = (int(np.random.randint(50, 255)), int(np.random.randint(50, 255)), int(np.random.randint(50, 255)))
            cv2.polylines(candidates_viz, [contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False, color=color,
                          thickness=2)

        points = contour.reshape(-1, 2)
        x_pts, y_pts = points[:, 0], points[:, 1]

        # DEBUG: Add ID and y_span text to enable_gui vertical coverage
        y_span_debug = int(y_pts.max() - y_pts.min())

        # OPTIMIZATION PRE-FILTER: Skip fitting entirely for noisy or short fragments that will be rejected anyway
        if len(y_pts) < 100 or y_span_debug < 60:
            continue

        if do_debug_viz:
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
        y_start_da = int(height * 0.20)
        da_sub = drivable_mask[y_start_da:, :]
        mask_uint8 = da_sub if da_sub.dtype == np.uint8 else ((da_sub > 0).astype(np.uint8) * 255)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)

        ego_label = 0
        center_x_img = width // 2
        bottom_y = valid_y_bottom - 10 - y_start_da

        if num_labels > 1 and 0 <= int(bottom_y) < mask_uint8.shape[0]:
            ego_label = labels[int(bottom_y), int(center_x_img)]
            if ego_label == 0:
                ego_label = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1

        if ego_label > 0:
            # Scan much higher up to the top of the horizon (20% of image height instead of 45%)
            # This provides valuable distant curve coordinates to make the 3rd-degree polynomial fit highly accurate at the horizon.
            y_end_da = int(valid_y_bottom) - y_start_da
            raw_left = []
            raw_right = []
            x_min_ego = int(stats[ego_label, cv2.CC_STAT_LEFT])
            y_min_ego = int(stats[ego_label, cv2.CC_STAT_TOP])
            w_ego = int(stats[ego_label, cv2.CC_STAT_WIDTH])
            h_ego = int(stats[ego_label, cv2.CC_STAT_HEIGHT])
            y0 = ((max(0, y_min_ego) + 1) // 2) * 2
            y1 = min(y_end_da, y_min_ego + h_ego)
            if y0 < y1 and w_ego > 5:
                ego_roi = (labels[y0:y1:2, x_min_ego:x_min_ego + w_ego] == ego_label)
                valid_idx = np.flatnonzero(ego_roi.sum(axis=1) > 5)
                if len(valid_idx) > 0:
                    valid_roi = ego_roi[valid_idx]
                    ys_valid = y_start_da + y0 + valid_idx * 2
                    left_xs = np.argmax(valid_roi, axis=1) + x_min_ego
                    right_xs = (w_ego - 1 - np.argmax(valid_roi[:, ::-1], axis=1)) + x_min_ego
                    raw_left = [[int(x), int(y)] for x, y in zip(left_xs, ys_valid)]
                    raw_right = [[int(x), int(y)] for x, y in zip(right_xs, ys_valid)]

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
                            prev_x, prev_y = pts_bottom_up[idx - 1, 0], pts_bottom_up[idx - 1, 1]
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
                            prev_x, prev_y = pts_bottom_up[idx - 1, 0], pts_bottom_up[idx - 1, 1]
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
                        fit_fn = _robust_lane_fit_fast(pts_np[:, 1], pts_np[:, 0], height, degree=3,
                                                       weight_bottom=False, use_ransac=True)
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
                            proj_dist_abs = abs(phys_x_max - (width / 2))
                            proj_x_bottom = float(phys_x_max + physical_slope * max(0.0, float(valid_y_bottom) - float(phys_y_max)))

                            # Calculate actual spatial/arc length of the DA edge to align with the LL contour length profile
                            spatial_length = 0.0
                            if len(pts_np) > 1:
                                spatial_length = np.sum(
                                    np.sqrt(np.diff(pts_np[:, 0]) ** 2 + np.diff(pts_np[:, 1]) ** 2))
                            da_length = int(spatial_length * 2.0)

                            da_edge_cands.append({
                                'lane': {'id': 998 if side == 'left' else 999, 'points': pts_np, 'fit_fn': fit_fn},
                                'x_bottom': phys_x_max, 'proj_x_bottom': proj_x_bottom, 'proj_dist_abs': proj_dist_abs,
                                'slope': physical_slope, 'pts': pts_np, 'centerline': (x_pts, y_pts),
                                'length': da_length, 'y_span': y_span, 'is_da': True
                            })
                    except Exception:
                        pass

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
            proj_x_bottom = float(phys_x_max + physical_slope * max(0.0, float(valid_y_bottom) - float(phys_y_max)))
            if float(x_pts.max()) < ego_center_x - 60.0 or (float(x_pts.max()) <= ego_center_x + 15.0 and physical_slope > 0.8 and float(phys_y_max) < height * 0.82):
                proj_x_bottom = min(proj_x_bottom, ego_center_x - 1.0)
            elif float(x_pts.min()) > ego_center_x + 60.0 or (float(x_pts.min()) >= ego_center_x - 15.0 and physical_slope < -0.8 and float(phys_y_max) < height * 0.82):
                proj_x_bottom = max(proj_x_bottom, ego_center_x + 1.0)
            y_unique, idx = np.unique(y_pts, return_inverse=True)
            x_unique = np.bincount(idx, weights=x_pts) / np.bincount(idx)

            enriched_cands.append({
                'lane': lane, 'x_bottom': physical_x_bottom, 'proj_x_bottom': proj_x_bottom, 'proj_dist_abs': proj_dist_abs,
                'slope': physical_slope, 'pts': pts, 'centerline': (x_unique, y_unique),
                'length': len(pts), 'y_span': y_span, 'is_da': False
            })

        # Add DA candidates if they exist
        if da_edge_cands:
            enriched_cands.extend(da_edge_cands)

        if enriched_cands:
            # Score all candidates (LL and DA)
            for cand in enriched_cands:
                if 'mean_eval_dist' not in cand:
                    y_eval_range = np.linspace(cand['centerline'][1].min(), valid_y_bottom, 20)
                    x_projected = np.array([cand['lane']['fit_fn'](y) for y in y_eval_range])
                    cand['mean_eval_dist'] = np.mean(np.abs(x_projected - ego_center_x))

            max_eval_dist = max([c['mean_eval_dist'] for c in enriched_cands if 'mean_eval_dist' in c] + [1.0])
            y_vp_score = height * VANISHING_POINT_Y_NORM
            road_h_score = max(1.0, float(valid_y_bottom) - y_vp_score)
            for cand in enriched_cands:
                norm_tracking = cand['mean_eval_dist'] / max_eval_dist
                norm_slope = min(abs(cand['slope']) / 2.0, 1.0)
                norm_proj = min(cand['proj_dist_abs'] / (width / 1.5), 1.0)
                span_cov = float(np.clip(cand['y_span'] / (road_h_score * 0.65), 0.0, 1.0))
                bot_gap = float(np.clip((float(valid_y_bottom) - float(cand['centerline'][1].max())) / road_h_score, 0.0, 1.0))
                ungrounded_pen = 0.5 * (1.0 - span_cov) + 0.5 * bot_gap
                outside_da_pen = 0.0
                if drivable_mask is not None and not cand.get('is_da', False) and len(cand['pts']) > 0:
                    c_pts = cand['pts']
                    step_da = max(1, len(c_pts) // 30)
                    s_pts = c_pts[::step_da]
                    in_da_cnt = 0
                    for px_d, py_d in s_pts:
                        iy = int(np.clip(py_d, 0, height - 1))
                        ix0 = int(np.clip(px_d - 12, 0, width - 1))
                        ix1 = int(np.clip(px_d + 13, 1, width))
                        if np.any(drivable_mask[iy, ix0:ix1] > 0):
                            in_da_cnt += 1
                    outside_da_pen = 1.0 - (float(in_da_cnt) / max(1, len(s_pts)))
                cand['outside_da_pen'] = outside_da_pen
                cand['combined_score'] = 0.6 * norm_tracking + 0.3 * norm_slope + 0.1 * norm_proj + 0.35 * ungrounded_pen + 0.45 * outside_da_pen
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

                    is_curled_noise = False
                    if not cand.get('is_da', False) and cand['y_span'] < 200:
                        cx_u, cy_u = cand['centerline']
                        if len(cx_u) >= 6:
                            mid_idx = len(cx_u) // 2
                            dx_upper = float(cx_u[mid_idx] - cx_u[0])
                            dx_lower = float(cx_u[-1] - cx_u[mid_idx])
                            if (dx_upper * dx_lower < 0) and min(abs(dx_upper), abs(dx_lower)) > 25.0:
                                is_curled_noise = True

                    if is_long_enough and is_tall_enough and not is_curled_noise:
                        cand['status'] = "OK"
                    else:
                        if is_curled_noise:
                            cand['status'] = "REJ_CURL"
                        elif not is_long_enough and not is_tall_enough:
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
            sorted_ll_cands = sorted(ll_cands, key=lambda c: c.get('proj_x_bottom', c['x_bottom']))
            left_of_center = [c for c in sorted_ll_cands if c.get('proj_x_bottom', c['x_bottom']) < left_margin]
            right_of_center = [c for c in sorted_ll_cands if c.get('proj_x_bottom', c['x_bottom']) >= right_margin]

            best_left_ll = None
            best_right_ll = None

            if left_of_center and right_of_center:
                best_left_ll = min(left_of_center, key=lambda c: c['combined_score'])
                best_right_ll = min(right_of_center, key=lambda c: c['combined_score'])
            elif len(left_of_center) >= 2 and not right_of_center:
                best_right_candidate = left_of_center[-1]
                too_far_left_threshold = width * 0.45  # Must be closer to center than 45% of width to act as right boundary
                if best_right_candidate.get('proj_x_bottom', best_right_candidate['x_bottom']) < too_far_left_threshold:
                    # Both lines are too far left! Treat as single line (elect only the highest-scoring candidate)
                    best_left_ll = min(left_of_center, key=lambda c: c['combined_score'])
                    best_right_ll = None
                else:
                    best_right_ll = best_right_candidate
                    best_left_ll = min(left_of_center[:-1], key=lambda c: c['combined_score'])
            elif len(right_of_center) >= 2 and not left_of_center:
                best_left_candidate = right_of_center[0]
                too_far_right_threshold = width * 0.55  # Must be closer to center than 55% of width to act as left boundary
                if best_left_candidate.get('proj_x_bottom', best_left_candidate['x_bottom']) > too_far_right_threshold:
                    # Both lines are too far right! Treat as single line (elect only the highest-scoring candidate)
                    best_right_ll = min(right_of_center, key=lambda c: c['combined_score'])
                    best_left_ll = None
                else:
                    best_left_ll = best_left_candidate
                    best_right_ll = min(right_of_center[1:], key=lambda c: c['combined_score'])
            elif len(sorted_ll_cands) == 1:
                cand = sorted_ll_cands[0]
                if cand.get('proj_x_bottom', cand['x_bottom']) < left_margin:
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
                    best_left_da = next(iter(sorted([c for c in da_cands if c['x_bottom'] < left_margin],
                                                    key=lambda c: c['combined_score'])), None)
                    best_right_da = next(iter(sorted([c for c in da_cands if c['x_bottom'] >= right_margin],
                                                     key=lambda c: c['combined_score'])), None)

                    best_left_pool = [c for c in [best_left_ll, best_left_da] if c]
                    best_right_pool = [c for c in [best_right_ll, best_right_da] if c]

                    best_left_cand = min(best_left_pool, key=lambda c: c['combined_score']) if best_left_pool else None
                    best_right_cand = min(best_right_pool,
                                          key=lambda c: c['combined_score']) if best_right_pool else None

                    use_center_is_current = CENTER_IS_CURRENT if center_is_current is None else bool(center_is_current)
                    if use_center_is_current and best_left_cand and best_right_cand:
                        if best_left_cand.get('is_da', False) != best_right_cand.get('is_da', False):
                            da_cand = best_left_cand if best_left_cand.get('is_da', False) else best_right_cand
                            ll_cand = best_right_cand if da_cand is best_left_cand else best_left_cand
                            if ll_cand.get('y_span', 0) < 100 and ll_cand.get('y_span', 0) < da_cand.get('y_span', 0) * 0.5:
                                if ll_cand is best_left_cand:
                                    best_left_cand = None
                                else:
                                    best_right_cand = None

                    if use_center_is_current and ((best_left_cand is not None) != (best_right_cand is not None)):
                        sole_cand = best_left_cand if best_left_cand is not None else best_right_cand
                        if (not sole_cand.get('is_da', False)) and sole_cand.get('y_span', 0) < 90 and sole_cand.get('length', 0) < 250 and da_cands:
                            best_long_da = max(da_cands, key=lambda c: c['length'])
                            if best_long_da.get('y_span', 0) >= sole_cand.get('y_span', 0) * 1.8 and best_long_da.get('length', 0) >= sole_cand.get('length', 0) * 3.0:
                                if best_long_da.get('proj_x_bottom', best_long_da['x_bottom']) < ego_center_x:
                                    best_left_cand, best_right_cand = best_long_da, None
                                else:
                                    best_left_cand, best_right_cand = None, best_long_da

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
                if len(da_cands) >= 2:
                    longest_da = max(da_cands, key=lambda c: c['length'])
                    filtered_da = [
                        c for c in da_cands
                        if not (c['length'] < longest_da['length'] * 0.35 or c['centerline'][1].min() > height * 0.72)
                    ]
                    if filtered_da:
                        da_cands = filtered_da
                if da_cands:
                    best_da = min(da_cands, key=lambda c: c['combined_score'])
                    best_da['is_elected'] = True
                    elected_cands = [best_da]
                    if best_da.get('proj_x_bottom', best_da['x_bottom']) < ego_center_x:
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
                l_ys = best_left_cand['centerline'][1]
                r_ys = best_right_cand['centerline'][1]
                bot_y_l = min(float(valid_y_bottom), float(l_ys.max()))
                bot_y_r = min(float(valid_y_bottom), float(r_ys.max()))

                # Evaluate width at the highest detected point of either line
                top_y_l = float(l_ys.min())
                top_y_r = float(r_ys.min())
                has_vertical_overlap = max(top_y_l, top_y_r) < min(bot_y_l, bot_y_r)
                if has_vertical_overlap:
                    bot_y = min(bot_y_l, bot_y_r)
                    top_y = max(top_y_l, top_y_r)
                    x_left_bottom = float(np.atleast_1d(best_left_cand['lane']['fit_fn'](bot_y))[0])
                    x_right_bottom = float(np.atleast_1d(best_right_cand['lane']['fit_fn'](bot_y))[0])
                    x_left_top = float(np.atleast_1d(best_left_cand['lane']['fit_fn'](top_y))[0])
                    x_right_top = float(np.atleast_1d(best_right_cand['lane']['fit_fn'](top_y))[0])
                else:
                    bot_y = max(bot_y_l, bot_y_r)
                    top_y = min(top_y_l, top_y_r)
                    x_left_bottom = float(np.atleast_1d(best_left_cand['lane']['fit_fn'](bot_y_l))[0])
                    x_right_bottom = float(np.atleast_1d(best_right_cand['lane']['fit_fn'](bot_y_r))[0])
                    x_left_top = float(np.atleast_1d(best_left_cand['lane']['fit_fn'](np.clip(top_y, top_y_l, bot_y_l)))[0])
                    x_right_top = float(np.atleast_1d(best_right_cand['lane']['fit_fn'](np.clip(top_y, top_y_r, bot_y_r)))[0])
                width_bottom = abs(x_right_bottom - x_left_bottom)
                width_top = abs(x_right_top - x_left_top)

                y_vp = height * VANISHING_POINT_Y_NORM
                bot_scale = np.clip(
                    (float(bot_y) - y_vp) / max(1.0, float(valid_y_bottom) - y_vp),
                    0.25, 1.0
                )
                expected_ratio = np.clip(
                    (float(top_y) - y_vp) / max(1.0, float(bot_y) - y_vp),
                    0.15, 1.0
                )
                allowed_top_ratio = min(1.05, max(TOP_LINES_IMAGE_WIDE_THRESOLD, expected_ratio * 1.6))
                same_dir_curve = (
                    (best_left_cand['slope'] * best_right_cand['slope'] > 0)
                    and width_bottom < (width * 0.35)
                    and width_top < (width * 0.25)
                )
                if width_bottom > (width * BOTTOM_LINES_IMAGE_WIDE_THRESOLD * bot_scale) or (
                        (not same_dir_curve) and width_top > (width_bottom * allowed_top_ratio)):
                    is_over_wide = True

                if is_over_wide:
                    rescued_pair = None
                    if left_of_center and right_of_center and (len(left_of_center) > 1 or len(right_of_center) > 1):
                        alt_pairs = [
                            (lc, rc) for lc in left_of_center for rc in right_of_center
                            if not (lc is best_left_cand and rc is best_right_cand)
                        ]
                        alt_pairs.sort(key=lambda pair: pair[0]['combined_score'] + pair[1]['combined_score'])
                        for lc, rc in alt_pairs:
                            a_lys, a_rys = lc['centerline'][1], rc['centerline'][1]
                            a_byl, a_byr = min(float(valid_y_bottom), float(a_lys.max())), min(float(valid_y_bottom), float(a_rys.max()))
                            a_tyl, a_tyr = float(a_lys.min()), float(a_rys.min())
                            if max(a_tyl, a_tyr) < min(a_byl, a_byr):
                                a_by, a_ty = min(a_byl, a_byr), max(a_tyl, a_tyr)
                                a_xlb = float(np.atleast_1d(lc['lane']['fit_fn'](a_by))[0])
                                a_xrb = float(np.atleast_1d(rc['lane']['fit_fn'](a_by))[0])
                                a_xlt = float(np.atleast_1d(lc['lane']['fit_fn'](a_ty))[0])
                                a_xrt = float(np.atleast_1d(rc['lane']['fit_fn'](a_ty))[0])
                            else:
                                a_by, a_ty = max(a_byl, a_byr), min(a_tyl, a_tyr)
                                a_xlb = float(np.atleast_1d(lc['lane']['fit_fn'](a_byl))[0])
                                a_xrb = float(np.atleast_1d(rc['lane']['fit_fn'](a_byr))[0])
                                a_xlt = float(np.atleast_1d(lc['lane']['fit_fn'](np.clip(a_ty, a_tyl, a_byl)))[0])
                                a_xrt = float(np.atleast_1d(rc['lane']['fit_fn'](np.clip(a_ty, a_tyr, a_byr)))[0])
                            a_wb, a_wt = abs(a_xrb - a_xlb), abs(a_xrt - a_xlt)
                            a_bs = np.clip((float(a_by) - y_vp) / max(1.0, float(valid_y_bottom) - y_vp), 0.25, 1.0)
                            a_er = np.clip((float(a_ty) - y_vp) / max(1.0, float(a_by) - y_vp), 0.15, 1.0)
                            a_atr = min(1.05, max(TOP_LINES_IMAGE_WIDE_THRESOLD, a_er * 1.6))
                            a_sdc = (lc['slope'] * rc['slope'] > 0) and a_wb < (width * 0.35) and a_wt < (width * 0.25)
                            if not (a_wb > (width * BOTTOM_LINES_IMAGE_WIDE_THRESOLD * a_bs) or ((not a_sdc) and a_wt > (a_wb * a_atr))):
                                rescued_pair = (lc, rc, a_wb, a_wt)
                                break
                    if rescued_pair is not None:
                        best_left_cand['is_elected'] = False
                        best_right_cand['is_elected'] = False
                        best_left_cand, best_right_cand, width_bottom, width_top = rescued_pair
                        best_left_cand['is_elected'] = True
                        best_right_cand['is_elected'] = True
                        elected_cands = [best_left_cand, best_right_cand]
                        is_over_wide = False
                    else:
                        # Discard worse and keep 1
                        winner = min([best_left_cand, best_right_cand], key=lambda c: c['combined_score'])
                        loser = best_left_cand if winner == best_right_cand else best_right_cand
                        loser['is_elected'] = False
                        elected_cands = [winner]
                        prev_left, prev_right = best_left_cand, best_right_cand
                        best_left_cand = winner if winner is prev_left else None
                        best_right_cand = winner if winner is prev_right else None

            if len(elected_cands) == 1:
                # Re-verify the single winner side just for text display
                if elected_cands[0].get('proj_x_bottom', elected_cands[0]['x_bottom']) < ego_center_x:
                    best_left_cand, best_right_cand = elected_cands[0], None
                else:
                    best_left_cand, best_right_cand = None, elected_cands[0]

                if do_debug_viz:
                    cv2.putText(candidates_viz, f"ONLY 1 LANE ELECTED (ID: {elected_cands[0]['lane']['id']})", (20, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

            if do_debug_viz:
                for i, d_txt in enumerate(debug_distances):
                    cv2.putText(candidates_viz, d_txt, (20, 90 + (i * 30)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 1)

            t_sel_math_time = (time.time() - t_sel_math_start) * 1000.0
            t_sel_draw_start = time.time()
            # 3. DRAW EVERYTHING ON CANDIDATES_VIZ
            # Sort candidates so the elected ones are drawn LAST (on top)
            if do_debug_viz:
                drawing_order = sorted(enriched_cands, key=lambda c: 1 if c.get('is_elected', False) else 0)
                drawn_y_intervals = []
                for idx, cand in enumerate(drawing_order):
                    is_elected = cand.get('is_elected', False)

                    if cand.get('rejected_overlap', False):
                        color = (0, 0, 255)  # Red if rejected for being too close
                        status_override = "REJ_OVERLAP"
                    elif is_elected:
                        color = (0, 255, 0)  # Green if elected
                        status_override = "ELECT"
                    else:
                        color = (0, 165, 255)  # Orange if regular candidate
                    status_override = cand['status']

                    # DRAW THE PHYSICAL PIXELS
                    # We no longer draw the `fit_fn` polynomial here. If the polynomial explodes,
                    # clipping it just causes OpenCV to draw a zigzagging horizontal line across the screen.
                    # We simply draw the actual physical points that generated the candidate in the correct status color.
                    physical_pts = cand['pts'].reshape((-1, 1, 2)).astype(np.int32)
                    cv2.polylines(candidates_viz, [physical_pts], isClosed=False, color=color,
                                  thickness=2 if is_elected else 1)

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
                    cv2.rectangle(candidates_viz, (text_x - 2, text_y - 15), (text_x + max_tw + 2, text_y + 35),
                                  (0, 0, 0), -1)
                    cv2.putText(candidates_viz, debug_txt, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    cv2.putText(candidates_viz, parts_txt, (text_x, text_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color,
                                1)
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
            img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/single_line/{int(time.time() * 1000)}.png"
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
    if do_debug_viz:
        if best_left_contour is not None:
            cv2.polylines(candidates_viz, [best_left_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False,
                          color=(255, 255, 0),
                          thickness=2)
        if best_right_contour is not None:
            cv2.polylines(candidates_viz, [best_right_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False,
                          color=(255, 0, 255),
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
                    pred_low = fit_low[0] * lower_pts[:, 1] + fit_low[1]
                    split_jump = abs(float(fit_low[0] * split_y + fit_low[1]) - float(poly_fit_fn(split_y)[0]))
                    if float(np.mean(np.abs(pred_low - lower_pts[:, 0]))) < 4.0 and split_jump < 6.0:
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
                    if enable_up_extrap and poly_fit_fn is None:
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
    r_poly_fit = best_right_cand['lane']['fit_fn'] if (
                best_right_cand and best_right_cand.get('is_da', False)) else None

    l_min_y, l_max_y, l_eval, _, _, _, _ = get_interpolator_and_tangent(best_left_contour, l_fit_up, l_fit_down,
                                                                        l_poly_fit)
    r_min_y, r_max_y, r_eval, _, _, _, _ = get_interpolator_and_tangent(best_right_contour, r_fit_up, r_fit_down,
                                                                        r_poly_fit)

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
    if do_debug_viz:
        lines_debug_viz = cv2.cvtColor(skeleton, cv2.COLOR_GRAY2BGR)
        if best_left_contour is not None:
            cv2.polylines(lines_debug_viz, [best_left_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False,
                          color=(255, 0, 0), thickness=2)
        if best_right_contour is not None:
            cv2.polylines(lines_debug_viz, [best_right_contour.reshape((-1, 1, 2)).astype(np.int32)], isClosed=False,
                          color=(0, 0, 255), thickness=2)
        all_paths_viz = lines_debug_viz.copy()
    else:
        lines_debug_viz = None
        all_paths_viz = None

    # Draw the specific points used for the upward and downward extensions in Bright Green
    if do_debug_viz:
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
        detected_top_y = int(min(y_min_candidates))
        y_min = detected_top_y if detected_top_y <= int(height * 0.58) else min(detected_top_y, horizon_y)
        y_min = max(y_min, int(height * VANISHING_POINT_Y_NORM))
        if drivable_mask is not None:
            row_has_da = np.any(drivable_mask > 0, axis=1)
            if np.any(row_has_da):
                da_top_y = int(np.argmax(row_has_da))
                y_min = max(y_min, da_top_y)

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

        use_center_is_current = CENTER_IS_CURRENT if center_is_current is None else bool(center_is_current)
        if use_center_is_current and has_overlap_model and l_eval is not None and r_eval is not None:
            y_vp_lock = height * VANISHING_POINT_Y_NORM
            denom_lock = max(1.0, float(y_max) - y_vp_lock)
            top_ratio_lock = float(np.clip(float(ONE_LINE_SHIFT_TOP) / max(1.0, float(ONE_LINE_SHIFT_BOTTOM)), 0.18, 0.95))
            da_sorted = sorted([c for c in all_valid if c.get('is_da', False)], key=lambda c: c['combined_score'])
            updated_l, updated_r = False, False
            max_da_shift_lock = max(width * 0.48, ONE_LINE_SHIFT_BOTTOM * (width / 1280.0) * 1.8)
            for da_c in da_sorted:
                try:
                    da_xs, da_ys = da_c['centerline'][0], da_c['centerline'][1]
                    in_f = (da_xs >= 0) & (da_xs <= width) & (da_ys <= y_max)
                    if np.any(in_f):
                        idx_ref = int(np.argmax(da_ys[in_f]))
                        ref_x = float(da_xs[in_f][idx_ref])
                        ref_y = float(da_ys[in_f][idx_ref])
                    else:
                        ref_x = float(da_c['x_bottom'])
                        ref_y = float(min(y_max, da_ys.max()))
                    if ref_y < height * 0.58:
                        continue
                    lx_ref = l_eval(ref_y, enable_up_extrap=False)
                    rx_ref = r_eval(ref_y, enable_up_extrap=False)
                    if lx_ref is None or rx_ref is None:
                        continue
                    mid_ref = 0.5 * (float(lx_ref) + float(rx_ref))
                    t_ref = float(np.clip((ref_y - y_vp_lock) / denom_lock, 0.15, 1.0))
                    scale_ref = top_ratio_lock + (1.0 - top_ratio_lock) * t_ref
                    norm_shift = abs(ref_x - mid_ref) / max(scale_ref, 0.18)
                except Exception:
                    continue
                if norm_shift > max_da_shift_lock * 1.25:
                    continue
                if not updated_l and ref_x < mid_ref and norm_shift > 10.0:
                    _TEMPORAL_DA_SHIFT_STATE['left'] = float(min(norm_shift, max_da_shift_lock))
                    updated_l = True
                elif not updated_r and ref_x > mid_ref and norm_shift > 10.0:
                    _TEMPORAL_DA_SHIFT_STATE['right'] = float(min(norm_shift, max_da_shift_lock))
                    updated_r = True
                if updated_l and updated_r:
                    break

        used_normal_path = False
        if use_center_is_current and not has_overlap_model and ((l_eval is not None) != (r_eval is not None)):
            single_side = 'left' if l_eval is not None else 'right'
            single_eval = l_eval if l_eval is not None else r_eval
            single_cand = best_left_cand if l_eval is not None else best_right_cand
            normal_res = _compute_inward_normal_path(
                sampled_ys, y_max, height, width, single_cand, single_eval, single_side, enable_extrap,
                drivable_mask=drivable_mask,
                locked_shift_bottom=_TEMPORAL_DA_SHIFT_STATE[single_side]
            )
            if normal_res is not None:
                hybrid_path_pts, hybrid_path_debug_pts = normal_res
                for y in sampled_ys:
                    lx_v = l_eval(y, enable_up_extrap=enable_extrap) if l_eval else None
                    rx_v = r_eval(y, enable_up_extrap=enable_extrap) if r_eval else None
                    if lx_v is not None: left_extended_pts_for_viz.append([int(lx_v), int(y)])
                    if rx_v is not None: right_extended_pts_for_viz.append([int(rx_v), int(y)])
                used_normal_path = True

        for y in ([] if used_normal_path else sampled_ys):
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
                l_past_bot = has_overlap_model and (l_max_y is not None) and (y > l_max_y + 15) and (r_max_y is not None) and (y <= r_max_y + 15)
                r_past_bot = has_overlap_model and (r_max_y is not None) and (y > r_max_y + 15) and (l_max_y is not None) and (y <= l_max_y + 15)
                if l_past_bot or (has_overlap_model and lx >= rx - 20 and r_max_y is not None and y <= r_max_y + 15):
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(rx - shift), y])
                    hybrid_path_debug_pts.append((None, None, int(rx), int(y)))
                elif r_past_bot or (has_overlap_model and lx >= rx - 20 and l_max_y is not None and y <= l_max_y + 15):
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(lx + shift), y])
                    hybrid_path_debug_pts.append((int(lx), int(y), None, None))
                else:
                    mid_x = (lx + rx) / 2.0
                    hybrid_path_pts.append([int(mid_x), y])
                    hybrid_path_debug_pts.append((int(lx), int(y), int(rx), int(y)))
            elif lx is not None:
                # Only left line is available at this height
                if has_overlap_model:
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(lx + shift), y])
                else:
                    shift = _compute_single_boundary_shift(
                        y, y_max, height, width, best_left_cand, l_eval, 'left', enable_extrap,
                        center_is_current=center_is_current
                    )
                    hybrid_path_pts.append([int(lx + shift), y])
                hybrid_path_debug_pts.append((int(lx), int(y), None, None))
            elif rx is not None:
                # Only right line is available at this height
                if has_overlap_model:
                    shift = get_half_width(y)
                    hybrid_path_pts.append([int(rx - shift), y])
                else:
                    shift = _compute_single_boundary_shift(
                        y, y_max, height, width, best_right_cand, r_eval, 'right', enable_extrap,
                        center_is_current=center_is_current
                    )
                    hybrid_path_pts.append([int(rx - shift), y])
                hybrid_path_debug_pts.append((None, None, int(rx), int(y)))

    t_path_end = time.time()

    if _COLLECT_DIAGNOSTICS:
        _LAST_FRAME_DIAGNOSTICS.clear()
        _LAST_FRAME_DIAGNOSTICS.update({
            "n_elected": len(elected_cands) if 'elected_cands' in locals() else 0,
            "elected_ids": [c['lane']['id'] for c in elected_cands] if 'elected_cands' in locals() else [],
            "over_wide": bool(is_over_wide) if 'is_over_wide' in locals() else False,
            "w_bot": round(float(width_bottom), 1) if 'width_bottom' in locals() else None,
            "w_top": round(float(width_top), 1) if 'width_top' in locals() else None,
            "used_normal_path": bool(used_normal_path) if 'used_normal_path' in locals() else False,
            "cands": [
                {
                    "id": c['lane']['id'],
                    "da": bool(c.get('is_da', False)),
                    "st": c.get('status', '?'),
                    "el": bool(c.get('is_elected', False)),
                    "len": int(c.get('length', 0)),
                    "ys": int(c.get('y_span', 0)),
                    "ymin": int(c['centerline'][1].min()),
                    "ymax": int(c['centerline'][1].max()),
                    "xb": round(float(c.get('x_bottom', 0.0)), 1),
                    "pxb": round(float(c.get('proj_x_bottom', c.get('x_bottom', 0.0))), 1),
                    "sl": round(float(c.get('slope', 0.0)), 2),
                    "oda": round(float(c.get('outside_da_pen', 0.0)), 2),
                    "sc": round(float(c.get('combined_score', 0.0)), 2),
                }
                for c in (enriched_cands if 'enriched_cands' in locals() else [])
                if c.get('status') == 'OK' or c.get('is_elected', False)
            ],
        })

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

        if do_debug_viz:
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
    all_extended_lines_mask = final_mask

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
            print(
                f"[debug] BOUNDARIES DETAIL | Morph: {t_morph_time:.1f}ms | Skeleton: {t_skeleton_time:.1f}ms | Contours: {t_contours_time:.1f}ms | Fitting: {t_fitting_time:.1f}ms | Select: {t_selection_time:.1f}ms | Draw: {t_drawing_time:.1f}ms")

        if VERBOSE_TRACING and g_boundaries_frame_count % 10 == 0:
            avg_m = sum(g_history_t_morph) / len(g_history_t_morph)
            avg_sk = sum(g_history_t_skeleton) / len(g_history_t_skeleton)
            avg_c = sum(g_history_t_contours) / len(g_history_t_contours)
            avg_f = sum(g_history_t_fitting) / len(g_history_t_fitting)
            avg_sel = sum(g_history_t_selection) / len(g_history_t_selection)
            avg_d = sum(g_history_t_drawing) / len(g_history_t_drawing)
            print(
                f"[debug] === BOUNDARIES 10-FRAME AVERAGE === Frame {g_boundaries_frame_count} | Morph: {avg_m:.1f}ms | Skeleton: {avg_sk:.1f}ms | Contours: {avg_c:.1f}ms | Fitting: {avg_f:.1f}ms | Select: {avg_sel:.1f}ms | Draw: {avg_d:.1f}ms")

    return final_mask, [], [], debug_viz, None, None, final_hybrid_path_points, lines_debug_viz, all_paths_viz, all_extended_lines_mask, candidates_viz, best_left_raw, best_right_raw


# GLOBAL TRACKING STATE
g_drivable_consecutive_failures = 0
g_hybrid_consecutive_failures = 0

# ==============================================================================
# --- OPTIMIZED PERCEPTION TUNING FOR REAL-TIME ASYNC PERFORMANCE ---
# ==============================================================================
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
    parser.add_argument('--camera-config', type=str, choices=['OLD_CAM', 'NEW_CAM'], default='NEW_CAM',
                        help='camera geometry preset for 1-line shift and vanishing point')
    parser.add_argument('--center-is-current', action='store_true',
                        help='enable center_is_current single-boundary DA/inward-normal mode (matches train_yolop_sac.yaml)')
    parser.add_argument('--dump-diagnostics', type=str, default=None,
                        help='write compact per-image election & path-health JSON diagnostics for low-token debugging')
    opt = parser.parse_args()
    with torch.no_grad():
        detect(opt)
