import os
import pickle
import weakref
from collections import Counter, defaultdict
import math
import time
import carla
import random
import cv2
import torch
# import psutil
import numpy as np
import json
import traceback
from collections import deque
from statistics import mean

from pyglet.libs.x11.xlib import None_
from sympy.solvers.ode import infinitesimals
import threading
import rl_studio.config_loader as config_loader
from rl_studio.envs.carla.utils.modified_tensorboard import ModifiedTensorBoard

from rl_studio.envs.carla.followlane.followlane_env import FollowLaneEnv
from rl_studio.envs.carla.followlane.settings import FollowLaneCarlaConfig
from rl_studio.envs.carla.followlane.utils import AutoCarlaUtils
from rl_studio.envs.carla.followlane.rewards import AutoCarlaRewards
from rl_studio.envs.carla.followlane.speed_planning import (
    calculate_v_goal_angle_degree,
    calculate_v_goal_0707,
    calculate_v_goal_stepwise_rad,
    calculate_v_goal_curves_aware,
)
from PIL import Image
from scipy.interpolate import interp1d
from sklearn.linear_model import LinearRegression
from gymnasium import spaces
import gc

from rl_studio.envs.carla.utils.bounding_boxes import BasicSynchronousClient
from rl_studio.envs.carla.utils.manual_control import CameraManager
from rl_studio.envs.carla.utils.visualize_multiple_sensors import (
    DisplayManager,
    SensorManager,
    CustomTimer,
)
import pygame

from rl_studio.envs.carla.utils.ground_truth.camera_geometry import (
    get_intrinsic_matrix,
    project_polyline,
    check_inside_image,
    create_lane_lines,
    get_matrix_global,
    CameraGeometry,
)

from rl_studio.envs.carla.utils.logger import logger
from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import (
    detect_lanes_yolop_clean_optimized_agent,
    detect_lanes_openpilot_agent,
    reset_openpilot_state,
)
from rl_studio.envs.carla.utils.observation_builder import CarlaObservationBuilder

NO_DETECTED = 0


def select_device(device='', batch_size=None):
    # device = 'cpu' or '0' or '0,1,2,3' or 'gpu'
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

    return torch.device('cuda:0' if cuda else 'cpu')


def draw_dash(index, dist, ll_segment):
    height, width = ll_segment.shape

    # List of relative positions around 'dist' to set
    offsets = [-5, -4, -3, -2, -1]

    for offset in offsets:
        x = index
        y = dist + offset
        if 0 <= x < height and 0 <= y < width:
            ll_segment[x, y] = 255


def calculate_midpoints(input_array):
    midpoints = []
    for i in range(0, len(input_array) - 1, 2):
        midpoint = (input_array[i] + input_array[i + 1]) // 2
        midpoints.append(midpoint)
    return midpoints


def add_midpoints(ll_segment_channel, index, dist):
    draw_dash(index, dist, ll_segment_channel)
    draw_dash(index + 2, dist, ll_segment_channel)
    draw_dash(index + 1, dist, ll_segment_channel)
    draw_dash(index - 1, dist, ll_segment_channel)
    draw_dash(index - 2, dist, ll_segment_channel)


def connect_dashed_lines(ll_seg_mask):
    # TODO
    return ll_seg_mask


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


def choose_lane(distance_to_center_normalized, center_points):
    close_lane_indexes = [min(enumerate(inner_array), key=lambda x: abs(x[1]))[0] for inner_array in
                          distance_to_center_normalized]
    distances = [array[index] for array, index in zip(distance_to_center_normalized, close_lane_indexes)]
    centers = [array[index] for array, index in zip(center_points, close_lane_indexes)]
    return distances, centers


def wasDetected(center_lanes):
    for i in range(len(center_lanes)):
        if abs(center_lanes[i]) > 0.1:
            return False
    return True


def getTransformFromPoints(points):
    try:
        # print(f"OJO!! {points[0]}")
        # print(f"{points[1]}")
        # print(f"{points[2]}")
        # print(f"{points[3]}")
        # print(f"{points[4]}")
        # print(f"{points[5]}")
        return carla.Transform(
            carla.Location(
                x=points[0],
                y=points[1],
                z=points[2],
            ),
            carla.Rotation(
                roll=points[3],
                pitch=points[4],
                yaw=points[5],
            ),
        )
    except (TypeError, IndexError) as e:
        # This error typically happens if the spawn_point data is malformed,
        # e.g., nested in an extra list or with the wrong number of elements.
        raise ValueError(f"Malformed spawn point data provided: {points}. Error: {e}")


def interpolate_lane_points(lane_points: np.ndarray, num_points: int = 20, start_y: int = 640) -> np.ndarray:
    """
    Interpolates `num_points` equidistant points along a polyline that starts at y = `start_y`
    (image bottom) and ends at lane_points[-1], extrapolating the initial segment if needed.

    Args:
        lane_points (np.ndarray): Array of shape (N, 2) representing the lane boundary points.
        num_points (int): Number of interpolated points to return.
        start_y (int): The y-coordinate from which to start the interpolation (e.g., 640).

    Returns:
        np.ndarray: Interpolated points along the extended lane, shape (num_points, 2)
    """
    if lane_points.shape[0] < 2:
        return np.zeros((num_points, 2), dtype=np.int32)

    p0 = lane_points[0]
    p1 = lane_points[1]

    dy = p1[1] - p0[1]
    dx = p1[0] - p0[0]

    if abs(dy) < 1e-3:
        slope = 0.0
    else:
        slope = np.clip(dx / dy, -1.5, 1.5)

    # Extrapolate backward to y = start_y
    delta_y = start_y - p0[1]
    extrapolated_x = p0[0] + slope * delta_y
    extrapolated_point = np.array([extrapolated_x, start_y])

    # Only prepend if extrapolated point is below p0 (i.e., y > p0[1])
    if start_y > p0[1]:
        lane_points = np.vstack([extrapolated_point, lane_points])

    # Compute arc length along the extended polyline
    deltas = np.diff(lane_points, axis=0)
    segment_lengths = np.linalg.norm(deltas, axis=1)
    cumulative_lengths = np.insert(np.cumsum(segment_lengths), 0, 0)

    # Interpolate along arc length
    target_lengths = np.linspace(0, cumulative_lengths[-1], num_points)
    interp_x = np.interp(target_lengths, cumulative_lengths, lane_points[:, 0])
    interp_y = np.interp(target_lengths, cumulative_lengths, lane_points[:, 1])

    interpolated = np.stack((interp_x, interp_y), axis=1)
    return interpolated.astype(np.int32)


def curvature_from_three_points(p1, p2, p3):
    a = np.linalg.norm(p2 - p1)
    b = np.linalg.norm(p3 - p2)
    c = np.linalg.norm(p1 - p3)
    s = (a + b + c) / 2
    area = np.sqrt(max(s * (s - a) * (s - b) * (s - c), 0))
    if area == 0:
        return 0
    return (4 * area) / (a * b * c)


def calculate_max_curveture_from_centers(center_points):
    curvatures = []
    for i in range(1, len(center_points) - 1):
        k = curvature_from_three_points(
            np.array(center_points[i - 1]),
            np.array(center_points[i]),
            np.array(center_points[i + 1])
        )
        curvatures.append(k)
    return max(curvatures) if curvatures else 0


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


def calculate_max_curveture_from_centers_v1(center_points, window_size=5):
    assert window_size >= 3 and window_size % 2 == 1, "window_size must be an odd number >= 3"

    curvatures = []
    half_window = window_size // 2

    points = np.array(center_points)

    for i in range(half_window, len(points) - half_window):
        # Extract a window of points
        window = points[i - half_window:i + half_window + 1]

        # First derivative (velocity): central difference
        dx = np.gradient(window[:, 0])
        dy = np.gradient(window[:, 1])

        # Second derivative (acceleration): central difference
        ddx = np.gradient(dx)
        ddy = np.gradient(dy)

        # Compute curvature κ = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
        numerator = np.abs(dx[half_window] * ddy[half_window] - dy[half_window] * ddx[half_window])
        denominator = (dx[half_window] ** 2 + dy[half_window] ** 2) ** 1.5
        curvature = numerator / denominator if denominator > 1e-6 else 0.0

        curvatures.append(curvature)

    return max(curvatures) if curvatures else 0.0


def calculate_curvature_from(x, y):
    try:
        # Create a mask for elements in `centers` that are NOT 1
        mask = y != 0

        # Apply the mask to both arrays
        x = x[mask]
        y = y[mask]

        if len(x) < 3:
            logger.info("Not enough points to fit a 2nd degree polynomial.")
            return -1.0

        coefficients = np.polyfit(x, y, 2)  # Returns [a, b, c]
        a, b, c = coefficients

        x_mid = x[2]  # Use the middle point
        y_prime = 2 * a * x_mid + b
        y_double_prime = 2 * a
        curvature = abs(y_double_prime) / ((1 + y_prime ** 2) ** (3 / 2))
    except Exception as e:
        logger.info("exception calculating the curvature" + repr(e))
        curvature = -1
    return curvature


def trim_polyline_to_image(points_2d, image_shape):
    h, w = image_shape
    trimmed = []

    for p in points_2d:
        if 0 <= p[0] < w and 0 <= p[1] < h:
            trimmed.append(p)

    return np.array(trimmed)


def get_closest_to_center_border(x_left_points, x_right_points):
    center = 320  # Image center

    # Convert to numpy arrays for efficient computation
    x_left_points = np.array(x_left_points)
    x_right_points = np.array(x_right_points)

    # Filter out points that are -1 and consider only points from index 300 onwards
    valid_left_points = x_left_points[300:][x_left_points[300:] != -1]
    valid_right_points = x_right_points[300:][x_right_points[300:] != -1]

    # Compute mean distance to center for each list
    left_dist = np.mean(np.abs(valid_left_points - center)) if valid_left_points.size > 0 else float('inf')
    right_dist = np.mean(np.abs(valid_right_points - center)) if valid_right_points.size > 0 else float('inf')

    # Return the list closer to center
    return x_left_points if left_dist < right_dist else x_right_points


def get_more_separated_line(line1_points, line2_points, middle_line_points):
    """
    Given two lane lines and a reference middle line (all as y-indexed x-values),
    return the one (line1 or line2) whose points are more separated on average from the middle line.

    Points with value -1 in either line or middle_line are excluded.
    """

    def average_separation(line_points, middle_line_points):
        separations = []
        for y in range(300, len(line_points)):
            x1 = line_points[y]
            xm = middle_line_points[y]
            if x1 != -1 and xm != -1:
                separations.append(abs(x1 - xm))
        return sum(separations) / len(separations) if separations else 0

    sep1 = average_separation(line1_points, middle_line_points)
    sep2 = average_separation(line2_points, middle_line_points)

    return line1_points if sep1 > sep2 else line2_points


def get_evenly_separated_points(closest_border, num_points):
    """
    Selects `num_points` evenly spaced (x, y) pairs along closest_border.
    If exact y-values don't exist or are -1, interpolates between valid points.
    Guarantees exactly `num_points` output, using (-1, -1) as fallback.
    """
    closest_border = list(closest_border)
    height = len(closest_border)

    # Collect all valid (y, x) pairs
    valid_points = [(y, closest_border[y]) for y in range(height) if closest_border[y] != -1]

    if len(valid_points) < 2:
        # Not enough valid points to interpolate
        return [(-1, -1)] * num_points

    # Sort by y to ensure order
    valid_points.sort()

    # Interpolate over y-axis
    y_vals, x_vals = zip(*valid_points)

    # Generate num_points evenly spaced y-values
    min_y = y_vals[0]
    max_y = y_vals[-1]
    if num_points == 1:
        sampled_y = [int(round((min_y + max_y) / 2))]
    else:
        step = (max_y - min_y) / (num_points - 1)
        sampled_y = [min(height - 1, max(0, int(round(min_y + i * step)))) for i in range(num_points)]

    # Interpolate x at sampled_y
    interpolated_points = []
    for y in sampled_y:
        # Find two closest known points around y
        lower = None
        upper = None
        for i in range(len(y_vals)):
            if y_vals[i] <= y:
                lower = (y_vals[i], x_vals[i])
            if y_vals[i] >= y:
                upper = (y_vals[i], x_vals[i])
                break

        if lower and upper:
            y0, x0 = lower
            y1, x1 = upper
            if y0 == y1:
                x = x0
            else:
                # Linear interpolation
                x = x0 + (x1 - x0) * (y - y0) / (y1 - y0)
            interpolated_points.append((int(round(x)), int(y)))
        else:
            interpolated_points.append((-1, -1))

    return interpolated_points


def flatten_points_and_merge(border_points, line_points):
    # Flatten each list: [x1, y1, x2, y2, ..., xN, yN]
    flat_border = [coord for point in border_points for coord in point]
    flat_line = [coord for point in line_points for coord in point]

    # Concatenate them
    state = flat_border + flat_line
    return state


def flatten_points(points):
    # Flatten each list: [x1, y1, x2, y2, ..., xN, yN]
    flat_line = [coord for point in points for coord in point]

    return flat_line


def get_center_points(line_points, border_points):
    """
    For each (x_border, y) in border_points, finds the corresponding x_line from line_points
    (or interpolated via polynomial regression), and returns the midpoint between (x_line, y)
    and (x_border, y).

    Returns:
    - List of (int(center_x), int(y)) center points.
    """
    if not line_points or not border_points:
        return []

    # Extract valid (y, x) points from line_points
    yx_valid = [(y, x) for y, x in enumerate(line_points) if x != -1]

    if len(yx_valid) < 2:
        # Not enough points to fit curve → fallback to using border x-values
        return [(int(x), int(y)) for x, y in border_points]

    # Fit polynomial x = f(y)
    y_vals, x_vals = zip(*yx_valid)
    y_vals = np.array(y_vals)
    x_vals = np.array(x_vals)

    try:
        degree = 3 if len(y_vals) > 2 else 1
        poly = np.poly1d(np.polyfit(y_vals, x_vals, deg=degree))
    except Exception as e:
        raise RuntimeError(f"Polynomial fitting failed: {e}")

    # For each border_point, estimate x_line and compute center
    center_points = []
    for x_border, y in border_points:
        if 0 <= y < len(line_points):
            if line_points[y] != -1:
                x_line = line_points[y]
            else:
                x_line = poly(y)
            x_center = (x_border + x_line) / 2
            center_points.append((int(round(x_center)), int(y)))

    return center_points


class SimpleLaneKF:
    def __init__(self, num_points):
        self.num_points = num_points
        self.x = None
        self.v = np.zeros(num_points)
        # Alpha-Beta filter parameters - Tuned for responsiveness and stability
        self.alpha = 0.5  # Position update weight (Increased to 0.5 to react much faster to valid lines)
        self.beta = 0.05  # Velocity update weight (Slightly increased for faster momentum tracking)

    def predict(self):
        if self.x is None: return None
        # Predict next position based on velocity, but significantly slowed down (e.g. dt = 0.25)
        # so it doesn't jump too aggressively into the distance when it goes blind
        self.x = self.x + (self.v * 0.25)

        # Dampen velocity AGGRESSIVELY during blind predictions to prevent drift
        self.v = self.v * 0.5
        return self.x

    def update(self, z, update_mask=None, update_velocity=True):
        z = np.array(z)
        if self.x is None:
            self.x = z.copy()
            self.v = np.zeros(self.num_points)
            return self.x

        if update_mask is None:
            update_mask = np.ones(self.num_points, dtype=bool)

        # 1. Predict (matching the slowed down prediction above)
        x_pred = self.x + (self.v * 0.25)

        # Initialize new state with predictions
        new_x = x_pred.copy()

        # 2. Gated Innovation / Adaptive Outlier Rejection:
        # Calculate innovation (measurement - prediction)
        innovation = z - x_pred

        # Point-by-point adaptive alpha based on innovation size
        # We normalize absolute deviation relative to typical image width (e.g. 1280 pixels)
        # An absolute jump of more than 50 pixels is treated as an outlier.
        for i in range(self.num_points):
            if update_mask[i]:
                abs_error = abs(innovation[i])
                if abs_error > 50.0:  # Gated outlier: massive jump!
                    # Reject outlier, rely heavily on prediction/momentum
                    adaptive_alpha = 0.05
                    adaptive_beta = 0.005
                elif abs_error > 20.0:  # Minor anomaly: medium smoothing
                    adaptive_alpha = 0.30
                    adaptive_beta = 0.02
                else:
                    # Perfect confidence: highly responsive, zero lag!
                    adaptive_alpha = 0.90
                    adaptive_beta = 0.10

                new_x[i] = x_pred[i] + adaptive_alpha * innovation[i]
                if update_velocity:
                    self.v[i] = self.v[i] + adaptive_beta * innovation[i]
            else:
                # Blind points: dampen velocity
                self.v[i] = self.v[i] * 0.5

        self.x = new_x
        return self.x


class FollowLaneStaticWeatherNoTraffic(FollowLaneEnv):
    def __init__(self, **config):
        logger.info(f"using seed {config.get('seed')}")
        random.seed(config.get("seed"))
        np.random.seed(config.get("seed"))
        torch.manual_seed(config.get("seed"))

        self.NON_DETECTED = -1
        self.dashboard = config.get("dashboard")
        self.estimated_steps_config = config.get("estimated_steps")
        self.estimated_steps = self.estimated_steps_config if not isinstance(self.estimated_steps_config,
                                                                             (dict, list)) else 200
        self.normalize = config.get("normalize")
        self.compensated_inits = config.get("compensated_inits", True)
        self.random_v_goal_multiplier = config.get("random_v_goal_multiplier", False)
        self.v_goal_multiplier = 1.0  # Default to neutral scaling
        self.random_speeds = config.get("random_speeds", True)
        self.random_direction = config.get("random_direction", True)

        self.algorithm_trained = config.get("algorithm_trained", "unknown")
        self.camera_fov = float(config.get("camera_fov", 90.0))
        self.camera_width = int(config.get("camera_width", 640))
        self.camera_height = int(config.get("camera_height", 512))
        self.camera_x = float(config.get("camera_x", -2.0))
        self.camera_y = float(config.get("camera_y", 0.0))
        self.camera_z = float(config.get("camera_z", 3.0))
        self.camera_pitch = float(config.get("camera_pitch", -3.0))
        self.camera_yaw = float(config.get("camera_yaw", 0.0))
        self.camera_roll = float(config.get("camera_roll", 0.0))
        self.center_is_current = config.get("center_is_current", False)

        self.start = time.time()

        self.last_lane_id = None
        self.prev_action = [0, 0]
        self.prev_steering = 0.0
        self.prev_center_distance = None
        self.episode_d_reward = 0
        self.curves_states = 0
        self.abs_w_no_curves_avg = 0
        self.episode_steer_jerk_avg = 0.0
        self.throttle_action_avg_no_curves = 0
        self.throttle_action_avg_curves = 0
        self.throttle_action_difference = 0
        self.throttle_action_std_dev_curves = 0
        self.throttle_action_variance_curves = 0
        self.throttle_action_std_dev_no_curves = 0
        self.throttle_action_variance_no_curves = 0
        self.episode_d_deviation = 0
        self.location_actions = {}
        self.location_rewards = {}
        self.location_next_states = {}
        self.location_stats = []
        self.enable_gui = config.get("enable_gui", False)
        self.show_all_points = False
        self.config = config
        self.tensorboard_location_writers = {}
        self.previous_action = [0, 0]
        self.masked_ll_segment = None
        self.extended_lanes_mask = None
        self.ema_lane_points = None
        self.EMA_ALPHA = config.get("ema_alpha", 1)
        self.last_detected_point = None

        self.reward_lib = AutoCarlaRewards()
        self.prev_left_contour = None
        self.prev_right_contour = None
        self._last_valid_gt_center_lanes = None
        self._gt_consecutive_dropouts = 0
        self.ema_left_contour = None
        self.ema_right_contour = None
        self.LANE_JUMP_THRESHOLD = 0.1  # Normalized distance threshold for lane center jump detection
        self.capture_broken_imgs = config.get("capture_broken_imgs", False)
        self.save_every_n_steps = config.get("save_every_n_steps", 0)
        self.last_raw_image = None
        self.last_seg_image = None
        self.mode = config.get("mode", "training")

        # Enforce that random_v_goal_multiplier is strictly disabled in inference/retraining modes
        if self.mode == "inference":
            self.random_v_goal_multiplier = False
            self.v_goal_multiplier = 1.0

        self.v_goal_planner = config.get("v_goal_planner", "default")
        self.reward_mode = config.get("reward_mode", "default")
        self.show_telemetry = config.get("show_telemetry", False)
        self.filter_noise = config.get("filter_noise", False)
        self.smooth_output = config.get("smooth_output", False)
        self.use_bell_weights = config.get("use_bell_weights", False)
        self.force_centered_centers = config.get("force_centered_centers", False)
        _init_det_mode = str(
            config.get("detection_mode")
            or config.get("postprocessing_strategy")
            or config.get("perception_model")
            or "yolop_v1_clean_optimized"
        ).lower()
        self.roi_y = config.get("roi_y", 240 if _init_det_mode == "yolop_bev" else 0)
        self.used_drivable_fallback = 0

        # Expert demonstration (Replay Buffer Seeding) settings
        self.expert_mode = False
        expert_cfg = config.get("expert_demonstration", {})
        if isinstance(expert_cfg, dict):
            self.expert_demonstration = (self.mode == "expert_demonstration") or expert_cfg.get("enabled", False)
            self.expert_warmup_steps = expert_cfg.get("num_warmup_steps", config.get("expert_warmup_steps", 30000))
            self.expert_pretrain_steps = expert_cfg.get("pretrain_epochs", config.get("expert_pretrain_steps", 10000))
            self.expert_speed_diff = expert_cfg.get("target_speed_diff", config.get("expert_speed_diff", -10))
        else:
            self.expert_demonstration = (self.mode == "expert_demonstration") or bool(expert_cfg)
            self.expert_warmup_steps = config.get("expert_warmup_steps", 30000)
            self.expert_pretrain_steps = config.get("expert_pretrain_steps", 10000)
            self.expert_speed_diff = config.get("expert_speed_diff", -10)

        # Export bell weights flag dynamically to the post-processing script
        import os
        os.environ["USE_BELL_WEIGHTS"] = "true" if self.use_bell_weights else "false"

        # Configure perceptions benchmark automatic global tracing flags dynamically based on show_telemetry and custom filters
        try:
            import rl_studio.envs.carla.utils.perceptions_benchmark_automatic as pba
            pba.VERBOSE_TRACING = self.show_telemetry
            pba.VERBOSE_TRACING_PER_FRAME = self.show_telemetry
            pba.DEBUG_DRAW = bool(self.enable_gui)
            pba._g_filter_noise = self.filter_noise
            pba._g_smooth_output = self.smooth_output
            pba.set_yolop_roi_y(self.roi_y)
        except Exception:
            pass

        self.update_from_hot_config(config)

        self.actions = config.get("actions")
        self.stage = config.get("stage")

        self.lane_points = None

        self.use_curves_state = config.get("use_curves_state")

        self.failures = 0
        self.town_switch_interval = config.get("town_switch_interval", 15)
        self.tensorboard = config.get("tensorboard")
        self.tensorboard_logs_dir = config.get("tensorboard_logs_dir")

        self.actor_list = []
        self.episodes_speed = []

        ###### init class variables
        FollowLaneCarlaConfig.__init__(self, **config)
        self.projected_x = config.get("projected_x_row")
        self.sync_mode = config["sync"]
        self.front_car = config.get("front_car")
        self.front_car_spawn_points = config.get("front_car_spawn_points")
        self.reset_threshold = config["reset_threshold"] if self.sync_mode else 1
        self.spawn_points = config.get("spawn_points")

        self.device = select_device(config.get("device", ""))
        self.fixed_delta_seconds = config.get("fixed_delta_seconds")
        self.appended_states = config.get("appended_states", 0)

        self.use_aligned_camera_geometry = True  # Set to False to instantly roll back to the old mismatched geometry

        self.detection_mode = (
                config.get("detection_mode")
                or config.get("postprocessing_strategy")
                or config.get("perception_model")
                or "yolop_v1_clean_optimized"
        )

        self.device = select_device(config.get("device", ""))
        self.fixed_delta_seconds = config.get("fixed_delta_seconds")
        self.appended_states = config.get("appended_states", 0)

        # Aligned exactly with the actual front_camera_1_5 sensor's physical transform (x=1.5, y=0.0, z=2.5, pitch=-15.0)
        self.camera_transform = carla.Transform(
            carla.Location(x=self.camera_x, y=self.camera_y, z=self.camera_z),
            carla.Rotation(pitch=self.camera_pitch, yaw=self.camera_yaw, roll=self.camera_roll)
        )

        # Translation matrix, convert vehicle reference system to camera reference system

        self.trafo_matrix_vehicle_to_cam = np.array(
            self.camera_transform.get_inverse_matrix()
        )
        self.k = get_intrinsic_matrix(self.camera_fov, self.camera_width, self.camera_height)

        # self.display_manager = None
        # self.vehicle = None
        # self.actor_list = []
        self.timer = CustomTimer()
        self.step_count = 1
        self.step_count_curves = 1
        self.step_count_no_curves = 1
        self.episode = 0
        self.deviated = 0
        self.all_steps = 0
        self.cumulated_reward = 0
        self.episode_v_eff_reward = 0
        self.ports = config["carla_client"]
        self.carla_ip = config["carla_server"]

        ## -- display manager
        self.display_manager = DisplayManager(
            grid_size=[2, 3],
            window_size=[1500, 800],
            headless=not self.enable_gui
        )

        try:
            self.initialize_carla()
        except Exception as e:
            logger.info("Waiting for CARLA to become available to reconnect...")
            self.reconnect_to_carla()

        self.car = None

        self.perfect_distance_pixels = None
        self.perfect_distance_normalized = None

        self.no_detected = [[0]] * len(self.x_row)

        self.master_used_drivable_fallback = config.get("master_used_drivable_fallback", False)
        self.num_points = self.appended_states
        num_states = self.num_points * 2
        num_states += 5
        if self.master_used_drivable_fallback:
            num_states += 1  # Add one for drivable fallback state
        if self.actions.get("b") is not None:
            self.action_space = spaces.Box(low=np.array([self.actions["v"][0],
                                                         self.actions["w"][0],
                                                         self.actions["b"][0]]),
                                           high=np.array([self.actions["v"][1],
                                                          self.actions["w"][1],
                                                          self.actions["b"][1]]),
                                           dtype=np.float32)
        else:
            self.action_space = spaces.Box(low=np.array([self.actions["v"][0],
                                                         self.actions["w"][0]]),
                                           high=np.array([self.actions["v"][1],
                                                          self.actions["w"][1]]),
                                           dtype=np.float32)
        self.observation_space = spaces.Box(low=-1, high=1, shape=(num_states,), dtype=np.float32)

        if config.get("seed") is not None:
            self.action_space.seed(config.get("seed"))
            self.observation_space.seed(config.get("seed"))

    @property
    def vehicle(self):
        return getattr(self, "car", None)

    def _setup_autopilot(self):
        if hasattr(self, "car") and self.car is not None and self.car.is_alive:
            try:
                tm_port = getattr(self.traffic_manager, "get_port", lambda: 8000)()
                self.car.set_autopilot(True, tm_port)
                if hasattr(self, "traffic_manager") and self.traffic_manager is not None:
                    speed_diff = getattr(self, "expert_speed_diff", -10)
                    self.traffic_manager.vehicle_percentage_speed_difference(self.car, float(speed_diff))
                    self.traffic_manager.auto_lane_change(self.car, False)
            except Exception as e:
                logger.warning(f"Could not enable autopilot on car: {e}")

    def _is_openpilot_mode(self):
        return any(
            "openpilot" in str(getattr(self, attr, "")).lower()
            for attr in ("postprocessing_strategy", "perception_model", "detection_mode")
        )

    def enable_expert_mode(self, speed_diff=None):
        self.expert_mode = True
        if speed_diff is not None:
            self.expert_speed_diff = speed_diff
        self._setup_autopilot()

    def disable_expert_mode(self):
        self.expert_mode = False
        if hasattr(self, "car") and self.car is not None and self.car.is_alive:
            try:
                self.car.set_autopilot(False)
            except Exception as e:
                logger.warning(f"Could not disable autopilot on car: {e}")

    def step_with_custom_reward(self, expert_action=None):
        res = self.step(expert_action if expert_action is not None else [0.0, 0.0])
        if len(res) == 5:
            obs, rew, terminated, truncated, info = res
            return obs, rew, (terminated or truncated), info
        return res

    def normalize_centers(self, centers):
        cam_w = getattr(getattr(self, "front_camera_1_5", None), "width", None) or self.camera_width
        cam_h = getattr(getattr(self, "front_camera_1_5", None), "height", None) or self.camera_height
        return CarlaObservationBuilder.normalize_centers(
            centers=centers,
            cam_w=cam_w,
            cam_h=cam_h,
            num_points=self.num_points,
        )

    def setup_car_fix_pose(self, init):
        car_bp = self.world.get_blueprint_library().filter("vehicle.*")[0]
        location = carla.Transform(
            carla.Location(
                x=init.transform.location.x,
                y=init.transform.location.y,
                z=init.transform.location.z,
            ),
            carla.Rotation(
                pitch=init.transform.rotation.pitch,
                yaw=init.transform.rotation.yaw,
                roll=init.transform.rotation.roll,
            ),
        )

        vehicle = self.world.spawn_actor(car_bp, location)
        while vehicle is None:
            vehicle = self.world.spawn_actor(car_bp, location)

        self.actor_list.append(vehicle)
        vehicle.reward = 0
        vehicle.error = 0
        return vehicle, location

    def close(self):
        if hasattr(self, "display_manager") and self.display_manager is not None:
            if hasattr(self.display_manager, "stop_sensors"):
                self.display_manager.stop_sensors()
        if hasattr(self, "actor_list") and self.actor_list:
            for actor in self.actor_list:
                try:
                    if hasattr(actor, 'is_listening') and actor.is_listening:
                        actor.stop()
                except Exception:
                    pass
        if self.sync_mode and self.world is not None:
            try:
                self.world.tick()
            except Exception:
                pass
        if hasattr(self, "display_manager") and self.display_manager is not None:
            self.display_manager.destroy()
        self.destroy_all_actors()

    def calculate_and_report_episode_stats(self):
        if len(self.episodes_speed) == 0:
            return
        episode_time = self.step_count * self.fixed_delta_seconds
        self.avg_speed = np.mean(self.episodes_speed)
        self.max_speed = np.max(self.episodes_speed)
        self.advanced_meters = self.avg_speed * episode_time

        # Store computed stats for external logging callbacks
        self.last_episode_advanced_meters = self.advanced_meters
        self.last_episode_avg_speed = self.avg_speed
        self.last_episode_max_speed = self.max_speed
        self.last_episode_steps = self.step_count

        if self.curves_states > 5:
            self.throttle_action_difference = self.throttle_action_avg_no_curves - self.throttle_action_avg_curves
        else:
            self.throttle_action_difference = None
            self.throttle_action_avg_curves = None
            self.throttle_action_std_dev_curves = None
            self.throttle_action_variance_curves = None

        if self.tensorboard is not None:
            self.update_all_tensorboard_stats()
        self.update_reward_monitor(self.cumulated_reward)

    def _update_v_goal_multiplier(self, current_step: int, force: bool = False):
        if (
                not getattr(self, "random_v_goal_multiplier", False)
                or getattr(self, "mode", "training") == "inference"
        ):
            self.v_goal_multiplier = 1.0
            self._next_v_goal_switch_step = float("inf")
            return

        if force or current_step >= getattr(self, "_next_v_goal_switch_step", 0):
            # 55% nominal speed (1.0), 45% straight/curve braking regime (0.35 - 0.75)
            if np.random.random() < 0.55:
                self.v_goal_multiplier = 1.0
            else:
                self.v_goal_multiplier = float(np.random.uniform(0.35, 0.75))
            hold_steps = int(np.random.randint(35, 61))  # 3.5s - 6.0s at 10 Hz
            self._next_v_goal_switch_step = current_step + hold_steps

    def doReset(self):
        # --- DYNAMIC LIGHTING / WEATHER ---
        weather_presets = [
            carla.WeatherParameters.ClearNoon,
            carla.WeatherParameters.CloudyNoon,
            carla.WeatherParameters.ClearSunset,
            carla.WeatherParameters.ClearSunset,
            carla.WeatherParameters.CloudySunset
        ]
        try:
            self.world.set_weather(random.choice(weather_presets))
        except Exception:
            pass

        # Always calculate episode stats on reset so callbacks can log them
        self.calculate_and_report_episode_stats()

        # Initialize periodic intra-episode v_goal multiplier
        self._update_v_goal_multiplier(current_step=1, force=True)

        # Check target map BEFORE deciding whether to tear down sensors/TCP streams
        try:
            current_map_name = self.world.get_map().name.split('/')[-1]
        except Exception:
            current_map_name = ""

        target_town_index = (self.episode // self.town_switch_interval) % len(self.towns)
        target_town = self.towns[target_town_index]
        world_needs_loading = current_map_name != target_town

        # Determine if we can reuse existing ego vehicle & sensor streams (avoids CARLA 0.9.13 TCP stream close race)
        reuse_ego = (
                not world_needs_loading
                and getattr(self, "car", None) is not None
                and getattr(self.car, "is_alive", False)
                and getattr(self, "front_camera_1_5", None) is not None
        )

        logger.info(
            f"[Map Check Debug]\n"
            f"  - Condition (current != target): {world_needs_loading}\n"
            f"  - reuse_ego_and_sensors:         {reuse_ego}\n"
            f"  - current_map_name: {repr(current_map_name)} (type: {type(current_map_name).__name__})\n"
            f"  - target_town:      {repr(target_town)} (type: {type(target_town).__name__})\n"
            f"  - episode:          {getattr(self, 'episode', None)}\n"
            f"  - switch_interval:  {getattr(self, 'town_switch_interval', None)}\n"
            f"  - target_index:     {target_town_index} (out of {len(self.towns)} towns)\n"
            f"  - towns_list:       {self.towns}\n"
        )

        if not reuse_ego:
            self.close()
            if self.sync_mode and self.world is not None:
                try:
                    for _ in range(2):
                        self.world.tick()
                except Exception:
                    pass
            time.sleep(0.5)

        if world_needs_loading:
            logger.info("Cleaning up active actors and flushing sensor buffers before map reload...")
            self.destroy_all_actors()

            if self.sync_mode and self.world is not None:
                try:
                    for _ in range(5):
                        self.world.tick()
                except Exception:
                    pass

            try:
                if self.tm is not None:
                    self.tm.set_synchronous_mode(False)
                if self.world is not None:
                    settings = self.world.get_settings()
                    settings.synchronous_mode = False
                    self.world.apply_settings(settings)
            except Exception:
                pass
            time.sleep(1.0)
            gc.collect()
            self.load_any_world(target_town)
            time.sleep(1.0)

        # Ensure we have a valid current_town name and resolve estimated_steps dynamically
        try:
            self.current_town = self.world.get_map().name.split('/')[-1]
        except Exception:
            self.current_town = target_town

        town_key = self.current_town.replace('_Opt', '')
        cfg = self.estimated_steps_config

        if isinstance(cfg, dict):
            # Lookup with exact match, stripped _Opt, case-insensitive, or first dict value
            lower_dict = {str(k).lower(): v for k, v in cfg.items()}
            self.estimated_steps = (
                cfg.get(self.current_town)
                or cfg.get(town_key)
                or lower_dict.get(self.current_town.lower())
                or lower_dict.get(town_key.lower())
                or (next(iter(cfg.values())) if cfg else 200)
            )
        elif isinstance(cfg, list):
            idx = next((i for i, t in enumerate(self.towns) if t == self.current_town or t.replace('_Opt', '') == town_key), 0)
            self.estimated_steps = cfg[idx] if idx < len(cfg) else (cfg[-1] if cfg else 200)
        else:
            self.estimated_steps = cfg if cfg is not None else 200

        if self.episode % 10 == 0:
            hot_config = config_loader.load_hot_config()
            self.update_from_hot_config(hot_config)

        if self.stage == "w":
            self.fixed_random_throttle = np.random.uniform(0.4, 0.8)

        self.episode += 1
        self.deviated = 0

        self.v_goal_buffer = deque(maxlen=10)
        self.v_goal_filtered = None

        self.location_stats_episode = {
            "actions": self.location_actions,
            "rewards": self.location_rewards,
            "next_states": self.location_next_states
        }
        self.location_stats.append(self.location_stats_episode)
        self.location_actions = {}
        self.location_rewards = {}
        self.location_next_states = {}
        self.last_centers = None
        self.lane_points = None
        self.ema_lane_points = None
        self.last_detected_point = None
        self.prev_left_contour = None
        self.prev_right_contour = None
        self._last_valid_gt_center_lanes = None
        self._gt_consecutive_dropouts = 0
        if self._is_openpilot_mode():
            reset_openpilot_state()

        self.steps_stopped = 0
        self.collision_hist = []
        self.invasion_hist = []
        if not reuse_ego:
            self.actor_list = []
        self.previous_time = 0

        self.v_component = 0.0
        self.d_reward = 0.0
        self.v_eff_reward = 0.0
        self.zig_zag_punish = 0.0
        self.error = 0.0
        self.prev_center_distance = None

        if not hasattr(self, "_do_reset_attempts"):
            self._do_reset_attempts = 0

        try:
            if reuse_ego:
                init_pose = self._compute_init_pose()
                self._teleport_existing_car(init_pose)
                logger.info(f"[Reuse Ego] Teleported existing car to {init_pose.location}")
            else:
                init_pose = self.set_init_pose()
            self.set_spectator_view(target_transform=init_pose)
            self._do_reset_attempts = 0  # reset on success
        except Exception as e:
            self._do_reset_attempts += 1
            # Force full respawn on retry if teleport failed
            self.car = None
            spawn_coords = getattr(self, "eval_spawn_point", "standard random")
            logger.warning(
                f"Could not initialize actor pose due to an error. Tried Spawning At: {spawn_coords}. Retrying reset. Details: {e} (Attempt {self._do_reset_attempts}/3)")
            if self._do_reset_attempts >= 3:
                self._do_reset_attempts = 0
                logger.error("🛑 CRITICAL: Maximum spawn attempts exceeded! Aborting doReset() with failure.")
                raise e
            return self.doReset()

        if self.sync_mode:
            self.world.tick()
        else:
            self.world.wait_for_tick()
        if not reuse_ego:
            time.sleep(0.5)

        # Set spectator view on the first episode after tick so vehicle transform is finalized on the server
        self.set_spectator_view(target_transform=init_pose)

        if self.car is not None:
            self.car.v_component = 0.0
            self.car.d_reward = 0.0
            self.car.v_eff_reward = 0.0
            self.car.v_punish = 0.0
            self.car.zig_zag_punish = 0.0
            self.car.acc_penalty = 0.0
            self.car.v_goal = 0.0
            self.car.error = 0.0
            self.car.reward = 0.0

        self.v_component = 0.0
        self.d_reward = 0.0
        self.v_eff_reward = 0.0
        self.zig_zag_punish = 0.0
        self.error = 0.0
        self.prev_center_distance = None

        if self.random_direction and not self.compensated_inits:
            self.vary_car_orientation()  # Call the orientation variation method

        if self.random_speeds:
            time.sleep(1)
            self.set_init_speed()  # It is done in step 5 now!
        else:
            self.speed = 0

        self.start_location_tag = get_car_location_tag(init_pose)

        self.car.apply_control(carla.VehicleControl(steer=0.0))

        if getattr(self, "expert_mode", False):
            self._setup_autopilot()

        raw_image = self.extract_image_from_sensor(self.front_camera_1_5.front_camera)

        while raw_image is None:
            if self.sync_mode:
                self.world.tick()
            else:
                self.world.wait_for_tick()
            time.sleep(0.1)
            raw_image = self.extract_image_from_sensor(self.front_camera_1_5.front_camera)

        use_openpilot = self._is_openpilot_mode()
        mode = str(getattr(self, "detection_mode", "yolop_v1_clean_optimized")).lower()
        use_semantic_gt = mode in [
            "ground_truth_segmentation", "semantic_segmentation", "semantic_gt", "gt_segmentation"
        ]
        use_carla_perfect_center = mode in ["carla_perfect_center", "carla_perfect", "carla_perfect_like_yolop"]

        if use_openpilot:
            ll_segment, distance_to_center, detected_center_lanes, _, _, _, _, _, self.prev_left_contour, self.prev_right_contour, da_seg = self.detect_lines_openpilot(
                raw_image
            )
        elif use_carla_perfect_center:
            ll_segment, distance_to_center, detected_center_lanes, _, _, _, _, _, self.prev_left_contour, self.prev_right_contour, da_seg = self.detect_lines_carla_perfect_center(
                raw_image, num_points=self.num_points
            )
        elif use_semantic_gt:
            seg_image = self.extract_image_from_sensor(self.front_camera_1_5_segmentated.front_camera)
            retry_count = 0
            while (seg_image is None or (
                    isinstance(seg_image, np.ndarray) and not seg_image.any())) and retry_count < 10:
                if self.sync_mode:
                    self.world.tick()
                else:
                    self.world.wait_for_tick()
                time.sleep(0.05)
                seg_image = self.extract_image_from_sensor(self.front_camera_1_5_segmentated.front_camera)
                retry_count += 1

            ll_segment, distance_to_center, detected_center_lanes, _, _, _, _, _, self.prev_left_contour, self.prev_right_contour, da_seg = self.detect_lines_semantic_gt(
                seg_image, raw_image=raw_image
            )
        else:
            # Initialize tracking contours as None for stateless processing
            self.prev_left_contour, self.prev_right_contour = None, None
            ll_segment, distance_to_center, detected_center_lanes, _, _, _, _, _, self.prev_left_contour, self.prev_right_contour, da_seg = self.detect_lines(
                raw_image, prev_left_contour=None, prev_right_contour=None
            )
        # Force stateless
        self.prev_left_contour, self.prev_right_contour = None, None

        mean_curvature = average_curvature_from_centers(detected_center_lanes)
        states, x_centers_normalized, y_normalized = self.normalize_centers(detected_center_lanes)

        x_normalized = np.array(x_centers_normalized)
        deviated_points = np.sum(np.abs(x_normalized - 0.5) > 0.1)

        planner_type = str(self.v_goal_planner).lower()
        if planner_type == "curves_aware":
            v_goal = calculate_v_goal_curves_aware(
                mean_curvature,
                distance_to_center,
                deviated_points,
                x_centers_normalized,
                self.appended_states,
            )
            self.v_goal_filtered = v_goal
        elif planner_type in ("conservative", "0508_extreme_conservative", "extreme_conservative"):
            from rl_studio.envs.carla.followlane.speed_planning import calculate_v_goal_extreme_conservative
            v_goal = calculate_v_goal_extreme_conservative(
                mean_curvature,
                distance_to_center,
                deviated_points,
                0.0,
                ll_segment,
                da_seg,
                show_telemetry=getattr(self, "show_telemetry", False),
                town_name=getattr(self, "current_town", None),
            )
            self.v_goal_filtered = v_goal
        elif planner_type in ("yolop_vgoal", "continuous_degree", "angle_degree"):
            v_goal = calculate_v_goal_angle_degree(mean_curvature, distance_to_center, deviated_points, 0.0)
            self.v_goal_filtered = v_goal
        else:
            # Default fallback: yaw-invariant bend logic
            v_goal = calculate_v_goal_stepwise_rad(
                mean_curvature,
                distance_to_center,
                deviated_points,
                self.appended_states,
                x_centers_normalized=x_centers_normalized,
                y_normalized=y_normalized,
            )
            self.v_goal_filtered = v_goal
        # Apply random v_goal multiplier before seeding EMA (keep >= 10 km/h floor to avoid stall penalty)
        mult = getattr(self, "v_goal_multiplier", 1.0)
        if mult != 1.0:
            v_goal = max(4.17, v_goal * mult)
        self.v_goal_filtered = v_goal

        states.append(0)
        states.append(0)
        states.append(0)
        states.append(0)
        if self.normalize:
            states.append(v_goal / 25)
        else:
            states.append(v_goal)
        if getattr(self, "master_used_drivable_fallback", False):
            states.append(self.used_drivable_fallback)
        state_size = len(states)

        self.cumulated_reward = 0
        self.step_count = 1
        self.lane_kf = SimpleLaneKF(self.num_points)
        self.step_count_curves = 1
        self.step_count_no_curves = 1
        self.episodes_speed = []
        self.recent_step_trace = deque(maxlen=4)
        self.episodes_v_goal_diff = []
        self.episodes_v_goal = []
        self.episode_d_deviation = 0
        self.prev_action = [0, 0]
        self.prev_steering = 0.0
        self.prev_center_distance = None
        self.curves_states = 0
        self.abs_w_no_curves_avg = 0
        self.episode_steer_jerk_avg = 0.0
        self.throttle_action_avg_no_curves = 0
        self.throttle_action_avg_curves = 0
        self.throttle_action_difference = 0
        self.throttle_action_std_dev_curves = 0
        self.throttle_action_variance_curves = 0
        self.throttle_action_std_dev_no_curves = 0
        self.throttle_action_variance_no_curves = 0

        # Initialize recently added curve/straight metrics to prevent AttributeError
        self.episodes_center_dist_straight = []
        self.episodes_center_dist_curve = []
        self.episode_successful_curves = 0
        self.episode_failed_curves = 0
        self.currently_in_curve = False

        self.start = time.time()
        return np.array(states), state_size

    def reset(self, seed=None, options=None):
        if getattr(self, "center_is_current", False):
            import rl_studio.envs.carla.utils.perceptions_benchmark_automatic as pba
            pba.reset_center_is_current_state()
        if not hasattr(self, "_reset_retries"):
            self._reset_retries = 0

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if hasattr(self, 'action_space') and self.action_space is not None:
                self.action_space.seed(seed)
            if hasattr(self, 'observation_space') and self.observation_space is not None:
                self.observation_space.seed(seed)
        try:
            res = self.doReset()
            self._reset_retries = 0  # reset on success
            return res
        except Exception as e:
            self._reset_retries += 1
            logger.info(f"Waiting for CARLA to become available to reset... after {e} (Retry {self._reset_retries}/3)")
            traceback.print_exc()
            if self._reset_retries >= 3:
                self._reset_retries = 0  # reset counter before raising
                logger.error(
                    "🛑 CRITICAL: Maximum reset retries exceeded! Aborting reset with failure to prevent infinite loops.")
                raise e
            self.reconnect_to_carla()
            return self.reset(seed=seed, options=options)

    def _build_episode_diagnostic_summary(self):
        # 1. Determine termination code and human-readable reason
        if len(self.collision_hist) > 0:
            other = getattr(self.collision_hist[0], "other_actor", None)
            actor_type = getattr(other, "type_id", "unknown") if other else "unknown"
            term_code = 2
            term_str = f"collision({actor_type})"
        elif self.steps_stopped > 100:
            term_code = 3
            term_str = "stuck"
        elif self.deviated > 0:
            term_code = 1
            term_str = f"off_road(d={self.episode_d_deviation:+.2f})"
        else:
            term_code = 0
            term_str = "completed"

        # 2. Spatial context (town, road_id, junction)
        town = getattr(self, "current_town", "unknown")
        road_id, lane_id, is_junc = "?", "?", "?"
        try:
            if getattr(self, "car", None) is not None and getattr(self, "map", None) is not None:
                wp = self.map.get_waypoint(self.car.get_location(), project_to_road=True)
                if wp:
                    road_id, lane_id, is_junc = wp.road_id, wp.lane_id, wp.is_junction
        except Exception:
            pass

        trace_str = " -> ".join(getattr(self, "recent_step_trace", []))
        summary_text = (
            f"ep={self.episode} | town={town} | road={road_id}/L{lane_id} | junc={is_junc} | "
            f"term={term_str} | inv={len(self.invasion_hist)} | "
            f"dist={self.advanced_meters:.1f}m | tail=[{trace_str}]"
        )
        return term_code, len(self.invasion_hist), summary_text

    ####################################################
    ####################################################

    def find_lane_center(self, mask, i, center_image):
        # Find the indices of 1s in the array
        mask_array = np.array(mask)
        indices = np.where(mask_array > 0.1)[0]

        # If there are no 1s or only one set of 1s, return None
        if len(indices) < 2:
            # TODO (Ruben) For the moment we will be dealing with no detection as a fixed number
            return self.miss_detection(i, center_image)

        # Find the indices where consecutive 1s change to 0
        diff_indices = np.where(np.diff(indices) > 1)[0]
        # If there is only one set of 1s, return None
        if len(diff_indices) == 0:
            return self.miss_detection(i, center_image)

        interested_line_borders = np.array([], dtype=np.int8)
        # print(indices)
        for index in diff_indices:
            interested_line_borders = np.append(interested_line_borders, indices[index])
            interested_line_borders = np.append(interested_line_borders, int(indices[index + 1]))

        midpoints = calculate_midpoints(interested_line_borders)
        self.no_detected[i] = midpoints

        return midpoints

    def calculate_center(self, mask):
        width = mask.shape[1]
        center_image = width / 2
        ## get total lines in every line point
        lines = [mask[self.x_row[i], :] for i, _ in enumerate(self.x_row)]
        # ## As we drive in the right lane, we get from right to left
        # lines_inversed = [list(reversed(lines[x])) for x, _ in enumerate(lines)]
        ## get the distance from the right lane to center
        center_lane_indexes = [
            self.find_lane_center(lines[x], x, center_image) for x, _ in enumerate(lines)
        ]

        # this part consists of checking the number of lines detected in all rows
        # then discarding the rows (set to 1) in which more or less centers are detected
        center_lane_indexes = discard_not_confident_centers(center_lane_indexes)

        center_lane_distances = [
            [center_image - x for x in inner_array] for inner_array in center_lane_indexes
        ]

        # Calculate the average position of the lane lines
        ## normalized distance
        distances_to_center_normalized = [
            np.array(x) / (width - center_image) for x in center_lane_distances
        ]

        return center_lane_indexes, distances_to_center_normalized

    def find_first_lanes_index(self, image):
        for i in range(image.shape[0]):
            line = image[i, :]
            # Find the indices of 1s in the array
            image_array = np.array(line)
            indices = np.where(image_array > 0.8)[0]
            diff_indices = np.where(np.diff(indices) > 1)[0]
            if len(diff_indices) == 0:
                continue

            interested_line_borders = np.array([], dtype=np.int8)

            for index in diff_indices:
                interested_line_borders = np.append(interested_line_borders, indices[index])
                interested_line_borders = np.append(interested_line_borders, int(indices[index + 1]))
            return interested_line_borders
        return None

    def calculate_states(self, mask):
        width = mask.shape[1]
        center_image = width / 2
        ## get total lines in every line point
        lines = [mask[self.x_row[i], :] for i, _ in enumerate(self.x_row)]
        ## As we drive in right lane, we get from right to left
        lines_inversed = [list(reversed(lines[x])) for x, _ in enumerate(lines)]
        ## get the distance from right lane to center
        inv_index_right = [
            np.argmax(lines_inversed[x]) for x, _ in enumerate(lines_inversed)
        ]
        index_right = [
            width - inv_index_right[x] for x, _ in enumerate(inv_index_right)
        ]
        distance_to_center = [
            width - inv_index_right[x] - center_image
            for x, _ in enumerate(inv_index_right)
        ]
        ## normalized distances
        distance_to_center_normalized = [
            abs(float((center_image - index_right[i]) / center_image))
            for i, _ in enumerate(index_right)
        ]
        # pixels_in_state = mask.shape[1] / self.num_regions
        # states = [int(value / pixels_in_state) for _, value in enumerate(index_right)]
        states = distance_to_center_normalized

        return states, distance_to_center, distance_to_center_normalized

    def preprocess_image(self, red_mask):
        ## first, we cut the upper image
        img_sliced = self.slice_image(red_mask)
        ## -- convert to GRAY
        gray_mask = cv2.cvtColor(img_sliced, cv2.COLOR_BGR2GRAY)
        ## --  aplicamos mascara para convertir a BLANCOS Y NEGROS
        _, white_mask = cv2.threshold(gray_mask, 10, 255, cv2.THRESH_BINARY)

        return white_mask

    def draw_waypoints(self, spawn_points, init, target, lane_id, life_time):
        filtered_waypoints = []
        # i = init
        # for waypoint in spawn_points[init + 1: target + 2]:
        i = 0
        for waypoint in spawn_points:
            filtered_waypoints.append(waypoint)
            string = f"[{waypoint.road_id},{waypoint.lane_id},{i}]"
            # if waypoint.lane_id == lane_id:
            if i != target:
                self.world.debug.draw_string(
                    waypoint.transform.location,
                    f"X - {string}",
                    draw_shadow=False,
                    color=carla.Color(r=0, g=255, b=0),
                    life_time=life_time,
                    persistent_lines=True,
                )
            else:
                self.world.debug.draw_string(
                    waypoint.transform.location,
                    f"X - {string}",
                    draw_shadow=False,
                    color=carla.Color(r=255, g=0, b=0),
                    life_time=life_time,
                    persistent_lines=True,
                )
            i += 1

        return filtered_waypoints

    def get_target_waypoint(self, target_waypoint, life_time):
        """
        draw target point
        """
        self.world.debug.draw_string(
            target_waypoint.transform.location,
            "O",
            draw_shadow=False,
            color=carla.Color(r=255, g=0, b=0),
            life_time=life_time,
            persistent_lines=True,
        )

    def setup_car_eval_pose(self, spawn_point):
        car_bp = self.world.get_blueprint_library().filter("vehicle.*")[0]
        location = getTransformFromPoints(spawn_point)

        # Snap vertically to nearest highway waypoint road surface to prevent under-bridge concrete collisions (EXACTLY like training!)
        waypoint = self.map.get_waypoint(location.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if waypoint:
            location = carla.Transform(
                carla.Location(x=location.location.x, y=location.location.y, z=waypoint.transform.location.z + 0.5),
                carla.Rotation(pitch=0.0, yaw=location.rotation.yaw, roll=0.0)
            )
        else:
            location = carla.Transform(
                location.location,
                carla.Rotation(pitch=0.0, yaw=location.rotation.yaw, roll=0.0)
            )

        vehicle = self.world.spawn_actor(car_bp, location)
        while vehicle is None:
            vehicle = self.world.spawn_actor(car_bp, location)

        self.actor_list.append(vehicle)
        vehicle.reward = 0
        vehicle.error = 0
        return vehicle, location

    def setup_car_random_pose(self, spawn_points):
        car_bp = self.world.get_blueprint_library().filter("vehicle.*")[0]
        map_name = self.map.name.split('/')[-1]
        if self.spawn_points is not None and map_name in self.spawn_points and len(self.spawn_points[map_name]) > 0:
            points = self.spawn_points[map_name]
            # print(f"found compensated {len(points)}")
            spawn_point_index = np.random.randint(0, len(points))
            spawn_point = points[spawn_point_index]
            location = getTransformFromPoints(spawn_point)

            # Snap vertically to nearest highway waypoint road surface to prevent under-bridge concrete collisions
            waypoint = self.map.get_waypoint(location.location, project_to_road=True, lane_type=carla.LaneType.Driving)
            if waypoint:
                location = carla.Transform(
                    carla.Location(x=location.location.x, y=location.location.y, z=waypoint.transform.location.z + 0.5),
                    location.rotation
                )

            # if random.random() <= 1:  # TODO make it configurable
            #     location = getTransformFromPoints(spawn_point)
            # else:
            #     location = random.choice(self.world.get_map().get_spawn_points())

            vehicle = self.world.spawn_actor(car_bp, location)
            while vehicle is None:
                vehicle = self.world.spawn_actor(car_bp, location)
        else:
            # print(f"random")
            location = random.choice(self.world.get_map().get_spawn_points())
            vehicle = self.world.try_spawn_actor(car_bp, location)
            while vehicle is None:
                vehicle = self.world.try_spawn_actor(car_bp, location)
        logger.info("Created car in position " + str(location))
        self.actor_list.append(vehicle)
        vehicle.reward = 0
        vehicle.error = 0
        return vehicle, location

    # Method to add the obstacle detector sensor to the vehicle
    def add_obstacle_detector(self, vehicle, world):
        """
        Adds an obstacle detector to the vehicle in CARLA world and starts listening to obstacles.
        """
        # Get the blueprint library for the world
        blueprint_library = world.get_blueprint_library()

        # Find the obstacle detector sensor blueprint
        obstacle_sensor_bp = blueprint_library.find('sensor.other.obstacle')

        # Set the position of the sensor (front of the vehicle)
        sensor_transform = carla.Transform(carla.Location(x=10, z=1))  # Adjust the position as needed

        # Visualize the position of the obstacle sensor by spawning a sphere
        # Get the blueprint library
        # blueprint_library = world.get_blueprint_library()

        # List all available blueprints
        # for blueprint in blueprint_library:
        #    print(f"Blueprint: {blueprint.id}")

        # Spawn the obstacle sensor and attach it to the vehicle
        obstacle_sensor = world.spawn_actor(obstacle_sensor_bp, sensor_transform, attach_to=vehicle)

        # Listen for obstacle data
        obstacle_sensor.listen(lambda data: self.on_obstacle_detected(data))

        self.actor_list.append(obstacle_sensor)

    # Callback function to handle the obstacle detection data
    def on_obstacle_detected(self, obstacle_data):
        """
        Callback function to process detected obstacles.
        """
        # Access the obstacle data directly (not as a list)
        logger.info(obstacle_data.other_actor)
        logger.info(f"Obstacle detected at: ")

    def setup_lane_sensor(self, vehicle):
        lane_invasion = self.world.get_blueprint_library().find("sensor.other.lane_invasion")
        transform = carla.Transform(carla.Location(x=0, z=2.5))
        self.lane_invasion = self.world.spawn_actor(
            lane_invasion, transform, attach_to=vehicle
        )
        self.actor_list.append(self.lane_invasion)
        self.lane_invasion.listen(lambda event: self.invasion_data(event))

    def invasion_data(self, event):
        self.invasion_hist.append(event)

    def setup_col_sensor(self, vehicle):
        colsensor = self.world.get_blueprint_library().find("sensor.other.collision")
        transform = carla.Transform(carla.Location(x=2.5, z=0.7))
        self.colsensor = self.world.spawn_actor(
            colsensor, transform, attach_to=vehicle
        )
        self.actor_list.append(self.colsensor)
        self.colsensor.listen(lambda event: self.collision_data(event))

    def collision_data(self, event):
        self.collision_hist.append(event)

    def destroy_all_actors(self):
        if len(self.actor_list) <= 0:
            return
        for actor in self.actor_list:
            try:
                if hasattr(actor, 'is_listening') and actor.is_listening:
                    actor.stop()
            except Exception:
                pass
        for actor in self.actor_list[::-1]:
            # for actor in self.actor_list:
            try:
                if hasattr(actor, 'is_alive') and not actor.is_alive:
                    continue
                actor.destroy()
            except Exception:
                pass

        self.actor_list.clear()
        # .client.apply_batch(
        #    [carla.command.DestroyActor(x) for x in self.actor_list[::-1]]
        # )

    def show_debug_points(self):
        if not self.debug_waypoints:
            return
        # average_abs = sum(abs(x) for x in centers) / len(centers)
        # # if average_abs > 0.8:
        # #     color = carla.Color(r=255, g=0, b=0)
        # # else:
        # #     green_value = max(int((1 - average_abs * 2 ) * 255), 0 )
        # #     color = carla.Color(r=0, g=green_value, b=0)
        # green_value = max(int((1 - average_abs * 2) * 255), 0)
        # color = carla.Color(r=0, g=green_value, b=0)
        #
        # self.world.debug.draw_string(
        #     self.car.get_transform().location,
        #     "X",
        #     draw_shadow=False,
        #     color=color,
        #     life_time=10000000,
        #     persistent_lines=True,
        # )
        if self.step_count % 10 == 1:
            logger.info(self.car.get_transform())

    def _build_common_reward_kwargs(self, action, params, gt_center_distance, v_goal):
        return dict(
            center_distance=gt_center_distance,
            velocity=params["velocity"],
            v_goal=v_goal,
            angular_velocity=params.get("angular_velocity", 0.0),
            prev_steering=getattr(self, "prev_steering", 0.0),
            current_steering=float(action[1]),
            current_action=action,
            deviation_importance=self.deviation_importance,
            beta=1.0 if getattr(self, "stage", None) == "w" else self.beta,
            punish_deviation=self.punish_deviation,
            punish_ineffective_vel=self.punish_ineffective_vel,
            punish_zig_zag_value=self.punish_zig_zag_value,
            punish_lateral_velocity=self.punish_lateral_velocity,
            punish_stopped=getattr(self, "punish_stopped", 2.0),
            steps_stopped=self.steps_stopped,
            step_count=self.step_count,
            estimated_steps=self.estimated_steps,
            is_out=self.is_out,
            has_crashed=self.has_crashed,
            reward_mode=getattr(self, "reward_mode", "default"),
            prev_center_distance=getattr(self, "prev_center_distance", None),
            lane_alignment=params.get("lane_alignment", 1.0),
        )

    def _finalize_reward_metrics(self, reward, info, gt_center_distance):
        self.prev_center_distance = gt_center_distance
        self.steps_stopped = info["steps_stopped"]
        self.visualize_rewards(
            info,
            gt_center_distance,
            info["eff_v_goal"],
            reward,
        )
        self.episode_v_eff_reward += (
                (info["v_eff_reward"] - self.episode_v_eff_reward) / self.step_count
        )
        self.episode_d_reward += (
                (info["d_reward"] - self.episode_d_reward) / self.step_count
        )
        self.episode_d_deviation += (
                (gt_center_distance - self.episode_d_deviation) / self.step_count
        )
        self.car.reward = reward

    def _compute_step_reward(self, action, params, gt_center_distance, v_goal):
        kwargs = self._build_common_reward_kwargs(action, params, gt_center_distance, v_goal)
        reward, done, has_crashed, info = self.reward_lib.reward_followlane(**kwargs)
        self._finalize_reward_metrics(reward, info, gt_center_distance)
        return reward, done, has_crashed

    def apply_step(self, action):
        self.show_debug_points()
        self.all_steps += 1

        # Control logic
        if getattr(self, "expert_mode", False):
            if self.sync_mode:
                self.world.tick()
            else:
                self.world.wait_for_tick()

            ctrl = self.car.get_control()
            expert_accel = float(ctrl.throttle) if ctrl.throttle > 0 else -float(ctrl.brake)
            expert_steer = float(ctrl.steer)
            action = np.array([expert_accel, expert_steer], dtype=np.float32)

            steer_jerk = abs(action[1] - self.prev_action[1])
            self.episode_steer_jerk_avg += (steer_jerk - self.episode_steer_jerk_avg) / max(self.step_count, 1)
            self.prev_steering = float(self.prev_action[1])
            self.prev_action = action

            params = {}
            v = self.car.get_velocity()
            params["velocity"] = (v.x ** 2 + v.y ** 2 + v.z ** 2) ** 0.5
            params["angular_velocity"] = self.get_lateral_velocity()
            params["steering_angle"] = expert_steer
            params["expert_action"] = action
        else:
            steer_jerk = abs(action[1] - self.prev_action[1])
            self.episode_steer_jerk_avg += (steer_jerk - self.episode_steer_jerk_avg) / max(self.step_count, 1)
            self.prev_steering = float(self.prev_action[1])
            self.prev_action = action

            params = self.control(action)

            if self.sync_mode:
                self.world.tick()
            else:
                self.world.wait_for_tick()

        speed = params["velocity"]
        w_angle = params["steering_angle"]

        now = time.time()
        params["fps"] = 1 / (now - self.previous_time)
        self.previous_time = now

        # Image acquisition and basic dims
        raw_image = self.extract_image_from_sensor(self.front_camera_1_5.front_camera)
        force_da = getattr(self, 'force_da_next', False)

        # 1. PERCEPTION: Detect lines
        use_openpilot = self._is_openpilot_mode()
        mode = str(getattr(self, "detection_mode", "yolop_v1_clean_optimized")).lower()
        use_semantic_gt = mode in [
            "ground_truth_segmentation", "semantic_segmentation", "semantic_gt", "gt_segmentation"
        ]
        use_carla_perfect_center = mode in ["carla_perfect_center", "carla_perfect", "carla_perfect_like_yolop"]

        if use_openpilot:
            (ll_segment, distance_to_center, detected_center_lanes, vis_image,
             candidates_viz, _, paths_image, _, extended_left, extended_right, da_seg) = self.detect_lines_openpilot(
                raw_image
            )
        elif use_carla_perfect_center:
            (ll_segment, distance_to_center, detected_center_lanes, vis_image,
             candidates_viz, _, paths_image, _, extended_left, extended_right, da_seg) = self.detect_lines_carla_perfect_center(
                raw_image, num_points=self.num_points
            )
        elif use_semantic_gt:
            seg_image = self.extract_image_from_sensor(self.front_camera_1_5_segmentated.front_camera)
            retry_count = 0
            while (seg_image is None or (
                    isinstance(seg_image, np.ndarray) and not seg_image.any())) and retry_count < 5:
                if self.sync_mode:
                    self.world.tick()
                else:
                    self.world.wait_for_tick()
                time.sleep(0.02)
                seg_image = self.extract_image_from_sensor(self.front_camera_1_5_segmentated.front_camera)
                retry_count += 1

            (ll_segment, distance_to_center, detected_center_lanes, vis_image,
             candidates_viz, _, paths_image, _, extended_left, extended_right, da_seg) = self.detect_lines_semantic_gt(
                seg_image, raw_image=raw_image
            )
        else:
            (ll_segment, distance_to_center, detected_center_lanes, vis_image,
             candidates_viz, _, paths_image, _, extended_left, extended_right, da_seg) = self.detect_lines(
                raw_image,
                prev_left_contour=self.prev_left_contour,
                prev_right_contour=self.prev_right_contour,
                perception_model=self.detection_mode,
                force_drivable_fallback=force_da
            )

        final_curvature = calculate_max_curveture_from_centers(detected_center_lanes)
        mean_curvature = average_curvature_from_centers(detected_center_lanes)
        states, x_centers_normalized, y_normalized = self.normalize_centers(detected_center_lanes)
        self.latest_detected_center_lanes = detected_center_lanes

        if not hasattr(self, 'consecutive_jumps'):
            self.consecutive_jumps = 0

        dynamic_jump_threshold = self.LANE_JUMP_THRESHOLD + (self.consecutive_jumps * 0.02)
        jump_detected = False

        if self.last_centers is not None and len(self.last_centers) == len(detected_center_lanes):
            valid_mask = (np.array(x_centers_normalized) != self.NON_DETECTED) & (
                    np.array(self.last_centers) != self.NON_DETECTED)

            if np.any(valid_mask):
                current_centers_np = np.array(x_centers_normalized)[valid_mask]
                last_centers_np = np.array(self.last_centers)[valid_mask]
                x_differences_valid = np.abs(current_centers_np - last_centers_np)

                x_differences = np.zeros(len(x_centers_normalized))
                x_differences[valid_mask] = x_differences_valid

                point_update_mask = (x_differences <= dynamic_jump_threshold)

                if np.any(~point_update_mask[valid_mask]):
                    jump_detected = True
                    max_diff = np.max(x_differences_valid)
                    jumped_indices = np.where(~point_update_mask)[0].tolist()
                    jumped_diffs = [round(float(x_differences[idx]), 4) for idx in jumped_indices]
                    logger.info(
                        f"[LANE JUMP DETECTED] Step: {getattr(self, 'step_count', 'N/A')}, "
                        f"Consecutive jumps: {self.consecutive_jumps}, "
                        f"Threshold: {dynamic_jump_threshold:.4f}, "
                        f"Max diff: {max_diff:.4f}, "
                        f"Jumped point indices: {jumped_indices}, "
                        f"Diffs: {jumped_diffs}"
                    )

        line_present = False
        if x_centers_normalized and x_centers_normalized[0] != self.NON_DETECTED:
            line_present = True

        if line_present:
            states[:len(x_centers_normalized)] = x_centers_normalized
            self.last_centers = np.array(x_centers_normalized).copy()

            if jump_detected:
                self.consecutive_jumps += 1
                reason = "Jumped"
                if self.capture_broken_imgs:
                    timestamp = int(time.time() * 1000)
                    img_path = f"~/Desktop/lane_detection_labels/broken_perc_curated/jump_{reason}_{timestamp}.png"
                    logger.info(f"[CAPTURE BROKEN IMG] Saving image (Reason: {reason}) -> {img_path}")
                    os.makedirs(os.path.dirname(img_path), exist_ok=True)
                    if use_semantic_gt:
                        if 'seg_image' in locals() and seg_image is not None:
                            cv2.imwrite(img_path.replace('.png', '_seg.png'), seg_image)
                        if getattr(self, 'last_seg_image', None) is not None:
                            cv2.imwrite(img_path.replace('.png', '_seg_prev.png'), self.last_seg_image)
                    else:
                        cv2.imwrite(img_path, raw_image)
                        if self.last_raw_image is not None:
                            cv2.imwrite(img_path.replace('.png', '_prev.png'), self.last_raw_image)
            else:
                self.consecutive_jumps = 0
        else:
            self.consecutive_jumps += 1
            reason = "Missing/Empty"
            if self.capture_broken_imgs:
                timestamp = int(time.time() * 1000)
                img_path = f"~/Desktop/lane_detection_labels/broken_perc_curated/jump_{reason}_{timestamp}.png"
                first_pt = x_centers_normalized[0] if x_centers_normalized else "Empty"
                logger.info(
                    f"[CAPTURE BROKEN IMG] Saving image (Reason: {reason}, First point: {first_pt}) -> {img_path}")
                os.makedirs(os.path.dirname(img_path), exist_ok=True)
                if use_semantic_gt:
                    if 'seg_image' in locals() and seg_image is not None:
                        cv2.imwrite(img_path.replace('.png', '_seg.png'), seg_image)
                    if getattr(self, 'last_seg_image', None) is not None:
                        cv2.imwrite(img_path.replace('.png', '_seg_prev.png'), self.last_seg_image)
                else:
                    cv2.imwrite(img_path, raw_image)
                    if self.last_raw_image is not None:
                        cv2.imwrite(img_path.replace('.png', '_prev.png'), self.last_raw_image)

            self.prev_left_contour = extended_left
            self.prev_right_contour = extended_right

        # --- SHOW DRIVABLE AREA MASK ---
        if self.enable_gui and da_seg is not None:
            if len(da_seg.shape) == 3:
                da_seg_vis = da_seg
            else:
                if da_seg.dtype != np.uint8 or da_seg.max() <= 1.0:
                    da_seg_vis = (da_seg * 255).astype(np.uint8)
                else:
                    da_seg_vis = da_seg
            self.show_image("drivable_area", da_seg_vis)

        # Ground truth lane position
        _, gt_center_distance, alignment = self.get_lane_position(self.car, self.map)

        # 5. REWARDS
        x_normalized = np.array(x_centers_normalized)
        deviated_points = np.sum(np.abs(x_normalized - 0.5) > 0.1)

        planner_type = str(getattr(self, "v_goal_planner", "default")).lower()
        if planner_type == "curves_aware":
            raw_v_goal = calculate_v_goal_curves_aware(
                mean_curvature,
                abs(distance_to_center),
                deviated_points,
                x_centers_normalized,
                self.appended_states,
            )
            ema_drop_alpha = 0.80
        elif planner_type in ("conservative", "0508_extreme_conservative", "extreme_conservative"):
            from rl_studio.envs.carla.followlane.speed_planning import calculate_v_goal_extreme_conservative
            raw_v_goal = calculate_v_goal_extreme_conservative(
                mean_curvature,
                abs(distance_to_center),
                deviated_points,
                speed,
                ll_segment,
                da_seg,
                show_telemetry=getattr(self, "show_telemetry", False),
                town_name=getattr(self, "current_town", None),
            )
            ema_drop_alpha = None
        elif planner_type in ("yolop_vgoal", "continuous_degree", "angle_degree"):
            raw_v_goal = calculate_v_goal_angle_degree(mean_curvature, abs(distance_to_center), deviated_points, speed)
            ema_drop_alpha = None
        else:
            # "default", "stepwise_rad" (yaw-invariant + fast-drop asymmetric EMA)
            raw_v_goal = calculate_v_goal_stepwise_rad(
                mean_curvature,
                abs(distance_to_center),
                deviated_points,
                self.appended_states,
                x_centers_normalized=x_centers_normalized,
                y_normalized=y_normalized,
            )
            ema_drop_alpha = 0.45

        # Apply multiplier BEFORE smoothing and keep >= 10 km/h (4.17 m/s) so random drops never trigger stall penalties
        mult = getattr(self, "v_goal_multiplier", 1.0)
        if mult != 1.0:
            raw_v_goal = max(4.17, raw_v_goal * mult)

        if ema_drop_alpha is not None:
            if getattr(self, "v_goal_filtered", None) is None:
                self.v_goal_filtered = raw_v_goal
            elif ema_drop_alpha == 0.45 and raw_v_goal < self.v_goal_filtered:
                ema_cand = ema_drop_alpha * raw_v_goal + (1.0 - ema_drop_alpha) * self.v_goal_filtered
                self.v_goal_filtered = max(raw_v_goal, max(self.v_goal_filtered - 2.2, ema_cand))
            else:
                alpha = ema_drop_alpha if raw_v_goal < self.v_goal_filtered else 0.15
                self.v_goal_filtered = alpha * raw_v_goal + (1.0 - alpha) * self.v_goal_filtered
            v_goal = float(self.v_goal_filtered)
        else:
            self.v_goal_buffer.append(raw_v_goal)
            v_goal = sum(self.v_goal_buffer) / len(self.v_goal_buffer)

        params["v_goal"] = float(v_goal)
        params["final_curvature"] = final_curvature

        # Single reward hook (overridden cleanly by ACC subclass)
        params["lane_alignment"] = float(alignment)
        reward, done, has_crashed = self._compute_step_reward(
            action, params, gt_center_distance, v_goal
        )
        self.recent_step_trace.append(
            f"v={speed * 3.6:.0f}/{v_goal * 3.6:.0f},d={gt_center_distance:+.2f},s={action[1]:+.2f}"
        )
        # Populate Gym info dict (`params` -> `infos[0]`) so SB3 TensorBoard callbacks receive them
        params["v_component"] = float(getattr(self, "v_component", 0.0))
        params["d_reward"] = float(getattr(self, "d_reward", 0.0))
        params["v_eff_reward"] = float(getattr(self, "v_eff_reward", 0.0))
        params["zig_zag_punish"] = float(getattr(self, "zig_zag_punish", 0.0))
        params["center_distance"] = float(getattr(self, "error", gt_center_distance))
        params["error"] = float(getattr(self, "error", gt_center_distance))

        self.monitor_deviation(gt_center_distance, action)

        self.cumulated_reward += reward
        self.episodes_speed.append(speed)
        self.episodes_v_goal_diff.append(abs(v_goal - speed))
        self.episodes_v_goal.append(v_goal)

        # 6. STATE VECTOR
        if self.normalize:
            states.append(speed / 25)
        else:
            states.append(speed)
        states.append(w_angle)
        states.append(action[0])
        states.append(action[1])
        if self.normalize:
            states.append(v_goal / 25)
        else:
            states.append(v_goal)
        if getattr(self, "master_used_drivable_fallback", False):
            states.append(self.used_drivable_fallback)

        # if self.step_count % 10 == 0:
        # print(f"states => {states}")
        if self.enable_gui:
            hud_base = paths_image.copy() if paths_image is not None else (
                raw_image.copy() if raw_image is not None else None)
            if hud_base is not None:
                hud_image = self.render_observation_hud(
                    debug_image=hud_base,
                    st_vec=states,
                    applied_action=action,
                    pred_action=action,
                    speed=speed,
                    v_goal=v_goal
                )
                if hud_image is not None:
                    self.show_image('observation_hud', hud_image)

        self.display_manager.render(vehicle=self.car)

        if self.save_every_n_steps > 0 and self.step_count % self.save_every_n_steps == 0:
            timestamp = int(time.time() * 1000)
            img_path = f"~/Desktop/lane_detection_labels/periodic_save/step_{self.step_count}_{timestamp}.png"
            os.makedirs(os.path.dirname(img_path), exist_ok=True)
            if use_semantic_gt:
                if 'seg_image' in locals() and seg_image is not None:
                    cv2.imwrite(img_path.replace('.png', '_seg.png'), seg_image)
                if getattr(self, 'last_seg_image', None) is not None:
                    cv2.imwrite(img_path.replace('.png', '_seg_prev.png'), self.last_seg_image)
            else:
                cv2.imwrite(img_path, raw_image)
                if self.last_raw_image is not None:
                    cv2.imwrite(img_path.replace('.png', '_prev.png'), self.last_raw_image)

        # --- CURVE SUCCESS/FAILURE METRIC ---
        true_curve = self.get_gt_curvature()
        CURVE_THRESHOLD = 0.05

        if true_curve > CURVE_THRESHOLD:
            self.currently_in_curve = True
        elif self.currently_in_curve and true_curve <= CURVE_THRESHOLD:
            self.episode_successful_curves += 1
            self.currently_in_curve = False

        if done:
            if self.currently_in_curve:
                self.episode_failed_curves += 1
                self.currently_in_curve = False

        self.last_raw_image = raw_image.copy()
        if use_semantic_gt and 'seg_image' in locals() and seg_image is not None:
            self.last_seg_image = seg_image.copy()
        return np.array(states), reward, done, done, params

    def set_eval_town_and_pose(self, town, pose_idx):
        """
        Sets a specific town and spawn pose for evaluation dynamically from config,
        disabling random pose variations.
        """
        # Map Town10 to Town10HD so CARLA can successfully load the map asset from disk
        target_town = "Town10HD" if town == "Town10" else town

        self.eval_town = target_town
        self.config["town"] = [target_town]
        self.towns = [target_town]
        self.current_town_index = 0

        # Load dynamically from YAML configuration!
        eval_poses = self.config.get("eval_poses", {})

        if eval_poses is not None and target_town in eval_poses and len(eval_poses[target_town]) > pose_idx:
            raw_point = eval_poses[target_town][pose_idx]
            self.eval_spawn_point = raw_point
            self.use_eval_pose = True
        else:
            logger.warning(f"No configured evaluation pose found for {target_town} at index {pose_idx}!")
            self.use_eval_pose = False

    def calculate_recommended_speed(self, right_center_lane, f=0.15, e=0.06):
        # Step 1: Curvature
        x = np.array(self.x_row)
        y = np.array(right_center_lane)

        coefficients = np.polyfit(x, y, 2)
        a, b, c = coefficients

        x_mid = x[2]
        y_prime = 2 * a * x_mid + b
        y_double_prime = 2 * a
        curvature = abs(y_double_prime) / ((1 + y_prime ** 2) ** (3 / 2))

        # Step 2: Convert to Radius
        radius = 1 / curvature if curvature != 0 else float('inf')  # Handle straight lines

        # Step 3: Compute recommended velocity
        g = 9.81  # m/s²
        v_squared = radius * g * (f + e)
        v = np.sqrt(v_squared)

        return v  # Velocity in m/s

    ################################################################################
    def step(self, action):
        # time.sleep(0.2)
        self.step_count += 1

        if self.step_count % 50 == 0:
            current_town_name = getattr(self, "current_town", "unknown")
            est_steps = getattr(self, "estimated_steps", "unknown")
            logger.info(f"[Town: {current_town_name}] Episode step {self.step_count}/{est_steps} running...")

        # test code to verify the initial position
        # for _ in range(100):
        #     time.sleep(0.2)
        #     states, reward, done, done, params = self.apply_step([0.5, 0.0])

        # TODO OJO, puede dañar el entrenamiento, pero con eso nos aseguramos
        # que trabaja con esta velocidad una vez aterriza en el suelo y se
        # endereza
        try:
            # if 5 < self.step_count <= 10 and self.random_speeds:
            #     self.set_init_speed()

            # for _ in range(1):  # Apply the action for 3 consecutive steps
            states, reward, done, done, params = self.apply_step(action)
        except Exception as e:
            logger.info(
                f"CARLA connection lost or timed out during step: {e}. Reconnecting and terminating the current episode.")
            traceback.print_exc()
            try:
                self.reconnect_to_carla()
            except Exception as rc_err:
                logger.error(f"Failed to reconnect to CARLA: {rc_err}")

            # Return a safe, valid, non-NaN dummy state to prevent training loop crashes.
            dummy_state = np.zeros(self.observation_space.shape, dtype=np.float32)
            return dummy_state, 0.0, True, True, {"fps": 0.0, "velocity": 0.0, "angular_velocity": 0.0,
                                                  "steering_angle": 0.0}

        if np.isnan(states).any():
            logger.error(f"WARNING: NaN detected in states observation! {states}")
        if np.isnan(reward):
            logger.error(f"WARNING: NaN detected in reward! {reward}")

        return states, reward, done, done, params

    def control(self, action):
        # action[0] = 0.6
        if float(action[0]) < 0:
            brake = -float(action[0])
            throttle = 0
        else:
            brake = 0
            throttle = float(action[0])

        if self.stage in ("r", "v"):
            self.car.apply_control(carla.VehicleControl(throttle=throttle, brake=brake,
                                                        steer=float(action[1])))
        else:
            action[0] = self.fixed_random_throttle
            self.car.apply_control(carla.VehicleControl(
                throttle=float(action[0]),
                steer=float(action[1])))

            if self.step_count == 10 or self.step_count == 20:
                transform = self.car.get_transform()
                forward_vector = transform.get_forward_vector()

                # Scale the forward vector by the desired speed
                target_velocity = carla.Vector3D(
                    x=forward_vector.x * self.speed,
                    y=forward_vector.y * self.speed,
                    z=forward_vector.z * self.speed  # Typically 0 unless you want vertical motion
                )
                self.car.set_target_velocity(target_velocity)

        params = {}

        v = self.car.get_velocity()
        params["velocity"] = (v.x ** 2 + v.y ** 2 + v.z ** 2) ** 0.5
        # params["angular_velocity"] = self.car.get_angular_velocity().z
        params["angular_velocity"] = self.get_lateral_velocity()

        w_angle = self.car.get_control().steer
        params["steering_angle"] = w_angle

        return params

    def get_lateral_velocity(self):
        # Get velocity and rotation
        velocity = self.car.get_velocity()
        transform = self.car.get_transform()
        yaw_rad = np.deg2rad(transform.rotation.yaw)

        # Create unit vector for vehicle's **right** direction
        right_vector = np.array([
            -np.sin(yaw_rad),  # x component
            np.cos(yaw_rad),  # y component
            0
        ])

        # Vehicle velocity vector
        vel_vector = np.array([velocity.x, velocity.y, velocity.z])

        # Project velocity onto right_vector
        lateral_vel = np.dot(vel_vector, right_vector)
        return lateral_vel

    def scale_velocity(self, velocity, v_max=30):
        # Logarithmic scaling formula
        return math.log(1 + velocity) / math.log(1 + v_max)

    def render_observation_hud(self, debug_image,
                               st_vec,
                               applied_action,
                               pred_action,
                               speed,
                               v_goal):
        """Draws the 30-observation bar HUD identical to BehaviorMetrics."""
        import cv2
        import numpy as np
        if debug_image is None:
            return debug_image

        h_img, w_img = debug_image.shape[:2]
        panel_w = 780
        overlay = debug_image.copy()
        cv2.rectangle(overlay, (0, 0), (panel_w, h_img), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.78, debug_image, 0.22, 0, debug_image)

        # 1. Action telemetry header
        act_txt = f"Action: Thr={applied_action[0]:+.3f} Steer={applied_action[1]:+.3f}"
        pred_txt = f"Pred:   Thr={pred_action[0]:+.3f} Steer={pred_action[1]:+.3f}"
        spd_txt = f"Speed:  Ego={speed * 3.6:4.1f}km/h Goal={v_goal * 3.6:4.1f}km/h"
        cv2.putText(debug_image, act_txt, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 255, 255), 2)
        cv2.putText(debug_image, pred_txt, (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (200, 200, 200), 2)
        cv2.putText(debug_image, spd_txt, (15, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (100, 255, 100), 2)

        # Labels
        n_points = getattr(self, "num_points", 10)
        feature_labels = [f"X_{i}" for i in range(n_points)] + [f"Y_{i}" for i in range(n_points)]
        feature_labels += ["v_ego", "w_ang", "p_thr", "p_str", "v_goal", "da_fb", "pend_t", "pend_s"]

        obs_values = list(st_vec)
        n_bars = min(len(obs_values), len(feature_labels))
        y_start = 110
        bar_height = max(16, int((h_img - y_start - 15) / max(n_bars, 1)))
        bar_center_x = 420
        bar_half_len = 130

        for i in range(n_bars):
            val = float(obs_values[i])
            lbl = feature_labels[i]
            y_pos = y_start + i * bar_height

            cv2.line(debug_image, (bar_center_x, y_pos - bar_height // 2 + 2),
                     (bar_center_x, y_pos + bar_height // 2 - 2), (180, 180, 180), 1)
            cv2.line(debug_image, (bar_center_x - bar_half_len, y_pos), (bar_center_x + bar_half_len, y_pos),
                     (80, 80, 80), 1)

            val_clamped = max(-1.0, min(1.0, val))
            end_x = int(bar_center_x + val_clamped * bar_half_len)

            color = (50, 255, 50) if val_clamped >= 0 else (50, 70, 255)
            top_left = (min(bar_center_x, end_x), y_pos - (bar_height // 2) + 3)
            bot_right = (max(bar_center_x, end_x), y_pos + (bar_height // 2) - 3)
            cv2.rectangle(debug_image, top_left, bot_right, color, -1)

            txt = f"{i:02d} {lbl:<6}: {val:+.2f}"
            cv2.putText(debug_image, txt, (15, y_pos + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1,
                        cv2.LINE_AA)

        return debug_image

    def visualize_rewards(self, info, center_distance, v_goal, reward):
        # Always store directly on self so env attributes and Gym info dicts stay populated
        self.v_component = float(info.get("v_component", 0.0))
        self.d_reward = float(info.get("d_reward", 0.0))
        self.v_eff_reward = float(info.get("v_eff_reward", 0.0))
        self.zig_zag_punish = float(info.get("zig_zag_punish_delta", 0.0))
        self.error = float(center_distance)

        if hasattr(self, "car") and self.car is not None:
            self.car.v_component = self.v_component
            self.car.d_reward = self.d_reward
            self.car.v_eff_reward = self.v_eff_reward
            self.car.v_punish = float(info.get("v_punish", getattr(self.car, "v_punish", 0.0)))
            self.car.zig_zag_punish = self.zig_zag_punish
            self.car.acc_penalty = float(info.get("acc_penalty", 0.0))
            self.car.error = self.error
            self.car.v_goal = v_goal
            self.car.reward = reward

    def monitor_deviation(self, center_distance, action):

        if center_distance < 0.05:
            self.episodes_center_dist_straight.append(abs(center_distance))
            # Step 1: Increase step count first
            self.step_count_no_curves += 1
            # --- Throttle action stats using Welford's algorithm ---
            delta = action[0] - self.throttle_action_avg_no_curves
            self.throttle_action_avg_no_curves += delta / self.step_count_no_curves
            delta2 = action[0] - self.throttle_action_avg_no_curves
            self.throttle_action_variance_no_curves += delta * delta2
            if self.step_count_no_curves > 1:
                self.throttle_action_std_dev_no_curves = (
                                                                 self.throttle_action_variance_no_curves / (
                                                                 self.step_count_no_curves - 1)
                                                         ) ** 0.5
            else:
                self.throttle_action_std_dev_no_curves = 0.0  # Not enough data yet
            # --- Absolute angular velocity (action[1]) average ---
            self.abs_w_no_curves_avg += (
                                                abs(action[1]) - self.abs_w_no_curves_avg
                                        ) / self.step_count_no_curves

        else:
            self.episodes_center_dist_curve.append(abs(center_distance))
            self.curves_states += 1
            # Step 1: Increase step count first
            self.step_count_curves += 1
            delta = action[0] - self.throttle_action_avg_curves
            self.throttle_action_avg_curves += delta / self.step_count_curves
            delta2 = action[0] - self.throttle_action_avg_curves
            self.throttle_action_variance_curves += delta * delta2
            if self.step_count_curves > 1:
                self.throttle_action_std_dev_curves = (self.throttle_action_variance_curves / (
                        self.step_count_curves - 1)) ** 0.5
            else:
                self.throttle_action_std_dev_curves = 0.0  # Not enough data yet

    # def backup_old_reward_funct(self, center_distance, action, params, x_centers_normalized, deviated_points, v_goal=None):
    #
    #     params["distance_error"] = center_distance
    #     params["d_reward"] = 0
    #     params["v_reward"] = 0
    #     params["v_eff_reward"] = 0
    #     params["reward"] = 0
    #
    #     d_reward = (1 - abs(center_distance)) ** 2
    #
    #     v = params["velocity"]
    #
    #     punish_deviation = -self.punish_deviation
    #
    #     if self.is_out(center_distance):
    #         return punish_deviation, True, self.has_crashed()
    #
    #     beta = self.beta
    #     if v < self.punish_ineffective_vel:
    #         self.steps_stopped += 1
    #         if self.steps_stopped > 100:
    #             print("too much time stopped")
    #             return punish_deviation, True, False
    #         return punish_deviation, False, False
    #     else:
    #         self.steps_stopped = 0
    #
    #     steering_change = abs(action[1] - self.prev_action[1])
    #     self.car.zig_zag_punish = self.punish_zig_zag_value * steering_change
    #
    #     function_reward = -self.car.zig_zag_punish
    #
    #     v_goal_km = v_goal * 3.6
    #     v_km = v * 3.6
    #     sigma = 15
    #     v_component = np.exp(-((v_km - v_goal_km) ** 2) / (2 * sigma ** 2))
    #     v_eff_reward = v_component * d_reward
    #
    #     self.car.v_component = v_component
    #     self.car.d_reward = d_reward
    #     self.car.v_eff_reward = v_eff_reward
    #
    #     beta = 1 if self.stage == "w" else beta
    #     d_reward_component = beta * d_reward
    #     v_reward_component = (1 - beta) * v_eff_reward
    #
    #     function_reward += d_reward_component + v_reward_component
    #
    #     self.episode_v_eff_reward = self.episode_v_eff_reward + (
    #             v_eff_reward - self.episode_v_eff_reward) / self.step_count
    #     params["v_eff_reward"] = v_eff_reward
    #     params["reward"] = function_reward
    #
    #     self.car.error = center_distance
    #
    #     if self.step_count > self.estimated_steps:
    #         print("episode finished")
    #         return function_reward, True, False
    #
    #     return function_reward, False, False

    def slice_image(self, red_mask):
        height = red_mask.shape[0]
        image_middle_line = (height) // 2
        img_sliced = red_mask[image_middle_line:]
        return img_sliced.copy()

    def extract_image_from_sensor(self, sensor_data):
        """
        Converts raw CARLA sensor data into a 3-channel RGB numpy array.
        Maintains original resolution (e.g., 1280x720).
        """
        if sensor_data is None:
            return None

        if hasattr(sensor_data, 'raw_data'):
            # Extract from CARLA raw buffer
            array = np.frombuffer(sensor_data.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (sensor_data.height, sensor_data.width, 4))
            # Convert BGRA to RGB (BGR actually, as CARLA is BGRA)
            # return a .copy() to ensure the memory is contiguous, avoiding silent OpenCV bugs
            return array[:, :, :3].copy()

        # If it's already an array (e.g., from a file)
        rgb_image = sensor_data
        if rgb_image.shape[-1] == 4:
            rgb_image = np.ascontiguousarray(rgb_image[:, :, :3]).copy()
        else:
            rgb_image = np.ascontiguousarray(rgb_image).copy()
        return rgb_image

    def extract_green_lines(self, image):
        # Convert the image to HSV color space
        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # Define the range for the green color in HSV space
        lower_green = np.array([35, 100, 200])
        upper_green = np.array([85, 255, 255])

        # Create a mask for the green color
        green_mask = cv2.inRange(hsv_image, lower_green, upper_green)

        return green_mask

    def draw_line_through_points(self, points, image):
        # Convert the points list to a format compatible with OpenCV (a numpy array)
        points = np.array(points, dtype=np.int32)  # Make sure points are integers

        # Draw a polyline through the points
        cv2.polylines(image, [points], isClosed=False, color=(255, 0, 0), thickness=2)

        return image

    def find_waypoint_by_lane_id(self, lane_id, location, map_api):
        """
        Helper to find a waypoint near the current location with a specific lane_id.
        This can be improved based on how to search waypoints around the car.
        """
        # For simplicity, get waypoint at location but filter lane_id
        wp = map_api.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp.lane_id == lane_id:
            return wp
        # Could add more sophisticated search around location if needed
        return None

    def calculate_lateral_distance(self, location, transform):
        """
        Calculate lateral distance of location from lane center transform.
        """
        dx = location.x - transform.location.x
        dy = location.y - transform.location.y
        # Assuming lane direction is along transform.rotation.yaw
        yaw_rad = np.deg2rad(transform.rotation.yaw)
        # Project vector onto lateral axis (perpendicular to lane direction)
        lateral_dist = abs(-np.sin(yaw_rad) * dx + np.cos(yaw_rad) * dy)
        return lateral_dist

    def adjust_lane_polyline_for_offset(self, polyline, lateral_offset):
        adjusted_polyline = []
        for i in range(len(polyline) - 1):
            p1 = polyline[i]
            p2 = polyline[i + 1]

            direction = p2[:2] - p1[:2]
            norm = np.linalg.norm(direction)
            if norm == 0:
                continue

            direction /= norm
            right_vec = np.array([-direction[1], direction[0]])

            p1_adjusted = p1[:2] + lateral_offset * right_vec
            adjusted_polyline.append(np.array([p1_adjusted[0], p1_adjusted[1], p1[2]]))

        # Include the last point using the last segment's direction
        if len(adjusted_polyline) > 0:
            p_last = polyline[-1]
            p_last_adjusted = adjusted_polyline[-1]  # Reuse last direction
            adjusted_polyline.append(np.array([p_last_adjusted[0], p_last_adjusted[1], p_last[2]]))

        return np.array(adjusted_polyline)

    def detect_center_line_perfect(self, ll_segment, num_points=20):
        ll_segment = cv2.cvtColor(ll_segment, cv2.COLOR_BGR2GRAY)

        height = ll_segment.shape[0]
        width = ll_segment.shape[1]

        trafo_matrix_global_to_camera = get_matrix_global(self.car, self.trafo_matrix_vehicle_to_cam)

        if self.k is None:
            fov = 110
            self.k = get_intrinsic_matrix(fov, width, height)

        _, center_distance, alignment = self.get_lane_position(self.car, self.map)
        opposite = alignment < 0.5
        misalignment = (1 - abs(alignment)) * 10

        center_list, current_wp = (
            self.get_stable_lane_lines(opposite=opposite))

        if center_list is None or len(center_list) < 2:
            interpolated_center = np.full((num_points, 2), self.NON_DETECTED)
        else:
            projected_center = project_polyline(
                center_list, trafo_matrix_global_to_camera, self.k, image_shape=ll_segment.shape
            ).astype(np.int32)

            # Discard non visible points from projected centers
            h, w = ll_segment.shape[:2]
            mask = np.array([
                0 <= pt[0] < w and 0 <= pt[1] < h
                for pt in projected_center
            ])

            if np.sum(mask) < 2:
                interpolated_center = np.full((num_points, 2), self.NON_DETECTED)
                self.lane_points = None
            else:
                # Apply the same mask to both 2D and 3D data
                visible_center = projected_center[mask]
                # In lane_points just remove the points that are not visible because they are behind the car
                for i, keep in enumerate(mask):
                    if keep:
                        first_true_index = i
                        break
                self.lane_points["center"] = self.lane_points["center"][first_true_index:]

                interpolated_center = interpolate_lane_points(visible_center, num_points, start_y=h)

            if self.lane_points is not None and len(self.lane_points["center"]) < 30:
                self.lane_points = None

        # If interpolation failed, return dummy points
        return ll_segment, misalignment, center_distance, interpolated_center

    def get_stable_lane_lines(self, segment_length: int = 80,
                              opposite: bool = False,
                              exclude_junctions: bool = False,
                              only_turns: bool = False):
        """
        Returns a stable rolling lane poly-line.
        On the first call it builds the N-point list from the car's current waypoint.
        On subsequent calls it only advances the list when the car has really moved
        past the first stored point, preventing abrupt lane switches.

        Returns
        -------
        center_list : np.ndarray  shape=(N,3)
        left_boundary : np.ndarray
        right_boundary : np.ndarray
        current_wp : carla.Waypoint       (the new reference waypoint)
        """

        # ------------------------------------------------------------------
        # 1)  Build the poly-line once
        # ------------------------------------------------------------------
        if self.lane_points is None or self.step_count < 30:
            wp = self.map.get_waypoint(
                self.car.get_transform().location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            center, left_b, right_b, last_wp = create_lane_lines(
                wp, opposite=opposite,
                exclude_junctions=exclude_junctions,
                only_turns=only_turns)

            # Keep both numpy arrays *and* the last carla.Waypoint for fast extension
            self.lane_points = {
                "center": center.tolist(),  # lists are easier to pop/append
                "last_wp": last_wp  # last waypoint object
            }

        while len(self.lane_points["center"]) < 90:
            last_wp = self.lane_points["last_wp"]

            # Try to move forward or backward depending on direction
            if opposite:
                next_wps = last_wp.previous(1.0)
            else:
                next_wps = last_wp.next(1.0)

            if not next_wps:
                self.lane_points = None
                break  # No more waypoints available, cannot extend further

            # Get new waypoint
            new_wp = next_wps[0]
            self.lane_points["last_wp"] = new_wp  # update stored last_wp

            # Compute new center/left/right lane points
            center_np = carla_vec_to_np_array(new_wp.transform.location)

            self.lane_points["center"].append(center_np.tolist())

        # ------------------------------------------------------------------
        # 3)  Return as numpy arrays
        # ------------------------------------------------------------------
        center_arr = np.asarray(self.lane_points["center"])
        return center_arr, self.lane_points["last_wp"]

    def get_lane_position(self, vehicle: carla.Vehicle, map: carla.Map):
        """
        Determines the vehicle's position relative to the lane.

        Returns:
            A dictionary containing:
            - lane_side: "left", "right", or "center"
            - lane_offset: Distance from the lane center (positive: left, negative: right)
            - lane_alignment: Alignment of vehicle and lane directions (1: aligned, -1: opposite)
        """

        waypoint = map.get_waypoint(
            vehicle.get_transform().location, project_to_road=True,
            lane_type=carla.LaneType.Driving
        )

        # Vehicle's forward vector
        vehicle_forward = vehicle.get_transform().get_forward_vector()
        vehicle_forward_np = np.array([vehicle_forward.x, vehicle_forward.y])

        # Lane's forward vector
        waypoint_forward = waypoint.transform.get_forward_vector()
        waypoint_forward_np = np.array([waypoint_forward.x, waypoint_forward.y])

        # Vector from waypoint to vehicle
        vehicle_location = vehicle.get_transform().location
        waypoint_location = waypoint.transform.location
        waypoint_to_vehicle = carla.Location(
            vehicle_location.x - waypoint_location.x,
            vehicle_location.y - waypoint_location.y,
            vehicle_location.z - waypoint_location.z
        )
        waypoint_to_vehicle_np = np.array([waypoint_to_vehicle.x, waypoint_to_vehicle.y])

        # 1. Lane Side (Left/Right)
        cross_product = np.cross(vehicle_forward_np, waypoint_forward_np)
        lane_side = "center"
        if cross_product > 0.1:
            lane_side = "left"
        elif cross_product < -0.1:
            lane_side = "right"

        # 2. Lane Offset (Distance to Center)
        # Project waypoint_to_vehicle onto a vector perpendicular to lane_forward
        lane_right_np = np.array([-waypoint_forward_np[1], waypoint_forward_np[0]])  # 90-degree rotation
        lane_offset = np.dot(waypoint_to_vehicle_np, lane_right_np)
        lane_offset /= np.linalg.norm(lane_right_np)

        # 3. Lane Alignment (Forward/Backward)~/Desktop/unibotics/src/RL-Studio/rl_studio/checkpoints/follow_lane_carla_sac_auto_carla_baselines/20250506-082233/best_model.zip
        lane_alignment = np.dot(vehicle_forward_np, waypoint_forward_np)

        return lane_side, lane_offset, lane_alignment

    def has_crashed(self):
        if len(self.collision_hist) > 0:  # te has chocado, baby
            logger.info("crash!")
            return True
        return False

    def has_invaded(self):
        if len(self.invasion_hist) > 0:  # te has chocado, baby
            logger.info("lane invaded!")
            return True
        return False

    def get_gt_curvature(self):
        try:
            import math
            current_wp = self.world.get_map().get_waypoint(self.car.get_location())
            next_wp = current_wp.next(20.0)[0]
            v1 = current_wp.transform.get_forward_vector()
            v2 = next_wp.transform.get_forward_vector()
            dot = max(-1.0, min(1.0, v1.x * v2.x + v1.y * v2.y))
            angle = math.acos(dot)
            # Normalize to same scale as perception curvature (0 to ~0.1)
            return angle * 2.0
        except:
            return 0.0

    def is_out(self, center_distance):
        # if self.has_invaded() or self.has_crashed() or abs(center_distance) > 1:  # te has chocado, baby
        too_far = abs(center_distance) > 1
        if self.has_crashed() or too_far:
            if self.mode == "inference" and not self.has_crashed():
                return False
            logger.info(f"Crashed. too_far = {too_far} ")
            try:
                waypoint = self.map.get_waypoint(self.car.get_location(), project_to_road=True)
                loaded_map = self.world.get_map().name.split('/')[-1] if self.world else "Unknown"
                logger.info(
                    f"[SPAWN DIAGNOSTICS] Loaded Map: {loaded_map} | "
                    f"Calculated Distance to Center: {center_distance:.4f}m (Threshold: 1.0m) | "
                    f"Closest Waypoint: Road ID {waypoint.road_id if waypoint else 'N/A'}, "
                    f"Lane ID {waypoint.lane_id if waypoint else 'N/A'}, "
                    f"Lane Width {waypoint.lane_width if waypoint else 0.0:.2f}m | "
                    f"Is Junction: {waypoint.is_junction if waypoint else 'N/A'}"
                )
            except Exception as e:
                logger.info(f"[SPAWN DIAGNOSTICS] Error gathering metrics: {e}")
            self.deviated += 1
            return True

        return False

    def set_spectator_view(self, target_transform=None):
        if getattr(self, "_spectator_initialized", False):
            return
        try:
            if hasattr(self, "world") and self.world is not None and hasattr(self, "car") and self.car is not None:
                spectator = self.world.get_spectator()
                if spectator is not None:
                    # Use provided transform or current vehicle transform
                    tf = target_transform if target_transform is not None else self.car.get_transform()
                    yaw_rad = math.radians(tf.rotation.yaw)
                    # Position spectator 6 meters behind the vehicle and 3 meters elevated, looking slightly down
                    spec_loc = carla.Location(
                        x=tf.location.x - 6.0 * math.cos(yaw_rad),
                        y=tf.location.y - 6.0 * math.sin(yaw_rad),
                        z=tf.location.z + 3.0
                    )
                    spec_rot = carla.Rotation(pitch=-15.0, yaw=tf.rotation.yaw, roll=0.0)
                    spectator.set_transform(carla.Transform(spec_loc, spec_rot))
                    self._spectator_initialized = True
                    logger.info(f"Spectator view positioned at vehicle spawn location: {spec_loc}")
        except Exception as e:
            logger.warning(f"Could not set spectator view: {e}")

    def _compute_init_pose(self):
        waypoints_town = self.world.get_map().generate_waypoints(1.0)
        if getattr(self, "use_eval_pose", False) and getattr(self, "eval_spawn_point", None) is not None:
            location = getTransformFromPoints(self.eval_spawn_point)
            waypoint = self.map.get_waypoint(location.location, project_to_road=True, lane_type=carla.LaneType.Driving)
            if waypoint:
                return carla.Transform(
                    carla.Location(x=location.location.x, y=location.location.y, z=waypoint.transform.location.z + 0.5),
                    carla.Rotation(pitch=0.0, yaw=location.rotation.yaw, roll=0.0),
                )
            return carla.Transform(location.location, carla.Rotation(pitch=0.0, yaw=location.rotation.yaw, roll=0.0))

        elif self.alternate_pose:
            map_name = self.map.name.split('/')[-1]
            if self.spawn_points is not None and map_name in self.spawn_points and len(self.spawn_points[map_name]) > 0:
                points = self.spawn_points[map_name]
                spawn_point = points[np.random.randint(0, len(points))]
                location = getTransformFromPoints(spawn_point)
                waypoint = self.map.get_waypoint(location.location, project_to_road=True,
                                                 lane_type=carla.LaneType.Driving)
                if waypoint:
                    return carla.Transform(
                        carla.Location(x=location.location.x, y=location.location.y,
                                       z=waypoint.transform.location.z + 0.5),
                        location.rotation,
                    )
                return location
            return random.choice(self.world.get_map().get_spawn_points())

        else:
            init_waypoint = waypoints_town[self.waypoints_init]
            return carla.Transform(
                carla.Location(
                    x=init_waypoint.transform.location.x,
                    y=init_waypoint.transform.location.y,
                    z=init_waypoint.transform.location.z,
                ),
                carla.Rotation(
                    pitch=init_waypoint.transform.rotation.pitch,
                    yaw=init_waypoint.transform.rotation.yaw,
                    roll=init_waypoint.transform.rotation.roll,
                ),
            )

    def _teleport_existing_car(self, init_pose):
        # Stop any residual motion and handbrake before teleporting
        self.car.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0, hand_brake=True))
        self.car.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        self.car.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        self.car.set_transform(init_pose)
        self.car.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        self.car.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))

        # Clear stale sensor frames & event histories so old episode data doesn't leak
        self.collision_hist = []
        self.invasion_hist = []
        self.front_camera_1_5.front_camera = None
        self.front_camera_1_5_segmentated.front_camera = None

        self.car.reward = 0
        self.car.error = 0

        # Tick once while handbraked so physics & sensors capture the new pose cleanly, then release handbrake
        if self.sync_mode:
            self.world.tick()
        else:
            self.world.wait_for_tick()
        self.car.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=0.0, hand_brake=False))

    def set_init_pose(self):
        ## ---  Car
        waypoints_town = self.world.get_map().generate_waypoints(1.0)
        # set self driving car
        if getattr(self, "use_eval_pose", False) and getattr(self, "eval_spawn_point", None) is not None:
            self.car, init_pose = self.setup_car_eval_pose(self.eval_spawn_point)
        elif self.alternate_pose:
            self.car, init_pose = self.setup_car_random_pose(self.spawn_points)
        # elif self.waypoints_init is not None:
        #     init_waypoint = waypoints_town[self.waypoints_init]
        #     if self.show_all_points:
        #         self.draw_waypoints(
        #             waypoints_town,
        #             self.waypoints_init,
        #             self.waypoints_target,
        #             self.waypoints_lane_id,
        #             2000,
        #         )
        #     self.car = self.setup_car_fix_pose(init_waypoint)
        #     init_pose = init_waypoint.transform
        else:  # TODO: hacer en el caso que se quiera poner el target con .next()
            init_waypoint = waypoints_town[self.waypoints_init]
            waypoints_lane = init_waypoint.next_until_lane_end(1000)
            waypoints_next = init_waypoint.next(1000)
            logger.info(f"{init_waypoint.transform.location.x = }")
            logger.info(f"{init_waypoint.transform.location.y = }")
            logger.info(f"{init_waypoint.lane_id = }")
            logger.info(f"{init_waypoint.road_id = }")
            logger.info(f"{len(waypoints_lane) = }")
            logger.info(f"{len(waypoints_next) = }")
            w_road = []
            w_lane = []
            for x in waypoints_next:
                w_road.append(x.road_id)
                w_lane.append(x.lane_id)

            counter_lanes = Counter(w_lane)
            counter_road = Counter(w_road)
            logger.info(f"{counter_lanes = }")
            logger.info(f"{counter_road = }")

            self.car, init_pose = self.setup_car_fix_pose(init_waypoint)

        ## --- Sensor collision
        self.setup_col_sensor(self.car)
        self.setup_lane_sensor(self.car)
        # self.add_obstacle_detector(self.car, self.world)

        # Create a camera sensor blueprint
        # camera_bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        # camera_bp.set_attribute("image_size_x", "800")
        # camera_bp.set_attribute("image_size_y", "600")
        # camera_bp.set_attribute("fov", "90")

        cam_transform = self.camera_transform
        cam_options = {
            "image_size_x": str(int(self.camera_width)),
            "image_size_y": str(int(self.camera_height)),
            "fov": str(int(self.camera_fov)),
            "role_name": "alt_camera_manual"
        }

        self.front_camera_1_5 = SensorManager(
            self.world,
            self.display_manager,
            "RGBCamera",
            cam_transform,
            self.car,
            cam_options,
            display_pos=[0, 0],
            save_on_disk=False
        )

        # self.birds_eye_camera = SensorManager(
        #     self.world,
        #     self.display_manager,
        #     "BIRD_VIEW",
        #     carla.Transform(carla.Location(x=0, y=0, z=60), carla.Rotation(pitch=-90)),
        #     self.car,
        #     {},
        #     display_pos=[1, 0],
        #     save_on_disk=False
        # )

        self.front_camera_1_5_segmentated = SensorManager(
            self.world,
            self.display_manager,
            "SemanticCamera",
            cam_transform,
            self.car,
            {
                "image_size_x": str(int(self.camera_width)),
                "image_size_y": str(int(self.camera_height)),
                "fov": str(int(self.camera_fov)),
            },
            display_pos=[0, 1],
            save_on_disk=False
        )

        self.ego_camera = SensorManager(
            self.world,
            self.display_manager,
            "BIRD_VIEW",
            carla.Transform(carla.Location(x=-2, y=0, z=4), carla.Rotation(pitch=-10)),
            self.car,
            {},
            display_pos=[1, 1],
        )

        # self.front_camera_1_5_red_mask = SensorManager(
        #     self.world,
        #     self.display_manager,
        #     "RedMask",
        #     carla.Transform(carla.Location(x=2, z=1.5), carla.Rotation(yaw=+0)),
        #     self.car,
        #     {},
        #     display_pos=[0, 2],
        # )

        return init_pose

    def has_bad_perception(self, detected_points, max_bad_real_states=1):
        states_above_threshold = sum(1 for state_value in detected_points if state_value == 0)

        if states_above_threshold is None:
            states_above_threshold = 0

        if states_above_threshold > max_bad_real_states:  # salimos porque no detecta linea a la derecha
            return True
        return False

    def vary_car_orientation(self):
        """
        Slightly varies the orientation (yaw) of the vehicle.

        Args:
            vehicle: The carla.Vehicle object.
        """

        # Get the current transform (position and rotation) of the vehicle
        transform = self.car.get_transform()
        rotation = transform.rotation

        # Generate a small random yaw offset (e.g., between -5 and 5 degrees)
        yaw_offset = random.uniform(-8.0, 8.0)  # Adjust range as needed

        # and randomly just get the car around 180%
        if random.random() < 0.5:
            yaw_offset += 180.0

        # Create a new rotation with the modified yaw
        new_rotation = carla.Rotation(pitch=rotation.pitch, yaw=rotation.yaw + yaw_offset, roll=rotation.roll)

        # Create a new transform with the modified rotation
        new_transform = carla.Transform(transform.location, new_rotation)

        # Apply the new transform to the vehicle
        self.car.set_transform(new_transform)

    def is_facing_lane_direction(self, threshold_degrees=90):
        car_forward = self.car.get_transform().get_forward_vector()
        waypoint = self.map.get_waypoint(self.car.get_location())
        lane_forward = waypoint.transform.get_forward_vector()

        # Normalize vectors
        def normalize(v):
            mag = math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)
            return carla.Vector3D(v.x / mag, v.y / mag, v.z / mag)

        car_f = normalize(car_forward)
        lane_f = normalize(lane_forward)

        dot = car_f.x * lane_f.x + car_f.y * lane_f.y + car_f.z * lane_f.z

        angle = math.degrees(math.acos(dot))

        return angle < threshold_degrees

    def set_init_speed(self):
        transform = self.car.get_transform()
        forward_vector = transform.get_forward_vector()
        rnd = random.random()
        # self.speed = 30
        # self.speed = 32 if rnd < 0.5 else random.randint(10, 36)
        self.speed = 0 if rnd < 0.5 else 20 \
            if rnd < 0.7 else random.randint(0, 26)
        # if not self.is_facing_lane_direction():
        # self.speed *= -1

        target_velocity = carla.Vector3D(
            x=forward_vector.x * self.speed,
            y=forward_vector.y * self.speed,
            z=0
        )
        self.car.set_target_velocity(target_velocity)

    # def init_world(self):
    #     if isinstance(self.towns, list):
    #         for i in range(len(self.towns)):
    #             world = self.load_world(self.clients[i], self.towns[i])
    #             self.worlds.append(world)
    #         self.world = random.choice(self.worlds)
    #     else:
    #         self.world = self.load_world(self.client, self.towns)
    #         self.worlds.append(self.world)

    def load_world(self, client, town):
        # print(f"\n maps in carla 0.9.13: {client.get_available_maps()}\n")
        # traffic_manager = client.get_trafficmanager(self.config["manager_port"])
        world = client.load_world(town)
        logger.info(f"loading world {town}, {self.algorithm_trained}")
        time.sleep(2.0)  # Needed to the simulator to be ready. TODO May be decrease to 1?
        self.load_world_settings(world)
        logger.info(f"Current World Settings: {world.get_settings()}")
        return world

    def load_any_world(self, town_name=None):
        if town_name is not None:
            town = town_name
            if town in self.towns:
                self.current_town_index = self.towns.index(town)
        else:
            # Round-robin selection
            town = self.towns[self.current_town_index]
            self.current_town_index = (self.current_town_index + 1) % len(self.towns)

        self.world = self.client.load_world(town)
        logger.info(f"loading world {town}, {self.algorithm_trained}")
        time.sleep(2.0)
        self.load_world_settings(self.world)
        # print(f"Current World Settings: {self.world.get_settings()}")
        self.map = self.world.get_map()

    def centers_switched(self, distances):
        """
        It returns true if more than half of coordinates (x or y) differs more than 10 pixels
        """
        if self.last_centers is None or self.step_count < 20:
            return False
        if all(x == 0 for x in distances):
            return False  # Tolerate missing frames

        differents = 0
        for i in range(len(distances)):
            if abs(distances[i] - self.last_centers[i]) > 0.2:
                differents += 1
                if differents > len(distances) // 4:
                    logger.info("centers switched!")
                    # print(f"from {self.last_centers} to {distances}!")
                    return True
        return False

    def reload_worlds(self):
        for client in self.clients:
            client.reload_world()
            world = client.get_world()
            self.load_world_settings(world)

    def load_world_settings(self, world):
        settings = world.get_settings()
        self.forced_freq = self.config.get("async_forced_delta_seconds")
        if self.sync_mode:
            settings.max_substep_delta_time = 0.02
            settings.fixed_delta_seconds = self.config.get("fixed_delta_seconds")
            settings.synchronous_mode = True
            # traffic_manager.set_synchronous_mode(True)
        # else:
        # traffic_manager.set_synchronous_mode(False)
        world.apply_settings(settings)
        # clear_noon = carla.WeatherParameters(
        #     sun_azimuth_angle=0.0,
        #     cloudiness=60.0,  # Clouds scatter light, making shadows softer/weaker
        #     precipitation=0.0,
        #     precipitation_deposits=0.0,
        #     wind_intensity=0.0,
        #     fog_density=0.0,  # Keep it clear for lane detection
        #     wetness=0.0,
        #     sun_altitude_angle=90.0,  # Directly overhead = minimal shadows
        # )
        #
        # world.set_weather(clear_noon)

    def update_from_hot_config(self, config):
        self.debug_waypoints = config.get("debug_waypoints")
        self.enable_gui = config.get("enable_gui")
        if hasattr(self, 'display_manager'):
            self.display_manager.set_headless(not self.enable_gui)

    def miss_detection(self, i, center_image):
        return [int((center_image * 2) - 1)] if self.no_detected[i][0] > center_image else [0]

    TRAINING_ID = os.getpid()  # or generate a UUID if needed
    REWARD_FILE_PATH = f"/tmp/rlstudio_reward_monitor_{TRAINING_ID}.json"

    def update_reward_monitor(self, avg_reward):
        try:
            with open(self.REWARD_FILE_PATH, "w") as f:
                json.dump({"avg_reward": avg_reward, "timestamp": time.time()}, f)
        except Exception as e:
            logger.info(f"Could not write reward monitor file: {e}")

    def _build_episode_diagnostic_summary(self):
        """Build numeric termination code, invasion count, and compact text trace for Stage 3 zoom-in."""
        if len(getattr(self, "collision_hist", [])) > 0:
            other = getattr(self.collision_hist[0], "other_actor", None)
            actor_type = getattr(other, "type_id", "unknown") if other else "unknown"
            term_code = 2
            term_str = f"collision({actor_type})"
        elif getattr(self, "steps_stopped", 0) > 100:
            term_code = 3
            term_str = "stuck"
        elif getattr(self, "deviated", 0) > 0:
            term_code = 1
            term_str = f"off_road(d={self.episode_d_deviation:+.2f})"
        else:
            term_code = 0
            term_str = "completed"

        town = getattr(self, "current_town", "unknown")
        road_id, lane_id, is_junc = "?", "?", "?"
        try:
            if getattr(self, "car", None) is not None and getattr(self, "map", None) is not None:
                wp = self.map.get_waypoint(self.car.get_location(), project_to_road=True)
                if wp:
                    road_id, lane_id, is_junc = wp.road_id, wp.lane_id, wp.is_junction
        except Exception:
            pass

        inv_count = len(getattr(self, "invasion_hist", []))
        trace_str = " -> ".join(getattr(self, "recent_step_trace", []))
        summary_text = (
            f"ep={self.episode} | town={town} | road={road_id}/L{lane_id} | junc={is_junc} | "
            f"term={term_str} | inv={inv_count} | "
            f"dist={self.advanced_meters:.1f}m | tail=[{trace_str}]"
        )
        return term_code, inv_count, summary_text

    def update_tensorboard_stats(self, tensorboard):
        term_code, inv_count, summary_text = self._build_episode_diagnostic_summary()

        tensorboard.update_stats(**{
            "episode/steps": self.step_count,
            "episode/cumulative_reward": self.cumulated_reward,
            "episode/avg_distance_reward": self.episode_d_reward,
            "episode/avg_velocity_reward": self.episode_v_eff_reward,
            "episode/avg_center_distance": self.episode_d_deviation,
            "episode/avg_speed_kmh": self.avg_speed * 3.6,
            "episode/max_speed_kmh": self.max_speed * 3.6,
            "episode/avg_v_goal_kmh": np.mean(self.episodes_v_goal) * 3.6 if self.episodes_v_goal else 0.0,
            "episode/avg_v_goal_diff_kmh": np.mean(
                self.episodes_v_goal_diff) * 3.6 if self.episodes_v_goal_diff else 0.0,
            "episode/avg_steering_magnitude": self.abs_w_no_curves_avg,
            "episode/avg_steering_jerk": self.episode_steer_jerk_avg,
            "episode/distance_advanced_meters": self.advanced_meters,
            "episode/is_crashed": 1 if self.deviated > 0 else 0,
            "episode/termination_code": term_code,
            "episode/lane_invasions_count": inv_count,
        })

        tensorboard.update_text("episode/event_summary", summary_text, index=self.all_steps)

    def show_image(self, name, image):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, 640, 360)
        cv2.imshow(name, image)
        cv2.waitKey(1)  # 1 millisecond

    def initialize_carla(self):
        while self.clients is None:

            try:
                if isinstance(self.ports, list):
                    self.clients = [
                        init_client(self.carla_ip, port)
                        for port in self.ports
                    ]
                else:
                    try:
                        del self.client
                    except:
                        pass

                    gc.collect()

                    self.client = init_client(self.carla_ip, self.ports)
                    self.clients = [self.client]
                self.towns = self.config["town"]

                # Ensure towns is a list to avoid string iteration bugs
                if not isinstance(self.towns, list):
                    self.towns = [self.towns]
                self.current_town_index = 0

                self.worlds = []
                self.world = None
                # self.init_world()
                self.load_any_world()
            except Exception as e:
                logger.info(f"Waiting for CARLA server... after {e}")
                traceback.print_exc()
                time.sleep(5.0)

    def get_stacked_image(self, centers, ll_segment):
        ll_segment_int8 = (ll_segment * 255).astype(np.uint8)

        ll_segment_all = [np.copy(ll_segment_int8), np.copy(ll_segment_int8), np.copy(ll_segment_int8)]

        # Draw the midpoint used as right center lane
        for index, dist in zip(self.x_row, centers):
            add_midpoints(ll_segment_all[0], index, dist)
        # for x, y in centers:
        #     if 0 <= y < ll_segment_all[0].shape[0] and 0 <= x < ll_segment_all[0].shape[1]:
        #         add_midpoints(ll_segment_all[2], x, y)

        # Draw a line for the selected perception points
        # for index in self.x_row:
        #     for i in range(630):
        #         ll_segment_all[0][index][i] = 255

        # Add interpolated lane points to the first channel
        # for pt in centers:
        #     x, y = int(pt[0]), int(pt[1])
        #     add_midpoints(ll_segment_all[2], y, x)
        # for pt in interpolated_right:
        #     x, y = int(pt[0]), int(pt[1])
        #         add_midpoints(ll_segment_all[2], y, x)

        return np.stack(ll_segment_all, axis=-1)

    def reconnect_to_carla(self):
        time.sleep(5.0)
        self.clients = None
        try:
            self.initialize_carla()
        except Exception as e:
            logger.info(f"Waiting for CARLA to become available to reconnect... after {e}")
            traceback.print_exc()
            self.reconnect_to_carla()

    def update_all_tensorboard_stats(self):
        import numpy as np

        # Log the split metrics
        avg_straight = np.mean(self.episodes_center_dist_straight) if self.episodes_center_dist_straight else 0.0
        avg_curve = np.mean(self.episodes_center_dist_curve) if self.episodes_center_dist_curve else 0.0

        if hasattr(self.tensorboard, 'update_stats_same_step'):
            self.tensorboard.update_stats_same_step(**{
                "episode/avg_error_straights": avg_straight,
                "episode/avg_error_curves": avg_curve,
                "episode/successful_curves": self.episode_successful_curves,
                "episode/failed_curves": self.episode_failed_curves
            })

        self.update_tensorboard_stats(self.tensorboard)
        # if self.spawn_points is None:
        #     return
        # if self.start_location_tag not in self.tensorboard_location_writers:
        #     self.tensorboard_location_writers[self.start_location_tag] = ModifiedTensorBoard(
        #         log_dir=f"{self.tensorboard_logs_dir}/{self.start_location_tag}"
        #     )
        # self.update_tensorboard_stats(self.tensorboard_location_writers[self.start_location_tag])
        # self.tensorboard.update_fps(self.step_fps)

    def has_bad_perception(self, distances_error, threshold=0.3, min_conf_states=5):
        done = False
        states_above_threshold = sum(1 for state_value in distances_error if state_value > threshold)

        if states_above_threshold is None:
            states_above_threshold = 0

        if (states_above_threshold > len(
                distances_error) - min_conf_states):  # salimos porque no detecta linea a la derecha
            done = True
        return done, states_above_threshold

    def _filter_and_merge_lines(self, lines, angle_threshold=20):
        if lines is None:
            return []

        merged_lines = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
            if abs(angle) < angle_threshold:
                continue

            found = False
            for i, merged_line in enumerate(merged_lines):
                m_x1, m_y1, m_x2, m_y2 = merged_line[0]
                m_angle = np.arctan2(m_y2 - m_y1, m_x2 - m_x1) * 180 / np.pi
                angle_diff = abs(m_angle - angle)
                dist = np.mean([np.abs(x1 - m_x1), np.abs(y1 - m_y1), np.abs(x2 - m_x2), np.abs(y2 - m_y2)])

                if angle_diff < 10 and dist < 50:
                    merged_lines[i] = [[(m_x1 + x1) // 2, (m_y1 + y1) // 2, (m_x2 + x2) // 2, (m_y2 + y2) // 2]]
                    found = True
                    break

            if not found:
                merged_lines.append(line)

        return merged_lines

    def detect_yolop_v1(self, raw_image):
        # Standard resize to the native resolution YOLOPv2 expects
        # Ensure this matches the 640x384 or 640x640 your model was trained on
        raw_image = cv2.resize(raw_image, (640, 384))

        img = self.transform(raw_image).to(self.device)
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # Inference
        outputs = self.yolop_model(img)

        # DEBUG: Uncomment this once to see the shapes in your console
        # for i, out in enumerate(outputs): print(f"Index {i} shape: {out.shape}")

        # For YOLOPv2 JIT, the lane line is usually at index 2 or 1
        # We select the lane head and apply softmax for better quality
        ll_seg_out = outputs[2]

        # QUALITY UPGRADE: Interpolate back to original resolution first
        # This prevents the "blocky" look in the raw window
        ll_seg_mask = torch.nn.functional.interpolate(
            ll_seg_out,
            size=(raw_image.shape[0], raw_image.shape[1]),
            mode='bilinear',
            align_corners=False
        )

        # Apply sigmoid to convert logits to probabilities
        probs = torch.sigmoid(ll_seg_mask)

        # Squeeze and convert to numpy for OpenCV operations
        probs_np = probs.squeeze().cpu().numpy()

        # --- Advanced Post-Processing ---
        # 1. Bilateral Filter: Smooth while preserving edges
        # blurred = cv2.bilateralFilter((probs_np * 255).astype(np.uint8), 9, 75, 75)

        # 2. Otsu's Thresholding: Find the optimal threshold to create a binary mask
        _, binary_mask = cv2.threshold(
            (probs_np * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # 3. Morphological Closing: Fill gaps in the detected lines
        kernel = np.ones((5, 5), np.uint8)
        cleaned_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

        return cleaned_mask

    def extract_masks_from_semantic_image(self, semantic_image):
        """
        Extracts binary lane markings mask and drivable road mask from the CARLA
        semantic segmentation camera image.
        Supports:
          1. CityScapesPalette RGB image:
             - Lane markings: RGB (157, 234, 50)
             - Road / Drivable: RGB (128, 64, 128)
          2. Raw CARLA semantic tag IDs (Tag 6 = Lane markings, Tag 7 = Road).
        Returns:
          ll_segment (uint8, 0 or 255), da_seg (uint8, 0 or 255)
        """
        if semantic_image is None:
            return None, None

        h, w = semantic_image.shape[:2]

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

    def detect_lines_openpilot(self, raw_image):
        """
        Perception mode using comma.ai Openpilot (supercombo.onnx).
        Predicts 3D ego-path waypoints directly from consecutive RGB frames and
        projects them into 2D camera space using the environment's IPM homography.
        """
        self.used_drivable_fallback = 0
        if raw_image is None:
            return np.zeros((720, 1280), dtype=np.uint8), 1.0, [], None, None, None, None, None, None, None, None

        res = detect_lanes_openpilot_agent(
            raw_image,
            source_fov_deg=self.camera_fov
        )
        (ll_segment, distance_to_center, center_lanes, _, _, _,
         paths_image_rgb, _, _, _, _, self.used_drivable_fallback, da_seg, bev_debug_img) = res[:14]

        if center_lanes is not None and len(center_lanes) > 0:
            self.last_detected_point = center_lanes[-1]

        self.masked_ll_segment = ll_segment.copy()

        paths_image_bgr = cv2.cvtColor(paths_image_rgb, cv2.COLOR_RGB2BGR) if paths_image_rgb is not None else None
        if self.enable_gui:
            if paths_image_bgr is not None:
                mode_text = "MODE: OPENPILOT SUPERCOMBO"
                (tw, th), _ = cv2.getTextSize(mode_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(paths_image_bgr, (15, 15), (25 + tw, 35 + th), (0, 0, 0), -1)
                cv2.putText(paths_image_bgr, mode_text, (20, 25 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                self.show_image('overlayed_image', paths_image_bgr)

        return (
            ll_segment,
            distance_to_center,
            center_lanes,
            paths_image_bgr,
            paths_image_bgr,
            None,
            None,
            None,
            None,
            None,
            da_seg
        )

    def get_stable_lane_lines(self, segment_length: int = 80,
                              opposite: bool = False,
                              exclude_junctions: bool = False,
                              only_turns: bool = False):
        """
        Returns a stable rolling lane polyline from CARLA waypoints.
        """
        if self.lane_points is None or self.step_count < 30:
            wp = self.map.get_waypoint(
                self.car.get_transform().location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            center, left_b, right_b, last_wp = create_lane_lines(
                wp, opposite=opposite,
                exclude_junctions=exclude_junctions,
                only_turns=only_turns)

            self.lane_points = {
                "center": center.tolist(),
                "last_wp": last_wp
            }

        while len(self.lane_points["center"]) < 90:
            last_wp = self.lane_points["last_wp"]
            next_wps = last_wp.previous(1.0) if opposite else last_wp.next(1.0)
            if not next_wps:
                break

            new_wp = next_wps[0]
            self.lane_points["last_wp"] = new_wp
            center_np = carla_vec_to_np_array(new_wp.transform.location)
            self.lane_points["center"].append(center_np.tolist())

        center_arr = np.asarray(self.lane_points["center"])
        return center_arr, self.lane_points["last_wp"]

    def detect_lines_carla_perfect_center(self, raw_image, num_points=None):
        """
        Ground-truth lane center detection using CARLA map waypoints projected into camera space.
        """
        num_points = num_points or self.num_points
        self.used_drivable_fallback = 0

        mode = str(getattr(self, "detection_mode", "yolop_v1_clean_optimized")).lower()
        use_yolop_like = mode == "carla_perfect_like_yolop"
        h, w = self.camera_height, self.camera_width
        ll_segment = np.zeros((h, w), dtype=np.uint8) if raw_image is None else cv2.cvtColor(cv2.resize(raw_image, (w, h)), cv2.COLOR_BGR2GRAY)
        trafo_matrix_global_to_camera = get_matrix_global(self.car, self.trafo_matrix_vehicle_to_cam)
        k_mat = get_intrinsic_matrix(self.camera_fov, w, h)
        interp_start_y = h

        _, center_distance, alignment = self.get_lane_position(self.car, self.map)
        opposite = alignment < 0.5

        center_list, _ = self.get_stable_lane_lines(opposite=opposite)

        if center_list is None or len(center_list) < 2:
            interpolated_center = np.full((num_points, 2), NO_DETECTED, dtype=np.float32)
        else:
            projected_center = project_polyline(
                center_list, trafo_matrix_global_to_camera, k_mat, image_shape=(h, w)
            ).astype(np.int32)

            mask = np.array([0 <= pt[0] < w and 0 <= pt[1] < h for pt in projected_center])

            if np.sum(mask) < 2:
                interpolated_center = np.full((num_points, 2), NO_DETECTED, dtype=np.float32)
            else:
                visible_center = projected_center[mask]
                first_true_index = int(np.argmax(mask))
                self.lane_points["center"] = self.lane_points["center"][first_true_index:]
                if use_yolop_like:
                    try:
                        from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import (
                            run_yolop_inference,
                            detect_yolop_lines,
                        )
                        if raw_image is not None:
                            _, ll_seg_out, _, metadata = run_yolop_inference(raw_image)
                            ll_seg_mask = detect_yolop_lines(raw_image, False, ll_seg_out, metadata)
                            y_indices = np.where(ll_seg_mask > 0)[0]
                            if len(y_indices) > 2:
                                y_min = max(int(h * 0.40), int(y_indices.min()))
                            else:
                                y_min = int(h * 0.40)
                        else:
                            y_min = int(h * 0.40)
                    except Exception as e:
                        logger.warning(f"Failed to extract YOLOP active range: {e}")
                        y_min = int(h * 0.40)

                    valid_mask = (
                        (visible_center[:, 0] > 0)
                        & (visible_center[:, 0] < w)
                        & (visible_center[:, 1] > 0)
                        & (visible_center[:, 1] < h)
                    )
                    valid_pts = visible_center[valid_mask]
                    if len(valid_pts) > 1:
                        sorted_indices = np.argsort(valid_pts[:, 1])
                        sorted_ys = valid_pts[sorted_indices, 1].astype(np.float32)
                        sorted_xs = valid_pts[sorted_indices, 0].astype(np.float32)

                        if sorted_ys[-1] < h:
                            dy_bot = sorted_ys[-1] - sorted_ys[-2]
                            slope_bot = (sorted_xs[-1] - sorted_xs[-2]) / dy_bot if dy_bot != 0 else 0.0
                            extrap_x_bot = sorted_xs[-1] + slope_bot * (float(h) - sorted_ys[-1])
                            sorted_ys = np.append(sorted_ys, float(h))
                            sorted_xs = np.append(sorted_xs, extrap_x_bot)

                        effective_y_min = max(float(y_min), float(sorted_ys[0]))
                        target_ys = np.linspace(effective_y_min, float(h), num_points, dtype=np.float32)
                        interp_xs = np.interp(target_ys, sorted_ys, sorted_xs)
                        interpolated_center = np.column_stack((interp_xs, target_ys)).astype(np.float32)
                    else:
                        interpolated_center = interpolate_lane_points(visible_center, num_points, start_y=interp_start_y)
                else:
                    interpolated_center = interpolate_lane_points(visible_center, num_points, start_y=interp_start_y)

            if self.lane_points is not None and len(self.lane_points["center"]) < 30:
                self.lane_points = None

        if interpolated_center is not None and len(interpolated_center) > 0:
            self.last_detected_point = interpolated_center[-1]

        self.masked_ll_segment = ll_segment.copy()

        paths_image = None
        if self.enable_gui and raw_image is not None:
            paths_image = np.ascontiguousarray(raw_image.copy(), dtype=np.uint8)
            circle_color = (0, 255, 255) if use_yolop_like else (255, 0, 255)
            for pt in interpolated_center:
                if pt[0] != NO_DETECTED:
                    cv2.circle(paths_image, (int(pt[0]), int(pt[1])), 5, circle_color, -1)
            mode_text = "MODE: CARLA PERFECT LIKE YOLOP (GT)" if use_yolop_like else "MODE: CARLA PERFECT CENTER (GT)"
            (tw, th), _ = cv2.getTextSize(mode_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(paths_image, (15, 15), (25 + tw, 35 + th), (0, 0, 0), -1)
            cv2.putText(paths_image, mode_text, (20, 25 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            self.show_image('overlayed_image', paths_image)

        return (
            np.zeros((h, w), dtype=np.uint8),
            float(center_distance),
            interpolated_center,
            paths_image,
            paths_image,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    def detect_lines(self, raw_image, prev_left_contour=None, prev_right_contour=None, perception_model='yolop',
                     force_drivable_fallback=False):
        # Dynamically set camera parameters for precise geometry and lane reconstruction
        from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import (
            set_camera_config, CameraConfig,
            detect_lanes_yolop_clean_optimized_agent,
            detect_lanes_yolop_bev_agent,
            init_ipm_for_fov,
        )

        # Now using wider FOV, camera configuration should reflect it.
        # It's currently mapped as 140 FOV in the initialization.
        if self.front_camera_1_5.sensor_options.get("fov") in ["110", "140"]:
            set_camera_config(CameraConfig.NEW_CAM)
        else:
            set_camera_config(CameraConfig.OLD_CAM)

        mode = str(getattr(self, "detection_mode", "yolop_v1_clean_optimized")).lower()
        self.used_drivable_fallback = 0
        da_seg = None

        if mode == "yolop_bev":
            cam_h, cam_w = raw_image.shape[:2]
            cam_fov = float(self.front_camera_1_5.sensor_options.get("fov", self.camera_fov))
            init_ipm_for_fov(
                fov_deg=cam_fov,
                pitch_deg=self.camera_pitch,
                cam_z=self.camera_z,
                cam_x=self.camera_x,
                W=float(cam_w),
                H=float(cam_h),
            )
            with torch.no_grad():
                res = detect_lanes_yolop_bev_agent(
                    raw_image,
                    reference_point=self.last_detected_point,
                    prev_left_contour=prev_left_contour,
                    prev_right_contour=prev_right_contour,
                    capture_broken_imgs=self.capture_broken_imgs,
                    force_drivable_fallback=force_drivable_fallback
                )
                # Slice the first 13 elements to safely ignore any extra debug returns (index 13, 14, etc.)
                (ll_segment, distance_to_center, center_lanes, _,
                 raw_detection_image, extended_image, paths_image, points_for_extension, candidates_viz_from_tracker,
                 self.used_drivable_fallback, da_seg, _, _) = res[:13]
                best_left_raw, best_right_raw = None, None
                self.used_drivable_fallback = int(bool(self.used_drivable_fallback))
        else:
            with torch.no_grad():
                res = detect_lanes_yolop_clean_optimized_agent(
                    raw_image,
                    reference_point=self.last_detected_point,
                    prev_left_contour=prev_left_contour,
                    prev_right_contour=prev_right_contour,
                    capture_broken_imgs=self.capture_broken_imgs,
                    force_drivable_fallback=force_drivable_fallback,
                    center_is_current=self.center_is_current
                )
                (ll_segment, distance_to_center, center_lanes, _,
                 raw_detection_image, extended_image, paths_image, points_for_extension, candidates_viz_from_tracker,
                 best_left_raw, best_right_raw, self.used_drivable_fallback, da_seg) = res[:13]
                self.used_drivable_fallback = int(bool(np.any(self.used_drivable_fallback)))

        if center_lanes is not None and len(center_lanes) > 0:
            self.last_detected_point = center_lanes[-1]

        self.masked_ll_segment = ll_segment.copy()

        if self.enable_gui:
            if paths_image is not None:
                if bool(np.any(getattr(self, 'used_drivable_fallback', 0))):
                    mode_text = "MODE: FALLBACK TO DRIVABLE AREA"
                else:
                    num_lines = sum([1 for l in [best_left_raw, best_right_raw] if l is not None and len(l) > 0])
                    mode_text = f"MODE: {num_lines}-LINE(S) PRIORITY"

                # Draw a background box for readability
                paths_image = np.ascontiguousarray(paths_image, dtype=np.uint8)
                (tw, th), _ = cv2.getTextSize(mode_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(paths_image, (15, 15), (25 + tw, 35 + th), (0, 0, 0), -1)
                cv2.putText(paths_image, mode_text, (20, 25 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                self.show_image('overlayed_image', paths_image)
            else:
                overlay_image = raw_image.copy()
                if raw_detection_image is not None:
                    if len(raw_detection_image.shape) == 3:
                        mask = raw_detection_image[:, :, 0] > 128
                    else:
                        mask = raw_detection_image > 128

                    if np.any(mask):
                        h, w = overlay_image.shape[:2]
                        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                        overlay_image[mask] = [0, 255, 255]

                if center_lanes is not None:
                    for point in center_lanes:
                        cv2.circle(overlay_image, (int(point[0]), int(point[1])), 5, (255, 0, 255), -1)

                self.show_image('overlayed_image', overlay_image)

            if raw_detection_image is not None:
                self.show_image('raw_detection', raw_detection_image)

            # Optional: Render the extra 2D camera drivable area if returned
            if len(res) >= 15 and res[14] is not None:
                self.show_image('drivable_area_2d', res[14])

            from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import get_last_bev_debug_image
            bev_image = get_last_bev_debug_image()
            if bev_image is not None:
                self.show_image('bev_projection', bev_image)

        return ll_segment, distance_to_center, center_lanes, paths_image, candidates_viz_from_tracker, None, None, None, best_left_raw, best_right_raw, da_seg

    def monitor_center_distance(self, action, center_distance):
        if center_distance < 0.05:
            # Step 1: Increase step count first
            self.step_count_no_curves += 1
            # --- Throttle action stats using Welford's algorithm ---
            delta = action[0] - self.throttle_action_avg_no_curves
            self.throttle_action_avg_no_curves += delta / self.step_count_no_curves
            delta2 = action[0] - self.throttle_action_avg_no_curves
            self.throttle_action_variance_no_curves += delta * delta2
            if self.step_count_no_curves > 1:
                self.throttle_action_std_dev_no_curves = (
                                                                 self.throttle_action_variance_no_curves / (
                                                                 self.step_count_no_curves - 1)
                                                         ) ** 0.5
            else:
                self.throttle_action_std_dev_no_curves = 0.0  # Not enough data yet
            # --- Absolute angular velocity (action[1]) average ---
            self.abs_w_no_curves_avg += (
                                                abs(action[1]) - self.abs_w_no_curves_avg
                                        ) / self.step_count_no_curves

        else:
            self.curves_states += 1
            # Step 1: Increase step count first
            self.step_count_curves += 1
            delta = action[0] - self.throttle_action_avg_curves
            self.throttle_action_avg_curves += delta / self.step_count_curves
            delta2 = action[0] - self.throttle_action_avg_curves
            self.throttle_action_variance_curves += delta * delta2
            if self.step_count_curves > 1:
                self.throttle_action_std_dev_curves = (self.throttle_action_variance_curves / (
                        self.step_count_curves - 1)) ** 0.5
            else:
                self.throttle_action_std_dev_curves = 0.0  # Not enough data yet


def init_client(ip, port):
    client = carla.Client(
        ip,
        port,
    )
    client.set_timeout(20.0)
    return client


def get_car_location_tag(transform):
    location = transform.location
    rotation = transform.rotation
    x, y, z = location.x, location.y, location.z
    pitch, roll, yaw = rotation.pitch, rotation.roll, rotation.yaw
    return f"x{int(x)}_y{int(y)}_z{int(z)}_p{int(pitch)}_r{int(roll)}_y{int(yaw)}";


def carla_vec_to_np_array(vec):
    """
    Converts a CARLA Location or Vector3D into a NumPy array [x, y, z].
    """
    return np.array([vec.x, vec.y, vec.z])

