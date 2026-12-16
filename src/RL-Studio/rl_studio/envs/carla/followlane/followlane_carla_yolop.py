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
from rl_studio.envs.carla.followlane.speed_planning import calculate_v_goal, calculate_v_goal_0707, calculate_v_goal_gt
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

from PIL import Image, ImageTk, ImageDraw

# --- Top of file ---
from rl_studio.envs.carla.utils.logger import logger
import rl_studio.envs.carla.utils.perceptions_benchmark_automatic_yolop as pba
from rl_studio.envs.carla.utils.perceptions_benchmark_automatic_yolop import (
    CameraConfig,
    detect_lanes_yolop_clean_agent,
    detect_lanes_yolop_clean_optimized_agent,
    detect_lanes_yolop_drivable_agent,
    detect_lanes_yolop_hybrid_agent,
    detect_lanes_yolop_raw_agent,
    detect_yolop_lines,
    run_yolop_inference,
    set_camera_config,
)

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

    if dy == 0:
        slope = 0
    else:
        slope = dx / dy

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

        # 2. Measure & Update ONLY the valid points
        innovation = z - x_pred
        new_x[update_mask] = x_pred[update_mask] + self.alpha * innovation[update_mask]

        self.x = new_x

        # Only update velocity (momentum) for the good points if the measurement is high-confidence overall
        if update_velocity:
            self.v[update_mask] = self.v[update_mask] + self.beta * innovation[update_mask]

        # For the bad points (predicted), dampen their velocity so they don't drift forever
        self.v[~update_mask] = self.v[~update_mask] * 0.5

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
        self.random_speeds = config.get("random_speeds", True)
        self.random_direction = config.get("random_direction", True)

        self.algorithm_trained = config.get("algorithm_trained", "unknown")

        self.start = time.time()

        self.last_lane_id = None
        self.prev_action = [0, 0]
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
        self.ema_left_contour = None
        self.ema_right_contour = None
        self.LANE_JUMP_THRESHOLD = 0.15  # Normalized distance threshold for lane center jump detection
        self.capture_broken_imgs = config.get("capture_broken_imgs", False)
        self.save_every_n_steps = config.get("save_every_n_steps", 0)
        self.last_raw_image = None
        self.perception_model = config.get("perception_model", "yolop")
        self.mode = config.get("mode", "training")
        self.v_goal_planner = config.get("v_goal_planner", "default")
        self.reward_mode = config.get("reward_mode", "default")
        self.show_telemetry = config.get("show_telemetry", False)

        self.update_from_hot_config(config)

        self.actions = config.get("actions")
        self.stage = config.get("stage")

        self.lane_points = None

        self.use_curves_state = config.get("use_curves_state")

        self.failures = 0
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
        self.detection_mode = config.get("detection_mode")
        self.device = select_device(config.get("device", ""))
        self.fixed_delta_seconds = config.get("fixed_delta_seconds")
        self.appended_states = config.get("appended_states", 0)

        if self.detection_mode == 'yolop':
            logger.info("YOLOP v1 is deprecated. Please use yolop_v1.")
            self.detection_mode = 'yolop_v1'

        self.use_aligned_camera_geometry = True  # Set to False to instantly roll back to the old mismatched geometry

        if self.use_aligned_camera_geometry:
            # Aligned exactly with the actual front_camera_1_5 sensor's physical transform (x=1.5, y=0.0, z=2.5, pitch=-15.0)
            self.camera_transform = carla.Transform(
                carla.Location(x=0.3, y=0.0, z=2.5),
                carla.Rotation(pitch=-1.0, yaw=0.0, roll=0.0)
            )
        else:
            # Old mismatched camera geometry (x=-2, y=0, z=3, pitch=-3)
            self.camera_transform = carla.Transform(
                carla.Location(x=-2, y=0, z=3),
                carla.Rotation(pitch=-3, yaw=0, roll=0.0)
            )

        # Translation matrix, convert vehicle reference system to camera reference system

        self.trafo_matrix_vehicle_to_cam = np.array(
            self.camera_transform.get_inverse_matrix()
        )
        self.k = None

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

        self.num_points = self.appended_states
        num_states = self.num_points * 2
        # num_states = 0
        # num_states = 0
        # num_states += len(self.x_row) if self.x_row is not None else 0
        # num_states += len(self.projected_x) if self.projected_x is not None else 0
        num_states += 5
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

    def normalize_centers(self, centers):
        centers = np.array(centers)

        # Get actual camera dimensions for accurate normalization
        cam_h = self.front_camera_1_5.height
        cam_w = self.front_camera_1_5.width

        if len(centers) == 0:
            x_centers = np.full(self.num_points, self.NON_DETECTED, dtype=float)
            y_centers = np.full(self.num_points, self.NON_DETECTED, dtype=float)
        else:
            x_centers = centers[:, 0].astype(float)
            y_centers = centers[:, 1].astype(float)

        # Protect NON_DETECTED (-1) and pure 0 flags from being mathematically normalized
        # so the RL agent can still recognize them as distinct failure states.
        x_mask = (x_centers != self.NON_DETECTED) & (x_centers != 0)
        y_mask = (y_centers != self.NON_DETECTED) & (y_centers != 0)

        x_centers_normalized = x_centers.copy()
        x_centers_normalized[x_mask] = x_centers_normalized[x_mask] / cam_w

        y_centers_normalized = y_centers.copy()
        y_centers_normalized[y_mask] = y_centers_normalized[y_mask] / cam_h

        x_centers_normalized = x_centers_normalized.tolist()
        y_centers_normalized = y_centers_normalized.tolist()

        states = x_centers_normalized + y_centers_normalized  # Returns a list
        return states, x_centers_normalized, y_centers_normalized

    def calculate_v_goal(self, cumulative_angle, center_distance, deviated_points, current_v, ll_segment=None,
                         da_seg=None):
        # Dynamically choose speed planner based on self.v_goal_planner configuration setting
        planner_type = str(self.v_goal_planner).lower()
        if planner_type in ("conservative", "0508_extreme_conservative", "extreme_conservative"):
            from rl_studio.envs.carla.followlane.speed_planning import calculate_v_goal_extreme_conservative
            return calculate_v_goal_extreme_conservative(cumulative_angle, center_distance, deviated_points, current_v,
                                                         ll_segment, da_seg,
                                                         show_telemetry=getattr(self, "show_telemetry", False))
        else:
            return calculate_v_goal(cumulative_angle, center_distance, deviated_points, current_v)

        # if self.step_count % 20 == 0:
        #     print(f"--- Hybrid V_GOAL Monitor ---")
        #     print(f"Curvature Penalty: {curvature_penalty:.2f} (Angle: {cumulative_angle:.2f})")
        #     print(f"Deviation Penalty: {deviation_penalty:.2f} (Points: {deviated_points})")
        #     print(f"Distance Penalty:  {dist_penalty:.2f} (Dist: {center_distance:.2f})")
        #     print(f"Final V_GOAL:      {v_goal:.2f}")
        return v_goal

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
        self.display_manager.destroy()
        self.destroy_all_actors()

    def doReset(self):
        # --- DYNAMIC LIGHTING / WEATHER ---
        import random
        import carla
        weather_presets = [
            carla.WeatherParameters.ClearNoon,
            carla.WeatherParameters.CloudyNoon,
            carla.WeatherParameters.ClearSunset,
            carla.WeatherParameters.CloudySunset
        ]
        try:
            self.world.set_weather(random.choice(weather_presets))
        except:
            pass

        ep_time = time.time() - self.start
        # logger.info("Step time: %f", ep_time / self.step_count)
        if self.tensorboard is not None:
            self.calculate_and_report_episode_stats()

        self.close()

        # Tick the world in synchronous mode to let actor destructions propagate on the CARLA server,
        # preventing "ghost collisions" when spawning a new vehicle at the same coordinates on reset.
        if self.sync_mode and self.world is not None:
            try:
                for _ in range(2):
                    self.world.tick()
            except Exception:
                pass

        # Ensure we are on the correct map/town!
        # This is CRITICAL during evaluation, where towns are switched dynamically in a loop.
        try:
            current_map_name = self.world.get_map().name.split('/')[-1]
        except Exception:
            current_map_name = ""

        target_town = self.towns[self.current_town_index % len(self.towns)]
        world_needs_loading = (current_map_name != target_town) or (self.episode % 15 == 0)

        if world_needs_loading:  # Restored reload interval back to 15 as requested, but also force loading if town changes
            gc.collect()
            # self.reload_worlds()
            self.load_any_world()
            # print(psutil.Process(os.getpid()).memory_info().rss / 1e6, "MB")
            # print(self.world.get_actors().filter("*"))
            # print("Thread count:", threading.active_count())

        # Ensure we have a valid current_town name and resolve estimated_steps dynamically
        try:
            self.current_town = self.world.get_map().name.split('/')[-1]
        except Exception:
            self.current_town = target_town

        town_key = self.current_town
        if town_key.endswith('_Opt'):
            town_key = town_key.replace('_Opt', '')

        config_val = self.estimated_steps_config
        if isinstance(config_val, dict):
            self.estimated_steps = config_val.get(self.current_town)
            if self.estimated_steps is None:
                self.estimated_steps = config_val.get(town_key)
            if self.estimated_steps is None:
                lower_keys = {k.lower(): v for k, v in config_val.items()}
                self.estimated_steps = lower_keys.get(self.current_town.lower())
                if self.estimated_steps is None:
                    self.estimated_steps = lower_keys.get(town_key.lower())
            if self.estimated_steps is None:
                self.estimated_steps = list(config_val.values())[0] if config_val else 200
        elif isinstance(config_val, list):
            try:
                town_idx = -1
                for i, t in enumerate(self.towns):
                    if t == self.current_town or t.replace('_Opt', '') == town_key:
                        town_idx = i
                        break
                if town_idx != -1 and town_idx < len(config_val):
                    self.estimated_steps = config_val[town_idx]
                else:
                    self.estimated_steps = config_val[-1] if config_val else 200
            except Exception:
                self.estimated_steps = config_val[0] if config_val else 200
        else:
            self.estimated_steps = config_val if config_val is not None else 200

        if self.episode % 10 == 0:
            hot_config = config_loader.load_hot_config()
            self.update_from_hot_config(hot_config)

        if self.stage == "w":
            self.fixed_random_throttle = np.random.uniform(0.4, 0.8)

        self.episode += 1
        self.deviated = 0

        self.v_goal_buffer = deque(maxlen=3)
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

        # if self.episode % 20 == 0:
        #     self.tensorboard.save_location_stats(self.location_stats)

        self.steps_stopped = 0
        self.collision_hist = []
        self.invasion_hist = []
        self.actor_list = []
        self.previous_time = 0

        try:
            init_pose = self.set_init_pose()
        except Exception as e:
            spawn_coords = getattr(self, "eval_spawn_point", "standard random")
            logger.warning(
                f"Could not initialize actor pose due to an error. Tried Spawning At: {spawn_coords}. Retrying reset. Details: {e}")
            return self.doReset()

        if self.sync_mode:
            self.world.tick()
        else:
            self.world.wait_for_tick()
        time.sleep(0.5)

        self.car.v_component = 0
        self.car.d_reward = 0
        self.car.v_eff_reward = 0
        self.car.v_punish = 0
        self.car.zig_zag_punish = 0
        self.car.v_goal = 0

        if self.random_direction and not self.compensated_inits:
            self.vary_car_orientation()  # Call the orientation variation method

        if self.random_speeds:
            time.sleep(1)
            self.set_init_speed()  # It is done in step 5 now!
        else:
            self.speed = 0

        self.start_location_tag = get_car_location_tag(init_pose)

        self.car.apply_control(carla.VehicleControl(steer=0.0))

        # AutoCarlaUtils.show_image("image", self.front_camera_1_5.front_camera, 1)
        # AutoCarlaUtils.show_image("bird_view", self.birds_eye_camera.front_camera, 1)

        # raw_image = self.front_camera_1_5.front_camera
        # segmentated_image = self.front_camera_1_5_segmentated.front_camera
        # segmentated_raw_data = self.front_camera_1_5_segmentated.raw_data

        raw_image = self.extract_image_from_sensor(self.front_camera_1_5.front_camera)
        while raw_image is None:
            if self.sync_mode:
                self.world.tick()
            else:
                self.world.wait_for_tick()
            time.sleep(0.1)
            raw_image = self.extract_image_from_sensor(self.front_camera_1_5.front_camera)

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
        # Exclude the 4 lowest points (closest to the hood) to prevent premature braking
        deviated_points = np.sum(np.abs(x_normalized[:-4] - 0.5) > 0.1)

        v_goal = self.calculate_v_goal(mean_curvature,
                                       distance_to_center,
                                       deviated_points,
                                       self.speed,
                                       ll_segment,
                                       da_seg)

        states.append(0)
        states.append(0)
        states.append(0)
        # states.append(0)
        # states.append(0)
        states.append(0)
        if self.normalize:
            states.append(v_goal / 25)
        else:
            states.append(v_goal)
        # states.append(0)
        # states.append(0)
        # if self.use_curves_state:
        #     states.append(curve)
        states.append(self.used_drivable_fallback)
        state_size = len(states)

        self.cumulated_reward = 0
        self.step_count = 1
        self.lane_kf = SimpleLaneKF(self.num_points)
        self.step_count_curves = 1
        self.step_count_no_curves = 1
        self.episodes_speed = []
        self.episodes_v_goal_diff = []
        self.episode_d_deviation = 0
        self.prev_action = [0, 0]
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
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if hasattr(self, 'action_space') and self.action_space is not None:
                self.action_space.seed(seed)
            if hasattr(self, 'observation_space') and self.observation_space is not None:
                self.observation_space.seed(seed)
        try:
            return self.doReset()
        except Exception as e:
            logger.info(f"Waiting for CARLA to become available to reset... after {e}")
            traceback.print_exc()
            self.reconnect_to_carla()
            return self.reset(seed=seed, options=options)

    def calculate_and_report_episode_stats(self):
        if len(self.episodes_speed) == 0:
            return
        episode_time = self.step_count * self.fixed_delta_seconds
        self.avg_speed = np.mean(self.episodes_speed)
        self.max_speed = np.max(self.episodes_speed)
        # cum_d_reward = np.sum(self.episodes_d_reward)
        # max_reward = np.max(self.episodes_reward)
        # steering_std_dev = np.std(self.episodes_steer)
        self.advanced_meters = self.avg_speed * episode_time
        if self.curves_states > 5:
            self.throttle_action_difference = self.throttle_action_avg_no_curves - self.throttle_action_avg_curves
        else:
            self.throttle_action_difference = None
            self.throttle_action_avg_curves = None
            self.throttle_action_std_dev_curves = None
            self.throttle_action_variance_curves = None
        # completed = 1 if self.step_count >= self.env_params.estimated_steps else 0
        self.update_all_tensorboard_stats()
        self.update_reward_monitor(self.cumulated_reward)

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

    def add_lidar_to_vehicle(self, world, vehicle, lidar_range=50.0, channels=32, rotation_frequency=10.0,
                             points_per_second=56000):
        # Get the Lidar blueprint
        blueprint_library = world.get_blueprint_library()
        lidar_bp = blueprint_library.find('sensor.lidar.ray_cast')

        # Configure the Lidar settings
        lidar_bp.set_attribute('range', '100')  # Maximum range in meters
        # lidar_bp.set_attribute('channels', str(channels))  # Number of vertical channels
        # lidar_bp.set_attribute('rotation_frequency', str(rotation_frequency))  # Rotations per second
        # lidar_bp.set_attribute('points_per_second', str(points_per_second))  # Points per second
        lidar_bp.set_attribute('upper_fov', '5')  # Top angle of vertical FOV (fixed direction)
        lidar_bp.set_attribute('lower_fov', '1')  # Bottom angle of vertical FOV (fixed direction)
        lidar_bp.set_attribute('horizontal_fov', '0')  # Single horizontal line
        lidar_bp.set_attribute('channels', '30')  # Single vertical line
        lidar_bp.set_attribute('channels', '20')  # Single vertical line
        lidar_bp.set_attribute('rotation_frequency', '20')  # Keep as is for 10 Hz
        lidar_bp.set_attribute('points_per_second', '5000')  # Fewer points for a narrow horizontal sweep

        # Set the Lidar sensor's position relative to the vehicle
        lidar_transform = carla.Transform(
            carla.Location(x=1.5, z=0),  # x is forward, z is height
            carla.Rotation(pitch=0, yaw=5, roll=0)
        )

        # Spawn the Lidar sensor and attach it to the vehicle
        self.lidar_sensor = world.spawn_actor(lidar_bp, lidar_transform, attach_to=vehicle)
        self.actor_list.append(self.lidar_sensor)

        self.lidar_sensor.listen(lambda data: self.process_lidar_data(data))

    def lidar_point_to_world(self, lidar_detection):
        # Get the sensor's transformation
        sensor_transform = self.lidar_sensor.get_transform()
        sensor_location = sensor_transform.location
        sensor_rotation = sensor_transform.rotation

        # Extract relative point from lidar detection
        relative_point = lidar_detection.point  # Example: (x, y, z) in sensor's frame

        # Convert sensor rotation to radians
        yaw = math.radians(sensor_rotation.yaw)
        pitch = math.radians(sensor_rotation.pitch)
        roll = math.radians(sensor_rotation.roll)

        # Rotation matrix for the sensor
        rotation_matrix = np.array([
            [
                math.cos(yaw) * math.cos(pitch),
                math.cos(yaw) * math.sin(pitch) * math.sin(roll) - math.sin(yaw) * math.cos(roll),
                math.cos(yaw) * math.sin(pitch) * math.cos(roll) + math.sin(yaw) * math.sin(roll)
            ],
            [
                math.sin(yaw) * math.cos(pitch),
                math.sin(yaw) * math.sin(pitch) * math.sin(roll) + math.cos(yaw) * math.cos(roll),
                math.sin(yaw) * math.sin(pitch) * math.cos(roll) - math.cos(yaw) * math.sin(roll)
            ],
            [
                -math.sin(pitch),
                math.cos(pitch) * math.sin(roll),
                math.cos(pitch) * math.cos(roll)
            ]
        ])

        # Transform the relative point to the world frame
        relative_vector = np.array([relative_point.x, relative_point.y, relative_point.z])
        world_vector = np.dot(rotation_matrix, relative_vector)

        # Add the sensor's global location
        world_x = sensor_location.x + world_vector[0]
        world_y = sensor_location.y + world_vector[1]
        world_z = sensor_location.z + world_vector[2]

        return carla.Location(x=world_x, y=world_y, z=world_z)

    def process_lidar_data(self, data):
        car_location = self.car.get_location()
        min_distance = float('inf')

        # Define the range of lateral (Y) distance for "front" filtering (optional)
        lateral_limit = 2.0  # 2 meters to the left and right of the vehicle's center

        # Define the angle range for the "cone" of front-facing points
        front_angle_limit = 30.0  # 30 degrees (left and right) from the center of the vehicle

        for detection in data:
            # Transform LiDAR point to world coordinates
            world_point = self.lidar_point_to_world(detection)

            # Only consider points ahead of the vehicle and within the cone
            # if world_point.x > car_location.x and abs(angle) <= front_angle_limit and abs(world_point.y) < lateral_limit:
            if True:
                # Compute distance to the car
                distance = car_location.distance(world_point)
                if distance < min_distance:
                    min_distance = distance

                # Visualize the LiDAR point in front of the vehicle
                # self.world.debug.draw_point(world_point, size=0.1, color=carla.Color(255, 0, 0), life_time=0.1)
        self.lidar_front_distance = min_distance if not math.isinf(min_distance) else 100
        # print(f"Closest object in front of the vehicle is {min_distance} meters away.")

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
        for actor in self.actor_list[::-1]:
            # for actor in self.actor_list:
            if hasattr(actor, 'is_listening') and actor.is_listening:
                actor.stop()
            actor.destroy()
        # print(f"\nin self.destroy_all_actors(), actor : {actor}\n")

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

    def project_line(self, y_points, x_points, x_normalized, new_y_points):
        # Filter indices where x_normalized != 1
        filtered_indices = [i for i, x in enumerate(x_normalized) if x != 1]
        filtered_x_points = [x_points[i] for i in filtered_indices]
        filtered_y_points = [y_points[i] for i in filtered_indices]
        filtered_x_normalized = [x_normalized[i] for i in filtered_indices]
        if len(filtered_indices) == 0:
            all_x_points = np.concatenate((x_points, x_points)).astype(int).tolist()
            all_x_normalized = np.concatenate((x_normalized, x_normalized)).tolist()

            return all_x_points, all_x_normalized

        # Create interpolation functions using the filtered points
        interpolation_function = interp1d(
            filtered_y_points, filtered_x_points, kind="linear", fill_value="extrapolate"
        )
        interpolation_function_normalized = interp1d(
            filtered_y_points, filtered_x_normalized, kind="linear", fill_value="extrapolate"
        )

        # Calculate x-values for the new y-values
        projected_x_points = interpolation_function(new_y_points)
        projected_x_normalized_points = interpolation_function_normalized(new_y_points)
        projected_x_normalized_points = np.where(np.isnan(projected_x_normalized_points), 1,
                                                 projected_x_normalized_points)
        projected_x_points = np.where(np.isnan(projected_x_points), 1, projected_x_points)

        # Append the projections to the original arrays
        all_x_points = np.concatenate((projected_x_points, x_points)).astype(int).tolist()
        all_x_normalized = np.concatenate((projected_x_normalized_points, x_normalized)).tolist()

        return all_x_points, all_x_normalized

    def apply_step(self, action):
        self.show_debug_points()
        self.all_steps += 1

        # Initialize car variables for the step
        self.car.v_component = 0
        self.car.d_reward = 0
        self.car.v_eff_reward = 0
        self.car.v_punish = 0
        self.car.zig_zag_punish = 0
        self.car.v_goal = 0

        # Control logic
        # Accumulate the steering jerk (action derivative) for tensorboard logging
        steer_jerk = abs(action[1] - self.prev_action[1])
        self.episode_steer_jerk_avg += (steer_jerk - self.episode_steer_jerk_avg) / self.step_count

        params = self.control(action)

        speed = params["velocity"]
        w_angle = params["steering_angle"]

        # Handle timing and synchronization
        now = time.time()
        if self.sync_mode:
            self.world.tick()
        else:
            self.world.wait_for_tick()

        now = time.time()
        params["fps"] = 1 / (now - self.previous_time)
        self.previous_time = now

        # Image acquisition and basic dims
        raw_image = self.extract_image_from_sensor(self.front_camera_1_5.front_camera)

        # Check if we need to force drivable area fallback on this frame due to previous frame's line-detection noise
        force_da = getattr(self, 'force_da_next', False)

        # 1. PERCEPTION: Detect lines (STATELESS - mimicking offline reliability while keeping 1280x720 quality)
        da_seg = None
        (ll_segment, distance_to_center, detected_center_lanes, vis_image,
         candidates_viz, _, paths_image, _, extended_left, extended_right, da_seg) = self.detect_lines(
            raw_image,
            prev_left_contour=self.prev_left_contour,
            prev_right_contour=self.prev_right_contour,
            perception_model=self.perception_model,
            force_drivable_fallback=force_da
        )

        final_curvature = calculate_max_curveture_from_centers(detected_center_lanes)
        mean_curvature = average_curvature_from_centers(detected_center_lanes)
        states, x_centers_normalized, y_normalized = self.normalize_centers(detected_center_lanes)

        # DEBUG: Monitor the exact state vector being sent to the RL agent
        # if self.step_count % 10 == 0:
        #     print(f"--- Full State Vector Verification (Step {self.step_count}) ---")
        #     print(f"States: {[round(s, 4) for s in states]}")
        #     print(f"Global Min: {min(states):.4f}, Global Max: {max(states):.4f}")
        #     print(f"-------------------------------------------------------")

        if not hasattr(self, 'consecutive_jumps'):
            self.consecutive_jumps = 0

        # Expand the allowable jump threshold based on how long we have been predicting blindly.
        # Every frame of KF prediction adds an extra 2% tolerance to the jump filter.
        # This prevents the system from getting "stuck" in a prediction loop because the
        # real line drifted away from the predicted line.
        dynamic_jump_threshold = self.LANE_JUMP_THRESHOLD + (self.consecutive_jumps * 0.02)

        # Check for sudden jumps in lane center detection
        x_differences = None
        jump_detected = False
        point_update_mask = None

        if self.last_centers is not None and len(self.last_centers) == len(detected_center_lanes):
            # Only compare valid points (ignore missing data flags during jump comparison)
            valid_mask = (np.array(x_centers_normalized) != self.NON_DETECTED) & (
                        np.array(self.last_centers) != self.NON_DETECTED)

            if np.any(valid_mask):
                current_centers_np = np.array(x_centers_normalized)[valid_mask]
                last_centers_np = np.array(self.last_centers)[valid_mask]
                x_differences_valid = np.abs(current_centers_np - last_centers_np)

                # Always reconstruct the full differences array
                x_differences = np.zeros(len(x_centers_normalized))
                x_differences[valid_mask] = x_differences_valid

                # PER-POINT OUTLIER REJECTION (NO AVERAGE):
                # Any individual point that jumps > threshold is flagged to be predicted by the KF.
                point_update_mask = (x_differences <= dynamic_jump_threshold)

                # If ANY valid point jumped more than the threshold, we trigger the jump logic
                if np.any(~point_update_mask[valid_mask]):
                    jump_detected = True
                    max_diff = np.max(x_differences_valid)

        # Confidence metric: The line is physically present if we have valid normalized center points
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
                    img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/jump_{reason}_{int(time.time() * 1000)}.png"
                    os.makedirs(os.path.dirname(img_path), exist_ok=True)
                    cv2.imwrite(img_path, raw_image)
                    if self.last_raw_image is not None:
                        cv2.imwrite(img_path.replace('.png', '_prev.png'), self.last_raw_image)
            else:
                self.consecutive_jumps = 0

            # The vis_image is already fully handled and displayed in detect_lines as 'overlayed_image'
            # We skip the redundant 'lane_boundaries' display here.
        else:
            self.consecutive_jumps += 1
            reason = "Missing/Empty"
            if self.capture_broken_imgs:
                img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/jump_{reason}_{int(time.time() * 1000)}.png"
                os.makedirs(os.path.dirname(img_path), exist_ok=True)
                cv2.imwrite(img_path, raw_image)
                if self.last_raw_image is not None:
                    cv2.imwrite(img_path.replace('.png', '_prev.png'), self.last_raw_image)

            # Update tracking memory
            self.prev_left_contour = extended_left
            self.prev_right_contour = extended_right

        # --- SHOW DRIVABLE AREA MASK (Always show if available) ---
        if self.enable_gui and self.detection_mode in ['yolop_v1', 'yolop_v1_clean', 'yolop_v1_clean_optimized',
                                                       'yolop_v1_drivable', 'yolop_v1_multiple'] and da_seg is not None:
            # Check if it's already a 3-channel color image (e.g. da_viz with yellow line)
            if len(da_seg.shape) == 3:
                da_seg_vis = da_seg
            else:
                # Ensure 1-channel da_seg is visualizable (e.g., uint8 0-255)
                if da_seg.dtype != np.uint8 or da_seg.max() <= 1.0:
                    da_seg_vis = (da_seg * 255).astype(np.uint8)
                else:
                    da_seg_vis = da_seg
            self.show_image("drivable_area", da_seg_vis)

        # Ground truth lane position for debugging
        _, gt_center_distance, alignment = self.get_lane_position(self.car, self.map)

        # 5. REWARDS
        x_normalized = np.array(x_centers_normalized)
        # Exclude the 4 lowest points (closest to the hood) to prevent premature braking
        deviated_points = np.sum(np.abs(x_normalized[:-4] - 0.5) > 0.1)

        v_goal = self.calculate_v_goal(mean_curvature, abs(distance_to_center), deviated_points, speed, ll_segment,
                                       da_seg)
        # Low deque buffer size to minimize delay (from 15 to 3)
        self.v_goal_buffer.append(v_goal)
        v_goal = sum(self.v_goal_buffer) / len(self.v_goal_buffer)

        if str(getattr(self, "v_goal_planner", "default")).lower() == "ema_legacy":
            # Safe, proactive asymmetric filtering: brake instantly, accelerate smoothly!
            if self.v_goal_filtered is None:
                self.v_goal_filtered = v_goal
            else:
                if v_goal < self.v_goal_filtered:
                    alpha = 0.85  # Decelerate instantly for safety
                else:
                    alpha = 0.15  # Accelerate comfortably for smooth transit
                self.v_goal_filtered = alpha * v_goal + (1 - alpha) * self.v_goal_filtered
            v_goal = self.v_goal_filtered
        else:
            if not hasattr(self, "v_goal_history"):
                self.v_goal_history = deque(maxlen=10)
            self.v_goal_history.append(v_goal)
            v_goal = float(np.mean(self.v_goal_history))

        # if self.step_count % 20 == 0:
        #     print(f"PERFECT Center Distance: {gt_center_distance}")
        #     print(f"Center Distance: {distance_to_center}")
        #     perfect_v_goal = self.calculate_v_goal(mean_curvature, abs(gt_center_distance), deviated_points, speed)
        #     print(f"PERFECT target speed.  {perfect_v_goal}")
        #     print(f"target speed.  {v_goal}")
        # OJO!! We could use this to monitor how good is current speed regarding perfect speed
        # self.monitor_center_distance(action, distance_to_center)

        params["final_curvature"] = final_curvature
        # Use distance_to_center for reward calculation
        reward, done, has_crashed = self.rewards_easy(action, params, gt_center_distance, v_goal=v_goal)

        self.car.v_goal = v_goal
        self.car.reward = reward
        self.cumulated_reward += reward
        self.episodes_speed.append(speed)
        self.episodes_v_goal_diff.append(abs(v_goal - speed))

        # print("points")
        # print(states)
        #
        # print("speed")
        # print(speed)
        #
        # print("v_goal")
        # print(v_goal)

        # 6. STATE VECTOR (Hybrid Speed Representation: Absolute current speed and Speed Error)
        speed_error = v_goal - speed
        if self.normalize:
            states.append(speed / 25)
            states.append(speed_error / 25)
        else:
            states.append(speed)
            states.append(speed_error)

        states.append(w_angle)
        states.append(action[0])
        states.append(action[1])
        states.append(self.used_drivable_fallback)

        # print(f"TRAIN STATES: {[round(float(s), 3) for s in states]}"); print(f"TRAIN ACTION: {action}"); self.previous_action = action
        self.display_manager.render(vehicle=self.car)

        # if x_differences is not None and np.any(x_differences > self.LANE_JUMP_THRESHOLD):
        # if self.step_count % 2 == 0:
        #    logger.info(f"Lane center jumped significantly. Resetting episode.")
        #    img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/jump_{int(time.time()*1000)}.png"
        #    os.makedirs(os.path.dirname(img_path), exist_ok=True)
        #    cv2.imwrite(img_path, raw_image)
        #    if candidates_viz is not None:
        #      cv2.imwrite(img_path.replace('.png', '_candidates.png'), candidates_viz)

        # Periodic Image Saving for dataset collection/debugging
        if self.save_every_n_steps > 0 and self.step_count % self.save_every_n_steps == 0:
            img_path = f"/home/ruben/Desktop/lane_detection_labels/periodic_save/step_{self.step_count}_{int(time.time() * 1000)}.png"
            os.makedirs(os.path.dirname(img_path), exist_ok=True)
            cv2.imwrite(img_path, raw_image)

        # if (jump_detected or not line_present) and self.mode != "inference":
        #    logger.info(f"Lane center lost or jumped. Resetting episode.")
        #    self.last_raw_image = raw_image.copy()
        #    return np.array(states), 0, True, True, params

        # --- CURVE SUCCESS/FAILURE METRIC ---
        true_curve = self.get_gt_curvature()
        CURVE_THRESHOLD = 0.05  # Threshold for considering it a "curve"

        if true_curve > CURVE_THRESHOLD:
            self.currently_in_curve = True
        elif self.currently_in_curve and true_curve <= CURVE_THRESHOLD:
            # We were in a curve, and now the road is straight again!
            self.episode_successful_curves += 1
            self.currently_in_curve = False

        if done:
            if self.currently_in_curve:
                # We crashed or finished before finishing the curve
                self.episode_failed_curves += 1
                self.currently_in_curve = False

        self.last_raw_image = raw_image.copy()
        return np.array(states), reward, done, done, params

    def set_eval_town_and_pose(self, town, pose_idx):
        """
        Sets a specific town and spawn pose for evaluation dynamically from config,
        disabling random pose variations.
        """
        # Map Town10 to Town10HD so CARLA can successfully load the map asset from disk
        target_town = "Town10HD" if town == "Town10" else town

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

    def rewards_easy(self, action, params, center_distance, v_goal):
        # 1. CALL MODULAR REWARD LIBRARY
        reward, done, crash, info = self.reward_lib.reward_followlane(
            center_distance=center_distance,
            velocity=params["velocity"],
            v_goal=v_goal,
            angular_velocity=params.get("angular_velocity", 0.0),
            prev_steering=getattr(self, "prev_steering", self.prev_action[1]),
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
        )

        # 2. UPDATE ENVIRONMENT STATE FROM LIBRARY INFO
        self.steps_stopped = info["steps_stopped"]

        # Update debug info for GUI/Logging
        self.car.v_component = info["v_component"]
        self.car.d_reward = info["d_reward"]
        self.car.v_eff_reward = info["v_eff_reward"]
        self.car.zig_zag_punish += info["zig_zag_punish_delta"]
        self.car.error = center_distance

        # Update episode statistics
        self.episode_v_eff_reward = self.episode_v_eff_reward + (
                    info["v_eff_reward"] - self.episode_v_eff_reward) / self.step_count
        self.episode_d_reward = self.episode_d_reward + (info["d_reward"] - self.episode_d_reward) / self.step_count
        self.episode_d_deviation = self.episode_d_deviation + (
                    center_distance - self.episode_d_deviation) / self.step_count

        # Log completion message if applicable
        if done and info["done_reason"] == "finished":
            logger.info(f"episode finished, {self.algorithm_trained}")
        elif done and info["done_reason"] == "stopped":
            logger.info("too much time stopped")

        # 3. MONITOR DEVIATION FOR GRAPHS
        self.monitor_deviation(center_distance, action)

        return reward, done, crash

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
            rgb_image = rgb_image[:, :, :3].copy()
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
            fov = 110 if getattr(self, 'use_aligned_camera_geometry', False) else 90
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

        # 3. Lane Alignment (Forward/Backward)/home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/checkpoints/follow_lane_carla_sac_auto_carla_baselines/20250506-082233/best_model.zip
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
            self.deviated += 1
            return True

        return False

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

        # set other car
        if self.front_car not in (None, "none"):
            self.setup_car_random_pose(self.front_car_spawn_points)

        ## --- Sensor collision
        self.setup_col_sensor(self.car)
        self.setup_lane_sensor(self.car)
        # self.add_obstacle_detector(self.car, self.world)
        self.add_lidar_to_vehicle(self.world, self.car)

        # Create a camera sensor blueprint
        # camera_bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        # camera_bp.set_attribute("image_size_x", "800")
        # camera_bp.set_attribute("image_size_y", "600")
        # camera_bp.set_attribute("fov", "90")

        self.front_camera_1_5 = SensorManager(
            self.world,
            self.display_manager,
            "RGBCamera",
            carla.Transform(
                carla.Location(x=0.3, y=0.0, z=2.5),
                carla.Rotation(pitch=-1.0, yaw=0.0, roll=0.0)
            ),
            self.car,
            {
                "image_size_x": "1280",
                "image_size_y": "720",
                "fov": "110",
                "role_name": "alt_camera_manual"
            },
            display_pos=[0, 0],
            save_on_disk=False
        )

        self.birds_eye_camera = SensorManager(
            self.world,
            self.display_manager,
            "BIRD_VIEW",
            carla.Transform(carla.Location(x=0, y=0, z=60), carla.Rotation(pitch=-90)),
            self.car,
            {},
            display_pos=[1, 0],
            save_on_disk=False
        )

        self.front_camera_1_5_segmentated = SensorManager(
            self.world,
            self.display_manager,
            "SemanticCamera",
            carla.Transform(carla.Location(x=1.5, z=2.5), carla.Rotation(pitch=-5.0, yaw=0.0)),
            self.car,
            {},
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

    def load_any_world(self):
        # Round-robin selection
        town = self.towns[self.current_town_index]
        self.current_town_index = (self.current_town_index + 1) % len(self.towns)

        self.world = self.client.load_world(town)
        logger.info(f"loading world {town}, {self.algorithm_trained}")
        time.sleep(2.0)  # Needed to the simulator to be ready. TODO May be decrease to 1?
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

    def update_tensorboard_stats(self, tensorboard):
        tensorboard.update_stats(**{
            "episode/steps": self.step_count,
            "episode/cumulative_reward": self.cumulated_reward,
            "episode/avg_distance_reward": self.episode_d_reward,
            "episode/avg_velocity_reward": self.episode_v_eff_reward,
            "episode/avg_center_distance": self.episode_d_deviation,
            "episode/avg_speed_kmh": self.avg_speed * 3.6,
            "episode/max_speed_kmh": self.max_speed * 3.6,
            "episode/avg_v_goal_diff_kmh": np.mean(
                self.episodes_v_goal_diff) * 3.6 if self.episodes_v_goal_diff else 0.0,
            "episode/avg_steering_magnitude": self.abs_w_no_curves_avg,
            "episode/avg_steering_jerk": self.episode_steer_jerk_avg,
            "episode/distance_advanced_meters": self.advanced_meters,
            "episode/is_crashed": 1 if self.deviated > 0 else 0
        })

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
        if self.detection_mode == "carla_perfect":
            ll_segment_int8 = ll_segment
        else:
            ll_segment_int8 = (ll_segment * 255).astype(np.uint8)

        height, width = ll_segment.shape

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

    def detect_lines(self, raw_image, prev_left_contour=None, prev_right_contour=None, perception_model='yolop',
                     force_drivable_fallback=False):
        # Dynamically set camera parameters for precise geometry and lane reconstruction
        if self.front_camera_1_5.sensor_options.get("fov") == "110":
            set_camera_config(CameraConfig.NEW_CAM)
        else:
            set_camera_config(CameraConfig.OLD_CAM)

        self.used_drivable_fallback = 0
        da_seg = None
        # YOLOPv2 gets a dedicated, simpler, more direct pipeline
        if self.detection_mode == 'yolop_v1':
            with torch.no_grad():
                (ll_segment, distance_to_center, center_lanes, _,
                 raw_detection_image, extended_image, paths_image, points_for_extension, candidates_viz_from_tracker,
                 best_left_raw, best_right_raw, self.used_drivable_fallback, da_seg,
                 _) = detect_lanes_yolop_hybrid_agent(
                    raw_image,
                    reference_point=self.last_detected_point,
                    prev_left_contour=prev_left_contour,
                    prev_right_contour=prev_right_contour,
                    capture_broken_imgs=self.capture_broken_imgs,
                    perception_model=perception_model,
                    force_drivable_fallback=force_drivable_fallback
                )
        elif self.detection_mode == 'yolop_v1_clean_optimized':
            with torch.no_grad():
                (ll_segment, distance_to_center, center_lanes, _,
                 raw_detection_image, extended_image, paths_image, points_for_extension, candidates_viz_from_tracker,
                 best_left_raw, best_right_raw, self.used_drivable_fallback,
                 da_seg) = detect_lanes_yolop_clean_optimized_agent(
                    raw_image,
                    reference_point=self.last_detected_point,
                    prev_left_contour=prev_left_contour,
                    prev_right_contour=prev_right_contour,
                    capture_broken_imgs=self.capture_broken_imgs,
                    force_drivable_fallback=force_drivable_fallback
                )
        elif self.detection_mode == 'yolop_v1_clean':
            with torch.no_grad():
                # Uses the exact same signature but calls the new clean_agent with the dashed line joiner
                (ll_segment, distance_to_center, center_lanes, _,
                 raw_detection_image, extended_image, paths_image, points_for_extension, candidates_viz_from_tracker,
                 best_left_raw, best_right_raw, self.used_drivable_fallback, da_seg) = detect_lanes_yolop_clean_agent(
                    raw_image,
                    reference_point=self.last_detected_point,
                    prev_left_contour=prev_left_contour,
                    prev_right_contour=prev_right_contour,
                    capture_broken_imgs=self.capture_broken_imgs,
                    force_drivable_fallback=force_drivable_fallback
                )
        elif self.detection_mode == 'yolop_v1_drivable':
            with torch.no_grad():
                (ll_segment, distance_to_center, center_lanes, _,
                 raw_detection_image, extended_image, paths_image, points_for_extension, candidates_viz_from_tracker,
                 best_left_raw, best_right_raw, self.used_drivable_fallback,
                 da_seg) = detect_lanes_yolop_drivable_agent(
                    raw_image,
                    reference_point=self.last_detected_point,
                    prev_left_contour=prev_left_contour,
                    prev_right_contour=prev_right_contour,
                    capture_broken_imgs=self.capture_broken_imgs,
                    force_drivable_fallback=force_drivable_fallback
                )
        elif self.detection_mode == 'yolop_v1_multiple':
            with torch.no_grad():
                (ll_segment, distance_to_center, center_lanes, _,
                 raw_detection_image, extended_image, paths_image, points_for_extension, candidates_viz_from_tracker,
                 best_left_raw, best_right_raw, self.used_drivable_fallback,
                 da_seg) = detect_lanes_yolop_clean_optimized_agent(
                    raw_image,
                    reference_point=self.last_detected_point,
                    prev_left_contour=prev_left_contour,
                    prev_right_contour=prev_right_contour,
                    capture_broken_imgs=self.capture_broken_imgs,
                    use_multiple_models=True,
                    force_drivable_fallback=force_drivable_fallback
                )
        elif self.detection_mode == 'yolop_v1_raw':
            with torch.no_grad():
                (ll_segment, distance_to_center, center_lanes, _,
                 raw_detection_image, extended_image, paths_image, points_for_extension, candidates_viz_from_tracker,
                 best_left_raw, best_right_raw, self.used_drivable_fallback, da_seg) = detect_lanes_yolop_raw_agent(
                    raw_image,
                    reference_point=self.last_detected_point,
                    prev_left_contour=prev_left_contour,
                    prev_right_contour=prev_right_contour,
                    capture_broken_imgs=self.capture_broken_imgs
                )
        elif self.detection_mode == 'carla_perfect':
            # Run the perfect lane detection using camera geometry
            (ll_segment, misalignment, distance_to_center, center_lanes) = self.detect_center_line_perfect(raw_image,
                                                                                                           num_points=self.num_points)
            # --- DEBUG GUI FOR PERFECT MODE ---
            # If GUI is enabled, draw the perfect centerline points on the raw image and display it
            if self.enable_gui and center_lanes is not None:
                overlay_image = raw_image.copy()
                for point in center_lanes:
                    if point is not None and point[0] != self.NON_DETECTED:
                        cv2.circle(overlay_image, (int(point[0]), int(point[1])), 5, (255, 0, 255),
                                   -1)  # Draw magenta circles for centers
                self.show_image('overlayed_image', overlay_image)
            return ll_segment, distance_to_center, center_lanes, None, None, None, None, None, None, None, None
        elif self.detection_mode == 'carla_perfect_like_yolop':
            # 1. Run YOLOP inference to find the current horizon/furthest detected point (y_min)
            try:
                da_seg_out, ll_seg_out, resized_image, metadata = run_yolop_inference(raw_image)
                ll_seg_mask = detect_yolop_lines(raw_image, False, ll_seg_out, metadata)

                # Find YOLOP's furthest/highest active line detection point (y_min)
                y_indices = np.where(ll_seg_mask > 0)[0]
                if len(y_indices) > 2:
                    # TEMPORARILY lowered by 10 pixels per user request (revert later)
                    y_min = y_indices.min() + 10
                else:
                    # TEMPORARILY lowered fallback by 10 pixels per user request (revert later)
                    y_min = int(
                        raw_image.shape[0] * 0.44) + 10  # Robust fallback to standard vanishing point (~316px) + 10px
            except Exception as e:
                logger.warning(f"Failed to extract YOLOP active range: {e}")
                y_min = int(raw_image.shape[0] * 0.44) + 10

            # 2. Get perfect center points from global coordinates (we retrieve a dense set of e.g. 50 points first)
            (ll_segment, misalignment, distance_to_center, perfect_center_pts) = self.detect_center_line_perfect(
                raw_image, num_points=50)

            # 3. Interpolate perfect points at evenly spaced y-coordinates from y_min to the literal bottom of the image (h)
            h, w = raw_image.shape[:2]
            if perfect_center_pts is not None and len(perfect_center_pts) > 1:
                try:
                    # Filter out any non-detected / off-screen perfect coordinates (prevent clumping/interpolation corruption)
                    valid_mask = (perfect_center_pts[:, 0] != self.NON_DETECTED) & (
                                perfect_center_pts[:, 1] != self.NON_DETECTED) & (perfect_center_pts[:, 0] > 0) & (
                                             perfect_center_pts[:, 1] > 0)
                    valid_pts = perfect_center_pts[valid_mask]

                    if len(valid_pts) > 1:
                        # Spacing coordinates starting from YOLOP's furthest horizon (y_min) all the way to the image bottom (h)
                        target_ys = np.linspace(y_min, h, self.num_points).astype(int)

                        # Sort perfect points on the y-axis for robust monotonic interpolation
                        perfect_xs = valid_pts[:, 0]
                        perfect_ys = valid_pts[:, 1]

                        sorted_indices = np.argsort(perfect_ys)
                        sorted_ys = perfect_ys[sorted_indices]
                        sorted_xs = perfect_xs[sorted_indices]

                        # Interpolate perfect x-coordinates at the target_ys levels
                        interp_xs = np.interp(target_ys, sorted_ys, sorted_xs)
                        center_lanes = np.column_stack((interp_xs.astype(np.int32), target_ys)).astype(np.int32)
                    else:
                        # Fallback if not enough on-screen perfect points
                        (ll_segment, misalignment, distance_to_center, center_lanes) = self.detect_center_line_perfect(
                            raw_image, num_points=self.num_points)
                except Exception as e:
                    logger.warning(f"Interpolation failed in carla_perfect_like_yolop: {e}")
                    (ll_segment, misalignment, distance_to_center, center_lanes) = self.detect_center_line_perfect(
                        raw_image, num_points=self.num_points)
            else:
                (ll_segment, misalignment, distance_to_center, center_lanes) = self.detect_center_line_perfect(
                    raw_image, num_points=self.num_points)

            # --- DEBUG GUI FOR PERFECT LIKE YOLOP MODE ---
            # Draws the perfect centerline points inside YOLOP's visual boundaries on the raw image
            if self.enable_gui and center_lanes is not None:
                overlay_image = raw_image.copy()
                for point in center_lanes:
                    if point is not None and point[0] != self.NON_DETECTED:
                        cv2.circle(overlay_image, (int(point[0]), int(point[1])), 5, (0, 255, 255),
                                   -1)  # Yellow circles for hybrid centers
                self.show_image('overlayed_image', overlay_image)

            return ll_segment, distance_to_center, center_lanes, None, None, None, None, None, None, None, None
        else:
            # Fallback to older methods
            return None, None, None, None, None, None, None, None, None, None, None

        if self.detection_mode in ['yolop_v1', 'yolop_v1_drivable', 'yolop_v1_clean', 'yolop_v1_clean_optimized',
                                   'yolop_v1_multiple', 'yolop_v1_raw']:
            if center_lanes is not None and len(center_lanes) > 0:
                self.last_detected_point = center_lanes[-1]

            # We DO NOT call show_image here anymore!
            # The environment main loop (apply_step) will handle showing the image
            # after the Kalman Filter has had a chance to draw its predictions on it.

            self.masked_ll_segment = ll_segment.copy()

            if self.enable_gui:
                if self.detection_mode in ['yolop_v1', 'yolop_v1_clean', 'yolop_v1_clean_optimized',
                                           'yolop_v1_drivable', 'yolop_v1_multiple']:
                    if paths_image is not None:
                        mode_text = "MODE: UNKNOWN"
                        if self.detection_mode == 'yolop_v1_drivable':
                            if getattr(self, 'used_drivable_fallback', 0):
                                mode_text = "MODE: DRIVABLE AREA (PRIORITY)"
                            else:
                                num_lines = sum(
                                    [1 for l in [best_left_raw, best_right_raw] if l is not None and len(l) > 0])
                                mode_text = f"MODE: FALLBACK TO {num_lines}-LINE(S)"
                        elif self.detection_mode in ['yolop_v1_clean', 'yolop_v1_clean_optimized', 'yolop_v1_multiple']:
                            if getattr(self, 'used_drivable_fallback', 0):
                                mode_text = "MODE: FALLBACK TO DRIVABLE AREA"
                            else:
                                num_lines = sum(
                                    [1 for l in [best_left_raw, best_right_raw] if l is not None and len(l) > 0])
                                mode_text = f"MODE: {num_lines}-LINE(S) PRIORITY"

                        # Draw a background box for readability
                        (tw, th), _ = cv2.getTextSize(mode_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                        cv2.rectangle(paths_image, (15, 15), (25 + tw, 35 + th), (0, 0, 0), -1)
                        cv2.putText(paths_image, mode_text, (20, 25 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255),
                                    2)

                        # DEBUG OVERLAY: Draw the center lines inferred using just the drivable area (with no lines) as neon green circles
                        try:
                            with torch.no_grad():
                                (_, _, dr_centers, _, _, _, _, _, _, _, _, _, _) = detect_lanes_yolop_drivable_agent(
                                    raw_image,
                                    reference_point=self.last_detected_point,
                                    prev_left_contour=prev_left_contour,
                                    prev_right_contour=prev_right_contour,
                                    capture_broken_imgs=self.capture_broken_imgs
                                )
                            # Commented out the green debug dots drawing per user request
                            # if dr_centers is not None and len(dr_centers) > 0:
                            #     for pt in dr_centers:
                            #         if pt is not None and len(pt) == 2:
                            #             cv2.circle(paths_image, (int(pt[0]), int(pt[1])), 4, (0, 255, 0), -1)
                            pass
                        except Exception as e:
                            logger.warning(f"Could not draw drivable-only centers for debugging: {e}")

                        self.show_image('overlayed_image', paths_image)
                else:
                    overlay_image = raw_image.copy()

                    # raw_detection_image is already correctly sized to the camera
                    # Check for single-channel mask and create boolean mask
                    if raw_detection_image is not None:
                        if len(raw_detection_image.shape) == 3:
                            # If it's BGR, use the first channel
                            mask = raw_detection_image[:, :, 0] > 128
                        else:
                            mask = raw_detection_image > 128

                        if np.any(mask):
                            # Ensure mask shape matches overlay_image height and width exactly
                            h, w = overlay_image.shape[:2]
                            # Resize mask just in case there's a 1-pixel rounding difference
                            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                            overlay_image[mask] = [0, 255, 255]

                    # The points returned from the perception script are already correctly scaled to original image space
                    if center_lanes is not None:
                        for point in center_lanes:
                            cv2.circle(overlay_image, (int(point[0]), int(point[1])), 5, (255, 0, 255), -1)

                    # DEBUG OVERLAY: Draw the center lines inferred using just the drivable area (with no lines) as neon green circles
                    try:
                        with torch.no_grad():
                            (_, _, dr_centers, _, _, _, _, _, _, _, _, _, _) = detect_lanes_yolop_drivable_agent(
                                raw_image,
                                reference_point=self.last_detected_point,
                                prev_left_contour=prev_left_contour,
                                prev_right_contour=prev_right_contour,
                                capture_broken_imgs=self.capture_broken_imgs
                            )
                        # Commented out the green debug dots drawing per user request
                        # if dr_centers is not None and len(dr_centers) > 0:
                        #     for pt in dr_centers:
                        #         if pt is not None and len(pt) == 2:
                        #             cv2.circle(overlay_image, (int(pt[0]), int(pt[1])), 4, (0, 255, 0), -1)
                        pass
                    except Exception as e:
                        logger.warning(f"Could not draw drivable-only centers for debugging: {e}")

                    self.show_image('overlayed_image', overlay_image)

                if raw_detection_image is not None:
                    self.show_image('raw_detection', raw_detection_image)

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

