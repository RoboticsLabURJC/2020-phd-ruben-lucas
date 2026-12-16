#!/usr/bin/python
# -*- coding: utf-8 -*-
# CONSTANT TO TOGGLE CONSOLE VERBOSE DEBUG PRINT LOGS
VERBOSE_TRACING = True

import os
import csv
import math
import numpy as np
import threading
import time
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from stable_baselines3 import SAC
import carla
import queue
from collections import deque

import random
import yaml
from albumentations import (
    Compose, Normalize, RandomRain, RandomBrightness, RandomShadow, RandomSnow, RandomFog, RandomSunFlare
)

import torch
import cv2
import sys

# Inject RL-Studio path
base_src_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
rl_studio_path = os.path.join(base_src_dir, 'RL-Studio')
if rl_studio_path not in sys.path:
    sys.path.insert(0, rl_studio_path)

from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import (
    detect_lanes_yolop_clean_optimized_agent,
    detect_lanes_semantic_gt_agent,
    init_ipm_for_fov,
    set_camera_config,
    CameraConfig
)
from rl_studio.envs.carla.utils.observation_builder import CarlaObservationBuilder
from rl_studio.envs.carla.utils.ground_truth.camera_geometry import get_matrix_global, get_intrinsic_matrix, project_polyline

from utils.constants import DATASETS_DIR, ROOT_PATH
from pydantic import BaseModel


class InferenceExecutorValidator(BaseModel):
    settings: dict
    inference: dict


def safe_rgb_image(img, fallback_img=None):
    if img is None:
        if fallback_img is not None:
            return np.zeros_like(fallback_img, dtype=np.uint8)
        return np.zeros((720, 1280, 3), dtype=np.uint8)

    img = np.ascontiguousarray(img)

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif len(img.shape) == 3 and img.shape[2] == 4:
        img = img[:, :, :3]

    if img.dtype != np.uint8:
        img = img.astype(np.uint8)

    return np.ascontiguousarray(img)


def calculate_v_goal_gt(mean_curvature, center_distance, deviated_points, appended_states=10):
    dist_error = abs(center_distance) * 10
    close_error = 0

    mean_curv = max(0, mean_curvature - 1.0) * 10.0

    if deviated_points >= appended_states / 2:
        mean_curv = max(0, mean_curvature - 1.0) * 30.0
        close_error = 9

    elif deviated_points >= appended_states / 3:
        mean_curv = max(0, mean_curvature - 1.0) * 20.0
        close_error = 6

    elif deviated_points >= appended_states / 4:
        mean_curv = max(0, mean_curvature - 1.0) * 10.0
        close_error = 3

    v_goal = max(8, 25.0 - (mean_curv + dist_error))
    v_goal = max(2, v_goal - close_error)

    return v_goal


def calculate_v_goal(cumulative_angle, center_distance, deviated_points, current_v):
    cumulative_angle_deg = np.rad2deg(cumulative_angle)

    curvature_threshold_deg = 65.0
    effective_angle_deg = max(0.0, cumulative_angle_deg - curvature_threshold_deg)
    curvature_penalty = 1.02 * effective_angle_deg

    deviation_penalty = 0.0
    if deviated_points >= 3:
        deviation_penalty = 2.0 + 1.0 * (deviated_points - 3)

    dist_penalty = abs(center_distance) * 10.0

    v_goal = 25.0 - curvature_penalty - deviation_penalty - dist_penalty
    v_goal = np.clip(v_goal, 2.78, 25.0)

    return v_goal


def calculate_v_goal_0707(cumulative_angle, center_distance, deviated_points, current_v):
    curvature_threshold = 0.3
    effective_angle = max(0, cumulative_angle - curvature_threshold)
    curvature_penalty = 45.0 * effective_angle

    deviation_penalty = 0.0
    if deviated_points >= 1:
        deviation_penalty = 5.0 + 1.5 * deviated_points

    dist_penalty = abs(center_distance) * 10.0

    v_goal = 22.0 - curvature_penalty - deviation_penalty - dist_penalty
    v_goal = np.clip(v_goal, 3.0, 22.0)

    return v_goal


class Brain:

    def __init__(self, sensors, actuators, handler, config=None):
        # Recursively unpack any nesting under list or 'Config' key, matching to current model if present
        while True:
            if isinstance(config, dict) and 'Config' in config:
                config = config['Config']
            elif isinstance(config, dict) and 'config' in config:
                config = config['config']
            elif isinstance(config, list) and len(config) > 0:
                target_model = None
                if handler:
                    if hasattr(handler, 'model'):
                        target_model = handler.model
                    elif hasattr(handler, 'active_model'):
                        target_model = handler.active_model

                matched_config = None
                if target_model:
                    for item in config:
                        if isinstance(item, dict) and item.get('ModelPath') == target_model:
                            matched_config = item
                            break

                if matched_config is not None:
                    config = matched_config
                else:
                    config = config[0]
            else:
                break

        if not isinstance(config, dict):
            config = {}

        self.config = config

        self.gpu = config.get("GPU", config.get("gpu", True))

        if not self.gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

        carla_port = int(os.environ.get('CARLA_PORT', 2000))
        self.client = carla.Client(
            "localhost",
            carla_port,
        )

        self.last_detected_point = None
        self.prev_left_contour = None
        self.prev_right_contour = None
        self.detection_mode = config.get('postprocessing_strategy', config.get('DetectionMode', 'yolop_v1_clean_optimized')) if config else 'yolop_v1_clean_optimized'
        self.visualize = config.get("visualize", False) if config else False
        self.log_locations = config.get("LogLocations", False) if config else False
        self.NON_DETECTED = -1
        self.appended_states = 10

        self.client.set_timeout(10.0)
        print(f"\n[ACC-Brain] Available maps in carla 0.9.13: {self.client.get_available_maps()}\n")
        self.controller = handler.controller

        self.world = self.client.get_world()
        self.map = self.world.get_map()

        # Set dynamic delta seconds & physics substep from config (matching FollowLaneCarlaS2RACC)
        try:
            delta_sec = float(config.get('FixedDeltaSeconds', 0.1))
            settings = self.world.get_settings()
            if settings.synchronous_mode:
                settings.max_substep_delta_time = 0.02
                settings.fixed_delta_seconds = delta_sec
                self.world.apply_settings(settings)
                print(f"[ACC-Brain] Set CARLA fixed_delta_seconds to {delta_sec} (max_substep_delta_time=0.02)")
            else:
                settings.fixed_delta_seconds = 0.0
                self.world.apply_settings(settings)
                print(f"[ACC-Brain] Disabled fixed_delta_seconds (set to 0.0) for asynchronous mode")
        except Exception as e:
            print(f"[ACC-Brain] Warning: Could not adjust fixed_delta_seconds: {e}")

        # Find ego vehicle
        self.car = None
        if hasattr(self.controller, 'ego_vehicle') and self.controller.ego_vehicle is not None:
            self.car = self.controller.ego_vehicle
        else:
            for _ in range(30):
                for v in self.world.get_actors().filter('vehicle.*'):
                    if v.attributes.get('role_name') == 'ego_vehicle' or len(self.world.get_actors().filter('vehicle.*')) == 1:
                        self.car = v
                        break
                if self.car:
                    break
                time.sleep(1)

        if not self.car:
            raise RuntimeError("Ego vehicle not found.")

        # Align camera_0 to config CameraTransform
        cam_cfg = config.get('CameraTransform', {}) if config else {}
        loc_cfg = cam_cfg.get('Location', [0.5, 0.0, 2.5])
        rot_cfg = cam_cfg.get('Rotation', [-10.0, 0.0, 0.0])
        camera_transform = carla.Transform(
            carla.Location(x=loc_cfg[0], y=loc_cfg[1], z=loc_cfg[2]),
            carla.Rotation(pitch=rot_cfg[0], yaw=rot_cfg[1], roll=rot_cfg[2])
        )
        self.camera_transform = camera_transform

        self.camera = sensors.get_camera('camera_0')
        self.camera_1 = sensors.get_camera('camera_1')

        self.camera_aligned = False
        try:
            target_role = self.camera.getTopic().split('/')[-2]
            for actor in self.world.get_actors():
                if actor.parent and actor.parent.id == self.car.id:
                    if 'sensor.camera.rgb' in actor.type_id:
                        role_name = actor.attributes.get('role_name')
                        if role_name == target_role:
                            actor.set_transform(camera_transform)
                            print(f"[ACC-Brain] Aligned Inference RGB camera {actor.id} ({role_name}) to {camera_transform}")
                            self.camera_aligned = True
        except Exception as e:
            print(f"[ACC-Brain] Warning: Could not selectively align camera: {e}")

        self.speedometer = sensors.get_speed('speedometer_0')
        self.wheel = sensors.get_wheel('wheel')
        self.v_goal_history = deque(maxlen=10)
        self.v_goal_sma_len = int(config.get('VGoalSMALen', 3)) if config else 3
        self.v_goal_buffer = deque(maxlen=self.v_goal_sma_len)
        self.v_goal_planner = config.get('v_goal_planner', 'yolop_vgoal')
        self.v_goal_filtered = None

        self.force_centered_centers = config.get("force_centered_centers", False) if config else False
        self.smooth_output = config.get("smooth_output", False) if config else False

        self.pose = sensors.get_pose3d('pose3d_0')

        self.previous_time = time.time()
        self.last_action = [0.0, 0.0]
        self._steer_hist = [0.0, 0.0]
        # 1-slot queue matches FollowLaneCarlaS2R exactly
        self.action_buffer = deque([[0.0, 0.0]])
        self.pending_action = [0.0, 0.0]
        self.last_sensor_frame = 0

        self.motors = actuators.get_motor('motors_0')
        self.handler = handler
        self.config = config

        self.step = 0
        self.avg_speed = 0
        self.start_time = time.time()
        self.last_movement_time = time.time()
        self.last_logged_distance = 0.0

        self.distance_run = 0.0
        self.last_location = self.car.get_transform().location

        if config and 'filename' in config:
            filename = config['filename']
        else:
            filename = 'brains/CARLA/followlane_yolop/config/config_inference_followlane_sb_sac_f1_carla.yaml'

        args = {
            'algorithm': 'sac',
            'environment': 'simple',
            'agent': 'f1',
            'filename': filename
        }

        f = open(args['filename'], "r")
        read_file = f.read()

        config_file = yaml.load(read_file, Loader=yaml.FullLoader)

        inference_params = {
            "settings": self.get_settings(config_file),
            "inference": self.get_inference(config_file, args['algorithm']),
        }

        self.fov = float(config.get('CameraFOV', 120))
        self.n_points = 10
        self.num_points = 10

        try:
            init_ipm_for_fov(self.fov, pitch_deg=-1.0, cam_z=2.5, cam_x=0.3)
            if str(int(self.fov)) in ["110", "120", "130", "140"] or str(config.get('CameraFOV', 80)) in ["110", "120", "130", "140"]:
                set_camera_config(CameraConfig.NEW_CAM)
            else:
                set_camera_config(CameraConfig.OLD_CAM)
            print(f"[ACC-Brain] Configured camera FOV={self.fov} deg and initialized dynamic IPM BEV homography.")
        except Exception as e:
            print(f"[ACC-Brain] Warning: Could not set camera configuration / IPM homography: {e}")

        params = InferenceExecutorValidator(**inference_params)
        inference_file = params.inference["params"]["inference_tf_model_name"]
        if self.config and 'ModelPath' in self.config:
            inference_file = self.config['ModelPath']

        if inference_file.endswith('.zip'):
            inference_file = inference_file[:-4]

        self.sac_agent = SAC.load(inference_file, device="auto" if self.gpu else "cpu")

        # Dynamically size self.previous_states
        expected_size = self.sac_agent.observation_space.shape[0]
        self.previous_states = [0] * expected_size
        self.state_history = deque(maxlen=3)

        # Build RGB / Semantic queue
        if expected_size == 25 and self.detection_mode in ['carla_perfect', 'carla_perfect_like_yolop']:
            cam_w, cam_h = '640', '512'
            cam_fov = '90'
        else:
            cam_w, cam_h = '1280', '720'
            cam_fov = str(config.get('CameraFOV', 130)) if config else '130'

        blueprint_library = self.world.get_blueprint_library()
        if self.detection_mode in ['ground_truth_segmentation', 'semantic_gt', 'semantic_segmentation', 'gt_segmentation']:
            seg_camera_bp = blueprint_library.find('sensor.camera.semantic_segmentation')
        else:
            seg_camera_bp = blueprint_library.find('sensor.camera.rgb')
        seg_camera_bp.set_attribute('image_size_x', cam_w)
        seg_camera_bp.set_attribute('image_size_y', cam_h)
        seg_camera_bp.set_attribute('fov', cam_fov)

        self.seg_camera_actor = self.world.spawn_actor(seg_camera_bp, self.camera_transform, attach_to=self.car)
        self.seg_queue = queue.Queue()
        self.seg_camera_actor.listen(self._on_rgb_image)

        # -----------------------------------------------------------------
        # Adaptive Cruise Control (ACC) & Scenario Setup
        # -----------------------------------------------------------------
        self.scenario = config.get("scenario", "constant_speed")
        print(f"[ACC-Brain] Initializing with Scenario: {self.scenario}")

        self.front_vehicle = None
        self.front_car_spawned = False
        self.v_lead = 0.0
        self.target_speed = 25.0
        self.lidar_front_distance = 100.0
        self.min_lidar_point = None
        self.tm = None

        # Add LIDAR sensor
        self.add_lidar_to_vehicle(self.world, self.car)
        print("[ACC-Brain] SAC & LIDAR initialized successfully!")

    def get_inference(self, config_file: dict, input_inference: str) -> dict:
        return {
            "name": input_inference,
            "params": config_file["inference"][input_inference],
        }

    def get_settings(self, config_file: dict) -> dict:
        return {
            "name": "settings",
            "params": config_file["settings"],
        }

    def update_frame(self, frame_id, data):
        self.handler.update_frame(frame_id, data)

    def update_pose(self, pose_data):
        self.handler.update_pose3d(pose_data)

    def _on_rgb_image(self, image):
        if hasattr(image, "frame"):
            self.last_sensor_frame = max(self.last_sensor_frame, int(image.frame))
        self.seg_queue.put(image)

    def add_lidar_to_vehicle(self, world, vehicle):
        blueprint_library = world.get_blueprint_library()
        lidar_bp = blueprint_library.find('sensor.lidar.ray_cast')
        lidar_bp.set_attribute('range', '80')
        lidar_bp.set_attribute('channels', '16')
        lidar_bp.set_attribute('rotation_frequency', '10')
        lidar_bp.set_attribute('points_per_second', '25000')
        lidar_bp.set_attribute('upper_fov', '1.5')
        lidar_bp.set_attribute('lower_fov', '-9.0')
        lidar_bp.set_attribute('horizontal_fov', '40.0')

        lidar_transform = carla.Transform(
            carla.Location(x=1.0, z=1.0),
            carla.Rotation(pitch=0.0, yaw=0.0, roll=0.0)
        )
        self.lidar_sensor = world.spawn_actor(lidar_bp, lidar_transform, attach_to=vehicle)
        self._latest_lidar_frame = None
        self.lidar_sensor.listen(self.process_lidar_data)

    def process_lidar_data(self, data):
        self._latest_lidar_frame = data
        if hasattr(data, "frame"):
            self.last_sensor_frame = max(self.last_sensor_frame, int(data.frame))

    def _process_latest_lidar_frame(self, data, detected_center_lanes=None):
        if data is None:
            self.lidar_front_distance = 100.0
            self.min_lidar_point = None
            return

        try:
            min_distance = float("inf")
            min_point = None

            centers = detected_center_lanes if detected_center_lanes is not None else getattr(self, "latest_detected_center_lanes", None)
            lane_poly = None

            if centers is not None and len(centers) >= 3:
                try:
                    from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import (
                        project_points_to_bev,
                    )

                    bev_pts = project_points_to_bev(centers)
                    if len(bev_pts) >= 3:
                        x_bev = bev_pts[:, 0]
                        y_bev = bev_pts[:, 1]

                        x_road = (595.50749938 - y_bev) / 14.97500006
                        x_lidar = x_road - 0.70
                        y_lidar = (x_bev - 200.0) / 40.0

                        valid_metric = (
                            (x_lidar >= 1.5) & (x_lidar <= 45.0) & (np.abs(y_lidar) <= 8.0)
                        )
                        x_filt = x_lidar[valid_metric]
                        y_filt = y_lidar[valid_metric]

                        if len(x_filt) >= 3:
                            sort_idx = np.argsort(x_filt)
                            x_filt = x_filt[sort_idx]
                            y_filt = y_filt[sort_idx]

                            weights = 1.0 / np.sqrt(np.clip(x_filt, 1.5, 45.0))

                            lin_fit = np.polyfit(x_filt, y_filt, 1, w=weights)
                            lin_poly = np.array([0.0, lin_fit[0], lin_fit[1]], dtype=np.float64)
                            lin_res = float(np.mean(np.abs(np.polyval(lin_poly, x_filt) - y_filt)))

                            x_span = float(x_filt[-1] - x_filt[0])
                            use_quadratic = False

                            if x_span >= 10.0 and len(x_filt) >= 5 and lin_res > 0.12:
                                try:
                                    quad_fit = np.polyfit(x_filt, y_filt, 2, w=weights)
                                    quad_res = float(
                                        np.mean(np.abs(np.polyval(quad_fit, x_filt) - y_filt))
                                    )

                                    if abs(quad_fit[0]) <= 0.0035 and (lin_res - quad_res) > 0.06:
                                        lane_poly = quad_fit
                                        use_quadratic = True
                                except Exception:
                                    pass

                            if not use_quadratic:
                                lane_poly = lin_poly
                except Exception:
                    lane_poly = None

            if not hasattr(self, "_filtered_lane_poly"):
                self._filtered_lane_poly = None

            if lane_poly is not None:
                if self._filtered_lane_poly is None:
                    self._filtered_lane_poly = lane_poly.copy()
                else:
                    is_curved = abs(lane_poly[0]) > 0.0008 or abs(lane_poly[1]) > 0.08
                    alpha = 0.85 if is_curved else 0.40

                    if lane_poly[0] == 0.0:
                        self._filtered_lane_poly[0] = 0.0
                        self._filtered_lane_poly[1] = (
                            (1.0 - alpha) * self._filtered_lane_poly[1] + alpha * lane_poly[1]
                        )
                        self._filtered_lane_poly[2] = (
                            (1.0 - alpha) * self._filtered_lane_poly[2] + alpha * lane_poly[2]
                        )
                    else:
                        self._filtered_lane_poly = (
                            (1.0 - alpha) * self._filtered_lane_poly + alpha * lane_poly
                        )

            active_poly = self._filtered_lane_poly

            def is_point_in_lane_corridor(p_loc):
                if active_poly is not None:
                    y_center = (
                        active_poly[0] * (p_loc.x ** 2)
                        + active_poly[1] * p_loc.x
                        + active_poly[2]
                    )
                    y_center = max(-8.0, min(8.0, y_center))
                else:
                    y_center = 0.0

                half_width = min(1.45, 1.25 + 0.005 * p_loc.x)
                return abs(p_loc.y - y_center) <= half_width

            corridor_points = []
            for d in data:
                p = d.point
                if p.x < 2.5 or p.x > 50.0:
                    continue
                if p.z < -0.35 or p.z > 0.85:
                    continue
                if not is_point_in_lane_corridor(p):
                    continue

                r = math.sqrt(p.x ** 2 + p.y ** 2 + p.z ** 2)
                corridor_points.append((p, r))

                if r < min_distance:
                    min_distance = r
                    min_point = p

            if self.scenario in ("none", "None", ""):
                self.lidar_front_distance = 100.0
                self.min_lidar_point = None
            else:
                self.lidar_front_distance = min_distance if min_point is not None else 100.0
                self.min_lidar_point = (min_point.x, min_point.y) if min_point is not None else None

            dt = 0.05
            v_lead = self.estimate_v_lead(min_distance, self.avg_speed, dt)
            self.target_speed = self.calculate_rss_speed(min_distance, self.avg_speed, v_lead)
        except Exception as e:
            print(f"[ACC-Brain] Error processing lidar data: {e}")

    def calculate_rss_speed(self, d_measured, v_ego, v_lead):
        rho = 0.5
        a_max_accel = 2.0
        a_min_brake = 3.0
        a_max_brake = 5.0
        speed_limit = 25.0

        term1 = v_ego * rho
        term2 = 0.5 * a_max_accel * (rho ** 2)
        term3 = (v_ego + rho * a_max_accel) ** 2 / (2 * a_min_brake)
        term4 = (v_lead ** 2) / (2 * a_max_brake)

        d_min = term1 + term2 + term3 - term4
        d_min = max(4.0, d_min)
        d_comfort = d_min + 15.0

        if d_measured > d_comfort:
            return speed_limit
        elif d_measured > d_min:
            ratio = (d_measured - d_min) / (d_comfort - d_min)
            target_speed = v_lead + ratio * (speed_limit - v_lead)
            return target_speed
        else:
            return 0.0

    def estimate_v_lead(self, current_dist, v_ego, dt):
        if current_dist >= 80.0 or dt <= 0:
            self.prev_dist = None
            self.v_lead = float(getattr(self, "front_car_speed", v_ego))
            return self.v_lead

        if getattr(self, "prev_dist", None) is None:
            self.prev_dist = current_dist
            self.v_lead = float(getattr(self, "front_car_speed", v_ego))
            return self.v_lead

        v_rel = (current_dist - self.prev_dist) / dt
        measured_v_lead = v_ego + v_rel

        if math.isnan(measured_v_lead):
            return self.v_lead

        self.v_lead = 0.7 * self.v_lead + 0.3 * measured_v_lead
        self.prev_dist = current_dist

        return max(0.0, self.v_lead)

    def destroy_front_vehicle(self):
        if getattr(self, "front_vehicle", None) is not None:
            try:
                if self.front_vehicle.is_alive:
                    self.front_vehicle.destroy()
                    print("[ACC-Brain] Successfully destroyed front vehicle.")
            except Exception as e:
                print(f"[ACC-Brain] Error destroying front vehicle: {e}")
            self.front_vehicle = None

    def execute(self):
        t_start = time.time()

        if self.step == 0:
            self.start_time = time.time()
            self.last_movement_time = time.time()
            self.last_real_location = self.car.get_transform().location
            self.last_real_time = time.time()

            init_transform = self.car.get_transform()
            init_loc = init_transform.location
            print(f"\n[ACC-Brain] EPISODE START - Car Initial Position: x={init_loc.x:.4f}, y={init_loc.y:.4f}, z={init_loc.z:.4f}\n")

        self.step += 1
        if not self.car.is_alive:
            print("[ACC-Brain] EXIT TRIGGER: Ego vehicle is not alive!")
            self.destroy_front_vehicle()
            return True

        # Stuck checks
        current_loc = self.car.get_transform().location
        if not hasattr(self, 'last_real_location'):
            self.last_real_location = current_loc
            self.last_real_time = time.time()

        if time.time() - self.last_real_time > 2.0:
            displacement = self.last_real_location.distance(current_loc)
            if displacement > 0.5:
                self.last_real_location = current_loc
                self.last_real_time = time.time()
                self.last_movement_time = time.time()
            else:
                self.last_real_time = time.time()

        if time.time() - self.last_movement_time > 20.0:
            print("[ACC-Brain] EXIT TRIGGER: Car stuck for 20 seconds. Stopping car.")
            self.controller.stop_car()
            self.destroy_front_vehicle()
            return True

        loc = self.car.get_transform().location
        self.distance_run += self.last_location.distance(loc)
        self.last_location = loc

        if self.controller.lap_completed(self.distance_run):
            print("[ACC-Brain] EXIT TRIGGER: Episode finished (lap completed)!")
            self.controller.stop_car()
            self.destroy_front_vehicle()
            return True

        # -----------------------------------------------------------------
        # Resilient Front Vehicle Spawning (Executed on first step)
        # -----------------------------------------------------------------
        if self.step == 1:
            if not getattr(self, 'camera_aligned', False):
                try:
                    target_role = self.camera.getTopic().split('/')[-2]
                    for actor in self.world.get_actors():
                        if actor.parent and actor.parent.id == self.car.id:
                            if 'sensor.camera.rgb' in actor.type_id:
                                role_name = actor.attributes.get('role_name')
                                if role_name == target_role:
                                    actor.set_transform(self.camera_transform)
                                    print(f"[ACC-Brain-Dynamic] Re-aligned Inference RGB camera to {self.camera_transform}")
                                    self.camera_aligned = True
                except Exception as e:
                    print(f"[ACC-Brain-Dynamic] Warning: Could not align camera: {e}")

            if self.scenario in ("constant_speed", "erratic_speed") and not self.front_car_spawned:
                carla_map = self.world.get_map()
                ego_transform = self.car.get_transform()
                current_waypoint = carla_map.get_waypoint(ego_transform.location)

                distance = float(self.config.get("front_car_distance", 35.0)) if self.config else 35.0
                next_waypoints = current_waypoint.next(distance)

                if next_waypoints:
                    front_car_bp = self.world.get_blueprint_library().filter("vehicle.*")[1]
                    for attempt in range(3):
                        try:
                            spawn_distance = distance + (attempt * 5.0)
                            wps = current_waypoint.next(spawn_distance)
                            if not wps:
                                continue
                            target_waypoint = wps[0]
                            front_car_transform = target_waypoint.transform

                            spawn_transform = carla.Transform(
                                carla.Location(
                                    x=front_car_transform.location.x,
                                    y=front_car_transform.location.y,
                                    z=front_car_transform.location.z + 0.5 + (attempt * 0.3)
                                ),
                                front_car_transform.rotation
                            )
                            self.front_vehicle = self.world.spawn_actor(front_car_bp, spawn_transform)
                            print(f"[ACC-Brain] Successfully spawned front vehicle on attempt {attempt + 1} (distance: {spawn_distance}m)")
                            break
                        except Exception as spawn_err:
                            print(f"[ACC-Brain] Spawning attempt {attempt + 1} failed: {spawn_err}")

                    if self.front_vehicle:
                        try:
                            tm_port = int(os.environ.get('CARLA_PORT', 2000)) + 4000
                            self.tm = self.client.get_trafficmanager(tm_port)
                            world_sync = self.world.get_settings().synchronous_mode
                            self.tm.set_synchronous_mode(world_sync)
                            self.front_vehicle.set_autopilot(True, self.tm.get_port())

                            limit_kmh = self.front_vehicle.get_speed_limit()
                            if limit_kmh <= 0:
                                limit_kmh = 50.0

                            rep = getattr(self.controller, 'repetition_counter', 0) or 0
                            speed_options = [8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
                            start_speed = speed_options[rep % len(speed_options)]
                            self.front_car_target_speed_kmh = start_speed * 3.6

                            percentage = (1.0 - (self.front_car_target_speed_kmh / limit_kmh)) * 100
                            percentage = np.clip(percentage, -90.0, 90.0)
                            self.tm.vehicle_percentage_speed_difference(self.front_vehicle, float(percentage))
                            self.tm.auto_lane_change(self.front_vehicle, False)

                            self.tm.ignore_lights_percentage(self.front_vehicle, 100.0)
                            self.tm.ignore_signs_percentage(self.front_vehicle, 100.0)
                            self.tm.ignore_vehicles_percentage(self.front_vehicle, 100.0)
                            self.tm.ignore_walkers_percentage(self.front_vehicle, 100.0)
                            self.tm.distance_to_leading_vehicle(self.front_vehicle, 0.0)

                            self.front_car_spawned = True
                            print(f"[ACC-Brain] Front vehicle autopilot started at speed: {start_speed:.2f} m/s (target_kmh: {self.front_car_target_speed_kmh:.1f}, TM port: {self.tm.get_port()}, world_sync: {world_sync})")
                        except Exception as tm_err:
                            print(f"[ACC-Brain] Error setting autopilot for spawned front vehicle: {tm_err}")

        # -----------------------------------------------------------------
        # Erratic Speed Control Modulation (Modulate autopilot & hard-brake)
        # -----------------------------------------------------------------
        if self.scenario == "erratic_speed" and self.front_vehicle and self.front_vehicle.is_alive:
            phase = (self.step // 50) % 5

            if phase == 0:
                target_v = 15.0
                apply_hard_brake = False
            elif phase == 1:
                target_v = 0.0
                apply_hard_brake = True
            elif phase == 2:
                target_v = 22.0
                apply_hard_brake = False
            elif phase == 3:
                target_v = 8.0
                apply_hard_brake = False
            else:
                target_v = 0.0
                apply_hard_brake = True

            if apply_hard_brake:
                if self.front_vehicle.get_autopilot():
                    self.front_vehicle.set_autopilot(False)
                self.front_vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
                if self.step % 10 == 0:
                    print(f"[ACC-Brain-Erratic] Step {self.step}: Phase {phase} - Applying EMERGENCY BRAKING!")
            else:
                if not self.front_vehicle.get_autopilot():
                    try:
                        self.front_vehicle.set_autopilot(True, self.tm.get_port())
                    except Exception:
                        pass

                self.front_car_target_speed_kmh = target_v * 3.6
                limit_kmh = self.front_vehicle.get_speed_limit()
                if limit_kmh <= 0:
                    limit_kmh = 50.0
                percentage = (1.0 - (self.front_car_target_speed_kmh / limit_kmh)) * 100
                percentage = np.clip(percentage, -90.0, 90.0)
                try:
                    self.tm.vehicle_percentage_speed_difference(self.front_vehicle, percentage)
                except Exception:
                    pass
                if self.step % 10 == 0:
                    print(f"[ACC-Brain-Erratic] Step {self.step}: Phase {phase} - Autopilot driving at {target_v:.2f} m/s")

        # -----------------------------------------------------------------
        # Real-time Image Acquisition & Perception Pipeline
        # -----------------------------------------------------------------
        rgb_img_msg = self.seg_queue.get(timeout=1.0)
        while not self.seg_queue.empty():
            rgb_img_msg = self.seg_queue.get_nowait()

        if self.detection_mode in ['ground_truth_segmentation', 'semantic_gt', 'semantic_segmentation', 'gt_segmentation']:
            rgb_img_msg.convert(carla.ColorConverter.CityScapesPalette)
        array = np.frombuffer(rgb_img_msg.raw_data, dtype=np.uint8).reshape((rgb_img_msg.height, rgb_img_msg.width, 4))
        image = np.ascontiguousarray(array[:, :, :3][:, :, ::-1]).copy()
        if image is None:
            return False

        # 1. PERCEPTION
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        detection_mode = self.config.get('postprocessing_strategy', self.config.get('DetectionMode', 'yolop_v1_clean_optimized')) if self.config else 'yolop_v1_clean_optimized'

        if detection_mode in ['carla_perfect', 'carla_perfect_like_yolop']:
            if not hasattr(self, 'lane_detector'):
                from brains.CARLA.utils.lanes_detector import LaneDetector
                expected_size = self.sac_agent.observation_space.shape[0]
                if expected_size == 25:
                    projection_transform = carla.Transform(
                        carla.Location(x=-2.0, y=0.0, z=3.0),
                        carla.Rotation(pitch=-3.0, yaw=0.0, roll=0.0)
                    )
                    projection_fov = 90.0
                else:
                    projection_transform = self.camera_transform
                    projection_fov = float(self.fov)

                self.lane_detector = LaneDetector(self.car, self.map, self.world, [1], projection_transform, projection_fov, 10, expected_size=expected_size)
                self.lane_detector.detection_mode = detection_mode

            center_points, stacked_image, distance_to_center, _ = self.lane_detector.process_image(image)
            detected_center_lanes = center_points
            yolop_mask = np.zeros_like(image[:, :, 0])
            vis_image = stacked_image
            drivable_mask = np.zeros_like(image[:, :, 0])
            self.used_drivable_fallback = 0
        else:
            with torch.no_grad():
                if detection_mode in ['ground_truth_segmentation', 'semantic_gt', 'semantic_segmentation', 'gt_segmentation']:
                    res = detect_lanes_semantic_gt_agent(image)
                elif detection_mode == 'yolop_v1_clean_optimized':
                    res = detect_lanes_yolop_clean_optimized_agent(
                        image,
                        prev_left_contour=self.prev_left_contour,
                        prev_right_contour=self.prev_right_contour
                    )
                else:
                    raise ValueError(f"unsupported mode {detection_mode}")

            detected_center_lanes = res[2]
            yolop_mask = res[4]
            vis_image = res[6]
            self.prev_left_contour = res[9]
            self.prev_right_contour = res[10]
            self.used_drivable_fallback = res[11]
            drivable_mask = res[12] if len(res) >= 13 else (res[11] if len(res) == 12 else None)
            distance_to_center = res[1]

        final_curvature = calculate_max_curveture_from_centers(detected_center_lanes)
        mean_curvature = average_curvature_from_centers(detected_center_lanes)
        cam_h, cam_w, _ = image.shape
        states, x_centers_normalized, y_centers_normalized, self.prev_x_centers = CarlaObservationBuilder.normalize_centers_s2r(
            centers=detected_center_lanes,
            cam_w=cam_w,
            cam_h=cam_h,
            num_points=self.num_points,
            force_centered_centers=getattr(self, "force_centered_centers", False),
            smooth_output=getattr(self, "smooth_output", False),
            prev_x_centers=getattr(self, "prev_x_centers", None),
            return_prev_centers=True
        )

        v = self.car.get_velocity()
        speed = (v.x ** 2 + v.y ** 2 + v.z ** 2) ** 0.5
        w_angle = self.car.get_control().steer

        v = self.car.get_velocity()
        speed = (v.x ** 2 + v.y ** 2 + v.z ** 2) ** 0.5
        # Lag steering feedback by 2 steps to match RL-Studio's delayed state timing
        w_angle = float(self._steer_hist[-2]) if self.step > 2 else 0.0

        x_normalized = np.array(x_centers_normalized)
        deviated_points = np.sum(np.abs(x_normalized[:-4] - 0.5) > 0.1)

        # Speed planner
        if self.v_goal_planner == "gt_vgoal":
            raw_v_goal = calculate_v_goal_gt(mean_curvature, abs(distance_to_center), deviated_points, self.appended_states)
        elif self.v_goal_planner == "0707_vgoal":
            raw_v_goal = calculate_v_goal_0707(mean_curvature, abs(distance_to_center), deviated_points, speed)
        elif self.v_goal_planner in ("0508_extreme_conservative", "extreme_conservative"):
            from rl_studio.envs.carla.followlane.speed_planning import calculate_v_goal_extreme_conservative
            raw_v_goal = calculate_v_goal_extreme_conservative(
                mean_curvature,
                abs(distance_to_center),
                deviated_points,
                speed,
                ll_segment=yolop_mask,
                da_seg=drivable_mask,
                show_telemetry=False,
                town_name=self.map.name
            )
        else:
            raw_v_goal = calculate_v_goal(mean_curvature, abs(distance_to_center), deviated_points, speed)

        # 1. 10-step moving average (matches calculate_v_goal)
        self.v_goal_history.append(raw_v_goal)
        v_goal = float(np.mean(self.v_goal_history))

        # 2. 3-step moving average (matches apply_step: maxlen=3)
        self.v_goal_buffer.append(v_goal)
        v_goal = sum(self.v_goal_buffer) / len(self.v_goal_buffer)

        # 3. Asymmetric EMA (matches apply_step)
        if self.v_goal_filtered is None:
            self.v_goal_filtered = v_goal
        else:
            alpha = 0.85 if v_goal < self.v_goal_filtered else 0.35
            self.v_goal_filtered = alpha * v_goal + (1 - alpha) * self.v_goal_filtered
        v_goal = self.v_goal_filtered

        # Process LiDAR frame with road corridor filter
        if hasattr(self, '_latest_lidar_frame') and self._latest_lidar_frame is not None:
            self._process_latest_lidar_frame(self._latest_lidar_frame, detected_center_lanes)
            self._latest_lidar_frame = None

        # -----------------------------------------------------------------
        # State Vector Assembly (Strictly Aligned with FollowLaneCarlaS2RACC)
        # -----------------------------------------------------------------
        expected_size = self.sac_agent.observation_space.shape[0]

        st_vec = list(states)  # 20 elements (lane centers)
        st_vec.append(speed / 25.0)
        st_vec.append((v_goal - speed) / 25.0)  # Relative speed_error
        st_vec.append(w_angle)
        st_vec.append(self.last_action[0])
        st_vec.append(self.last_action[1])
        st_vec.append(float(getattr(self, 'used_drivable_fallback', 0)))

        # Pending action is self.action_buffer[-1] (the action currently waiting in the 1-slot queue)
        if expected_size in (29, 87):
            st_vec.append(self.action_buffer[-1][0])
            st_vec.append(self.action_buffer[-1][1])

        lidar_max_distance = float(self.config.get("lidar_max_distance", 50.0)) if self.config else 50.0
        st_vec.append(float(np.clip(self.lidar_front_distance / lidar_max_distance, 0.0, 1.0)))
        if self.step <= 10:
            print(f"[ACC-Brain-Obs-Debug] Step {self.step}: centers_x={list(np.round(st_vec[:5], 3))} speed={st_vec[20]:.3f}, spd_err={st_vec[21]:.3f}, w={st_vec[22]:.3f}, prev_a=[{st_vec[23]:.3f}, {st_vec[24]:.3f}], pend_a=[{st_vec[26]:.3f}, {st_vec[27]:.3f}], lidar={st_vec[28]:.3f}")

        # History stacking: If model expects 3-frame stacked state (81 or 87)
        if expected_size in (81, 87):
            if len(self.state_history) == 0:
                self.state_history.append(np.array(st_vec, dtype=np.float32))
                self.state_history.append(np.array(st_vec, dtype=np.float32))
                self.state_history.append(np.array(st_vec, dtype=np.float32))
            else:
                self.state_history.append(np.array(st_vec, dtype=np.float32))
            self.previous_states = np.concatenate(list(self.state_history), axis=0).astype(np.float32)
        else:
            self.previous_states = np.array(st_vec, dtype=np.float32)

        # Predict Action
        [action, _] = self.sac_agent.predict(self.previous_states, deterministic=True)

        # Sim-to-Real 1-step action delay buffer (matches FollowLaneCarlaS2R)
        applied_action = self.action_buffer.popleft()
        self.action_buffer.append([float(action[0]), float(action[1])])
        self.last_action = list(applied_action)
        self._steer_hist.append(float(applied_action[1]))
        self._steer_hist = self._steer_hist[-2:]

        if float(applied_action[0]) > 0:
            throttle = float(applied_action[0])
            brake = 0
        else:
            brake = -float(applied_action[0])
            throttle = 0

        steer = float(applied_action[1])

        # Apply controls to ego vehicle
        self.car.apply_control(carla.VehicleControl(throttle=throttle,
                                                    brake=brake,
                                                    steer=steer))

        # Sync ROS actuator state to avoid conflicting zero-control publishing
        if hasattr(self, 'motors') and self.motors is not None:
            try:
                self.motors.sendThrottle(throttle)
                self.motors.sendSteer(steer)
                self.motors.sendBrake(brake)
            except Exception:
                pass

        if VERBOSE_TRACING and self.step % 10 == 0:
            print(
                f"[ACC-Brain-Trace] Step: {self.step} | Scenario: {self.scenario} | "
                f"LIDAR Dist: {self.lidar_front_distance:.2f}m | RSS Speed Target: {self.target_speed:.2f} m/s | "
                f"Ego Speed: {speed:.2f} m/s | v_goal capped: {v_goal:.2f} m/s | Action: [{action[0]:.3f}, {action[1]:.3f}]"
            )

        # Progress reporting
        if self.distance_run - self.last_logged_distance >= 50.0:
            self.last_logged_distance = self.distance_run
            current_transform = self.car.get_transform()
            loc = current_transform.location
            print(f"[ACC-Brain] Car progressed {self.distance_run:.2f}m. Pos: ({loc.x:.1f}, {loc.y:.1f}, {loc.z:.1f})")

        # Record step timing
        t_exec_end = time.time()
        step_exec_duration = t_exec_end - t_start
        self.avg_speed = self.avg_speed + (speed - self.avg_speed) / self.step

        if self.step <= 15 or self.step % 20 == 0:
            exec_fps = 1.0 / max(step_exec_duration, 1e-4)
            print(
                f"[ACC-Brain-Time] Step: {self.step:4d} | Steer: {steer:+.3f} | Throttle: {throttle:+.3f} | "
                f"Speed: {speed * 3.6:4.1f} km/h (Goal: {v_goal * 3.6:4.1f}) | "
                f"Exec dt: {step_exec_duration*1000:.1f}ms ({exec_fps:.1f} FPS)"
            )

        # Visual telemetry HUD on frame_0
        debug_image = image.copy() if image is not None else np.zeros((720, 1280, 3), dtype=np.uint8)
        try:
            h_img, w_img = debug_image.shape[:2]
            panel_w = 580
            overlay = debug_image.copy()
            cv2.rectangle(overlay, (0, 0), (panel_w, h_img), (15, 15, 15), -1)
            cv2.addWeighted(overlay, 0.78, debug_image, 0.22, 0, debug_image)

            act_txt = f"Action: Thr={applied_action[0]:+.3f} Steer={applied_action[1]:+.3f}"
            pred_txt = f"Pred:   Thr={action[0]:+.3f} Steer={action[1]:+.3f}"
            spd_txt = f"Speed:  Ego={speed*3.6:4.1f}km/h Goal={v_goal*3.6:4.1f}km/h"
            cv2.putText(debug_image, act_txt, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 255, 255), 2)
            cv2.putText(debug_image, pred_txt, (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (200, 200, 200), 2)
            cv2.putText(debug_image, spd_txt, (15, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (100, 255, 100), 2)

            feature_labels = [f"X_{i}" for i in range(10)] + [f"Y_{i}" for i in range(10)]
            feature_labels += ["v_ego", "v_err", "w_ang", "p_thr", "p_str", "da_fb"]
            if expected_size in (29, 87):
                feature_labels += ["pend_t", "pend_s"]
            feature_labels += ["lidar"]

            obs_values = st_vec if isinstance(st_vec, list) else list(st_vec)
            n_bars = min(len(obs_values), len(feature_labels))
            y_start = 110
            bar_height = max(16, int((h_img - y_start - 15) / max(n_bars, 1)))
            bar_center_x = 420
            bar_half_len = 130

            for i in range(n_bars):
                val = float(obs_values[i])
                lbl = feature_labels[i]
                y_pos = y_start + i * bar_height

                cv2.line(debug_image, (bar_center_x, y_pos - bar_height // 2 + 2), (bar_center_x, y_pos + bar_height // 2 - 2), (180, 180, 180), 1)
                cv2.line(debug_image, (bar_center_x - bar_half_len, y_pos), (bar_center_x + bar_half_len, y_pos), (80, 80, 80), 1)

                val_clamped = max(-1.0, min(1.0, val))
                end_x = int(bar_center_x + val_clamped * bar_half_len)

                color = (50, 255, 50) if val_clamped >= 0 else (50, 70, 255)
                top_left = (min(bar_center_x, end_x), y_pos - (bar_height // 2) + 3)
                bot_right = (max(bar_center_x, end_x), y_pos + (bar_height // 2) - 3)
                cv2.rectangle(debug_image, top_left, bot_right, color, -1)

                # Text label: index, name and numerical value with large clear font
                txt = f"{i:02d} {lbl:<6}: {val:+.2f}"
                cv2.putText(debug_image, txt, (15, y_pos + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1,
                            cv2.LINE_AA)

                # 3. Draw the exact 10 normalized observation points (X_0..9, Y_0..9) on the camera view
            cv2.line(debug_image, (w_img // 2, 0), (w_img // 2, h_img), (100, 100, 100), 1)
            obs_pts = []
            for pt_idx in range(10):
                px = int(round(float(st_vec[pt_idx]) * w_img))
                py = int(round(float(st_vec[10 + pt_idx]) * h_img))
                if 0 <= px < w_img and 0 <= py < h_img:
                    obs_pts.append((px, py))
                    cv2.circle(debug_image, (px, py), 6, (255, 0, 255), -1)
                    cv2.putText(
                        debug_image, str(pt_idx), (px + 8, py + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
                    )
            if len(obs_pts) >= 2:
                cv2.polylines(debug_image, [np.array(obs_pts, dtype=np.int32)], False, (0, 255, 255), 2)
        except Exception as hud_err:
            pass

        self.update_frame('frame_0', debug_image)
        self.update_frame('frame_1', vis_image)
        self.update_pose(self.pose.getPose3d())
        return False

    def cleanup(self):
        """Clean up spawned actors and listeners before exiting."""
        try:
            if hasattr(self, 'seg_camera_actor') and self.seg_camera_actor:
                try:
                    self.seg_camera_actor.stop()
                except Exception:
                    pass
                try:
                    self.seg_camera_actor.destroy()
                except Exception:
                    pass
                self.seg_camera_actor = None
        except Exception:
            pass

        try:
            if hasattr(self, 'lidar_sensor') and self.lidar_sensor:
                try:
                    self.lidar_sensor.stop()
                except Exception:
                    pass
                try:
                    self.lidar_sensor.destroy()
                except Exception:
                    pass
                self.lidar_sensor = None
        except Exception:
            pass

        try:
            self.destroy_front_vehicle()
        except Exception:
            pass

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass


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
            continue

        cos_theta = np.clip(np.dot(v1, v2) / (norm_v1 * norm_v2), -1.0, 1.0)
        angle = np.arccos(cos_theta)

        total_angle += angle

    return total_angle