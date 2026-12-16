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

from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import detect_lanes_yolop_clean_optimized_agent
from rl_studio.envs.carla.utils.observation_builder import CarlaObservationBuilder
from rl_studio.envs.carla.utils.ground_truth.camera_geometry import get_matrix_global, get_intrinsic_matrix, project_polyline
# from brains.CARLA.utils.lanes_detector_yolopv2 import LaneDetector as LaneDetectorYolop
# from brains.CARLA.utils.lanes_detector import LaneDetector as LaneDetector
# from brains.CARLA.utils.lane_detector_paper_1_backup import LaneDetector

from utils.constants import DATASETS_DIR, ROOT_PATH

# from brains.CARLA.utils.modified_tensorboard import ModifiedTensorBoard
from stable_baselines3.common.noise import NormalActionNoise


GENERATED_DATASETS_DIR = ROOT_PATH + '/' + DATASETS_DIR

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

# def calculate_v_goal_july2026(cumulative_angle, center_distance, deviated_points, current_v):
#     """Aligned v_goal calculation matching followlane_carla_sb_3.py (July 2026 training env).
#        Kept for older YOLOP July 2026 training models.
#     """
#     curvature_threshold = 0.4
#     effective_angle = max(0, cumulative_angle - curvature_threshold)
#     curvature_penalty = 35.0 * effective_angle
# 
#     deviation_penalty = 0.0
#     if deviated_points >= 2:
#         deviation_penalty = 2.0 + 1.0 * (deviated_points - 2)
# 
#     dist_penalty = abs(center_distance) * 10.0
# 
#     v_goal = 22.0 - curvature_penalty - deviation_penalty - dist_penalty
#     v_goal = np.clip(v_goal, 4.0, 22.0)
#     return v_goal

def calculate_v_goal_gt(mean_curvature, center_distance, deviated_points, appended_states=10):
    """
    Ground Truth v_goal calculation from original backup code.
    Designed for higher speed, larger curvature thresholds, and step-wise penalties.
    Used for postprocessing_strategy: carla_perfect (gt_vgoal).
    """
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
    """
    Tuned speed planner configured for:
    - 90 km/h (25.0 m/s) on straights (angle < 65 degrees)
    - 30-40 km/h (approx 35 km/h) in slight curves (angle 76 - 83 degrees)
    - 10 km/h (2.78 m/s) floor in sharp curves (angle >= 91 degrees)
    """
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
    """
    Deprecated conservative speed planner (as of 0707).
    Triggers early and steep curve slowdowns down to a safe cornering floor of 3.0 m/s.
    """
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
                # If we have multiple configurations, try to find the one matching the active model path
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
        # self.detection_mode = 'carla_perfect_like_yolop'
        self.visualize = config.get("visualize", False) if config else False
        self.log_locations = config.get("LogLocations", False) if config else False
        self.NON_DETECTED = -1
        self.appended_states = 10

        self.LANE_JUMP_THRESHOLD = 0.15 # Normalized distance threshold for lane center jump detection
        self.consecutive_jumps = 0
        self.capture_broken_imgs = False
        self.last_raw_image = None
        self.last_x_centers = None

        self.client.set_timeout(10.0)
        print(f"\n maps in carla 0.9.13: {self.client.get_available_maps()}\n")
        self.controller = handler.controller

        self.world = self.client.get_world()
        self.map = self.world.get_map()

        # Detect and log CARLA simulator sync mode without overwriting carla_ros_bridge master settings
        try:
            delta_sec = float(config.get('FixedDeltaSeconds', 0.1))
            settings = self.world.get_settings()
            print(f"[Brain-YOLOP] Current CARLA Settings: synchronous_mode={settings.synchronous_mode}, fixed_delta_seconds={settings.fixed_delta_seconds}")
            if settings.synchronous_mode:
                if settings.fixed_delta_seconds != delta_sec:
                    settings.fixed_delta_seconds = delta_sec
                    self.world.apply_settings(settings)
                    print(f"[Brain-YOLOP] Aligned CARLA fixed_delta_seconds to {delta_sec}")
            else:
                print(f"[Brain-YOLOP] Simulator is running in asynchronous mode.")
        except Exception as e:
            print(f"[Brain-YOLOP] Warning: Could not inspect or adjust CARLA settings: {e}")

        # Align camera_0 to config CameraTransform
        if hasattr(self.controller, 'ego_vehicle') and self.controller.ego_vehicle is not None:
            self.car = self.controller.ego_vehicle
        else:
            for _ in range(30):
                for v in self.world.get_actors().filter('vehicle.*'):
                    if v.attributes.get('role_name') == 'ego_vehicle' or len(self.world.get_actors().filter('vehicle.*')) == 1:
                        self.car = v
                        break
                if self.car: break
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
                            print(f"[Brain] Aligned Inference RGB camera {actor.id} ({role_name}) to {camera_transform}")
                            self.camera_aligned = True
        except Exception as e:
            print(f"[Brain] Warning: Could not selectively align camera: {e}")

        self.speedometer = sensors.get_speed('speedometer_0')
        self.wheel = sensors.get_wheel('wheel')
        self.v_goal_sma_len = int(config.get('VGoalSMALen', 10)) if config else 10
        self.v_goal_buffer = deque(maxlen=self.v_goal_sma_len)
        self.v_goal_planner = config.get('v_goal_planner', 'yolop_vgoal')
        self.v_goal_filtered = None

        self.pose = sensors.get_pose3d('pose3d_0')

        self.previous_time = time.time()
        self.last_control_time = 0
        self.last_action = [0, 0]
        self.last_applied_control = carla.VehicleControl(throttle=0, steer=0, brake=0)

        # S2R 1-step action delay buffer and state trackers (Sim-to-Real Option C)
        self.action_buffer = deque([[0.0, 0.0]], maxlen=1)
        self.applied_action = [0.0, 0.0]
        self.pending_action = [0.0, 0.0]
        self.v_goal_history = deque(maxlen=10)
        self.force_centered_centers = config.get('ForceCenteredCenters', False) if config else False

        self.motors = actuators.get_motor('motors_0')
        self.handler = handler
        self.config = config

        self.threshold_image = np.zeros((640, 360, 3), np.uint8)
        self.color_image = np.zeros((640, 360, 3), np.uint8)
        self.lock = threading.Lock()
        self.threshold_image_lock = threading.Lock()
        self.color_image_lock = threading.Lock()
        self.cont = 0
        self.iteration = 0
        self.step = 0
        self.previous_states = [0] * 26
        self.used_drivable_fallback = 0

        self.avg_speed = 0
        self.start_time = time.time()
        self.last_movement_time = time.time()
        self.last_movement_distance = 0.0
        self.last_logged_distance = 0.0

        # self.detection_mode = 'lane_detector'

        self.previous_v = None
        self.previous_w = None
        self.previous_w_normalized = None

        self.tensorboard = None

        self.distance_run = 0.0
        self.last_location = self.car.get_transform().location
        self.last_carla_frame = 0
        self.next_spatial_log_dist = 0.0

        if config and 'filename' in config:
            filename = config['filename']
        else:
            filename = 'brains/CARLA/followlane_yolop/config/config_inference_followlane_sb_sac_f1_carla.yaml'

        print(filename)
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

        # self.x_row = [350, 380, 410, 460, 500] # TODO Read from config
        self.x_row = self.get_states_rows(config_file)

        self.fov = float(config.get('CameraFOV', 130))
        self.n_points = 10

        # Dynamically set camera parameters based on configured CameraFOV for precise geometry and lane reconstruction
        try:
            from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import set_camera_config, CameraConfig
            if str(config.get('CameraFOV', 80)) in ["110"]:
                set_camera_config(CameraConfig.NEW_CAM)
            else:
                set_camera_config(CameraConfig.OLD_CAM)
        except Exception as e:
            print(f"[Brain] Warning: Could not set camera configuration from perceptions_benchmark_automatic: {e}")

        # Stabilizing perception flags (matching RL-Studio S2R config)
        self.force_centered_centers = config.get("force_centered_centers", True) if config else True
        self.use_bell_weights = config.get("use_bell_weights", True) if config else True
        os.environ["USE_BELL_WEIGHTS"] = "true" if self.use_bell_weights else "false"
        self.smooth_output = config.get("smooth_output", False) if config else False
        print(f"[Brain-S2R] Perception stabilizers initialized: force_centered_centers={self.force_centered_centers}, USE_BELL_WEIGHTS={os.environ['USE_BELL_WEIGHTS']}, smooth_output={self.smooth_output}")

        # self.lane_detector_yolop = LaneDetectorYolop(self.n_points)
        # self.lane_detector = LaneDetector(self.car,
        #                                   self.map,
        #                                   self.world,
        #                                   self.x_row,
        #                                   camera_transform,
        #                                   self.fov,
        #                                   self.n_points)


        params = InferenceExecutorValidator(**inference_params)
        inference_file = params.inference["params"]["inference_tf_model_name"]
        if self.config and 'ModelPath' in self.config:
            inference_file = self.config['ModelPath']
        elif handler and hasattr(handler, 'model') and handler.model:
            inference_file = handler.model
            
        if inference_file.endswith('.zip'):
            inference_file = inference_file[:-4]
            
        self.sac_agent = SAC.load(inference_file, device="auto" if self.gpu else "cpu")

        # Dynamically size self.previous_states to match the model's actual expected shape
        expected_size = self.sac_agent.observation_space.shape[0]
        self.previous_states = [0] * expected_size
        self.state_history = deque(maxlen=3)

        # Determine camera resolution and fov dynamically based on model expected size (640x512 for 25-element perfect ground truth model!)
        if expected_size == 25 and self.detection_mode in ['carla_perfect', 'carla_perfect_like_yolop']:
            cam_w, cam_h = '640', '512'
            cam_fov = '90'
        else:
            cam_w, cam_h = '1280', '720'
            cam_fov = str(config.get('CameraFOV', 130)) if config else '130'

        blueprint_library = self.world.get_blueprint_library()
        seg_camera_bp = blueprint_library.find('sensor.camera.rgb')
        seg_camera_bp.set_attribute('image_size_x', cam_w)
        seg_camera_bp.set_attribute('image_size_y', cam_h)
        seg_camera_bp.set_attribute('fov', cam_fov)
        
        self.seg_camera_actor = self.world.spawn_actor(seg_camera_bp, self.camera_transform, attach_to=self.car)
        self.seg_queue = queue.Queue()
        self.seg_camera_actor.listen(self.seg_queue.put)

        # Town04 multiple

        print("SAC initialized!")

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

    def get_states_rows(self, config_file: dict) -> dict:
        return  config_file["states"][config_file["settings"]["states"]][0]

    def update_frame(self, frame_id, data):
        """Update the information to be shown in one of the GUI's frames.

        Arguments:
            frame_id {str} -- Id of the frame that will represent the data
            data {*} -- Data to be shown in the frame. Depending on the type of frame (rgbimage, laser, pose3d, etc)
        """
        self.handler.update_frame(frame_id, data)

    def update_pose(self, pose_data):
        self.handler.update_pose3d(pose_data)

    def show_image(self, name, image):
        # cv2.imshow from background daemon thread causes Segmentation Fault in X11.
        # All visualizations are already safely handled by self.update_frame().
        pass

    def execute(self):
        t_start = time.time()
        
        if self.step == 0:
            self.start_time = time.time()
            self.last_movement_time = time.time()
            self.last_movement_distance = 0.0
            self.last_real_location = self.car.get_transform().location
            self.last_real_time = time.time()

            init_transform = self.car.get_transform()
            init_loc = init_transform.location
            init_rot = init_transform.rotation
            print(f"\n[YOLOP-Brain-Execute] EPISODE START - Car Initial Position: x={init_loc.x:.4f}, y={init_loc.y:.4f}, z={init_loc.z:.4f} | Roll={init_rot.roll:.4f}, Pitch={init_rot.pitch:.4f}, Yaw={init_rot.yaw:.4f}\n")

            self.action_buffer = deque([[0.0, 0.0]])
            self.applied_action = [0.0, 0.0]
            self.pending_action = [0.0, 0.0]
            self.last_action = [0.0, 0.0]
            self.v_goal_history.clear()
            self.state_history.clear()
            self.v_goal_buffer.clear()
            self.v_goal_filtered = None

        self.step += 1
        if not self.car.is_alive:
            print(f"[YOLOP-Brain-Execute] EXIT TRIGGER: Car is not alive! is_alive={self.car.is_alive}")
            return True

        loc = self.car.get_transform().location
        self.distance_run += self.last_location.distance(loc)
        self.last_location = loc
        
        # Stuck checks (robust displacement-based detection over 2-second windows)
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
            print(f"[YOLOP-Brain-Execute] EXIT TRIGGER: Car stuck for 20 seconds. Stopping car.")
            self.controller.stop_car()
            return True

        if self.controller.lap_completed(self.distance_run):
            print(f"[YOLOP-Brain-Execute] EXIT TRIGGER: Episode finished (lap completed)!")
            self.controller.stop_car()
            return True

        if self.step == 1:
            # Robust dynamic alignment backup on first simulation step (defeats ROS bridge race conditions)
            if not getattr(self, 'camera_aligned', False):
                try:
                    target_role = self.camera.getTopic().split('/')[-2]
                    for actor in self.world.get_actors():
                        if actor.parent and actor.parent.id == self.car.id:
                            if 'sensor.camera.rgb' in actor.type_id:
                                role_name = actor.attributes.get('role_name')
                                if role_name == target_role:
                                    actor.set_transform(self.camera_transform)
                                    print(f"[Brain-Dynamic] Re-aligned Inference RGB camera {actor.id} ({role_name}) to {self.camera_transform}")
                                    self.camera_aligned = True
                except Exception as e:
                    print(f"[Brain-Dynamic] Warning: Could not selectively align camera dynamically: {e}")

        # Retrieve the perfect aligned 1280x720 RGB image directly from dynamically spawned camera queue
        t_acq_start = time.time()
        rgb_img_msg = self.seg_queue.get(timeout=2.0)
        # Ensure we wait for a genuinely new CARLA sensor frame generated after the latest tick
        while getattr(rgb_img_msg, 'frame', 0) <= getattr(self, 'last_carla_frame', 0):
            try:
                rgb_img_msg = self.seg_queue.get(timeout=0.2)
            except queue.Empty:
                break
        # Drain any older frames to get the absolute freshest one
        while not self.seg_queue.empty():
            candidate = self.seg_queue.get_nowait()
            if getattr(candidate, 'frame', 0) > getattr(rgb_img_msg, 'frame', 0):
                rgb_img_msg = candidate
        self.last_carla_frame = getattr(rgb_img_msg, 'frame', 0)

        # Parse raw BGRA byte buffer from CARLA into BGR NumPy image (matches training BGR representation exactly)
        image_rgba = np.frombuffer(rgb_img_msg.raw_data, dtype=np.uint8).reshape((rgb_img_msg.height, rgb_img_msg.width, 4))
        image = image_rgba[:, :, :3].copy()
        t_acq_end = time.time()
        if image is None:
            return False

        # --- LATENCY AND AGE TRACING (Investigation Goals 1 & 2) ---
        import rospy
        ros_now = rospy.Time.now()
        seq = getattr(rgb_img_msg, 'frame', 0)
        stamp_sec = getattr(rgb_img_msg, 'timestamp', 0)
        stamp = rospy.Time.from_sec(stamp_sec)

        # Use global toggle check
        if VERBOSE_TRACING:
            if stamp:
                latency = (ros_now - stamp).to_sec() * 1000.0
                print(f"[ASYNC-TRACER] IMAGE STATS: Sequence={seq} | Stamp={stamp.to_sec():.4f} | ROS Now={ros_now.to_sec():.4f} | Latency={latency:.2f} ms")

            # 2. CARLA Simulation Speed (Goal 5)
            try:
                snapshot = self.world.get_snapshot()
                frame = snapshot.frame
                elapsed = snapshot.timestamp.elapsed_seconds
                delta = snapshot.timestamp.delta_seconds
                carla_fps = 1.0 / delta if delta > 0 else 0
                print(f"[ASYNC-TRACER] CARLA Snapshot: Frame={frame} | Sim Time={elapsed:.4f}s | Delta={delta:.4f}s ({carla_fps:.1f} FPS)")
            except Exception:
                pass

        # 1. PERCEPTION
        t_perception_start = time.time()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        detection_mode = self.config.get('postprocessing_strategy', self.config.get('DetectionMode', 'yolop_v1_clean_optimized')) if self.config else 'yolop_v1_clean_optimized'
        
        if detection_mode in ['carla_perfect', 'carla_perfect_like_yolop']:
            if not hasattr(self, 'lane_detector'):
                from brains.CARLA.utils.lanes_detector import LaneDetector
                expected_size = self.sac_agent.observation_space.shape[0]
                if expected_size == 25:
                    # Legacy perfect model always expects projection from the backup camera transform and FOV 90.0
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
            candidates_viz = stacked_image
            drivable_mask = np.zeros_like(image[:, :, 0])
            self.used_drivable_fallback = 0
        else:
            with torch.no_grad():
                if detection_mode == 'yolop_v1_clean_optimized':
                    res = detect_lanes_yolop_clean_optimized_agent(
                        image,
                        prev_left_contour=self.prev_left_contour,
                        prev_right_contour=self.prev_right_contour
                    )
                elif detection_mode == 'yolop_v1_clean':
                    res = detect_lanes_yolop_clean_agent(
                        image,
                        prev_left_contour=self.prev_left_contour,
                        prev_right_contour=self.prev_right_contour
                    )
                elif detection_mode == 'yolop_v1_drivable':
                    res = detect_lanes_yolop_drivable_agent(
                        image,
                        prev_right_contour=self.prev_right_contour
                    )
                else:
                    res = detect_lanes_yolop_hybrid_agent(
                        image,
                        prev_left_contour=self.prev_left_contour,
                        prev_right_contour=self.prev_right_contour
                    )

            # Unpack results cleanly
            detected_center_lanes = res[2]
            yolop_mask = res[4]
            vis_image = res[6]
            candidates_viz = res[8]
            self.prev_left_contour = res[9]
            self.prev_right_contour = res[10]
            self.used_drivable_fallback = res[11]
            drivable_mask = res[12] if len(res) >= 13 else (res[11] if len(res) == 12 else None)
            distance_to_center = res[1]

        t_perception_end = time.time()

        final_curvature = calculate_max_curveture_from_centers(detected_center_lanes)
        mean_curvature = average_curvature_from_centers(detected_center_lanes)
        cam_h, cam_w, channels = image.shape
        states, x_centers_normalized, y_normalized, self.prev_x_centers = CarlaObservationBuilder.normalize_centers_s2r(
            centers=detected_center_lanes,
            cam_w=cam_w,
            cam_h=cam_h,
            num_points=self.appended_states,
            force_centered_centers=getattr(self, "force_centered_centers", True),
            smooth_output=getattr(self, "smooth_output", False),
            prev_x_centers=getattr(self, "prev_x_centers", None),
            return_prev_centers=True
        )

        jump_detected = False
        current_x_centers = np.array(x_centers_normalized)
        # if self.last_x_centers is not None:
            # Only compare points that are valid in both frames
            # valid_mask = (current_x_centers != self.NON_DETECTED) & (self.last_x_centers != self.NON_DETECTED)
            # if np.any(valid_mask):
            #     x_differences = np.abs(current_x_centers - self.last_x_centers)
            #     x_differences_valid = x_differences[valid_mask]
            #
            #     dynamic_jump_threshold = self.LANE_JUMP_THRESHOLD + (self.consecutive_jumps * 0.02)
            #
            #     if np.any(x_differences_valid > dynamic_jump_threshold):
            #         jump_detected = True
            #         max_diff = np.max(x_differences_valid)
            #         print(f"[JUMP DETECTED] Max Shift: {max_diff:.4f} > Threshold: {dynamic_jump_threshold:.4f}")

        # if jump_detected:
        #     self.consecutive_jumps += 1
        #     reason = "Jumped"
        #     if self.capture_broken_imgs:
        #         img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/jump_{reason}_{int(time.time()*1000)}.png"
        #         os.makedirs(os.path.dirname(img_path), exist_ok=True)
        #         cv2.imwrite(img_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        #         if self.last_raw_image is not None:
        #             cv2.imwrite(img_path.replace('.png', '_prev.png'), cv2.cvtColor(self.last_raw_image, cv2.COLOR_RGB2BGR))
        # else:
        #     self.consecutive_jumps = 0

        self.last_x_centers = current_x_centers
        self.last_raw_image = image

        v = self.car.get_velocity()
        speed = (v.x ** 2 + v.y ** 2 + v.z ** 2) ** 0.5
        w_angle = self.car.get_control().steer

        x_normalized = np.array(x_centers_normalized)
        # Exclude the 4 lowest points (closest to the hood) to prevent premature braking (matches RL-Studio)
        deviated_points = np.sum(np.abs(x_normalized[:-4] - 0.5) > 0.1)

        # Dynamically choose speed planner based on self.v_goal_planner configuration setting
        if self.v_goal_planner == "gt_vgoal":
            v_goal_now = calculate_v_goal_gt(mean_curvature, abs(distance_to_center), deviated_points, self.appended_states)
        elif self.v_goal_planner == "0707_vgoal":
            v_goal_now = calculate_v_goal_0707(mean_curvature, abs(distance_to_center), deviated_points, speed)
        elif self.v_goal_planner in ("0508_extreme_conservative", "extreme_conservative"):
            from rl_studio.envs.carla.followlane.speed_planning import calculate_v_goal_extreme_conservative
            v_goal_now = calculate_v_goal_extreme_conservative(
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
            # Default to yolop_vgoal (our latest, less conservative telemetry-tuned planner)
            v_goal_now = calculate_v_goal(mean_curvature, abs(distance_to_center), deviated_points, speed)

        # 10-step history moving average (matches RL-Studio calculate_v_goal)
        self.v_goal_history.append(v_goal_now)
        v_goal_smoothed = float(np.mean(self.v_goal_history))

        self.v_goal_buffer.append(v_goal_smoothed)
        v_goal = sum(self.v_goal_buffer) / len(self.v_goal_buffer)

        # 6. STATE VECTOR
        expected_size = self.sac_agent.observation_space.shape[0]

        # Smooth out v_goal with an Exponential Moving Average (EMA) (only for modern models)
        if expected_size >= 26:
            if self.v_goal_filtered is None:
                self.v_goal_filtered = v_goal
            else:
                # Safe, proactive asymmetric filtering: brake instantly, accelerate smoothly!
                if v_goal < self.v_goal_filtered:
                    alpha = 0.85  # Decelerate instantly for safety
                else:
                    alpha = 0.15  # Accelerate comfortably for smooth transit
                self.v_goal_filtered = alpha * v_goal + (1 - alpha) * self.v_goal_filtered
            v_goal = self.v_goal_filtered
        
        # Build SAC state vector
        if expected_size in (78, 84):
            if self.step == 1:
                st_vec = list(states)  # 20 elements
                # Matches RL-Studio doReset() state initialization:
                # [speed/25=0, speed_err/25=0, w_angle=0, action[0]=0, action[1]=v_goal/25, fallback=0, (pending[0]=0, pending[1]=0)]
                st_vec.append(0.0)
                st_vec.append(0.0)
                st_vec.append(0.0)
                st_vec.append(0.0)
                st_vec.append(v_goal / 25.0)
                st_vec.append(float(self.used_drivable_fallback))
                if expected_size == 84:
                    st_vec.append(0.0)
                    st_vec.append(0.0)
                self.applied_action = [0.0, 0.0]
                self.pending_action = [0.0, 0.0]
                self.last_action = [0.0, 0.0]
            else:
                st_vec = list(states)  # 20 elements
                st_vec.append(speed / 25.0)
                st_vec.append((v_goal - speed) / 25.0)
                st_vec.append(w_angle)
                st_vec.append(self.applied_action[0])
                st_vec.append(self.applied_action[1])
                st_vec.append(float(self.used_drivable_fallback))
                if expected_size == 84:
                    # In RL-Studio FollowLaneCarlaS2R, appends pending action
                    st_vec.append(self.pending_action[0])
                    st_vec.append(self.pending_action[1])
        elif expected_size == 25:
            st_vec = list(states)
            st_vec.append(speed / 25)
            st_vec.append(w_angle)
            st_vec.append(self.last_action[0])
            st_vec.append(self.last_action[1])
            st_vec.append(v_goal / 25)
        elif expected_size == 26:
            st_vec = list(states)
            st_vec.append(speed / 25)
            st_vec.append(v_goal / 25)
            st_vec.append(w_angle)
            st_vec.append(self.last_action[0])
            st_vec.append(self.last_action[1])
            st_vec.append(float(self.used_drivable_fallback))
        else:
            st_vec = list(states)

        # History queue logic for 3-frame stacking
        if expected_size in (78, 84):
            if len(self.state_history) == 0:
                # Initialize the stack
                self.state_history.append(np.array(st_vec))
                self.state_history.append(np.array(st_vec))
                self.state_history.append(np.array(st_vec))
            else:
                self.state_history.append(st_vec)
            self.previous_states = np.concatenate([np.array(x) for x in self.state_history]).astype(np.float32)
        else:
            self.previous_states = np.array(st_vec).astype(np.float32)

        # Predict action
        t_predict_start = time.time()
        # print(f"[DEBUG-STATES] State vector: {[round(float(x), 4) for x in self.previous_states]}")
        [action, _] = self.sac_agent.predict(self.previous_states, deterministic=True)
        t_predict_end = time.time()

        # Sim-to-Real Action Application:
        # --------------------------------------------------------------------------------------------------
        # TOGGLE: Uncomment ONE of the two blocks below to test Instant Action vs 1-Step Buffer
        # --------------------------------------------------------------------------------------------------
        # OPTION 1 (INSTANT ACTION - NO 1-STEP BUFFER DELAY):
        # action_to_apply = action
        # self.applied_action = action
        # self.pending_action = action

        # OPTION 2 (DEFAULT 1-STEP DELAY BUFFER - matches RL-Studio FollowLaneCarlaS2R Option C):
        if expected_size == 84:
            action_to_apply = self.action_buffer.popleft()
            self.action_buffer.append(action)
            self.applied_action = action_to_apply
            self.pending_action = action
        else:
            action_to_apply = action
            self.applied_action = action
            self.pending_action = action
        # --------------------------------------------------------------------------------------------------
        self.last_action = action_to_apply

        # print(f"[DEBUG-SPEED] V_Goal: {v_goal:.2f} m/s | Speed: {speed:.2f} m/s | Action Throttle: {action_to_apply[0]:.4f}")

        if float(action_to_apply[0]) > 0:
            throttle = float(action_to_apply[0])
            brake = 0
        else:
            brake = -float(action_to_apply[0])
            throttle = 0

        steer = float(action_to_apply[1])

        # Always apply the last calculated control
        t_control_start = time.time()
        self.car.apply_control(carla.VehicleControl(throttle=throttle,
                                                    brake=brake,
                                                    steer=steer))
        t_control_end = time.time()

        # Non-blocking snapshot to read current simulation state without stalling
        executed_snapshot = self.world.get_snapshot()
        t_sim_executed = time.time()
        exec_frame = getattr(executed_snapshot, 'frame', 'N/A')

        current_ctrl = self.car.get_control()
        dt_brain_ms = (t_control_end - t_acq_start) * 1000.0
        dt_sim_exec_ms = (t_sim_executed - t_control_end) * 1000.0
        dt_total_ms = (t_sim_executed - t_acq_start) * 1000.0

        applied_throttle = throttle if throttle > 0 else -brake
        print(f"[LATENCY-TRACE] Step: {self.step:03d} | ImgFrame: {getattr(rgb_img_msg, 'frame', 'N/A')} -> ExecFrame: {exec_frame} | "
              f"Brain Delay: {dt_brain_ms:5.1f}ms | Snapshot Delay: {dt_sim_exec_ms:5.1f}ms | Total Pipeline: {dt_total_ms:5.1f}ms | "
              f"Applied: [thr={applied_throttle:5.2f}, str={steer:5.2f}] | ReadBack: [thr={current_ctrl.throttle:5.2f}, str={current_ctrl.steer:5.2f}]")

        # Structured comparison log (matches RL-Studio format)
        if self.step <= 25 or self.step % 10 == 0:
            print(f"[BEHAVIOR-STEP] Step: {self.step:02d} | Speed: {speed:.2f} m/s | v_goal: {v_goal:.2f} | Action: {[round(float(a), 3) for a in action]} | AppliedToCar: [{applied_throttle:.3f}, {steer:.3f}] | Frame[-8:]: {[round(float(x), 3) for x in st_vec[-8:]]}")

        # Spatial comparison log (every 10 meters)
        if self.distance_run >= getattr(self, 'next_spatial_log_dist', 0.0):
            self.next_spatial_log_dist = self.distance_run + 10.0
            cur_trans = self.car.get_transform()
            cur_loc = cur_trans.location
            cur_rot = cur_trans.rotation
            x_pts = [round(float(x), 3) for x in x_centers_normalized]
            print(f"[SPATIAL-TRACE] Dist: {self.distance_run:6.1f}m | Loc: ({cur_loc.x:6.1f}, {cur_loc.y:6.1f}, yaw: {cur_rot.yaw:5.1f}) | Speed: {speed:5.2f} m/s | v_goal: {v_goal:5.2f} | w_angle: {w_angle:6.3f} | AppliedToCar: [{applied_throttle:5.3f}, {steer:6.3f}] | x_centers: {x_pts}")

        # --- END-TO-END TIMING PIPELINE (Investigation Goal 4 & 6) ---
        acquisition = (t_acq_end - t_acq_start) * 1000.0
        perception = (t_perception_end - t_perception_start) * 1000.0
        predict = (t_predict_end - t_predict_start) * 1000.0
        control = (t_control_end - t_control_start) * 1000.0
        total_time = (time.time() - t_start) * 1000.0
        
        if VERBOSE_TRACING:
            print(f"[ASYNC-TRACER] Stage Timings: acquisition={acquisition:.1f}ms | perception={perception:.1f}ms | predict={predict:.1f}ms | control={control:.1f}ms | total={total_time:.1f}ms")
            print(f"[ASYNC-TRACER] Actuation Delay: Control throttle={throttle:.4f}, steer={steer:.4f} sent to CARLA at Frame={frame if 'frame' in locals() else 'N/A'} (Image source Seq={seq})")

        # Add periodic location logging to gather new spawn points
        if self.distance_run - self.last_logged_distance >= 50.0:
            self.last_logged_distance = self.distance_run
            # print(f"car progressed {self.distance_run:.2f}")
            current_transform = self.car.get_transform()
            loc = current_transform.location
            rot = current_transform.rotation
            # print(f"[STEP {self.step}] Current Position: {loc.x:.2f}, {loc.y:.2f}, {loc.z:.2f}, {rot.roll:.2f}, {rot.pitch:.2f}, {rot.yaw:.2f}")

        # To calculate distance to center on inference we use the 5 lowest points to reduce curve noise
        self.avg_speed = self.avg_speed + (speed - self.avg_speed) / self.step

        # --- UPDATE BEHAVIORMETRICS GUI ---
        # Show YOLOP raw binary output in Frame 0
        yolop_raw_rgb = safe_rgb_image(yolop_mask, fallback_img=image)

        # Show the final path visualization in Frame 1
        vis_image_rgb = safe_rgb_image(vis_image, fallback_img=image)
        
        # Overlay target speed (v_goal) and actual vehicle speed on frame_1 visualization
        text_str = f"v_goal: {v_goal:.2f} m/s | speed: {speed:.2f} m/s"
        cv2.putText(
            vis_image_rgb,
            text_str,
            (30, 50),                      # Position in top-left corner
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,                           # Font scale
            (0, 255, 0),                   # High-visibility Green color
            3,                             # Thickness
            cv2.LINE_AA
        )

        # Show the drivable area mask (or candidate fallback) in Frame 2
        drivable_mask_rgb = safe_rgb_image(drivable_mask if drivable_mask is not None else candidates_viz, fallback_img=image)

        self.update_frame('frame_0', yolop_raw_rgb)      # Raw YOLOP mask
        self.update_frame('frame_1', vis_image_rgb)      # Final Path visualization
        self.update_frame('frame_2', drivable_mask_rgb)  # Drivable Area or Candidate viz

        # Make spectator camera follow the vehicle dynamically from a Bird's Eye View (BEV) straight above
        try:
            spectator = self.world.get_spectator()
            car_transform = self.car.get_transform()
            spectator_location = car_transform.location + carla.Location(z=30.0)
            spectator_rotation = car_transform.rotation
            spectator_rotation.pitch = -90.0
            spectator_rotation.roll = 0.0
            spectator.set_transform(carla.Transform(spectator_location, spectator_rotation))
        except Exception:
            pass

        return False

    def __del__(self):
        try:
            if hasattr(self, 'seg_camera_actor') and self.seg_camera_actor:
                self.seg_camera_actor.destroy()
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
            continue  # skip degenerate segment

        cos_theta = np.clip(np.dot(v1, v2) / (norm_v1 * norm_v2), -1.0, 1.0)
        angle = np.arccos(cos_theta)  # radians

        total_angle += angle

    return total_angle  # in radians
