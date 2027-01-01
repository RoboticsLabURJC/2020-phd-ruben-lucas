#!/usr/bin/python
# -*- coding: utf-8 -*-
import os
import sys
import queue
import csv
import cv2
import math
import numpy as np
import threading
import time
from PIL import Image
from sklearn.linear_model import LinearRegression
import carla
from collections import deque

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from stable_baselines3 import PPO

import torch
from collections import Counter

import random
import yaml
from albumentations import (
    Compose, Normalize, RandomRain, RandomBrightness, RandomShadow, RandomSnow, RandomFog, RandomSunFlare
)

from brains.CARLA.utils.lanes_detector import LaneDetector
from utils.constants import DATASETS_DIR, ROOT_PATH

from brains.CARLA.utils.modified_tensorboard import ModifiedTensorBoard
from stable_baselines3.common.noise import NormalActionNoise

# Inject RL-Studio path
base_src_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
rl_studio_path = os.path.join(base_src_dir, 'RL-Studio')
if rl_studio_path not in sys.path:
    sys.path.insert(0, rl_studio_path)

from rl_studio.envs.carla.followlane.speed_planning import plan_v_goal
from rl_studio.envs.carla.utils.observation_builder import CarlaObservationBuilder


GENERATED_DATASETS_DIR = ROOT_PATH + '/' + DATASETS_DIR

NO_DETECTED = 1


def average_curvature_from_centers(center_points):
    """Compute cumulative turning angle (radians) along ordered lane center points."""
    total_angle = 0.0
    for i in range(1, len(center_points) - 1):
        p1 = np.array(center_points[i - 1])
        p2 = np.array(center_points[i])
        p3 = np.array(center_points[i + 1])
        if p1[0] <= 0 or p2[0] <= 0 or p3[0] <= 0:
            continue
        v1, v2 = p2 - p1, p3 - p2
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 0 and n2 > 0:
            total_angle += np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return total_angle


from pydantic import BaseModel
class InferenceExecutorValidator(BaseModel):
    settings: dict
    inference: dict

from stable_baselines3.common.policies import ActorCriticPolicy
import torch.nn as nn

class PIDController:
    def __init__(self, Kp, Ki, Kd, dt=0.1, output_limits=(-1.0, 1.0), integral_limit=1.0):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt
        self.output_limits = output_limits
        self.integral_limit = integral_limit
        self.integral = 0.0
        self.prev_error = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0

    def step(self, error):
        # Proportional
        P = self.Kp * error

        # Integral
        self.integral = np.clip(self.integral + error * self.dt, -self.integral_limit, self.integral_limit)
        I = self.Ki * self.integral

        # Derivative
        D = self.Kd * (error - self.prev_error) / self.dt

        output = P + I + D
        self.prev_error = error

        # Clamp
        return np.clip(output, self.output_limits[0], self.output_limits[1])

class Brain:

    def __init__(self, sensors, actuators, handler, config=None):
        carla_port = int(os.environ.get('CARLA_PORT', 2000))
        self.client = carla.Client(
            "localhost",
            carla_port,
        )
        self.client.set_timeout(10.0)
        print(f"\n maps in carla 0.9.13: {self.client.get_available_maps()}\n")
        self.controller = handler.controller

        self.world = self.client.get_world()
        self.map = self.world.get_map()
        print(self.map.name)
        all_actors = self.world.get_actors()
        print(all_actors)
        if hasattr(self.controller, 'ego_vehicle') and self.controller.ego_vehicle is not None:
            self.car = self.controller.ego_vehicle
        else:
            vehicles = all_actors.filter("vehicle.*")
            ego_vehicles = [v for v in vehicles if v.attributes.get('role_name') == 'ego_vehicle']
            if len(ego_vehicles) > 0:
                self.car = ego_vehicles[0]
            elif len(vehicles) > 0:
                self.car = vehicles[0]
            else:
                print("No vehicles found in the world.")

        # self.lidar = all_actors.filter("sensor.lidar.ray_cast")[0]
        # self.lidar.listen(self.process_lidar_data)

        # location = self.car.get_transform()
        # spectator = self.world.get_spectator()
        # spectator_location = carla.Transform(
        #     location.location + carla.Location(z=100),
        #     carla.Rotation(-90, location.rotation.yaw, 0))
        # spectator.set_transform(spectator_location)

        self.last_action = [0, 0]
        self.last_state = [0, 0, 0, 0, 0]
        self.detection_mode = (
            config.get('postprocessing_strategy', config.get('DetectionMode', 'carla_perfect'))
            if config else 'carla_perfect'
        )
        self.is_yolop_mode = self.detection_mode not in ['carla_perfect', 'carla_perfect_like_yolop']
        self.is_horizon_cropped_gt = self.detection_mode == 'carla_perfect_like_yolop'
        default_aligned_cam = self.is_yolop_mode or self.is_horizon_cropped_gt
        self.use_aligned_camera = bool(config.get('UseAlignedCamera', default_aligned_cam)) if config else default_aligned_cam
        self.camera = sensors.get_camera('camera_0')
        self.camera_1 = sensors.get_camera('camera_1')
        self.camera_2 = sensors.get_camera('camera_2')
        self.camera_3 = sensors.get_camera('camera_3')
        self.speedometer = sensors.get_speed('speedometer_0')
        self.wheel = sensors.get_wheel('wheel')
        self.v_goal_sma_len = int(config.get('VGoalSMALen', 5 if self.is_yolop_mode else 10)) if config else (5 if self.is_yolop_mode else 10)
        self.v_goal_planner = config.get('v_goal_planner', 'default') if config else 'default'
        self.v_goal_buffer = deque(maxlen=self.v_goal_sma_len)
        self.v_goal_filtered = None

        self.start_time = time.time()
        self.avg_speed = 0
        self.distance_run = 0.0
        self.last_location = self.car.get_transform().location
        self.last_real_location = self.car.get_transform().location
        self.last_movement_time = time.time()
        self.last_real_time = time.time()

        self.pose = sensors.get_pose3d('pose3d_0')

        self.previous_time = 0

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
        self.previous_states = [0] * 20
        self.speed = 0
        self.v_goal = 0

        self.sync_mode = True
        self.show_images = False
        # self.detection_mode = 'lane_detector'

        # self.previous_timestamp = 0
        # self.previous_image = 0

        self.tensorboard = ModifiedTensorBoard(
            log_dir=f"logs/Tensorboard/ppo/{time.strftime('%Y%m%d-%H%M%S')}"
        )

        if config and 'filename' in config:
            filename = config['filename']
        elif os.path.exists('brains/CARLA/followlane/config/config_inference_followlane_sb_ppo_f1_carla.yaml'):
            filename = 'brains/CARLA/followlane/config/config_inference_followlane_sb_ppo_f1_carla.yaml'
        else:
            filename = None

        if filename and os.path.exists(filename):
            with open(filename, "r") as f:
                read_file = f.read()
            config_file = yaml.load(read_file, Loader=yaml.FullLoader)
            self.x_row = self.get_states_rows(config_file)
        else:
            self.x_row = [350, 380, 410, 460, 500]

        # Use Camera configuration from config if available, fallback to mode-appropriate default
        cam_cfg = config.get('CameraTransform', {}) if config else {}
        if self.use_aligned_camera:
            loc_cfg = cam_cfg.get('Location', [-2.0, 0.0, 3.0] if self.is_horizon_cropped_gt else [0.3, 0.0, 2.5])
            rot_cfg = cam_cfg.get('Rotation', [-3.0, 0.0, 0.0] if self.is_horizon_cropped_gt else [-1.0, 0.0, 0.0])
            default_fov = 110
        else:
            loc_cfg = cam_cfg.get('Location', [-2.0, 0.0, 3.0])
            rot_cfg = cam_cfg.get('Rotation', [-3.0, 0.0, 0.0])
            default_fov = 90
        camera_transform = carla.Transform(
            carla.Location(x=loc_cfg[0], y=loc_cfg[1], z=loc_cfg[2]),
            carla.Rotation(pitch=rot_cfg[0], yaw=rot_cfg[1], roll=rot_cfg[2])
        )
        self.camera_transform = camera_transform

        self.fov = float(config.get('CameraFOV', default_fov)) if config else default_fov
        self.camera_aligned = False
        self._align_camera()
        self.n_points = 10
        self.seg_camera_actor = None
        self.seg_queue = None

        if self.use_aligned_camera:
            blueprint_library = self.world.get_blueprint_library()
            seg_camera_bp = blueprint_library.find('sensor.camera.rgb')
            seg_camera_bp.set_attribute('image_size_x', '1280')
            seg_camera_bp.set_attribute('image_size_y', '720')
            seg_camera_bp.set_attribute('fov', str(int(self.fov)))

            self.seg_camera_actor = self.world.spawn_actor(seg_camera_bp, camera_transform, attach_to=self.car)
            self.seg_queue = queue.Queue()
            self.seg_camera_actor.listen(self.seg_queue.put)

        if self.is_yolop_mode:
            base_src_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
            rl_studio_path = os.path.join(base_src_dir, 'RL-Studio')
            if rl_studio_path not in sys.path:
                sys.path.insert(0, rl_studio_path)

            from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import (
                detect_lanes_yolop_clean_optimized_agent,
                set_camera_config,
                CameraConfig,
                init_ipm_for_fov,
            )
            from rl_studio.envs.carla.utils.observation_builder import CarlaObservationBuilder

            self._detect_yolop_fn = detect_lanes_yolop_clean_optimized_agent
            self._obs_builder = CarlaObservationBuilder

            if str(int(self.fov)) in ["110", "140"]:
                set_camera_config(CameraConfig.NEW_CAM)
            else:
                set_camera_config(CameraConfig.OLD_CAM)

            init_ipm_for_fov(
                fov_deg=float(self.fov),
                pitch_deg=float(rot_cfg[0]),
                cam_z=float(loc_cfg[2]),
                cam_x=float(loc_cfg[0]),
                W=1280.0,
                H=720.0,
            )
            self._cam_x = float(loc_cfg[0])
            fov_rad = np.radians(float(self.fov))
            f_px = (1280.0 / 2.0) / np.tan(fov_rad / 2.0)
            k_mat = np.array([[f_px, 0.0, 640.0], [0.0, f_px, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            theta = np.radians(float(rot_cfg[0]))
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            cam_z = float(loc_cfg[2])
            m_road2cam = np.array([
                [0.0, 1.0, 0.0],
                [sin_t, 0.0, cam_z * cos_t],
                [cos_t, 0.0, -cam_z * sin_t],
            ], dtype=np.float64)
            self._h_cam2road = np.linalg.inv(k_mat @ m_road2cam)
            self._h_cam2road /= self._h_cam2road[2, 2]
            print(f"[Brain] Initialized YOLOP mode ({self.detection_mode}) with 1280x720 camera FOV={self.fov}, transform={camera_transform}")
        else:
            if self.is_horizon_cropped_gt:
                from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import (
                    set_camera_config,
                    CameraConfig,
                    init_ipm_for_fov,
                )
                if str(int(self.fov)) in ["110", "140"]:
                    set_camera_config(CameraConfig.NEW_CAM)
                else:
                    set_camera_config(CameraConfig.OLD_CAM)
                proj_w = 1280.0 if self.use_aligned_camera else 640.0
                proj_h = 720.0 if self.use_aligned_camera else 512.0
                init_ipm_for_fov(
                    fov_deg=float(self.fov),
                    pitch_deg=float(rot_cfg[0]),
                    cam_z=float(loc_cfg[2]),
                    cam_x=float(loc_cfg[0]),
                    W=proj_w,
                    H=proj_h,
                )
                self._cam_x = float(loc_cfg[0])
                fov_rad = np.radians(float(self.fov))
                f_px = (proj_w / 2.0) / np.tan(fov_rad / 2.0)
                k_mat = np.array([[f_px, 0.0, proj_w / 2.0], [0.0, f_px, proj_h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                theta = np.radians(float(rot_cfg[0]))
                cos_t, sin_t = np.cos(theta), np.sin(theta)
                cam_z = float(loc_cfg[2])
                m_road2cam = np.array([
                    [0.0, 1.0, 0.0],
                    [sin_t, 0.0, cam_z * cos_t],
                    [cos_t, 0.0, -cam_z * sin_t],
                ], dtype=np.float64)
                self._h_cam2road = np.linalg.inv(k_mat @ m_road2cam)
                self._h_cam2road /= self._h_cam2road[2, 2]
            self.lane_detector = LaneDetector(self.car,
                                              self.map,
                                              self.world,
                                              self.x_row,
                                              camera_transform,
                                              self.fov,
                                              self.n_points,
                                              expected_size=25)
            self.lane_detector.detection_mode = self.detection_mode
            self.inference_distance = self.lane_detector.inference_distances[self.map.name]
            if self.use_aligned_camera:
                print(f"[Brain] Initialized GT mode ({self.detection_mode}) with aligned 1280x720 camera FOV={self.fov}, transform={camera_transform}")

        self.steer_pid = PIDController(Kp=1.2, Ki=0.0, Kd=0.15, dt=0.1, output_limits=(-0.5, 0.5), integral_limit=0.2)
        # The speed PID seems reasonable but can be fine-tuned if needed
        self.speed_pid = PIDController(Kp=0.35, Ki=0.08, Kd=0.05, dt=0.1, output_limits=(-1.0, 1.0), integral_limit=5.0)
        # self.ppo_agent.action_noise = action_noise
        # self.lane_detector.set_init_pose()

        ## Town04 multiple
        # location = carla.Transform(
        #     carla.Location(
        #         x=389.385938,
        #         y=-179.152158,
        #         z=1.457793,
        #     ),
        #     carla.Rotation(
        #         pitch=0.082516,
        #         yaw=270.889893,
        #         roll=0.078263,
        #     ),
        # )
        #
        # self.car.set_transform(location)

        time.sleep(2)

    def _align_camera(self):
        if self.camera_aligned or not hasattr(self.camera, 'getTopic'):
            return
        try:
            target_role = self.camera.getTopic().split('/')[-2]
            for actor in self.world.get_actors():
                if actor.parent and actor.parent.id == self.car.id:
                    if 'sensor.camera.rgb' in actor.type_id:
                        role_name = actor.attributes.get('role_name')
                        if role_name == target_role:
                            actor.set_transform(self.camera_transform)
                            if not self.use_aligned_camera and 'fov' in actor.attributes:
                                self.fov = float(actor.attributes['fov'])
                                if hasattr(self, 'lane_detector'):
                                    self.lane_detector.fov = self.fov
                                    self.lane_detector.k = None
                            self.camera_aligned = True
                            print(f"[Brain] Aligned RGB camera {actor.id} ({role_name}) to {self.camera_transform} (fov={self.fov})")
                            break
        except Exception as e:
            print(f"[Brain] Warning: Could not align camera: {e}")

    def _perceive_yolop(self):
        """Capture latest 1280x720 BGR frame and run YOLOP lane perception."""
        rgb_img_msg = self.seg_queue.get(timeout=1.0)
        while not self.seg_queue.empty():
            rgb_img_msg = self.seg_queue.get_nowait()

        image_rgba = np.frombuffer(rgb_img_msg.raw_data, dtype=np.uint8).reshape(
            (rgb_img_msg.height, rgb_img_msg.width, 4)
        )
        image = cv2.cvtColor(image_rgba, cv2.COLOR_BGRA2BGR)

        with torch.no_grad():
            res = self._detect_yolop_fn(
                image,
                prev_left_contour=None,
                prev_right_contour=None,
                use_multiple_models=(self.detection_mode == 'yolop_v1_multiple'),
            )

        center_distance = res[1]
        centers = res[2]
        yolop_mask = res[4]
        vis_image = res[6].copy() if res[6] is not None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if yolop_mask is not None and yolop_mask.shape[:2] == vis_image.shape[:2]:
            lane_pixels = yolop_mask > 0
            vis_image[lane_pixels] = (0, 200, 0)
        valid_pts = [(int(pt[0]), int(pt[1])) for pt in centers if pt[0] > 0 and pt[1] > 0]
        if len(valid_pts) >= 2:
            cv2.polylines(vis_image, [np.array(valid_pts, dtype=np.int32).reshape(-1, 1, 2)], False, (0, 255, 255), 3)
        for px, py in valid_pts:
            cv2.circle(vis_image, (px, py), 6, (255, 255, 0), -1)
        return image, centers, vis_image, center_distance

    def _compute_yolop_3d_pure_pursuit_error(self, centers, lookahead_m, wheelbase=2.875):
        """Project YOLOP 2D center points onto the ground plane for metric 3D Pure Pursuit."""
        if centers is None or len(centers) == 0 or not hasattr(self, '_h_cam2road'):
            return None, None

        valid_pts = [pt for pt in centers if pt[0] > 0 and pt[1] > 0]
        if not valid_pts:
            return None, None

        # Sort bottom-to-top (closest to vehicle first)
        valid_pts.sort(key=lambda pt: pt[1], reverse=True)

        best_ahead = None
        target = None
        target_px = None
        for pt in valid_pts:
            vec = self._h_cam2road @ np.array([float(pt[0]), float(pt[1]), 1.0], dtype=np.float64)
            if abs(vec[2]) < 1e-6:
                continue
            x_local = (vec[0] / vec[2]) + self._cam_x
            y_local = vec[1] / vec[2]
            if x_local <= 1.0:
                continue
            dist = math.hypot(x_local, y_local)
            best_ahead = (x_local, y_local, dist)
            target_px = pt
            if dist >= lookahead_m:
                target = best_ahead
                break

        if target is None:
            target = best_ahead
        if target is None:
            return None, None

        x_local, y_local, dist = target
        alpha = math.atan2(y_local, x_local)
        return math.atan2(2.0 * wheelbase * math.sin(alpha), max(dist, 1.0)), target_px

    def _compute_3d_pure_pursuit_error(self, lookahead_m, wheelbase=2.875):
        """Compute Pure Pursuit steering error in vehicle-local 3D coordinates."""
        lane_pts = getattr(self.lane_detector, 'lane_points', None)
        if not lane_pts or not lane_pts.get("center"):
            return None

        car_tf = self.car.get_transform()
        car_loc = car_tf.location
        fwd = car_tf.get_forward_vector()
        right = car_tf.get_right_vector()

        best_ahead = None
        target = None
        for pt in lane_pts["center"]:
            dx_w = pt[0] - car_loc.x
            dy_w = pt[1] - car_loc.y
            x_local = dx_w * fwd.x + dy_w * fwd.y
            y_local = dx_w * right.x + dy_w * right.y
            if x_local <= 1.0:
                continue
            dist = math.hypot(x_local, y_local)
            best_ahead = (x_local, y_local, dist)
            if dist >= lookahead_m:
                target = best_ahead
                break

        if target is None:
            target = best_ahead
        if target is None:
            return None

        x_local, y_local, dist = target
        alpha = math.atan2(y_local, x_local)
        return math.atan2(2.0 * wheelbase * math.sin(alpha), max(dist, 1.0))

    def get_states_rows(self, config_file: dict) -> dict:
        return  config_file["states"][config_file["settings"]["states"]][0]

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
        """Update the information to be shown in one of the GUI's frames.

        Arguments:
            frame_id {str} -- Id of the frame that will represent the data
            data {*} -- Data to be shown in the frame. Depending on the type of frame (rgbimage, laser, pose3d, etc)
        """
        self.handler.update_frame(frame_id, data)

    def update_pose(self, pose_data):
        self.handler.update_pose3d(pose_data)

    def lidar_point_to_world(self, lidar_detection):
        # Get the sensor's transformation
        sensor_transform = self.lidar.get_transform()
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

            # Get the angle of the point relative to the vehicle's forward direction
            angle = math.degrees(math.atan2(world_point.y - car_location.y, world_point.x - car_location.x))

            # Only consider points ahead of the vehicle and within the cone
            # if world_point.x > car_location.x and abs(angle) <= front_angle_limit and abs(world_point.y) < lateral_limit:
            if True:
                # Compute distance to the car
                distance = car_location.distance(world_point)
                if distance < min_distance:
                    min_distance = distance

                # Visualize the LiDAR point in front of the vehicle
        self.lidar_front_distance = min_distance if not math.isinf(min_distance) else 100
        # print(f"Closest object in front of the vehicle is {min_distance} meters away.")

    def execute(self):
        if self.step == 0:
            self._align_camera()
            self.start_time = time.time()
            self.last_location = self.car.get_transform().location
            self.last_real_location = self.car.get_transform().location
            self.last_real_time = time.time()
            self.last_movement_time = time.time()

        if not self.car.is_alive:
            return True

        current_loc = self.car.get_transform().location
        self.distance_run += self.last_location.distance(current_loc)
        self.last_location = current_loc

        # Stuck check: displacement over 2 seconds
        if time.time() - self.last_real_time > 2.0:
            displacement = self.last_real_location.distance(current_loc)
            if displacement > 0.5:
                self.last_real_location = current_loc
                self.last_real_time = time.time()
                self.last_movement_time = time.time()
            else:
                self.last_real_time = time.time()

        # If completely stuck for more than 20s, terminate lap
        if time.time() - self.last_movement_time > 20.0:
            self.controller.stop_car()
            return True

        # Lap completion check: guard with minimum 50m distance to avoid start-line false triggers
        if self.distance_run > 50.0 and self.controller.lap_completed(self.distance_run):
            print("episode finished")
            self.controller.stop_car()
            return True
        if not self.step % 200:
            print(self.car.get_transform())
            print(self.distance_run)

        self.step += 1

        now = time.time()


        fps = 1 / (now - self.previous_time)
        self.previous_time = now
        self.tensorboard.update_fps(fps)

        if self.is_yolop_mode:
            image, centers, image_processed, center_distance = self._perceive_yolop()
            sensor_time = time.time()
            self.tensorboard.update_times(sensor_time - self.previous_time, "sensor")
            perception_time = sensor_time
            self.tensorboard.update_times(perception_time - sensor_time, "perception")
        else:
            if self.use_aligned_camera:
                rgb_img_msg = self.seg_queue.get(timeout=1.0)
                while not self.seg_queue.empty():
                    rgb_img_msg = self.seg_queue.get_nowait()
                image_rgba = np.frombuffer(rgb_img_msg.raw_data, dtype=np.uint8).reshape(
                    (rgb_img_msg.height, rgb_img_msg.width, 4)
                )
                image = cv2.cvtColor(image_rgba, cv2.COLOR_BGRA2BGR)
            else:
                image = self.camera.getImage().data
            sensor_time = time.time()
            self.tensorboard.update_times(sensor_time - self.previous_time, "sensor")
            centers, image_processed, center_distance, _ = self.lane_detector.process_image(image)
            if self.use_aligned_camera:
                cam_h_raw, cam_w_raw = image.shape[:2]
                image_processed = image.copy()
                scale_x = 1.0 if self.is_horizon_cropped_gt else (cam_w_raw / 640.0)
                scale_y = 1.0 if self.is_horizon_cropped_gt else (cam_h_raw / 512.0)
                for pt in centers:
                    if pt is not None and pt[0] > 0 and pt[1] > 0:
                        cv2.circle(
                            image_processed,
                            (int(pt[0] * scale_x), int(pt[1] * scale_y)),
                            radius=6,
                            color=(255, 0, 255),
                            thickness=-1,
                        )
            perception_time = time.time()
            self.tensorboard.update_times(perception_time - sensor_time, "perception")

        # speed = self.speedometer.getSpeedometer().data
        # w_angle = self.wheel.getWheelAngle()
        # state.append(speed)
        # state.append(w_angle)
        # final_curvature = self.lane_detector.calculate_max_curveture_from_centers(state)

        v = self.car.get_velocity()
        self.speed = (v.x ** 2 + v.y ** 2 + v.z ** 2) ** 0.5
        speed = self.speed
        self.w_angle = self.car.get_control().steer

        cam_h, cam_w = image.shape[:2]
        car_pixel_x = cam_w / 2.0
        car_pixel_y = float(cam_h)

        if self.is_yolop_mode:
            state, x_centers_normalized, y_normalized = self._obs_builder.normalize_centers(
                centers, cam_w, cam_h, self.n_points
            )
            deviated_points = int(np.sum(np.abs(np.array(x_centers_normalized)[:-4] - 0.5) > 0.1))
            mean_curvature = average_curvature_from_centers(centers)
        elif self.is_horizon_cropped_gt:
            state, x_centers_normalized, y_normalized = CarlaObservationBuilder.normalize_centers(
                centers, cam_w, cam_h, self.n_points
            )
            x_normalized = np.array(x_centers_normalized)
            deviated_points = np.sum(np.abs(x_normalized - 0.5) > 0.1)
            mean_curvature = average_curvature_from_centers(centers)
        else:
            state, x_centers_normalized, y_normalized = self.lane_detector.normalize_centers(centers)
            half_image = len(x_centers_normalized)//2
            close_points_dev = abs(x_centers_normalized[0] - x_centers_normalized[half_image])
            x_normalized = np.array(x_centers_normalized)
            deviated_points = np.sum(np.abs(x_normalized - 0.5) > 0.1)

            mean_curvature = self.lane_detector.average_curvature_from_centers(centers)

        if not self.is_yolop_mode and str(self.v_goal_planner or "default").lower() in ("legacy", "lane_detector"):
            v_goal_now = self.lane_detector.calculate_v_goal(mean_curvature, center_distance, deviated_points)
            self.v_goal_buffer.append(v_goal_now)
            self.v_goal = float(sum(self.v_goal_buffer) / len(self.v_goal_buffer))
        else:
            self.v_goal, self.v_goal_filtered = plan_v_goal(
                planner_type=self.v_goal_planner,
                mean_curvature=mean_curvature,
                center_distance=abs(center_distance),
                deviated_points=deviated_points,
                current_v=speed,
                appended_states=self.n_points,
                x_centers_normalized=x_centers_normalized,
                y_normalized=y_normalized,
                town_name=self.map.name,
                v_goal_buffer=self.v_goal_buffer,
                v_goal_filtered=self.v_goal_filtered,
                apply_legacy_ema=self.is_yolop_mode,
            )

        # --- Pure Pursuit Controller (Vehicle-Frame 3D Lookahead, Camera-Independent) ---
        curvature_reduction = float(np.clip(mean_curvature * 3.0, 0.0, 3.5))
        lookahead_m = float(np.clip(3.0 + 0.30 * self.speed - curvature_reduction, 3.0, 9.0))
        target_pt = None
        if self.is_yolop_mode or self.is_horizon_cropped_gt:
            pp_error, target_pt = self._compute_yolop_3d_pure_pursuit_error(centers, lookahead_m)
        else:
            pp_error = self._compute_3d_pure_pursuit_error(lookahead_m)

        if pp_error is not None:
            steer_cmd = self.steer_pid.step(pp_error)
            steer = float(np.clip(steer_cmd, -0.5, 0.5))
        else:
            # 2D pixel-space Pure Pursuit (YOLOP returns top-to-bottom centers; sort bottom-to-top)
            pp_centers = [pt for pt in centers if pt[0] > 0 and pt[1] > 0]
            pp_centers.sort(key=lambda pt: pt[1], reverse=True)

            base_lookahead = 2 + int(self.speed / 8.0)
            curvature_penalty = int(np.clip(mean_curvature * 15.0, 0, 3))
            lookahead_idx = int(np.clip(base_lookahead - curvature_penalty, 1, min(len(pp_centers) - 1, 4))) if len(pp_centers) > 1 else 0

            steer = 0.0
            if len(pp_centers) > lookahead_idx:
                target_pt = pp_centers[lookahead_idx]
                dx = float(target_pt[0]) - car_pixel_x
                dy = car_pixel_y - float(target_pt[1])
                if dy > 5.0:
                    error_angle = math.atan2(dx, dy)
                    steer_cmd = self.steer_pid.step(error_angle)
                    steer = np.clip(steer_cmd, -0.5, 0.5)
                else:
                    steer = np.clip(self.car.get_control().steer, -0.5, 0.5)
            elif len(pp_centers) > 0:
                target_pt = pp_centers[0]
                dx = float(target_pt[0]) - car_pixel_x
                dy = max(10.0, car_pixel_y - float(target_pt[1]))
                error_angle = math.atan2(dx, dy)
                steer = np.clip(self.steer_pid.step(error_angle), -0.5, 0.5)
            else:
                steer = np.clip(self.car.get_control().steer, -0.5, 0.5)

        if self.is_yolop_mode and image_processed is not None:
            if target_pt is not None:
                cv2.circle(image_processed, (int(target_pt[0]), int(target_pt[1])), 9, (255, 0, 255), -1)
            cv2.putText(
                image_processed,
                f"v_goal: {self.v_goal:.2f} m/s | speed: {self.speed:.2f} m/s | steer: {steer:.2f}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        # Longitudinal PID Control tracking v_goal accurately
        speed_error = self.v_goal - self.speed
        throttle_cmd = self.speed_pid.step(speed_error)

        if self.speed < 1.5 and self.v_goal > 2.0:
            # Launch assist: force vehicle to shift into gear 1 and break standstill inertia
            throttle = float(np.clip(max(0.65, throttle_cmd), 0.0, 1.0))
            brake = 0.0
        elif throttle_cmd > 0:
            throttle = float(np.clip(throttle_cmd, 0.0, 1.0))
            brake = 0.0
        else:
            throttle = 0.0
            brake = float(np.clip(-throttle_cmd, 0.0, 1.0))

        self.car.apply_control(carla.VehicleControl(
            throttle=throttle,
            brake=brake,
            steer=steer
        ))

        self.previous_states = state

        #self.tensorboard.update_actions(action, self.step)

        # To calculate distance to center on inference we use the 5 lowest points to reduce curve noise
        dists = np.mean(state[:2])  # Take 7 elements, apply abs, then mean
        # dists = np.mean(state)
        # print(dists)
        # print(state[:10])
        state = { "speed" : speed, "distances": center_distance, "curvatures": mean_curvature}
        self.tensorboard.update_state(state, self.step)

        self.avg_speed = self.avg_speed + (self.speed - self.avg_speed) / self.step

        # print(str(action))
        # print("----")

        action_time = time.time()
        self.tensorboard.update_times(action_time - perception_time, "action")

        self.update_frame('frame_0', cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if self.use_aligned_camera else image)
        self.update_frame('frame_1', cv2.cvtColor(image_processed, cv2.COLOR_BGR2RGB) if (self.use_aligned_camera and not self.is_yolop_mode) else image_processed)
        # self.update_frame('frame_2', image_2)
        # self.update_frame('frame_3', image_3)
        self.update_pose(self.pose.getPose3d())
        #print(self.pose.getPose3d())

        display_time = time.time()
        self.tensorboard.update_times(display_time - action_time, "display")
        return False

    def __del__(self):
        try:
            if hasattr(self, 'seg_camera_actor') and self.seg_camera_actor:
                self.seg_camera_actor.destroy()
        except Exception:
            pass