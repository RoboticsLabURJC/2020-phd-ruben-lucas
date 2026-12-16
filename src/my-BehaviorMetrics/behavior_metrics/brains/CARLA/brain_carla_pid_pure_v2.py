#!/usr/bin/python
# -*- coding: utf-8 -*-
import os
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


GENERATED_DATASETS_DIR = ROOT_PATH + '/' + DATASETS_DIR

NO_DETECTED = 1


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
        self.detection_mode = "carla_perfect"
        self.camera = sensors.get_camera('camera_0')
        self.camera_1 = sensors.get_camera('camera_1')
        self.camera_2 = sensors.get_camera('camera_2')
        self.camera_3 = sensors.get_camera('camera_3')
        self.speedometer = sensors.get_speed('speedometer_0')
        self.wheel = sensors.get_wheel('wheel')
        self.v_goal_buffer = deque(maxlen=10)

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

        # Use Camera configuration from config if available, fallback to default
        cam_cfg = config.get('CameraTransform', {}) if config else {}
        loc_cfg = cam_cfg.get('Location', [-2.0, 0.0, 3.0])
        rot_cfg = cam_cfg.get('Rotation', [-3.0, 0.0, 0.0])
        camera_transform = carla.Transform(
            carla.Location(x=loc_cfg[0], y=loc_cfg[1], z=loc_cfg[2]),
            carla.Rotation(pitch=rot_cfg[0], yaw=rot_cfg[1], roll=rot_cfg[2])
        )
        self.camera_transform = camera_transform

        self.fov = float(config.get('CameraFOV', 90)) if config else 90
        self.camera_aligned = False
        self._align_camera()
        self.n_points = 10
        self.lane_detector = LaneDetector(self.car,
                                          self.map,
                                          self.world,
                                          self.x_row,
                                          camera_transform,
                                          self.fov,
                                          self.n_points,
                                          expected_size=25)
        self.lane_detector.detection_mode = "carla_perfect"

        self.inference_distance = self.lane_detector.inference_distances[self.map.name]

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
                            if 'fov' in actor.attributes:
                                self.fov = float(actor.attributes['fov'])
                                if hasattr(self, 'lane_detector'):
                                    self.lane_detector.fov = self.fov
                                    self.lane_detector.k = None
                            self.camera_aligned = True
                            print(f"[Brain] Aligned RGB camera {actor.id} ({role_name}) to {self.camera_transform} (fov={self.fov})")
                            break
        except Exception as e:
            print(f"[Brain] Warning: Could not align camera: {e}")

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

        image = self.camera.getImage().data
        image_1 = self.camera_1.getImage().data if hasattr(self.camera_1, 'getImage') else None
        image_2 = self.camera_2.getImage().data if hasattr(self.camera_2, 'getImage') else None
        image_3 = self.camera_3.getImage().data if hasattr(self.camera_3, 'getImage') else None

        sensor_time = time.time()
        self.tensorboard.update_times(sensor_time - self.previous_time, "sensor")

        centers, image_processed, center_distance, _ = self.lane_detector.process_image(image)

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

        state, x_centers_normalized, y_normalized = self.lane_detector.normalize_centers(centers)
        half_image = len(x_centers_normalized)//2
        close_points_dev = abs(x_centers_normalized[0] - x_centers_normalized[half_image])
        x_normalized = np.array(x_centers_normalized)
        deviated_points = np.sum(np.abs(x_normalized - 0.5) > 0.1)

        mean_curvature = self.lane_detector.average_curvature_from_centers(centers)
        v_goal_now = self.lane_detector.calculate_v_goal(mean_curvature, center_distance, deviated_points)
        self.v_goal_buffer.append(v_goal_now)
        self.v_goal = float(sum(self.v_goal_buffer) / len(self.v_goal_buffer))

        # --- Pure Pursuit Controller (Vehicle-Frame 3D Lookahead, Camera-Independent) ---
        curvature_reduction = float(np.clip(mean_curvature * 3.0, 0.0, 3.5))
        lookahead_m = float(np.clip(3.0 + 0.30 * self.speed - curvature_reduction, 3.0, 9.0))
        pp_error = self._compute_3d_pure_pursuit_error(lookahead_m)

        if pp_error is not None:
            steer_cmd = self.steer_pid.step(pp_error)
            steer = float(np.clip(steer_cmd, -0.5, 0.5))
        else:
            # Fallback to 2D pixel-space Pure Pursuit if 3D lane_points are unavailable
            base_lookahead = 2 + int(self.speed / 8.0)
            curvature_penalty = int(np.clip(mean_curvature * 15.0, 0, 3))
            lookahead_idx = int(np.clip(base_lookahead - curvature_penalty, 1, min(len(centers) - 1, 4))) if len(centers) > 0 else 1

            steer = 0.0
            if len(centers) > lookahead_idx and centers[lookahead_idx][0] > 0 and centers[lookahead_idx][1] > 0:
                target_pt = centers[lookahead_idx]
                dx = float(target_pt[0]) - car_pixel_x
                dy = car_pixel_y - float(target_pt[1])
                if dy > 5.0:
                    error_angle = math.atan2(dx, dy)
                    steer_cmd = self.steer_pid.step(error_angle)
                    steer = np.clip(steer_cmd, -0.5, 0.5)
                else:
                    steer = np.clip(self.car.get_control().steer, -0.5, 0.5)
            elif len(centers) > 0 and centers[0][0] > 0:
                target_pt = centers[0]
                dx = float(target_pt[0]) - car_pixel_x
                dy = max(10.0, car_pixel_y - float(target_pt[1]))
                error_angle = math.atan2(dx, dy)
                steer = np.clip(self.steer_pid.step(error_angle), -0.5, 0.5)
            else:
                steer = np.clip(self.car.get_control().steer, -0.5, 0.5)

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

        self.update_frame('frame_0', image)
        self.update_frame('frame_1', image_processed)
        # self.update_frame('frame_2', image_2)
        # self.update_frame('frame_3', image_3)
        self.update_pose(self.pose.getPose3d())
        #print(self.pose.getPose3d())

        display_time = time.time()
        self.tensorboard.update_times(display_time - action_time, "display")
        return False