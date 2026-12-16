#!/usr/bin/python
# -*- coding: utf-8 -*-
import csv
import cv2
import math
import numpy as np
import threading
import time
import os
import sys
import torch
import carla
from albumentations import (
    Compose, Normalize, RandomRain, RandomBrightness, RandomShadow, RandomSnow, RandomFog, RandomSunFlare
)
from utils.constants import DATASETS_DIR, ROOT_PATH
from brains.CARLA.utils.lanes_detector import LaneDetector
from brains.CARLA.utils.modified_tensorboard import ModifiedTensorBoard


GENERATED_DATASETS_DIR = ROOT_PATH + '/' + DATASETS_DIR


def draw_lane_offset(world, vehicle, map):
    vehicle_transform = vehicle.get_transform()
    vehicle_loc = vehicle_transform.location

    # Get lane center
    waypoint = map.get_waypoint(vehicle_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    lane_center = waypoint.transform.location

    # Draw a line from lane center to vehicle
    world.debug.draw_line(lane_center + carla.Location(z=0.3),
                          vehicle_loc + carla.Location(z=0.3),
                          thickness=0.05,
                          color=carla.Color(255, 0, 0),
                          life_time=0.5)

    # Optional: draw vehicle forward direction
    forward_vector = vehicle_transform.get_forward_vector()
    world.debug.draw_arrow(vehicle_loc + carla.Location(z=0.5),
                           vehicle_loc + forward_vector * 2 + carla.Location(z=0.5),
                           thickness=0.02, arrow_size=0.2,
                           color=carla.Color(0, 0, 255), life_time=0.5)


def draw_lane_center(world, map, vehicle, length=50, interval=1.5):
    location = vehicle.get_transform().location
    waypoint = map.get_waypoint(location, project_to_road=True, lane_type=carla.LaneType.Driving)

    for i in range(length):
        world.debug.draw_point(waypoint.transform.location + carla.Location(z=0.3),
                               size=0.1, color=carla.Color(0, 255, 0), life_time=0.5)
        waypoint = waypoint.next(interval)[0]  # move forward


class Brain:

    def __init__(self, sensors, actuators, handler, config=None):
        self.camera = sensors.get_camera('camera_0')
        self.camera_1 = sensors.get_camera('camera_1')
        self.camera_2 = sensors.get_camera('camera_2')
        self.camera_3 = sensors.get_camera('camera_3')

        self.pose = sensors.get_pose3d('pose3d_0')
        self.one_time_code = False

#        self.bird_eye_view = sensors.get_bird_eye_view('bird_eye_view_0')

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

        # self.previous_timestamp = 0
        # self.previous_image = 0

        self.previous_v = None
        self.previous_w = None
        self.previous_w_normalized = None
        
        client = carla.Client('localhost', 2000)
        client.set_timeout(10.0) # seconds
        self.client = client
        self.world = client.get_world()
        self.map = self.world.get_map()

        time.sleep(3)
        self.car = self.world.get_actors().filter('vehicle.*')[0]

        self.counter = 0

        traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
        traffic_speed_limits = self.world.get_actors().filter('traffic.speed_limit*')
        print(traffic_speed_limits)
        for traffic_light in traffic_lights:
            traffic_light.set_green_time(20000)
            traffic_light.set_state(carla.TrafficLightState.Green)

        for speed_limit in traffic_speed_limits:
            success = speed_limit.destroy()
            print(success)
        self.x_row = [275, 280, 285, 295, 320, 360, 390, 420, 450, 480]


        # route = ["Straight", "Straight", "Straight", "Straight", "Straight",
        # "Straight", "Straight", "Straight", "Straight", "Straight",
        # "Straight", "Straight", "Straight", "Straight", "Straight",
        # "Straight", "Straight", "Straight", "Straight", "Straight",
        # "Straight", "Straight", "Straight", "Straight", "Straight",
        # "Straight", "Straight", "Straight", "Straight", "Straight"]
        # traffic_manager = client.get_trafficmanager()
        # traffic_manager.set_route(self.car, route)
        # self.car.set_autopilot(True) # Delayed until the first execute tick to allow manual or initial placement
        camera_transform = carla.Transform(carla.Location(x=-2, y=0.0, z=3),
                        carla.Rotation(pitch=-3, yaw=0, roll=0.0))
        self.fov = 90
        self.n_points = 10
        self.lane_detector = LaneDetector(self.car,
                                          self.map,
                                          self.world,
                                          self.x_row,
                                          camera_transform,
                                          self.fov,
                                          self.n_points)
        self.lane_detector.detection_mode = 'yolop_v1_clean_optimized'
        self.prev_left_contour = None
        self.prev_right_contour = None
        self.step = 0
        self.tensorboard = ModifiedTensorBoard(
            log_dir=f"logs/Tensorboard/autopilot/{time.strftime('%Y%m%d-%H%M%S')}"
        )

        # Clean up existing manual alternative cameras if any
        for actor in self.world.get_actors().filter('sensor.camera.rgb'):
            if actor.parent and actor.parent.id == self.car.id and actor.attributes.get('role_name') == 'alt_camera_manual':
                actor.destroy()

        # Spawn alternative camera (higher and a little backwards with fov 110)
        blueprint_library = self.world.get_blueprint_library()
        camera_bp = blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', '1280')
        camera_bp.set_attribute('image_size_y', '720')
        camera_bp.set_attribute('fov', '130')
        camera_bp.set_attribute('role_name', 'alt_camera_manual')
        
        alt_camera_transform = carla.Transform(carla.Location(x=0.5, y=0.0, z=2.5),
                                               carla.Rotation(pitch=-10.0, yaw=0.0, roll=0.0))
        
        self.alt_camera = self.world.spawn_actor(camera_bp, alt_camera_transform, attach_to=self.car)
        
        self.alt_camera_image = None
        self.alt_camera.listen(self._on_alt_camera_image)
        
        self.alt_prev_left = None
        self.alt_prev_right = None
        self.alt_seg_prev_left = None
        self.alt_seg_prev_right = None

    def _on_alt_camera_image(self, image):
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = np.reshape(array, (image.height, image.width, 4))
        # CARLA BGRA to RGB (since JdeRobot UI and YOLOP expect RGB/BGR format)
        self.alt_camera_image = cv2.cvtColor(array, cv2.COLOR_BGRA2RGB)

    def update_frame(self, frame_id, data):
        """Update the information to be shown in one of the GUI's frames.

        Arguments:
            frame_id {str} -- Id of the frame that will represent the data
            data {*} -- Data to be shown in the frame. Depending on the type of frame (rgbimage, laser, pose3d, etc)
        """
        self.handler.update_frame(frame_id, data)

    def update_pose(self, pose_data):
        self.handler.update_pose3d(pose_data)

    def execute(self):
        self.step += 1

        # Commented out to prevent 3D debug lines from contaminating the raw camera feeds passed to YOLOP
        # draw_lane_center(self.world, self.map, self.car)
        # draw_lane_offset(self.world, self.car, self.map)

        image = self.camera.getImage().data
        image_1 = self.camera_1.getImage().data
        image_2 = self.camera_2.getImage().data
        image_3 = self.camera_3.getImage().data

        # bird_eye_view_1 = self.bird_eye_view.getImage(self.vehicle)
        # bird_eye_view_1 = cv2.cvtColor(bird_eye_view_1, cv2.COLOR_BGR2RGB)

        #print(self.bird_eye_view.getImage(self.vehicle))
        detection_mode = getattr(self.lane_detector, 'detection_mode', 'carla_perfect')
        if detection_mode == 'yolop_v1_clean_optimized':
            base_src_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
            rl_studio_path = os.path.join(base_src_dir, 'RL-Studio')
            if rl_studio_path not in sys.path:
                sys.path.insert(0, rl_studio_path)

            from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import detect_lanes_yolop_clean_optimized_agent, detect_lanes_yolop_hybrid_agent
            
            # Commented out main camera inference to optimize GPU and focus entirely on Alternative Camera benchmarking
            center_distance = 0.0
            image_processed = np.zeros_like(image)
            
            # Alternative camera YOLOP and SegFormer inferences
            if self.alt_camera_image is not None:
                # 1. YOLOP Inference on Alternative Camera
                with torch.no_grad():
                    (alt_ll_segment, _, _, _,
                     alt_raw_detection_image, _, alt_paths_image, _, _,
                     alt_best_left, alt_best_right, _, alt_drivable_mask) = detect_lanes_yolop_clean_optimized_agent(
                        self.alt_camera_image,
                        prev_left_contour=self.alt_prev_left,
                        prev_right_contour=self.alt_prev_right
                    )
                self.alt_prev_left = alt_best_left
                self.alt_prev_right = alt_best_right

                # Show the calculated center points and boundaries for the alternative camera (YOLOP) in frame_1
                frame_1_image = alt_paths_image

                # Alternative camera raw lane lines (YOLOP)
                alt_ll_img = alt_raw_detection_image.astype(np.uint8)
                if alt_ll_img.max() <= 1:
                    alt_ll_img = alt_ll_img * 255
                frame_0_image = cv2.cvtColor(alt_ll_img, cv2.COLOR_GRAY2RGB)
                
                # 2. SegFormer Inference on Alternative Camera
                with torch.no_grad():
                    (alt_seg_ll_segment, alt_seg_distance, _, _,
                     alt_seg_raw_detection_image, _, alt_seg_paths_image, _, _,
                     alt_seg_best_left, alt_seg_best_right, _, alt_seg_drivable_mask, _) = detect_lanes_yolop_hybrid_agent(
                        self.alt_camera_image,
                        prev_left_contour=self.alt_seg_prev_left,
                        prev_right_contour=self.alt_seg_prev_right,
                        perception_model='segformer'
                    )
                self.alt_seg_prev_left = alt_seg_best_left
                self.alt_seg_prev_right = alt_seg_best_right
                
                center_distance = alt_seg_distance
                image_processed = alt_seg_paths_image

                # Show the calculated center points and boundaries for the alternative camera (Segformer) in frame_2
                frame_2_image = alt_seg_paths_image

                # Alternative camera raw lane lines (Segformer)
                alt_seg_ll_img = alt_seg_raw_detection_image.astype(np.uint8)
                if alt_seg_ll_img.max() <= 1:
                    alt_seg_ll_img = alt_seg_ll_img * 255
                frame_3_image = cv2.cvtColor(alt_seg_ll_img, cv2.COLOR_GRAY2RGB)
            else:
                frame_0_image = np.zeros_like(image)
                frame_1_image = np.zeros_like(image_1)
                frame_2_image = np.zeros_like(image_1)
                frame_3_image = np.zeros_like(image)
        else:
            centers, image_processed, center_distance = self.lane_detector.process_image(image)
            state, x_centers_normalized, y_normalized = self.lane_detector.normalize_centers(centers)
            
            frame_0_image = image_processed
            frame_1_image = image
            frame_2_image = image_1
            frame_3_image = image_3

        # print(f"{center_distance} - {x_centers_normalized[0]}, {x_centers_normalized[1]}, {x_centers_normalized[2]}")
        # curvature = self.lane_detector.calculate_curvature_from(state)

        # self.tensorboard.update_times(state[0], "state_1")
        # self.tensorboard.update_times(state[1], "state_2")
        # self.tensorboard.update_times(state[2], "state_3")
        # self.tensorboard.update_times(state[3], "state_4")
        # self.tensorboard.update_times(state[4], "state_5")
        # self.tensorboard.update_times(state[5], "state_6")
        # self.tensorboard.update_times(state[6], "state_7")
        # self.tensorboard.update_times(state[7], "state_8")
        # self.tensorboard.update_times(state[8], "state_9")
        # self.tensorboard.update_times(state[9], "state_10")
        # self.tensorboard.update_times(curvature, "final_curvature")
        self.tensorboard.update_times(center_distance, "center_distance")

        if not self.one_time_code:
            self.lane_detector.move_car_to_lane_center(self.car, self.world, self.map)
            self.car.set_autopilot(True) # Actuate autopilot ONLY after teleportation is complete!
            traffic_manager = self.client.get_trafficmanager()
            try:
                limit = self.car.get_speed_limit() # returns km/h (typically 30.0 in Town01)
                if limit <= 0:
                    limit = 30.0
                desired_speed = 15.0
                percentage = 100.0 * (1.0 - desired_speed / limit)
                traffic_manager.vehicle_percentage_speed_difference(self.car, percentage)
            except Exception:
                traffic_manager.vehicle_percentage_speed_difference(self.car, 50.0) # Fallback to 50% slower
            self.one_time_code = True
        # if self.step % 100 == 0:
        #     #Cálculos cutres de la velocidad objetivo
        #     curv = (abs(curvature)*120000)
        #     error = abs(center_distance) * 15
        #     print("-----")
        #     print(curv)
        #     print(error)
        #     print(max(5, 25 - (curv + error)))

        self.update_frame('frame_1', frame_1_image)
        self.update_frame('frame_2', frame_2_image)
        self.update_frame('frame_3', frame_3_image)

        self.update_frame('frame_0', frame_0_image)
        

        self.update_pose(self.pose.getPose3d())
        #print(self.pose.getPose3d())

