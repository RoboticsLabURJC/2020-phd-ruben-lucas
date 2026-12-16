#!/usr/bin/python
# -*- coding: utf-8 -*-
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import cv2
import math
import numpy as np
import threading
import time
import carla
import sys
import yaml
import queue
from collections import deque
from stable_baselines3 import SAC
from pydantic import BaseModel

# Inject RL-Studio path
base_src_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
rl_studio_path = os.path.join(base_src_dir, 'RL-Studio')
if rl_studio_path not in sys.path:
    sys.path.insert(0, rl_studio_path)

from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import detect_lanes_yolop_hybrid_agent, detect_lanes_yolop_clean_agent, detect_lanes_yolop_clean_optimized_agent
from rl_studio.envs.carla.utils.observation_builder import CarlaObservationBuilder


class InferenceExecutorValidator(BaseModel):
    settings: dict
    inference: dict

def get_ground_truth_offset(vehicle: carla.Vehicle, map: carla.Map):
    """Calculates the physical distance from the vehicle to the true center of the lane."""
    if not vehicle or not vehicle.is_alive:
        return 0.0
        
    waypoint = map.get_waypoint(
        vehicle.get_transform().location, project_to_road=True,
        lane_type=carla.LaneType.Driving
    )
    if not waypoint:
        return 0.0

    vehicle_location = vehicle.get_transform().location
    waypoint_location = waypoint.transform.location
    waypoint_forward = waypoint.transform.get_forward_vector()
    waypoint_forward_np = np.array([waypoint_forward.x, waypoint_forward.y])
    
    waypoint_to_vehicle = np.array([
        vehicle_location.x - waypoint_location.x,
        vehicle_location.y - waypoint_location.y
    ])
    
    # Dot product with the perpendicular vector to find the lateral offset
    lane_right_np = np.array([-waypoint_forward_np[1], waypoint_forward_np[0]])
    lane_offset = np.dot(waypoint_to_vehicle, lane_right_np)
    
    return lane_offset

def connect_dashed_lines(vis_mask):
    """Ported exact tracking logic from convert_to_yolop.py to connect dashed lines in GT."""
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(vis_mask, connectivity=8)
    
    if num_labels <= 2:
        return vis_mask
        
    H, W = vis_mask.shape
    dashes = []
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 3: continue
        y_coords, x_coords = np.where(labels == i)
        top_idx, bottom_idx = np.argmin(y_coords), np.argmax(y_coords)
        top_pt = np.array([x_coords[top_idx], y_coords[top_idx]])
        bottom_pt = np.array([x_coords[bottom_idx], y_coords[bottom_idx]])
        vec = top_pt - bottom_pt
        length = np.linalg.norm(vec)
        vec = vec / length if length >= 2 else np.array([0.0, -1.0])
        if vec[1] > 0: vec = -vec
        dashes.append({'top_pt': top_pt, 'bottom_pt': bottom_pt, 'centroid': centroids[i], 'vec': vec})
    
    dashes.sort(key=lambda d: d['centroid'][1], reverse=True)
    tracks = []
    for dash in dashes:
        best_track_idx, best_score = -1, float('inf')
        for t_idx, track in enumerate(tracks):
            last_dash = track[-1]
            if dash['centroid'][1] > last_dash['centroid'][1] - 3: continue
            
            jump_vec = dash['bottom_pt'] - last_dash['top_pt']
            dist = np.linalg.norm(jump_vec)
            if dist == 0: continue
            
            max_dist = max(50, 400 * (last_dash['top_pt'][1] / H))
            if dist > max_dist: continue 
            
            jump_dir = jump_vec / dist
            alignment = np.dot(last_dash['vec'], jump_dir)
            dash_alignment = np.dot(dash['vec'], jump_dir)
            
            min_alignment = 0.85 + 0.10 * (dist / max_dist) 
            
            if alignment > min_alignment and dash_alignment > 0.80 and dist < best_score:
                best_score, best_track_idx = dist, t_idx
                
        if best_track_idx != -1: tracks[best_track_idx].append(dash)
        else: tracks.append([dash])
        
    new_ll_mask = np.zeros_like(vis_mask)
    for track in tracks:
        if len(track) > 1:
            for i in range(len(track) - 1):
                cv2.line(new_ll_mask, tuple(track[i]['top_pt'].astype(int)), 
                         tuple(track[i+1]['bottom_pt'].astype(int)), 255, thickness=4)
        
        bottom_dash = track[0]
        bottom_pt = bottom_dash['bottom_pt']
        vec = bottom_dash['vec']
        top_dash = track[-1]
        track_spatial_length = np.linalg.norm(bottom_pt - top_dash['top_pt'])
        
        if bottom_pt[1] > H * 0.7 and bottom_pt[1] < H - 5 and track_spatial_length > 100:
            down_vec = -vec 
            if down_vec[1] > 0.1: 
                dy = (H - 1) - bottom_pt[1]
                t = dy / down_vec[1]
                dx = t * down_vec[0]
                new_bottom_x = bottom_pt[0] + dx
                ext_pt = np.array([new_bottom_x, H - 1])
                cv2.line(new_ll_mask, tuple(bottom_pt.astype(int)), tuple(ext_pt.astype(int)), 255, thickness=4)

    return cv2.bitwise_or(vis_mask, new_ll_mask)

def average_curvature_from_centers(center_points):
    total_angle = 0.0
    for i in range(1, len(center_points) - 1):
        v1, v2 = np.array(center_points[i]) - np.array(center_points[i-1]), np.array(center_points[i+1]) - np.array(center_points[i])
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 0 and n2 > 0:
            total_angle += np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return total_angle

class Brain:
    def __init__(self, sensors, actuators, handler, config=None):
        self.camera = sensors.get_camera('camera_0')
        self.handler = handler
        self.config = config
        self.gpu = config.get('GPU', True) if config else True
        if not self.gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

        carla_port = int(os.environ.get('CARLA_PORT', 2000))
        self.client = carla.Client('localhost', carla_port)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.map = self.world.get_map()
        self.controller = handler.controller
        
        # Locate Ego Vehicle
        self.car = None
        for _ in range(30):
            for v in self.world.get_actors().filter('vehicle.*'):
                if v.attributes.get('role_name') == 'ego_vehicle' or len(self.world.get_actors().filter('vehicle.*')) == 1:
                    self.car = v
                    break
            if self.car: break
            time.sleep(1)
        
        if not self.car: raise RuntimeError("Ego vehicle not found.")

        # Auto-spawn Semantic Segmentation Camera
        blueprint_library = self.world.get_blueprint_library()
        seg_camera_bp = blueprint_library.find('sensor.camera.semantic_segmentation')
        
        # 1. Camera Configuration (Aligned with YOLOPv2 Retraining by default)
        # Retraining: x=1.5, y=0, z=2.5, pitch=-5.0, FOV=80
        cam_cfg = config.get('CameraTransform', {})
        loc_cfg = cam_cfg.get('Location', [1.5, 0.0, 2.5])
        rot_cfg = cam_cfg.get('Rotation', [-5.0, 0.0, 0.0])
        cam_fov = str(config.get('CameraFOV', 80))

        camera_transform = carla.Transform(
            carla.Location(x=loc_cfg[0], y=loc_cfg[1], z=loc_cfg[2]),
            carla.Rotation(pitch=rot_cfg[0], yaw=rot_cfg[1], roll=rot_cfg[2])
        )

        seg_camera_bp.set_attribute('image_size_x', '1280')
        seg_camera_bp.set_attribute('image_size_y', '720')
        seg_camera_bp.set_attribute('fov', cam_fov)
        
        self.seg_camera_actor = self.world.spawn_actor(seg_camera_bp, camera_transform, attach_to=self.car)
        self.seg_queue = queue.Queue()
        self.seg_camera_actor.listen(self.seg_queue.put)

        # 2. Align Existing RGB Camera (camera_0) to same transform
        # This avoids having to modify objects.json
        # We only align the camera used by the agent for inference (camera_0)
        try:
            target_role = self.camera.getTopic().split('/')[-2]
            for actor in self.world.get_actors():
                if actor.parent and actor.parent.id == self.car.id:
                    if 'sensor.camera.rgb' in actor.type_id:
                        role_name = actor.attributes.get('role_name')
                        if role_name == target_role:
                            actor.set_transform(camera_transform)
                            print(f"[Brain] Aligned Inference RGB camera {actor.id} ({role_name}) to {camera_transform}")
                        else:
                            print(f"[Brain] Skipping alignment for visualization camera: {role_name}")
        except Exception as e:
            print(f"[Brain] Warning: Could not selectively align camera: {e}")

        # Load SAC Agent (Best Model from user request)
        inference_file = config.get('ModelPath', '/home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/checkpoints/follow_lane_carla_sac_auto_carla_baselines/20260531-005501/model_360000_steps_20260531-233241.zip')
        self.sac_agent = SAC.load(inference_file, device="auto" if self.gpu else "cpu")
        
        self.appended_states = 10
        self.previous_states = [0] * 27 # Vector state size is 27
        self.v_goal_buffer = deque(maxlen=10)
        self.last_action = [0, 0]

        # Benchmarking State
        self.step = 0
        self.distance_run = 0.0
        self.last_location = self.car.get_transform().location
        self.last_movement_time = time.time()
        self.last_movement_distance = 0.0
        self.perception_dots = []
        self.last_x_centers = None
        self.LANE_JUMP_THRESHOLD = 0.15
        self.NON_DETECTED = -1

        self.spectator = self.world.get_spectator()
        self.initial_bev_saved = False
        self.final_bev_saved = False
        self.first_step_time = None

        import rospy
        from std_msgs.msg import Float32
        self.perception_pub = rospy.Publisher('/carla/ego_vehicle/perception_status', Float32, queue_size=1)
        self.percept_err_pub = rospy.Publisher('/carla/ego_vehicle/perception_error', Float32, queue_size=1)
        self.control_err_pub = rospy.Publisher('/carla/ego_vehicle/control_error', Float32, queue_size=1)

    def _save_spectator_snapshot(self, filename):
        import subprocess
        import json
        try:
            metrics_dir = getattr(self.controller, 'metrics_record_dir_path', '.')
            os.makedirs(metrics_dir, exist_ok=True)
            dots_json_path = os.path.join(metrics_dir, f"{filename}.dots.json")
            with open(dots_json_path, 'w') as f: json.dump(self.perception_dots, f)
            subprocess.check_call(["python3", "take_bev.py", metrics_dir, filename, dots_json_path])
        except Exception as e: print(f"Snapshot failed: {e}")

    def create_state_image(self, ll_mask, da_mask):
        """Prepare the 84x84 3-channel image for CNN input."""
        H, W = 720, 1280
        top = int(H * 0.40)
        bottom = int(H * 0.95)
        
        if ll_mask is None: ll_mask = np.zeros((H, W), dtype=np.uint8)
        if da_mask is None: da_mask = np.zeros((H, W), dtype=np.uint8)
        
        ll_crop = ll_mask[top:bottom, :]
        da_crop = da_mask[top:bottom, :]
        
        ll_resized = cv2.resize(ll_crop, (84, 84), interpolation=cv2.INTER_NEAREST)
        da_resized = cv2.resize(da_crop, (84, 84), interpolation=cv2.INTER_NEAREST)
        
        empty_channel = np.zeros((84, 84), dtype=np.uint8)
        # (C, H, W) format for PyTorch
        state_image = np.stack([ll_resized, da_resized, empty_channel], axis=0)
        return state_image

    def update_frame(self, fid, data): self.handler.update_frame(fid, data)

    def execute(self):
        self.step += 1
        if not self.car.is_alive: return True

        loc = self.car.get_transform().location
        self.distance_run += self.last_location.distance(loc)
        self.last_location = loc

        if self.step == 1:
            self.first_step_time = time.time()
            self.last_movement_time = time.time()
        if self.distance_run > self.last_movement_distance + 0.1:
            self.last_movement_time = time.time()
            self.last_movement_distance = self.distance_run
        
        if time.time() - self.last_movement_time > 20.0:
            self.controller.stop_car()
            return True

        if not self.final_bev_saved and hasattr(self.controller, 'lap_completed'):
            if self.controller.lap_completed(self.distance_run):
                # self._save_spectator_snapshot("bev_end.png")
                self.final_bev_saved = True
                self.controller.stop_car()
                return True

        # 1. PERCEPTION
        image = self.camera.getImage().data
        if image is None: return
        
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        detection_mode = self.config.get('DetectionMode', 'yolop_v1_clean_optimized')
        with torch.no_grad():
            if detection_mode == 'yolop_v1_clean_optimized':
                res = detect_lanes_yolop_clean_optimized_agent(image, None, None)
            elif detection_mode == 'yolop_v1_clean':
                res = detect_lanes_yolop_clean_agent(image, None, None)
            else:
                res = detect_lanes_yolop_hybrid_agent(image, None, None)
        
        detected_centers = res[2]
        yolop_mask = res[4]
        vis_image = res[6]
        drivable_mask = res[12] if len(res) >= 13 else (res[11] if len(res) == 12 else None)
        used_drivable_fallback = res[11] if len(res) >= 13 else 0

        # 2. GT ERROR & mIoU
        gt_error = 0.0
        miou = 0.0
        try:
            # Drain queue to get latest
            seg_img = None
            while not self.seg_queue.empty():
                seg_img = self.seg_queue.get_nowait()
            
            if seg_img:
                seg_np = np.frombuffer(seg_img.raw_data, dtype=np.uint8).reshape((seg_img.height, seg_img.width, 4))
                seg_class = seg_np[:, :, 2]
                gt_lane_mask = (seg_class == 6).astype(np.uint8) * 255
                perfect_gt = connect_dashed_lines(gt_lane_mask)
                
                h_gt, w_gt = perfect_gt.shape
                yolop_mask_resized = cv2.resize(yolop_mask, (w_gt, h_gt), interpolation=cv2.INTER_NEAREST)
                
                inter = np.logical_and(perfect_gt > 0, yolop_mask_resized > 0).sum()
                union = np.logical_or(perfect_gt > 0, yolop_mask_resized > 0).sum()
                miou = inter / (union + 1e-6)
                gt_error = 1.0 - miou
        except Exception: pass

        from std_msgs.msg import Float32
        self.percept_err_pub.publish(Float32(float(gt_error)))

        # 3. CONTROL ERROR
        lat_dev = get_ground_truth_offset(self.car, self.map)
        self.control_err_pub.publish(Float32(float(abs(lat_dev))))

        # 4. SAC NAVIGATION (CNN + Vector)
        h_orig, w_orig, _ = image.shape
        states, x_norm, _ = CarlaObservationBuilder.normalize_centers(detected_centers, w_orig, h_orig, self.appended_states)
        
        v = self.car.get_velocity()
        speed = (v.x**2 + v.y**2 + v.z**2)**0.5
        w_angle = self.car.get_control().steer
        
        mean_k = average_curvature_from_centers(detected_centers)
        dev_pts = np.sum(np.abs(np.array(x_norm) - 0.5) > 0.1)
        v_goal_now = CarlaObservationBuilder.calculate_v_goal(mean_k, abs(lat_dev), dev_pts, speed, self.appended_states)
        self.v_goal_buffer.append(v_goal_now)
        v_goal = sum(self.v_goal_buffer) / len(self.v_goal_buffer)

        # Build SAC state vector (27 elements)
        st_vec = list(states) # 20 elements
        st_vec.append(speed / 25)
        st_vec.append(v_goal / 25)
        st_vec.append(w_angle)
        st_vec.append(self.last_action[0])
        st_vec.append(self.last_action[1])
        st_vec.append(float(mean_k))
        st_vec.append(float(used_drivable_fallback))

        # Build CNN input image
        state_img = self.create_state_image(yolop_mask, drivable_mask)

        # Combined Dict Observation
        obs = {
            "image": state_img,
            "vector": np.array(st_vec, dtype=np.float32)
        }
        
        [action, _] = self.sac_agent.predict(obs, deterministic=True)
        self.last_action = action
        
        throttle = float(action[0]) if action[0] > 0 else 0
        brake = -float(action[0]) if action[0] <= 0 else 0
        self.car.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=float(action[1])))

        # 5. DOTS & VIZ
        jump = False
        if self.last_x_centers is not None:
            valid = (np.array(x_norm) != self.NON_DETECTED) & (self.last_x_centers != self.NON_DETECTED)
            if np.any(valid) and np.any(np.abs(np.array(x_norm)[valid] - self.last_x_centers[valid]) > self.LANE_JUMP_THRESHOLD):
                jump = True
        self.last_x_centers = np.array(x_norm)

        is_correct = bool(miou > 0.3 and not jump)
        self.perception_dots.append({'x': loc.x, 'y': loc.y, 'z': loc.z, 'correct': is_correct})
        self.perception_pub.publish(Float32(1.0 if is_correct else 0.0))
        
        color = carla.Color(0, 255, 0) if is_correct else carla.Color(255, 0, 0)
        self.world.debug.draw_string(loc + carla.Location(z=0.5), "X", color=color, life_time=1500.0, persistent_lines=True)

        self.update_frame('frame_0', cv2.cvtColor(yolop_mask, cv2.COLOR_GRAY2RGB))
        self.update_frame('frame_1', vis_image)
        self.update_frame('frame_2', cv2.cvtColor(drivable_mask, cv2.COLOR_GRAY2RGB) if drivable_mask is not None else np.zeros_like(image))

        return False
