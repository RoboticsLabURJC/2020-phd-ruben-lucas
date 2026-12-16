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
        # Recursively unpack any nesting under list or 'Config' key
        while True:
            if isinstance(config, list) and len(config) > 0:
                config = config[0]
            elif isinstance(config, dict) and 'Config' in config:
                config = config['Config']
            elif isinstance(config, dict) and 'config' in config:
                config = config['config']
            else:
                break
                
        if not isinstance(config, dict):
            config = {}
            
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

        # Set dynamic delta seconds from config (defaults to 0.1 to match training)
        try:
            delta_sec = float(config.get('FixedDeltaSeconds', 0.1))
            settings = self.world.get_settings()
            if settings.synchronous_mode:
                settings.fixed_delta_seconds = delta_sec
                self.world.apply_settings(settings)
                print(f"[Brain-Stacked] Set CARLA fixed_delta_seconds to {delta_sec}")
        except Exception as e:
            print(f"[Brain-Stacked] Warning: Could not adjust fixed_delta_seconds: {e}")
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

        blueprint_library = self.world.get_blueprint_library()
        seg_camera_bp = blueprint_library.find('sensor.camera.rgb')
        
        # Camera Configuration
        cam_cfg = config.get('CameraTransform', {})
        loc_cfg = cam_cfg.get('Location', [0.5, 0.0, 2.5])
        rot_cfg = cam_cfg.get('Rotation', [-10.0, 0.0, 0.0])
        cam_fov = str(config.get('CameraFOV', 130))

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
        # 1. PERCEPTION
        # Dynamically set camera parameters based on configured CameraFOV for precise geometry and lane reconstruction
        from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import set_camera_config, CameraConfig
        # if str(self.config.get('CameraFOV', 80)) in ["130", "140"]:
        if str(self.config.get('CameraFOV', 80)) in ["110"]:
            set_camera_config(CameraConfig.NEW_CAM)
        else:
            set_camera_config(CameraConfig.OLD_CAM)

        self.camera_transform = camera_transform
        self.camera_aligned = False
        # Align Existing RGB Camera (camera_0) to same transform (kept as safety/visualization backup)
        try:
            target_role = self.camera.getTopic().split('/')[-2]
            for actor in self.world.get_actors():
                if actor.parent and actor.parent.id == self.car.id:
                    if 'sensor.camera.rgb' in actor.type_id:
                        role_name = actor.attributes.get('role_name')
                        if role_name == target_role:
                            actor.set_transform(camera_transform)
                            print(f"[Brain-Stacked] Aligned Inference RGB camera {actor.id} ({role_name}) to {camera_transform}")
                            self.camera_aligned = True
                        else:
                            print(f"[Brain-Stacked] Skipping alignment for visualization camera: {role_name}")
        except Exception as e:
            print(f"[Brain-Stacked] Warning: Could not selectively align camera: {e}")

        # Load SAC Agent (aligned to followlane_carla_sb_3)
        inference_file = config.get('ModelPath', '/home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/checkpoints/sac/follow_lane_sac_auto_carla_baselines/20260617-224155/model_440000_steps_20260619-001038.zip')
        self.sac_agent = SAC.load(inference_file, device="auto" if self.gpu else "cpu")
        
        # VGoal Filter Parameters (Configurable to tune braking aggressiveness in curves)
        self.v_goal_sma_len = int(config.get('VGoalSMALen', 15))
        self.v_goal_ema_alpha = float(config.get('VGoalEMAAlpha', 0.15))

        self.appended_states = 10
        self.state_history = deque(maxlen=3)
        self.v_goal_buffer = deque(maxlen=self.v_goal_sma_len)
        self.v_goal_filtered = None
        self.last_action = [0, 0]

        # Contour Tracking State (essential for Path Persistence and vector prediction)
        self.prev_left_contour = None
        self.prev_right_contour = None

        # Benchmarking State
        self.step = 0
        self.distance_run = 0.0
        self.last_logged_distance = 0.0
        self.last_location = self.car.get_transform().location
        self.last_movement_time = time.time()
        self.last_movement_distance = 0.0
        self.perception_dots = []
        self.last_x_centers = None
        self.LANE_JUMP_THRESHOLD = 0.15
        self.NON_DETECTED = -1
        self.consecutive_jumps = 0
        self.capture_broken_imgs = False
        self.last_raw_image = None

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
        pass

    def update_frame(self, fid, data): self.handler.update_frame(fid, data)

    def execute(self):
        self.step += 1
        if not self.car.is_alive: return True
        # time.sleep(0.2)
        loc = self.car.get_transform().location
        self.distance_run += self.last_location.distance(loc)
        self.last_location = loc

        if self.step == 1:
            self.first_step_time = time.time()
            self.last_movement_time = time.time()
            
            # Robust dynamic alignment backup on first simulation step (defeats ROS bridge race conditions)
            if not self.camera_aligned:
                try:
                    target_role = self.camera.getTopic().split('/')[-2]
                    for actor in self.world.get_actors():
                        if actor.parent and actor.parent.id == self.car.id:
                            if 'sensor.camera.rgb' in actor.type_id:
                                role_name = actor.attributes.get('role_name')
                                if role_name == target_role:
                                    actor.set_transform(self.camera_transform)
                                    print(f"[Brain-Stacked-Dynamic] Re-aligned Inference RGB camera {actor.id} ({role_name}) to {self.camera_transform}")
                                    self.camera_aligned = True
                except Exception as e:
                    print(f"[Brain-Stacked-Dynamic] Warning: Could not selectively align camera dynamically: {e}")
        if self.distance_run > self.last_movement_distance + 0.1:
            self.last_movement_time = time.time()
            self.last_movement_distance = self.distance_run
        
        if time.time() - self.last_movement_time > 20.0:
            self.controller.stop_car()
            return True

        if not self.final_bev_saved and hasattr(self.controller, 'lap_completed'):
            if self.controller.lap_completed(self.distance_run):
                self.final_bev_saved = True
                self.controller.stop_car()
                return True

        # Retrieve the perfect aligned 1280x720 130 FOV RGB image directly from dynamically spawned camera queue
        # Block until the fresh frame for this tick is queued (prevents race-condition flickering with old topic)
        rgb_img_msg = self.seg_queue.get(timeout=1.0)
        # Drain any older frames to get the absolute freshest one
        while not self.seg_queue.empty():
            rgb_img_msg = self.seg_queue.get_nowait()

        # Parse raw BGRA byte buffer from CARLA into BGR NumPy image (matches training BGR representation exactly)
        image_rgba = np.frombuffer(rgb_img_msg.raw_data, dtype=np.uint8).reshape((rgb_img_msg.height, rgb_img_msg.width, 4))
        image = image_rgba[:, :, :3].copy()

        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()

        detection_mode = self.config.get('DetectionMode', 'yolop_v1_clean_optimized')
        with torch.no_grad():
            if detection_mode == 'yolop_v1_clean_optimized':
                res = detect_lanes_yolop_clean_optimized_agent(
                    image, 
                    prev_left_contour=self.prev_left_contour, 
                    prev_right_contour=self.prev_right_contour
                )
            elif detection_mode == 'yolop_v1_multiple':
                res = detect_lanes_yolop_clean_optimized_agent(
                    image, 
                    prev_left_contour=self.prev_left_contour, 
                    prev_right_contour=self.prev_right_contour,
                    use_multiple_models=True
                )
            elif detection_mode == 'yolop_v1_clean':
                res = detect_lanes_yolop_clean_agent(
                    image, 
                    prev_left_contour=self.prev_left_contour, 
                    prev_right_contour=self.prev_right_contour
                )
            else:
                res = detect_lanes_yolop_hybrid_agent(
                    image, 
                    prev_left_contour=self.prev_left_contour, 
                    prev_right_contour=self.prev_right_contour
                )
        
        distance_to_center = res[1]
        detected_centers = res[2]
        yolop_mask = res[4]
        vis_image = res[6]
        self.prev_left_contour = res[9]
        self.prev_right_contour = res[10]
        drivable_mask = res[12] if len(res) >= 13 else (res[11] if len(res) == 12 else None)
        used_drivable_fallback = res[11] if len(res) >= 13 else 0

        # 2. GT ERROR & mIoU
        gt_error = 0.0
        miou = 0.0
        try:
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

        # 4. SAC NAVIGATION (Vector Only, stacked to 78 elements)
        h_orig, w_orig, _ = image.shape
        states, x_norm, _ = CarlaObservationBuilder.normalize_centers(detected_centers, w_orig, h_orig, self.appended_states)
        
        v = self.car.get_velocity()
        speed = (v.x**2 + v.y**2 + v.z**2)**0.5
        w_angle = self.car.get_control().steer
        
        mean_k = average_curvature_from_centers(detected_centers)
        dev_pts = np.sum(np.abs(np.array(x_norm) - 0.5) > 0.1)

        # Exact aligned v_goal calculation from followlane_carla_sb_3.py (training env)
        curvature_threshold = 0.5
        effective_angle = max(0, mean_k - curvature_threshold)
        curvature_penalty = 35.0 * effective_angle
        dist_penalty = abs(distance_to_center) * 10.0

        v_goal_now = 22.0 - curvature_penalty - dist_penalty
        v_goal_now = np.clip(v_goal_now, 4.0, 22.0)

        # SMA filtering
        self.v_goal_buffer.append(v_goal_now)
        v_goal_sma = sum(self.v_goal_buffer) / len(self.v_goal_buffer)

        # EMA low-pass filtering (matches training followlane env exactly, or uses user-configured value)
        if self.v_goal_filtered is None:
            self.v_goal_filtered = v_goal_sma
        else:
            alpha = self.v_goal_ema_alpha
            self.v_goal_filtered = alpha * v_goal_sma + (1 - alpha) * self.v_goal_filtered
        v_goal = self.v_goal_filtered

        # Adapt observation shape dynamically (26 for non-stacked models, 78 for stacked models)
        expected_size = self.sac_agent.observation_space.shape[0]

        # Build SAC state vector (26 elements) with dynamic speed/error feedback
        st_vec = list(states) # 20 elements
        st_vec.append(speed / 25)
        
        if expected_size == 26:
            st_vec.append(v_goal / 25)  # Absolute v_goal for older non-stacked models
        else:
            st_vec.append((v_goal - speed) / 25) # Relative speed_error for new stacked models
            
        st_vec.append(w_angle)
        
        if self.step == 1:
            # Initialize previous actions as all zeroes on step 1 (prevents out-of-distribution steering spikes)
            self.last_action = [0.0, 0.0]
            
        st_vec.append(self.last_action[0])
        st_vec.append(self.last_action[1])
        st_vec.append(float(used_drivable_fallback))
        
        # History queue logic for 3-frame stacking matching SB3's VecFrameStack exactly
        if len(self.state_history) == 0:
            # On first step (reset), initialize the stack with zeroes for older frames and put the newest frame at the end
            self.state_history.append(np.zeros_like(st_vec))
            self.state_history.append(np.zeros_like(st_vec))
            self.state_history.append(st_vec)
        else:
            self.state_history.append(st_vec)
            
        if expected_size == 26:
            st_vec_input = np.array(st_vec).astype(np.float32)
        else:
            # Concatenate 3 frames of 26 elements to get 78 elements
            st_vec_input = np.concatenate([np.array(x) for x in self.state_history]).astype(np.float32)

        [action, _] = self.sac_agent.predict(st_vec_input, deterministic=True)
        self.last_action = action

        # Debug console print to trace target vs actual speeds and actions in real-time
        print(f"[DEBUG-PILOT] Step: {self.step} | Mean_K: {mean_k:.3f} | Dist: {distance_to_center:.3f} | V_Goal: {v_goal:.2f} m/s | Speed: {speed:.2f} m/s | Error: {(v_goal - speed):.2f} | Action Steer: {action[1]:.4f} | Action Throttle: {action[0]:.4f}")
        
        if self.step == 10:
            print(f"[DEBUG-STATE] Step 10 State Vector (26 elements): {[round(float(s), 4) for s in st_vec]}")
        
        throttle = float(action[0]) if action[0] > 0 else 0
        brake = -float(action[0]) if action[0] <= 0 else 0
        self.car.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=float(action[1])))

        # 5. DOTS & VIZ
        jump = False
        current_x_centers = np.array(x_norm)
        if self.last_x_centers is not None:
            valid = (current_x_centers != self.NON_DETECTED) & (self.last_x_centers != self.NON_DETECTED)
            if np.any(valid):
                x_differences = np.abs(current_x_centers - self.last_x_centers)
                x_differences_valid = x_differences[valid]
                
                dynamic_jump_threshold = self.LANE_JUMP_THRESHOLD + (self.consecutive_jumps * 0.02)
                
                if np.any(x_differences_valid > dynamic_jump_threshold):
                    jump = True
                    max_diff = np.max(x_differences_valid)
                    print(f"[JUMP DETECTED] Max Shift: {max_diff:.4f} > Threshold: {dynamic_jump_threshold:.4f}")

        if jump:
            self.consecutive_jumps += 1
            reason = "Jumped"
            if self.capture_broken_imgs:
                img_path = f"/home/ruben/Desktop/lane_detection_labels/broken_perc_curated/jump_{reason}_{int(time.time()*1000)}.png"
                os.makedirs(os.path.dirname(img_path), exist_ok=True)
                cv2.imwrite(img_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                if self.last_raw_image is not None:
                    cv2.imwrite(img_path.replace('.png', '_prev.png'), cv2.cvtColor(self.last_raw_image, cv2.COLOR_RGB2BGR))
        else:
            self.consecutive_jumps = 0

        self.last_x_centers = current_x_centers
        self.last_raw_image = image

        is_correct = bool(miou > 0.3 and not jump)
        self.perception_dots.append({'x': loc.x, 'y': loc.y, 'z': loc.z, 'correct': is_correct})
        self.perception_pub.publish(Float32(1.0 if is_correct else 0.0))
        
        color = carla.Color(0, 255, 0) if is_correct else carla.Color(255, 0, 0)
        self.world.debug.draw_string(loc + carla.Location(z=0.5), "X", color=color, life_time=1500.0, persistent_lines=True)

        self.update_frame('frame_0', cv2.cvtColor(yolop_mask, cv2.COLOR_GRAY2RGB))
        
        # Overlay target speed (v_goal) and actual vehicle speed on frame_1 visualization
        vis_image_drawn = vis_image.copy() if vis_image is not None else np.zeros_like(image)
        text_str = f"v_goal: {v_goal:.2f} m/s | speed: {speed:.2f} m/s"
        cv2.putText(
            vis_image_drawn,
            text_str,
            (30, 50),                      # Position in top-left corner
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,                           # Font scale
            (0, 255, 0),                   # High-visibility Green color
            3,                             # Thickness
            cv2.LINE_AA
        )
        self.update_frame('frame_1', vis_image_drawn)
        self.update_frame('frame_2', cv2.cvtColor(drivable_mask, cv2.COLOR_GRAY2RGB) if drivable_mask is not None else np.zeros_like(image))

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

        # Add periodic location logging to gather new spawn points
        if self.distance_run - self.last_logged_distance >= 50.0:
            self.last_logged_distance = self.distance_run
            print(f"car progressed {self.distance_run:.2f}")
            current_transform = self.car.get_transform()
            loc = current_transform.location
            rot = current_transform.rotation
            print(f"[STEP {self.step}] Current Position: {loc.x:.2f}, {loc.y:.2f}, {loc.z:.2f}, {rot.roll:.2f}, {rot.pitch:.2f}, {rot.yaw:.2f}")

        return False

    def __del__(self):
        try:
            if hasattr(self, 'seg_camera_actor') and self.seg_camera_actor:
                self.seg_camera_actor.destroy()
        except Exception:
            pass
