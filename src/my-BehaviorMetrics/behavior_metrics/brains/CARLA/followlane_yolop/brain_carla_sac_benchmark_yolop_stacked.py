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
import json
import queue
from collections import deque
from stable_baselines3 import SAC
from pydantic import BaseModel
from std_msgs.msg import Float32

# Inject RL-Studio path
base_src_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
rl_studio_path = os.path.join(base_src_dir, 'RL-Studio')
if rl_studio_path not in sys.path:
    sys.path.insert(0, rl_studio_path)

from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import detect_lanes_yolop_clean_optimized_agent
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
            else:
                settings.fixed_delta_seconds = 0.0
                self.world.apply_settings(settings)
                print(f"[Brain-Stacked] Disabled fixed_delta_seconds (set to 0.0) for asynchronous mode")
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
        from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import set_camera_config, CameraConfig, init_ipm_for_fov
        # if str(self.config.get('CameraFOV', 80)) in ["130", "140"]:
        if str(self.config.get('CameraFOV', 80)) in ["110", "140"]:
            set_camera_config(CameraConfig.NEW_CAM)
        else:
            set_camera_config(CameraConfig.OLD_CAM)

        init_ipm_for_fov(
            fov_deg=float(cam_fov),
            pitch_deg=float(rot_cfg[0]),
            cam_z=float(loc_cfg[2]),
            cam_x=float(loc_cfg[0]),
            W=1280.0,
            H=720.0,
        )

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
        inference_file = config.get('ModelPath')
        self.sac_agent = SAC.load(inference_file, device="auto" if self.gpu else "cpu")
        
        # VGoal Filter Parameters (Configurable to tune braking aggressiveness in curves)
        self.v_goal_sma_len = int(config.get('VGoalSMALen', 3))  # Aligned to size 3 for modern models
        self.v_goal_ema_alpha = float(config.get('VGoalEMAAlpha', 0.25)) # Aligned to 0.25 for modern models
        self.v_goal_planner = config.get('v_goal_planner', 'yolop_vgoal')

        self.appended_states = 10
        self.state_history = deque(maxlen=3)
        self.v_goal_buffer = deque(maxlen=self.v_goal_sma_len)
        self.v_goal_filtered = None
        self.last_action = [0, 0]

        # Simulation of Async Behavior in Sync Mode
        self.control_buffer = deque(maxlen=10)
        self.timing_logs = config.get('TimingLogs', True)
        self.performance_logs = config.get('PerformanceLogs', False)
        self.simulate_vision_delay = int(config.get('SimulateVisionDelay', 0))
        self.simulate_action_delay = int(config.get('SimulateActionDelay', 0))
        self.vision_buffer = deque(maxlen=10)
        self.last_applied_steer = 0.0
        self.steer_ema_alpha = float(config.get('SteerEMAAlpha', 1.0))
        self.sync_telemetry = config.get('SyncTelemetry', True)
        self.publish_debug_errors = bool(config.get('PublishDebugErrors', False))

        # Contour Tracking State (essential for Path Persistence and vector prediction)
        self.prev_left_contour = None
        self.prev_right_contour = None

        # Benchmarking State
        self.step = 0
        self.distance_run = 0.0
        self.last_logged_distance = 0.0
        self.last_location = self.car.get_transform().location
        self.last_movement_time = time.time()
        self.last_step_sim_time = None
        self.perception_latencies = []
        self.total_cycle_latencies = []
        self.stage_latencies = []
        self.ros_norm_breakdown = []
        self.latency_log_path = os.path.join(
            "logs", "latency_benchmarks", f"latency_{time.strftime('%Y%m%d-%H%M%S')}.json"
        )
        self.last_exec_time = None
        self.stretched_steps_count = 0
        self.max_step_delta = 0.0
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
        self.perception_pub = rospy.Publisher('/carla/ego_vehicle/perception_status', Float32, queue_size=1, tcp_nodelay=True)
        self.percept_err_pub = rospy.Publisher('/carla/ego_vehicle/perception_error', Float32, queue_size=1, tcp_nodelay=True)
        self.control_err_pub = rospy.Publisher('/carla/ego_vehicle/control_error', Float32, queue_size=1, tcp_nodelay=True)

    def _save_spectator_snapshot(self, filename):
        pass

    def update_frame(self, fid, data): self.handler.update_frame(fid, data)


    def _print_latency_summary(self):
        if self.stage_latencies:
            os.makedirs(os.path.dirname(self.latency_log_path), exist_ok=True)
            with open(self.latency_log_path, "w") as f:
                json.dump(self.stage_latencies, f, indent=2)
        if len(self.perception_latencies) > 5:
            p_lats = np.array(self.perception_latencies)
            c_lats = np.array(self.total_cycle_latencies) if len(self.total_cycle_latencies) > 5 else p_lats
            p_mean, p95, p99 = np.mean(p_lats), np.percentile(p_lats, 95), np.percentile(p_lats, 99)
            c_mean, c95, c99 = np.mean(c_lats), np.percentile(c_lats, 95), np.percentile(c_lats, 99)
            freq_hz = 1000.0 / c_mean if c_mean > 0 else 0.0
            print(f"\n[LATENCY BENCHMARK SUMMARY (Step {self.step})]")
            print(f"  Perception Latency   : Mean={p_mean:.1f}ms | P95={p95:.1f}ms | P99={p99:.1f}ms | Max={np.max(p_lats):.1f}ms")
            print(f"  Total Cycle Duration : Mean={c_mean:.1f}ms | P95={c95:.1f}ms | P99={c99:.1f}ms | Max={np.max(c_lats):.1f}ms")
            print(f"  Effective Frequency  : {freq_hz:.2f} Hz\n")
        if self.ros_norm_breakdown:
            keys = self.ros_norm_breakdown[0].keys()
            print(f"[ROS & NORM BREAKDOWN (N={len(self.ros_norm_breakdown)})]")
            for k in keys:
                arr = np.array([r[k] for r in self.ros_norm_breakdown], dtype=float)
                print(f"  {k:24s}: Mean={np.mean(arr):.2f}ms | Median={np.median(arr):.2f}ms | P95={np.percentile(arr, 95):.2f}ms")
            print()

    def execute(self):
        t_exec_start = time.time()
        t_perf_start = time.perf_counter()
        if self.last_exec_time is not None:
            cycle_dt = t_exec_start - self.last_exec_time
            self.total_cycle_latencies.append(cycle_dt * 1000.0)
        self.last_exec_time = t_exec_start
        self.step += 1
        if not self.car.is_alive: return True
        # time.sleep(0.2)
        loc = self.car.get_transform().location
        self.distance_run += self.last_location.distance(loc)
        self.last_location = loc

        if self.step == 1:
            self.first_step_time = time.time()
            self.last_movement_time = time.time()
            self.last_real_location = self.car.get_transform().location
            self.last_real_time = time.time()
            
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
            self._print_latency_summary(); self.controller.stop_car()
            return True

        if not self.final_bev_saved and hasattr(self.controller, 'lap_completed'):
            if self.controller.lap_completed(self.distance_run):
                self.final_bev_saved = True
                self._print_latency_summary(); self.controller.stop_car()
                return True

        # Retrieve the perfect aligned 1280x720 130 FOV RGB image directly from dynamically spawned camera queue
        # Block until the fresh frame for this tick is queued (prevents race-condition flickering with old topic)
        t_wait_start = time.perf_counter()
        rgb_img_msg = self.seg_queue.get(timeout=1.0)
        # Drain any older frames to get the absolute freshest one
        while not self.seg_queue.empty():
            rgb_img_msg = self.seg_queue.get_nowait()
        t_wait_end = time.perf_counter()

        # Parse raw BGRA byte buffer from CARLA into BGR NumPy image (matches training BGR representation exactly)
        t_proc_start = time.perf_counter()
        t_decode_start = t_proc_start
        image_rgba = np.frombuffer(rgb_img_msg.raw_data, dtype=np.uint8).reshape((rgb_img_msg.height, rgb_img_msg.width, 4))
        image = cv2.cvtColor(image_rgba, cv2.COLOR_BGRA2BGR)
        t_decode_end = time.perf_counter()

        # Read synced telemetry (speed and steering angle) immediately at camera capture time to prevent temporal lag mismatch
        t_sync_start = time.perf_counter()
        if self.sync_telemetry:
            v_synced = self.car.get_velocity()
            speed_synced = (v_synced.x**2 + v_synced.y**2 + v_synced.z**2)**0.5
            w_angle_synced = self.car.get_control().steer
        else:
            speed_synced = None
            w_angle_synced = None
        t_sync_end = time.perf_counter()

        t_cache_start = time.perf_counter()
        import torch
        t_cache_end = time.perf_counter()

        detection_mode = self.config.get('postprocessing_strategy', self.config.get('DetectionMode', 'yolop_v1_clean_optimized'))
        t_perc_start = time.time()
        with torch.no_grad():
            if detection_mode in ['carla_perfect', 'carla_perfect_like_yolop']:
                if not hasattr(self, 'lane_detector'):
                    from brains.CARLA.utils.lanes_detector import LaneDetector
                    # Standard cam_transform aligned to camera_transform config
                    cam_transform = self.camera_transform
                    self.lane_detector = LaneDetector(self.car, self.map, self.world, [1], cam_transform, float(self.config.get('CameraFOV', 110)), 10)
                    self.lane_detector.detection_mode = detection_mode
                
                # Image processing using perfect lane detector
                center_points, stacked_image, distance_to_center, _ = self.lane_detector.process_image(image)
                detected_centers = center_points
                yolop_mask = np.zeros_like(image[:, :, 0])
                vis_image = stacked_image
                drivable_mask = np.zeros_like(image[:, :, 0])
                used_drivable_fallback = 0
            elif detection_mode == 'yolop_v1_clean_optimized':
                res = detect_lanes_yolop_clean_optimized_agent(
                    image, 
                    prev_left_contour=self.prev_left_contour, 
                    prev_right_contour=self.prev_right_contour
                )
                distance_to_center = res[1]
                detected_centers = res[2]
                yolop_mask = res[4]
                vis_image = res[6]
                self.prev_left_contour = None
                self.prev_right_contour = None
                used_drivable_fallback = res[9] if len(res) > 9 else 0
                drivable_mask = res[10] if len(res) > 10 else None
            elif detection_mode == 'yolop_v1_multiple':
                res = detect_lanes_yolop_clean_optimized_agent(
                    image, 
                    prev_left_contour=self.prev_left_contour, 
                    prev_right_contour=self.prev_right_contour,
                    use_multiple_models=True
                )
                distance_to_center = res[1]
                detected_centers = res[2]
                yolop_mask = res[4]
                vis_image = res[6]
                self.prev_left_contour = None
                self.prev_right_contour = None
                used_drivable_fallback = res[9] if len(res) > 9 else 0
                drivable_mask = res[10] if len(res) > 10 else None
            elif detection_mode == 'yolop_v1_clean':
                res = detect_lanes_yolop_clean_agent(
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

        # Vision Delay Simulation Buffer
        current_vision_data = (distance_to_center, detected_centers, yolop_mask, vis_image, used_drivable_fallback)
        self.vision_buffer.append(current_vision_data)

        if self.simulate_vision_delay > 0:
            if len(self.vision_buffer) > self.simulate_vision_delay:
                distance_to_center, detected_centers, yolop_mask, vis_image, used_drivable_fallback = self.vision_buffer[-1 - self.simulate_vision_delay]
            else:
                distance_to_center, detected_centers, yolop_mask, vis_image, used_drivable_fallback = self.vision_buffer[0]

        # 2. GT ERROR & mIoU
        t_gt_ros_start = time.perf_counter()
        gt_error = 0.0
        miou = 0.0
        if self.publish_debug_errors:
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

            self.percept_err_pub.publish(Float32(float(gt_error)))

            # 3. CONTROL ERROR
            lat_dev = get_ground_truth_offset(self.car, self.map)
            self.control_err_pub.publish(Float32(float(abs(lat_dev))))

        # 4. SAC NAVIGATION (Vector Only, stacked to 78 elements)
        t_gt_ros_end = time.perf_counter()
        t_norm_start = time.perf_counter()
        h_orig, w_orig, _ = image.shape
        states, x_norm, _ = CarlaObservationBuilder.normalize_centers(detected_centers, w_orig, h_orig, self.appended_states)
        
        if self.sync_telemetry and speed_synced is not None and w_angle_synced is not None:
            speed = speed_synced
            w_angle = w_angle_synced
        else:
            v = self.car.get_velocity()
            speed = (v.x**2 + v.y**2 + v.z**2)**0.5
            w_angle = self.car.get_control().steer
        
        mean_k = average_curvature_from_centers(detected_centers)
        
        # Aligned to training environment slicing and threshold (look-ahead [:-4] and > 0.1 threshold)
        dev_pts = np.sum(np.abs(np.array(x_norm)[:-4] - 0.5) > 0.1)

        # Exact aligned v_goal calculation from followlane_carla_sb_3.py (training env)
        # Dynamically choose speed planner based on self.v_goal_planner configuration setting
        if self.v_goal_planner == "gt_vgoal":
            v_goal_now = calculate_v_goal_gt(mean_k, distance_to_center, dev_pts, self.appended_states)
        elif self.v_goal_planner == "0707_vgoal":
            v_goal_now = calculate_v_goal_0707(mean_k, distance_to_center, dev_pts, speed)
        elif self.v_goal_planner in ("0508_extreme_conservative", "extreme_conservative"):
            from rl_studio.envs.carla.followlane.speed_planning import calculate_v_goal_extreme_conservative
            v_goal_now = calculate_v_goal_extreme_conservative(
                mean_k,
                distance_to_center,
                dev_pts,
                speed,
                ll_segment=yolop_mask,
                da_seg=drivable_mask,
                show_telemetry=False,
                town_name=self.map.name
            )
        else:
            # Default to yolop_vgoal (our latest, less conservative telemetry-tuned planner)
            v_goal_now = calculate_v_goal(mean_k, distance_to_center, dev_pts, speed)

        self.v_goal_buffer.append(v_goal_now)
        v_goal_sma = sum(self.v_goal_buffer) / len(self.v_goal_buffer)

        # Aligned asymmetric EMA low-pass filtering matching training environment precisely
        if self.v_goal_planner == "default":
            v_goal = v_goal_sma
        else:
            if self.v_goal_filtered is None:
                self.v_goal_filtered = v_goal_sma
            else:
                alpha = 0.85 if v_goal_sma < self.v_goal_filtered else 0.15
                self.v_goal_filtered = alpha * v_goal_sma + (1 - alpha) * self.v_goal_filtered
            v_goal = self.v_goal_filtered

        # Adapt observation shape dynamically (25/26 for non-stacked models, 75/78/84 for stacked models)
        expected_size = self.sac_agent.observation_space.shape[0]

        # Build SAC state vector with dynamic speed/error feedback
        st_vec = list(states) # 20 elements
        st_vec.append(speed / 25)
        
        if expected_size in (25, 26):
            st_vec.append(v_goal / 25)  # Absolute v_goal for older non-stacked models
        else:
            st_vec.append((v_goal - speed) / 25) # Relative speed_error for stacked models
            
        st_vec.append(w_angle)
        
        if self.step == 1:
            # Initialize previous actions as all zeroes on step 1 (prevents out-of-distribution steering spikes)
            self.last_action = [0.0, 0.0]
            
        st_vec.append(self.last_action[0])
        st_vec.append(self.last_action[1])
        if expected_size in (26, 78, 84):
            st_vec.append(float(used_drivable_fallback)) # 26 elements
        
        if expected_size == 84:
            st_vec.append(self.last_action[0])
            st_vec.append(self.last_action[1]) # 28 elements
        
        # History queue logic for 3-frame stacking matching SB3's VecFrameStack exactly
        st_arr = np.asarray(st_vec, dtype=np.float32)
        if len(self.state_history) == 0:
            # On first step (reset), initialize the stack by repeating the initial state vector 3 times
            self.state_history.append(st_arr)
            self.state_history.append(st_arr)
            self.state_history.append(st_arr)
        else:
            self.state_history.append(st_arr)
            
        t_perc_end = time.time()
        self.perception_latencies.append((t_perc_end - t_perc_start) * 1000.0)

        if expected_size in (25, 26):
            st_vec_input = st_arr
        else:
            # Concatenate 3 frames of elements
            st_vec_input = np.concatenate(self.state_history)

        t_norm_end = time.perf_counter()
        t_sac_start = time.perf_counter()
        [action, _] = self.sac_agent.predict(st_vec_input, deterministic=True)
        t_sac_end = time.perf_counter()
        self.last_action = action

        # Debug console print to trace target vs actual speeds and actions in real-time
        if self.timing_logs:
            print(f"[DEBUG-PILOT] Step: {self.step} | Mean_K: {mean_k:.3f} | Dist: {distance_to_center:.3f} | V_Goal: {v_goal:.2f} m/s | Speed: {speed:.2f} m/s | Error: {(v_goal - speed):.2f} | Action Steer: {action[1]:.4f} | Action Throttle: {action[0]:.4f}")
        
        if self.step == 10:
            print(f"[DEBUG-STATE] Step 10 State Vector (26 elements): {[round(float(s), 4) for s in st_vec]}")
        
        throttle = float(action[0]) if action[0] > 0 else 0
        brake = -float(action[0]) if action[0] <= 0 else 0

        # Apply steering EMA smoothing to prevent high-frequency oscillations under latency
        if self.step == 1:
            self.last_applied_steer = float(action[1])
        else:
            self.last_applied_steer = self.steer_ema_alpha * float(action[1]) + (1.0 - self.steer_ema_alpha) * self.last_applied_steer

        current_control = carla.VehicleControl(throttle=throttle, brake=brake, steer=self.last_applied_steer)

        # Simulation of Action Delay
        if self.simulate_action_delay > 0:
            self.control_buffer.append(current_control)
            if len(self.control_buffer) > self.simulate_action_delay:
                control_to_apply = self.control_buffer[-1 - self.simulate_action_delay]
            else:
                control_to_apply = carla.VehicleControl(throttle=0.3, brake=0.0, steer=0.0)
        else:
            control_to_apply = current_control

        t_ctrl_start = time.perf_counter()
        self.car.apply_control(control_to_apply)
        t_ctrl_end = time.perf_counter()

        breakdown = {
            "pre_wait_overhead_ms": (t_wait_start - t_perf_start) * 1000.0,
            "wait_carla_tick_ms": (t_wait_end - t_wait_start) * 1000.0,
            "img_decode_ms": (t_decode_end - t_decode_start) * 1000.0,
            "sync_telemetry_ms": (t_sync_end - t_sync_start) * 1000.0,
            "cuda_empty_cache_ms": (t_cache_end - t_cache_start) * 1000.0,
            "gt_and_ros_pub_ms": (t_gt_ros_end - t_gt_ros_start) * 1000.0,
            "state_norm_ms": (t_norm_end - t_norm_start) * 1000.0,
            "apply_control_ms": (t_ctrl_end - t_ctrl_start) * 1000.0,
        }
        self.ros_norm_breakdown.append(breakdown)

        perc_timings = getattr(detect_lanes_yolop_clean_optimized_agent, "last_timings", {})
        yolop_inf_ms = perc_timings.get("yolop_inference_ms", 0.0)
        lines_post_ms = perc_timings.get("lines_post_ms", 0.0)
        drivable_post_ms = perc_timings.get("drivable_post_ms", 0.0)
        center_ext_ms = perc_timings.get("centerlane_extraction_ms", 0.0)
        sac_inf_ms = (t_sac_end - t_sac_start) * 1000.0
        total_ms = (t_ctrl_end - t_proc_start) * 1000.0
        ros_norm_ms = max(0.0, total_ms - (yolop_inf_ms + lines_post_ms + drivable_post_ms + center_ext_ms + sac_inf_ms))
        self.stage_latencies.append({
            "step": self.step,
            "yolop_inference_ms": yolop_inf_ms,
            "lines_post_ms": lines_post_ms,
            "drivable_post_ms": drivable_post_ms,
            "centerlane_extraction_ms": center_ext_ms,
            "sac_inference_ms": sac_inf_ms,
            "ros_and_norm_ms": ros_norm_ms,
            "total_latency_ms": total_ms,
            **breakdown,
        })

        if self.step % 100 == 0:
            self._print_latency_summary()

        if self.performance_logs:
            try:
                # Capture current server state
                snapshot = self.world.get_snapshot()
                current_frame = snapshot.frame
                current_sim_time = snapshot.timestamp.elapsed_seconds
                
                captured_frame = rgb_img_msg.frame
                captured_sim_time = rgb_img_msg.timestamp
                
                frame_lag = current_frame - captured_frame
                time_lag = current_sim_time - captured_sim_time
                
                applied_steer = control_to_apply.steer
                applied_throttle = control_to_apply.throttle
                
                print(f"[PERFORMANCE-LOG] Step: {self.step} | Captured Frame: {captured_frame} | Current Frame: {current_frame} | Frame Lag: {frame_lag} | "
                      f"Sim Time Lag: {time_lag*1000.0:.1f}ms | Steer Applied: {applied_steer:.4f} | Throttle Applied: {applied_throttle:.4f}")

                # Track step-to-step simulated delta (detect stretched steps)
                if self.last_step_sim_time is not None:
                    step_delta = current_sim_time - self.last_step_sim_time
                    if step_delta > 0.105: # Stretched step (> 100ms + 5ms tolerance)
                        self.stretched_steps_count += 1
                        self.max_step_delta = max(self.max_step_delta, step_delta)
                        print(f"[STRETCHED-ITERATION WARNING] Step: {self.step} | Duration: {step_delta*1000.0:.1f}ms (> 100ms expected) | "
                              f"Total Late Steps: {self.stretched_steps_count} | Worst Delay: {self.max_step_delta*1000.0:.1f}ms")
                self.last_step_sim_time = current_sim_time
            except Exception as e:
                pass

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
