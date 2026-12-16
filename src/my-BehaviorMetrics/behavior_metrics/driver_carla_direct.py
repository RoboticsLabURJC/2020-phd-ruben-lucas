#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Standalone Direct CARLA Driver (driver_carla_direct.py)
Executes BehaviorMetrics brains directly against CARLA C++ Python API,
bypassing ROS bridge, rosmaster, and ROS actuator queues to ensure
identical synchronous execution dynamics as RL-Studio.
"""

import os
import sys
import time
import math
import argparse
import yaml
import carla
import numpy as np

# Inject RL-Studio path
base_src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rl_studio_path = os.path.join(base_src_dir, 'RL-Studio')
if rl_studio_path not in sys.path:
    sys.path.insert(0, rl_studio_path)

from utils.configuration import Config


class DummyPose:
    def __init__(self, car):
        self.car = car

    def getPose3d(self):
        try:
            trans = self.car.get_transform()
            loc = trans.location
            rot = trans.rotation
            return [loc.x, loc.y, loc.z, rot.roll, rot.pitch, rot.yaw]
        except Exception:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


class DummySensors:
    def __init__(self, car):
        self.car = car
        self.pose = DummyPose(car)

    def get_camera(self, name):
        class DummyCam:
            def getTopic(self):
                return "/carla/ego_vehicle/rgb_front/image"
        return DummyCam()

    def get_speed(self, name):
        class DummySpeed:
            pass
        return DummySpeed()

    def get_wheel(self, name):
        class DummyWheel:
            pass
        return DummyWheel()

    def get_pose3d(self, name):
        return self.pose

    def kill(self):
        pass


class DummyActuators:
    def get_motor(self, name):
        class DummyMotor:
            def sendThrottle(self, t): pass
            def sendSteer(self, s): pass
            def sendBrake(self, b): pass
            def stop(self): pass
        return DummyMotor()

    def kill(self):
        pass


class DummyController:
    def __init__(self, ego_vehicle):
        self.ego_vehicle = ego_vehicle

    def stop_car(self):
        if self.ego_vehicle and self.ego_vehicle.is_alive:
            self.ego_vehicle.apply_control(
                carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0, hand_brake=True)
            )

    def lap_completed(self, distance_run):
        return distance_run >= 1500.0


class DummyHandler:
    def __init__(self, controller):
        self.controller = controller

    def update_frame(self, frame_id, data):
        if os.environ.get('DIRECT_SHOW_IMAGE', '1') == '1' and frame_id == 'frame_0' and data is not None:
            try:
                import cv2
                cv2.imshow("Direct CARLA - Observation HUD", data)
                cv2.waitKey(1)
            except Exception:
                pass

    def update_pose3d(self, pose_data):
        pass


def _find_brain_obs(brain):
    """Best-effort lookup for the latest observation array inside Brain."""
    candidate_names = (
        'last_obs', 'obs', 'stacked_obs', 'current_obs',
        'observation', 'state', 'frame_stack'
    )
    for attr in candidate_names:
        val = getattr(brain, attr, None)
        if val is not None:
            try:
                arr = np.asarray(val, dtype=np.float32).flatten()
                if arr.size >= 29:
                    return arr
            except Exception:
                pass
    return None


def _snapshot_brain_sensor_refs(brain):
    """Capture object IDs of sensor attributes on Brain to detect async callback updates."""
    refs = {}
    for attr in (
        'image', 'front_image', 'rgb_image', 'cam_image', 'raw_image',
        'lidar_data', 'lidar_points', 'min_lidar_dist', 'lidar_dist'
    ):
        if hasattr(brain, attr):
            val = getattr(brain, attr)
            if val is not None:
                refs[attr] = id(val)
    return refs


def run_direct(config_path, max_steps=1200):
    print(f"[Direct-CARLA] Loading configuration: {config_path}")
    with open(config_path, 'r') as f:
        raw_cfg = yaml.safe_load(f)

    robot_cfg = raw_cfg['Behaviors']['Robot']
    param_cfg = robot_cfg['Parameters']
    brain_cfg = dict(param_cfg['Config'][0] if isinstance(param_cfg['Config'], list) else param_cfg['Config'])

    carla_port = int(os.environ.get('CARLA_PORT', 2000))
    print(f"[Direct-CARLA] Connecting directly to CARLA on localhost:{carla_port}...")
    client = carla.Client("localhost", carla_port)
    client.set_timeout(10.0)
    world = client.get_world()
    world_map = world.get_map()
    raw_town_name = world_map.name.split('/')[-1]
    town_name = raw_town_name.replace('_Opt', '')
    print(f"[Direct-CARLA] Connected to CARLA world: {raw_town_name} (Town: {town_name})")

    existing_vehicles = list(world.get_actors().filter('vehicle.*'))
    if existing_vehicles:
        print(f"[Direct-CARLA] Cleaning up {len(existing_vehicles)} lingering vehicle(s) in CARLA world before start...")
        for old_v in existing_vehicles:
            try:
                old_v.destroy()
            except Exception:
                pass
        time.sleep(0.5)

    RL_STUDIO_FALLBACK_SPAWNS = {
        'Town01': [
            [40.865658, -2.057781, 0.3, -0.161072, 0.036166, -179.905731],
            [1.960665, 259.266327, 0.3, 0.141889, 0.022096, 89.392151],
            [-2.114511, 28.115679, 0.3, 0.153735, 0.173569, -85.910088],
            [1.114511, 28.115679, 0.3, 0.153735, 0.173569, -85.910088]
        ],
        'Town02': [
            [193.672714, 290.619232, 0.5, 0.0, 0.0, -89.960808],
            [-7.44, 154.36, 0.5, -0.00, 0.06, -91.28],
            [193.68, 176.90, 0.5, 0.0, 0.0, -83.00],
            [95.39195, 105.42147, 1.0, 0.0, 0.0, -179.961],
            [121.14752, 306.55459, 1.0, 0.0, 0.0, 0.0194]
        ],
        'Town03': [
            [124.700043, 59.006218, 0.675307, 0.0, 0.0, 179.852554]
        ],
        'Town04': [
            [278.050293, -368.798950, 0.357949, -2.257110, 0.095828, 16.101439],
            [384.381470, -116.060329, 0.507339, 0.008101, 0.031453, 90.310402]
        ],
        'Town06': [
            [10.0, -40.74, 1.0, 0.00, -23.78, -88.68],
            [-8.72, -47.23, 1.0, 0.00, -23.78, -88.68]
        ],
        'Town10HD': [
            [109.41, 43.37, 2.51, -2.31, 0.00, 85.94],
            [-114.41, 42.37, 2.51, -2.31, 0.00, 85.91]
        ],
        'Town10': [
            [109.41, 43.37, 2.51, -2.31, 0.00, 85.94],
            [-114.41, 42.37, 2.51, -2.31, 0.00, 85.91]
        ]
    }

    rl_studio_base = "/home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio"
    rl_orch_cfg_path = os.path.join(rl_studio_base, "config/config_orchestrator_Town04_s2r_acc.yaml")
    rl_studio_cfg_path = os.path.join(rl_studio_base, "config/config_training_followlane_bs_sac_f1_carla_s2r_acc.yaml")

    rl_eval_poses = {}
    rl_spawn_points = {}
    rl_fixed_dt = None

    if os.path.exists(rl_orch_cfg_path):
        try:
            with open(rl_orch_cfg_path, 'r') as of:
                orch_cfg = yaml.safe_load(of) or {}
                exp_cfg = (orch_cfg.get('experiments') or [{}])[0]
                sub_rel = exp_cfg.get('config')
                if sub_rel:
                    candidate_sub = os.path.join(rl_studio_base, sub_rel)
                    if os.path.exists(candidate_sub):
                        rl_studio_cfg_path = candidate_sub
        except Exception as e:
            print(f"[Direct-CARLA] Warning reading RL-Studio orchestrator config: {e}")

    if os.path.exists(rl_studio_cfg_path):
        try:
            with open(rl_studio_cfg_path, 'r') as rlf:
                rl_cfg = yaml.safe_load(rlf) or {}

            if os.path.exists(rl_orch_cfg_path):
                with open(rl_orch_cfg_path, 'r') as of:
                    orch_cfg = yaml.safe_load(of) or {}
                    exp_cfg = (orch_cfg.get('experiments') or [{}])[0]
                    orch_env_cfg = exp_cfg.get('carla_environments', {}).get('followlane_carla_s2r_acc', {})
                    orch_settings = exp_cfg.get('settings', {})
                    rl_cfg.setdefault('carla_environments', {}).setdefault('followlane_carla_s2r_acc', {}).update(orch_env_cfg)
                    rl_cfg.setdefault('settings', {}).update(orch_settings)

            env_cfg = (
                rl_cfg.get('carla_environments', {}).get('followlane_carla_s2r_acc', {})
                or rl_cfg.get('environment', {})
            )
            settings_cfg = rl_cfg.get('settings', {})
            rl_eval_poses = env_cfg.get('eval_poses') or rl_cfg.get('environment', {}).get('eval_poses') or {}
            rl_spawn_points = env_cfg.get('spawn_points') or rl_cfg.get('environment', {}).get('spawn_points') or {}
            rl_fixed_dt = (
                env_cfg.get('fixed_delta_seconds')
                or settings_cfg.get('fixed_delta_seconds')
            )
        except Exception as e:
            print(f"[Direct-CARLA] Warning reading RL-Studio config: {e}")

    selected_point = None
    spawn_override = os.environ.get('SPAWN_OVERRIDE')
    if spawn_override:
        selected_point = [float(v.strip()) for v in spawn_override.split(',')]
        print(f"[Direct-CARLA] Using SPAWN_OVERRIDE: {selected_point}")
    else:
        # 1. Check RL_STUDIO_FALLBACK_SPAWNS first (aligned eval poses)
        for key in [town_name, raw_town_name]:
            if key in RL_STUDIO_FALLBACK_SPAWNS and len(RL_STUDIO_FALLBACK_SPAWNS[key]) > 0:
                selected_point = RL_STUDIO_FALLBACK_SPAWNS[key][0]
                print(f"[Direct-CARLA] Found fallback spawn[{key}][0]: {selected_point}")
                break

        # 2. Check RL-Studio eval_poses
        if selected_point is None:
            for key in [town_name, raw_town_name]:
                if key in rl_eval_poses and len(rl_eval_poses[key]) > 0:
                    selected_point = rl_eval_poses[key][0]
                    print(f"[Direct-CARLA] Found RL-Studio eval_poses[{key}][0]: {selected_point}")
                    break

        # 3. Check RL-Studio spawn_points
        if selected_point is None:
            for key in [town_name, raw_town_name]:
                if key in rl_spawn_points and len(rl_spawn_points[key]) > 0:
                    selected_point = rl_spawn_points[key][0]
                    print(f"[Direct-CARLA] Found RL-Studio spawn_points[{key}][0]: {selected_point}")
                    break

    spawn_transform = None
    if selected_point is not None and len(selected_point) >= 6:
        pt_x, pt_y, pt_z, pt_roll, pt_pitch, pt_yaw = [float(v) for v in selected_point[:6]]
        raw_loc = carla.Location(x=pt_x, y=pt_y, z=pt_z)
        wp = world_map.get_waypoint(raw_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp:
            spawn_transform = carla.Transform(
                carla.Location(x=pt_x, y=pt_y, z=wp.transform.location.z + 0.5),
                carla.Rotation(
                    pitch=wp.transform.rotation.pitch,
                    yaw=pt_yaw,
                    roll=wp.transform.rotation.roll
                )
            )
            print(
                f"[Direct-CARLA] Snapped to driving road waypoint at z={wp.transform.location.z:.2f} + 0.5m "
                f"(pitch={wp.transform.rotation.pitch:.2f}, roll={wp.transform.rotation.roll:.2f})"
            )
        else:
            spawn_transform = carla.Transform(
                carla.Location(x=pt_x, y=pt_y, z=pt_z + 0.5),
                carla.Rotation(pitch=pt_pitch, yaw=pt_yaw, roll=pt_roll)
            )

    if spawn_transform is None:
        map_spawn_points = world_map.get_spawn_points()
        if map_spawn_points:
            spawn_transform = map_spawn_points[0]
        else:
            spawn_transform = carla.Transform(carla.Location(x=0, y=0, z=2), carla.Rotation())

    print(
        f"[Direct-CARLA] Spawning ego vehicle at Location: "
        f"({spawn_transform.location.x:.2f}, {spawn_transform.location.y:.2f}, {spawn_transform.location.z:.2f}), "
        f"Yaw: {spawn_transform.rotation.yaw:.2f}"
    )

    fixed_dt = float(
        brain_cfg.get('FixedDeltaSeconds')
        or rl_fixed_dt
        or 0.1
    )
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.max_substep_delta_time = 0.02
    settings.fixed_delta_seconds = fixed_dt
    world.apply_settings(settings)
    print(f"[Direct-CARLA] Enabled CARLA synchronous mode (fixed_delta_seconds={settings.fixed_delta_seconds}, max_substep_delta_time=0.02)")

    bp_lib = world.get_blueprint_library()
    car_bp = bp_lib.filter("vehicle.tesla.model3")
    if not car_bp:
        car_bp = bp_lib.filter("vehicle.*")
    ego_bp = car_bp[0]
    ego_bp.set_attribute('role_name', 'ego_vehicle')

    ego_vehicle = world.try_spawn_actor(ego_bp, spawn_transform)
    if ego_vehicle is None:
        spawn_transform.location.z += 0.5
        ego_vehicle = world.try_spawn_actor(ego_bp, spawn_transform)

    if ego_vehicle is None:
        for sp in world_map.get_spawn_points():
            ego_vehicle = world.try_spawn_actor(ego_bp, sp)
            if ego_vehicle is not None:
                spawn_transform = sp
                break

    if ego_vehicle is None:
        raise RuntimeError("[Direct-CARLA] Failed to spawn ego vehicle in CARLA world.")

    spawned_by_driver = True
    print(f"[Direct-CARLA] Successfully spawned ego vehicle ID: {ego_vehicle.id} ({ego_vehicle.type_id}) at {spawn_transform.location}")

    world.tick()

    sensors = DummySensors(ego_vehicle)
    actuators = DummyActuators()
    controller = DummyController(ego_vehicle)
    handler = DummyHandler(controller)

    from brains.CARLA.acc.brain_carla_s2r_acc_eval import Brain
    brain = Brain(sensors, actuators, handler, config=brain_cfg)

    def sync_after_tick(target_frame, prev_refs=None, max_wait=0.002):
        """
        Yields briefly for `last_sensor_frame` or observed sensor attribute updates,
        exiting within `max_wait` (default 2ms) rather than stalling.
        """
        if getattr(brain, 'last_sensor_frame', None) is not None:
            deadline = time.perf_counter() + max_wait
            while time.perf_counter() < deadline:
                if getattr(brain, 'last_sensor_frame', 0) >= target_frame:
                    return
                time.sleep(0.0005)
            return

        if prev_refs:
            deadline = time.perf_counter() + max_wait
            while time.perf_counter() < deadline:
                cur_refs = _snapshot_brain_sensor_refs(brain)
                if any(k in cur_refs and cur_refs[k] != old_id for k, old_id in prev_refs.items()):
                    return
                time.sleep(0.0005)

    def update_spectator():
        if ego_vehicle and ego_vehicle.is_alive:
            try:
                veh_trans = ego_vehicle.get_transform()
                yaw_rad = math.radians(veh_trans.rotation.yaw)
                cam_x = veh_trans.location.x - 8.0 * math.cos(yaw_rad)
                cam_y = veh_trans.location.y - 8.0 * math.sin(yaw_rad)
                cam_z = veh_trans.location.z + 4.5
                spectator.set_transform(carla.Transform(
                    carla.Location(x=cam_x, y=cam_y, z=cam_z),
                    carla.Rotation(pitch=-20.0, yaw=veh_trans.rotation.yaw, roll=0.0)
                ))
            except Exception:
                pass

    spectator = world.get_spectator()
    warmup_ticks = int(brain_cfg.get('WarmupTicks', 20))
    print(f"[Direct-CARLA] Running {warmup_ticks} warmup ticks to settle suspension and fill sensor buffers...")
    ego_vehicle.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
    last_frame = None
    for w_idx in range(warmup_ticks):
        if w_idx == warmup_ticks - 5:
            ego_vehicle.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0))
        prev_refs = _snapshot_brain_sensor_refs(brain)
        last_frame = world.tick()
        sync_after_tick(last_frame, prev_refs=prev_refs)
    update_spectator()

    print("[Direct-CARLA] Warmup complete (obs_0 ready). Starting synchronous execution loop...")
    step = 0
    steer_history = []
    throttle_history = []
    t_start = time.time()
    t_prev_loop = time.time()

    try:
        while step < max_steps:
            t_loop_start = time.time()
            loop_interval = t_loop_start - t_prev_loop
            t_prev_loop = t_loop_start

            t_brain_0 = time.time()
            done = brain.execute()
            t_brain_done = time.time()
            brain_dt = t_brain_done - t_brain_0

            ctrl = ego_vehicle.get_control()
            steer_history.append(float(ctrl.steer))
            throttle_history.append(float(ctrl.throttle))

            if step < 10:
                obs_arr = _find_brain_obs(brain)
                if obs_arr is not None:
                    o = obs_arr[-29:]
                    print(
                        f"[Direct-Obs-Debug]   Step {step+1}: centers_x={list(np.round(o[:5], 3))} "
                        f"speed={o[20]:.3f}, spd_err={o[21]:.3f}, w={o[22]:.3f}, "
                        f"prev_a=[{o[23]:.3f}, {o[24]:.3f}], pend_a=[{o[26]:.3f}, {o[27]:.3f}], lidar={o[28]:.3f}"
                    )

            if done:
                print(f"[Direct-CARLA] Brain indicated run finished at step {step}")
                break

            prev_refs = _snapshot_brain_sensor_refs(brain)
            t_tick_0 = time.time()
            if settings.synchronous_mode:
                frame_id = world.tick()
                sync_after_tick(frame_id, prev_refs=prev_refs)
            t_tick_done = time.time()
            tick_dt = t_tick_done - t_tick_0

            update_spectator()
            total_loop_dt = t_tick_done - t_loop_start

            if step < 15 or step % 20 == 0:
                vel = ego_vehicle.get_velocity()
                speed_kmh = 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
                fps = 1.0 / max(total_loop_dt, 1e-4)
                print(
                    f"[Step {step:4d}] Steer: {ctrl.steer:+.3f} | Throttle: {ctrl.throttle:+.3f} | "
                    f"Brake: {ctrl.brake:.2f} | Speed: {speed_kmh:4.1f} km/h | "
                    f"Brain: {brain_dt*1000:.1f}ms | Tick+Sync: {tick_dt*1000:.1f}ms | "
                    f"Total: {total_loop_dt*1000:.1f}ms ({fps:.1f} FPS) | Interval: {loop_interval*1000:.1f}ms"
                )

            step += 1
    except KeyboardInterrupt:
        print("[Direct-CARLA] Interrupted by user.")
    finally:
        if steer_history:
            print("\n--- Direct-CARLA Summary ---")
            print(
                f"Steer range:    [{min(steer_history):.3f}, {max(steer_history):.3f}] | "
                f"Mean: {np.mean(steer_history):.3f} | Std: {np.std(steer_history):.3f}"
            )
            print(
                f"Throttle range: [{min(throttle_history):.3f}, {max(throttle_history):.3f}] | "
                f"Mean: {np.mean(throttle_history):.3f}"
            )

        print("[Direct-CARLA] Cleaning up sensors and restoring settings...")
        try:
            brain.cleanup()
        except Exception as e:
            print(f"[Direct-CARLA] Brain cleanup error: {e}")
        if spawned_by_driver and ego_vehicle and ego_vehicle.is_alive:
            try:
                ego_vehicle.destroy()
                print("[Direct-CARLA] Destroyed spawned ego vehicle.")
            except Exception:
                pass
        try:
            settings = world.get_settings()
            settings.synchronous_mode = False
            world.apply_settings(settings)
            print("[Direct-CARLA] Disabled synchronous mode.")
        except Exception:
            pass
        print(f"[Direct-CARLA] Finished {step} steps in {time.time() - t_start:.2f}s.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Standalone Direct CARLA Driver")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--steps", type=int, default=1200, help="Max steps to execute")
    args = parser.parse_args()
    run_direct(args.config, args.steps)