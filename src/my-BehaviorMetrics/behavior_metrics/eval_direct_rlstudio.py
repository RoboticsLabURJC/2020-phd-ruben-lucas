#!/usr/bin/env python3
"""
Direct RL-Studio Evaluation Script with ROS & BehaviorMetrics Integration (Option A)
Directly instantiates RL-Studio's FollowLaneCarlaS2RACC wrapped in DummyVecEnv
and VecFrameStack(n_stack=3). Runs step-by-step identically to RL-Studio inference mode,
while publishing vehicle telemetry to ROS, recording a BehaviorMetrics-compatible rosbag,
and automatically running metrics_carla.get_metrics at the end of the run.
"""

import os
import sys

# Prevent CarlaEnv from killing roscore/rosmaster/simulators
os.environ["DONT_KILL_SIMULATORS"] = "True"

# Add RL-Studio to sys.path and configure config_loader before any rl_studio imports
RL_STUDIO_DIR = "/home/ruben/Desktop/unibotics/src/RL-Studio"
if RL_STUDIO_DIR not in sys.path:
    sys.path.insert(0, RL_STUDIO_DIR)

orchestrator_config_path = os.path.join(
    RL_STUDIO_DIR, "rl_studio/config/config_orchestrator_Town04_s2r_acc.yaml"
)
training_subconfig_path = os.path.join(
    RL_STUDIO_DIR, "rl_studio/config/config_training_followlane_bs_sac_f1_carla_s2r_acc.yaml"
)
os.environ["CONFIG_PATH"] = training_subconfig_path
import rl_studio.config_loader as config_loader
config_loader.set_config_path(training_subconfig_path)

import yaml
import json
import time
import math
import argparse
import subprocess
import socket
import numpy as np

import gymnasium as gym
import carla
import rl_studio.envs.carla
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

# ROS and BehaviorMetrics imports (optional / graceful fallback)
HAVE_ROS = False
try:
    import rospy
    import rosbag
    from rosgraph_msgs.msg import Clock
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Float32, Header
    from geometry_msgs.msg import Point, Quaternion, Pose, Twist, Vector3
    from sensor_msgs.msg import Image as RosImage
    try:
        from carla_msgs.msg import CarlaEgoVehicleControl, CarlaEgoVehicleStatus
    except ImportError:
        CarlaEgoVehicleControl = None
        CarlaEgoVehicleStatus = None
    HAVE_ROS = True
except ImportError as ros_err:
    print(f"[Direct-RLStudio] ROS modules not available in current Python environment: {ros_err}")

# BehaviorMetrics metrics module
try:
    from utils import metrics_carla
    from utils.constants import CARLA_TOWNS_TIMEOUTS, get_clean_map_name, DISTANCE_PER_MAP
    HAVE_METRICS = True
except ImportError:
    HAVE_METRICS = False


def is_ros_master_running():
    """Check if ROS master port is listening to prevent blocking on rospy.init_node."""
    try:
        uri = os.environ.get("ROS_MASTER_URI", "http://localhost:11311")
        # Extract host and port
        cleaned = uri.replace("http://", "").replace("/", "")
        if ":" in cleaned:
            host, port_str = cleaned.split(":")
            port = int(port_str)
        else:
            host = cleaned
            port = 11311
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.5)
        res = sock.connect_ex((host, port))
        sock.close()
        return res == 0
    except Exception:
        return False


def euler_to_quaternion(roll_rad, pitch_rad, yaw_rad):
    """Convert Euler angles (in radians) to a ROS geometry_msgs/Quaternion."""
    cy = math.cos(yaw_rad * 0.5)
    sy = math.sin(yaw_rad * 0.5)
    cp = math.cos(pitch_rad * 0.5)
    sp = math.sin(pitch_rad * 0.5)
    cr = math.cos(roll_rad * 0.5)
    sr = math.sin(roll_rad * 0.5)

    q = Quaternion()
    q.w = cr * cp * cy + sr * sp * sy
    q.x = sr * cp * cy - cr * sp * sy
    q.y = cr * sp * cy + sr * cp * sy
    q.z = cr * cp * sy - sr * sp * cy
    return q


def determine_loop_direction(ordered_waypoints):
    """
    Dynamically determine loop winding direction (clockwise vs anticlockwise)
    matching ControllerCarla logic by summing yaw angle differences.
    """
    total_yaw_change = 0.0
    for i in range(len(ordered_waypoints) - 1):
        yaw1 = ordered_waypoints[i].transform.rotation.yaw
        yaw2 = ordered_waypoints[i + 1].transform.rotation.yaw
        diff = (yaw2 - yaw1 + 180) % 360 - 180
        total_yaw_change += diff
    clockwise = (total_yaw_change < 0)
    return clockwise, total_yaw_change


def build_waypoints_info(carla_map, start_wp, spawn_forward, num_sectors=10):
    """
    Build ordered waypoints and waypoints_info structure expected by metrics_carla.
    """
    wp_forward = start_wp.transform.get_forward_vector()
    dot = spawn_forward.x * wp_forward.x + spawn_forward.y * wp_forward.y + spawn_forward.z * wp_forward.z

    ordered_waypoints = [start_wp]
    visited_positions = [start_wp.transform.location]
    current_wp = start_wp
    num_visited = 0

    while True:
        if dot > 0:
            next_wps = current_wp.next(1.0)
        else:
            next_wps = current_wp.previous(1.0)

        if not next_wps:
            break
        next_wp = next_wps[0]

        # Visited check (within 1 meter of previous points)
        visited = False
        for pos in visited_positions:
            if next_wp.transform.location.distance(pos) < 1.0:
                visited = True
                break

        if visited:
            num_visited += 1
            if num_visited > 3:
                break

        ordered_waypoints.append(next_wp)
        visited_positions.append(next_wp.transform.location)
        current_wp = next_wp

    cum_dist = [0.0]
    for i in range(1, len(ordered_waypoints)):
        loc_prev = ordered_waypoints[i - 1].transform.location
        loc_curr = ordered_waypoints[i].transform.location
        dist = loc_curr.distance(loc_prev)
        cum_dist.append(cum_dist[-1] + dist)

    total_distance = cum_dist[-1] if cum_dist[-1] > 0 else 1.0
    sector_length = total_distance / num_sectors

    waypoints_info = []
    for i, wp in enumerate(ordered_waypoints):
        distance = cum_dist[i]
        sector_id = min(int(distance // sector_length), num_sectors - 1)
        waypoints_info.append({
            'index': i,
            'transform': wp.transform,
            'sector': sector_id,
            'color': {'r': 255, 'g': 255, 'b': 255}
        })

    clockwise, _ = determine_loop_direction(ordered_waypoints)
    return ordered_waypoints, waypoints_info, clockwise


def load_rlstudio_env(port=2000, town="Town04", model_path_override=None):
    config_orchestrator_path = os.path.join(
        RL_STUDIO_DIR, "rl_studio/config/config_orchestrator_Town04_s2r_acc.yaml"
    )
    with open(config_orchestrator_path, "r") as f:
        orch_config = yaml.safe_load(f)

    exp_cfg = orch_config["experiments"][0]
    sub_config_path = os.path.join(RL_STUDIO_DIR, "rl_studio", exp_cfg["config"])
    config_loader.set_config_path(sub_config_path)
    os.environ["CONFIG_PATH"] = sub_config_path
    with open(sub_config_path, "r") as f:
        training_config = yaml.safe_load(f)

    # Merge orchestrator overrides safely (deep merge reward_params)
    env_name = "followlane_carla_s2r_acc"
    env_cfg = exp_cfg.get("carla_environments", {}).get(env_name, {})
    settings_cfg = dict(exp_cfg.get("settings", {}))
    retrain_cfg = exp_cfg.get("retraining", {}).get("sac", {})

    if "reward_params" in settings_cfg and "reward_params" in training_config["settings"]:
        training_config["settings"]["reward_params"].update(settings_cfg.pop("reward_params"))

    training_config["settings"].update(settings_cfg)
    tm_port = int(port) + 4000  # Unique TM port (e.g. 8013 for carla 4013) to prevent collision with other sessions
    training_config["settings"]["mode"] = "inference"
    training_config["settings"]["port"] = int(port)
    training_config["settings"]["seed"] = int(settings_cfg.get("seed", 42) or 42)
    training_config["carla"] = {
        "carla_server": "localhost",
        "carla_client": int(port),
        "manager_port": tm_port
    }

    # Environment-specific settings
    training_config["carla_environments"][env_name].update(env_cfg)
    training_config["carla_environments"][env_name]["port"] = int(port)
    training_config["carla_environments"][env_name]["town"] = [town]
    training_config["carla_environments"][env_name]["manager_port"] = tm_port

    if model_path_override:
        model_path = model_path_override
    else:
        model_path = retrain_cfg.get(
            "retrain_sac_tf_model_name",
            training_config["retraining"]["sac"]["retrain_sac_tf_model_name"]
        )

    from rl_studio.agents.f1.loaders import LoadEnvVariablesSACCarla, LoadEnvParams
    env_params = LoadEnvParams(training_config)
    env_variables = LoadEnvVariablesSACCarla(training_config)
    env_variables.environment["mode"] = "inference"
    env_variables.environment["port"] = int(port)
    env_variables.environment["town"] = [town]
    env_variables.environment["seed"] = 42
    env_variables.environment["manager_port"] = tm_port

    print(f"[Direct-RLStudio] Initializing FollowLaneCarlaS2RACC on CARLA port {port}, Town: {town}...")
    from rl_studio.envs.carla.followlane.followlane_carla_s2r_acc import FollowLaneCarlaS2RACC
    base_env = FollowLaneCarlaS2RACC(**env_variables.environment)

    # Wrap with DummyVecEnv + VecFrameStack (matching RL-Studio train_followlane_bs_sac_f1_carla.py)
    vec_env = DummyVecEnv([lambda: base_env])
    if settings_cfg.get("stacking", True):
        print("[Direct-RLStudio] Applying VecFrameStack(n_stack=3)...")
        vec_env = VecFrameStack(vec_env, n_stack=3)

    print(f"[Direct-RLStudio] Loading SAC Model from: {model_path}")
    model = SAC.load(model_path, env=vec_env)

    return vec_env, model, base_env, model_path


def run_eval(port=2000, town="Town02", steps=1200, record_bag=True, publish_ros=True, output_dir=None, model_path=None, start_roscore=False, brain_name="brain_direct_rlstudio.py", world_name=None, app_config=None, use_ros_control=False):
    # Setup directories and timestamp
    time_str = time.strftime("%Y%m%d-%H%M%S")
    current_world_tail = world_name if world_name else f"{town.lower()}_sync.launch"
    current_brain_tail = brain_name if brain_name else "brain_direct_rlstudio.py"
    run_name = f"{time_str}_{current_brain_tail}_{current_world_tail}"
    if output_dir is None:
        output_dir = os.path.join(".", run_name)
    os.makedirs(output_dir, exist_ok=True)
    bag_filename = os.path.join(output_dir, f"{time_str}.bag")

    roscore_proc = None
    if HAVE_ROS and (publish_ros or record_bag):
        if not is_ros_master_running():
            if start_roscore:
                print("[Direct-RLStudio] ROS master not detected. Starting local roscore...")
                roscore_proc = subprocess.Popen(["roscore"])
                time.sleep(3.0)
            else:
                print("[Direct-RLStudio] Notice: ROS master (roscore) is not running on localhost:11311.")
                print("[Direct-RLStudio] Live ROS publishing and rosbag recording will be bypassed for this run.")
                print("[Direct-RLStudio] (Tip: Run 'roscore' in another terminal or use --start-roscore if you want ROS publishing/rosbag).")
                publish_ros = False
                record_bag = False

    env, model, base_env, resolved_model_path = load_rlstudio_env(port=port, town=town, model_path_override=model_path)

    # ROS Publishers and bag setup
    ros_initialized = False
    bag = None
    publishers = {}

    if HAVE_ROS and (publish_ros or record_bag) and is_ros_master_running():
        try:
            if not rospy.core.is_initialized():
                rospy.init_node("eval_direct_rlstudio", anonymous=True, disable_signals=True)
            ros_initialized = True
            print("[Direct-RLStudio] ROS node initialized successfully.")
        except Exception as e:
            print(f"[Direct-RLStudio] Warning: ROS master connection failed ({e}). Disabling live ROS publishing.")
            publish_ros = False

        if publish_ros and ros_initialized:
            publishers['clock'] = rospy.Publisher('/clock', Clock, queue_size=1)
            publishers['odometry'] = rospy.Publisher('/carla/ego_vehicle/odometry', Odometry, queue_size=1)
            publishers['speedometer'] = rospy.Publisher('/carla/ego_vehicle/speedometer', Float32, queue_size=1)
            publishers['steering'] = rospy.Publisher('/carla/ego_vehicle/steering_angle', Float32, queue_size=1)
            if CarlaEgoVehicleControl is not None:
                publishers['vehicle_status'] = rospy.Publisher('/carla/ego_vehicle/vehicle_status', CarlaEgoVehicleControl, queue_size=1)
                publishers['vehicle_control_cmd'] = rospy.Publisher('/carla/ego_vehicle/vehicle_control_cmd', CarlaEgoVehicleControl, queue_size=1)

        if record_bag:
            try:
                bag = rosbag.Bag(bag_filename, 'w')
                print(f"[Direct-RLStudio] Recording metrics rosbag: {bag_filename}")
            except Exception as e:
                print(f"[Direct-RLStudio] Warning: Could not open rosbag for writing ({e}).")
                bag = None

    # Setup ROS control override if requested
    if use_ros_control and CarlaEgoVehicleControl is not None:
        cmd_pub = rospy.Publisher('/carla/ego_vehicle/vehicle_control_cmd', CarlaEgoVehicleControl, queue_size=1)
        orig_control = base_env.control

        def ros_control_wrapper(action):
            act_throttle = float(action[0])
            act_steer = float(action[1])
            ctrl_msg = CarlaEgoVehicleControl()
            if act_throttle >= 0:
                ctrl_msg.throttle = act_throttle
                ctrl_msg.brake = 0.0
            else:
                ctrl_msg.throttle = 0.0
                ctrl_msg.brake = abs(act_throttle)
            ctrl_msg.steer = act_steer
            ctrl_msg.hand_brake = False
            ctrl_msg.reverse = False
            cmd_pub.publish(ctrl_msg)
            return orig_control(action)

        base_env.control = ros_control_wrapper
        print("[Direct-RLStudio] [Option 1] ROS vehicle_control_cmd publishing active on each step.")

    print(f"\n[Direct-RLStudio] Starting inference run ({steps} steps)...")
    obs = env.reset()
    done = False

    steer_history = []
    throttle_history = []
    step_times = []

    # Get initial spawn transform & map waypoints for loop info
    ego_car = getattr(base_env, "car", None)
    carla_map = getattr(base_env, "carla_map", None) or getattr(base_env, "map", None)
    if carla_map is None and hasattr(base_env, "world") and base_env.world:
        carla_map = base_env.world.get_map()

    waypoints_info = []
    clockwise = False
    map_waypoints = []
    if ego_car and carla_map:
        spawn_transform = ego_car.get_transform()
        start_wp = carla_map.get_waypoint(spawn_transform.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        spawn_forward = spawn_transform.get_forward_vector()
        ordered_wps, waypoints_info, clockwise = build_waypoints_info(carla_map, start_wp, spawn_forward)
        map_waypoints = carla_map.generate_waypoints(2.0)
        print(f"[Direct-RLStudio] Detected loop winding: {'clockwise' if clockwise else 'anticlockwise'}")

    # Simulated clock accumulator
    fixed_delta = 0.05
    if hasattr(base_env, "fixed_delta_seconds"):
        fixed_delta = float(base_env.fixed_delta_seconds)
    sim_time = 0.0

    for step_idx in range(steps):
        t_step_start = time.time()
        sim_time += fixed_delta

        if step_idx < 10:
            flat_obs = obs[0]
            # print base obs frame 0 (last 29 features of the 87 stacked obs)
            o = flat_obs[-29:]
            print(f"[RLStudio-Obs-Debug] Step {step_idx+1}: centers_x={list(np.round(o[:5], 3))} speed={o[20]:.3f}, spd_err={o[21]:.3f}, w={o[22]:.3f}, prev_a=[{o[23]:.3f}, {o[24]:.3f}], pend_a=[{o[26]:.3f}, {o[27]:.3f}], lidar={o[28]:.3f}")

        action, _ = model.predict(obs, deterministic=True)
        obs, reward, dones, infos = env.step(action)
        t_step_end = time.time()
        step_dt = t_step_end - t_step_start
        step_times.append(step_dt)

        applied_act = action[0]
        steer = float(applied_act[1])
        throttle = float(applied_act[0])
        brake = 0.0
        if throttle < 0:
            brake = abs(throttle)
            throttle = 0.0

        steer_history.append(steer)
        throttle_history.append(applied_act[0])

        # Publish and record ROS messages if ROS master is active
        if ros_initialized and ego_car is not None:
            now_ros_time = rospy.Time.from_sec(sim_time)

            # 1. /clock
            clock_msg = Clock()
            clock_msg.clock = now_ros_time
            if publish_ros and 'clock' in publishers:
                publishers['clock'].publish(clock_msg)
            if bag is not None:
                bag.write('/clock', clock_msg, now_ros_time)

            # 2. /carla/ego_vehicle/odometry
            try:
                trans = ego_car.get_transform()
                loc = trans.location
                rot = trans.rotation
                vel = ego_car.get_velocity()

                odom_msg = Odometry()
                odom_msg.header.stamp = now_ros_time
                odom_msg.header.frame_id = "map"
                odom_msg.child_frame_id = "ego_vehicle"

                # CARLA (x, y, z) -> ROS coordinates (x, -y, z)
                odom_msg.pose.pose.position.x = float(loc.x)
                odom_msg.pose.pose.position.y = -float(loc.y)
                odom_msg.pose.pose.position.z = float(loc.z)

                # Convert CARLA rotation (degrees) to radians: roll, -pitch, -yaw
                roll_rad = math.radians(rot.roll)
                pitch_rad = math.radians(-rot.pitch)
                yaw_rad = math.radians(-rot.yaw)
                odom_msg.pose.pose.orientation = euler_to_quaternion(roll_rad, pitch_rad, yaw_rad)

                odom_msg.twist.twist.linear.x = float(vel.x)
                odom_msg.twist.twist.linear.y = -float(vel.y)
                odom_msg.twist.twist.linear.z = float(vel.z)

                if publish_ros and 'odometry' in publishers:
                    publishers['odometry'].publish(odom_msg)
                if bag is not None:
                    bag.write('/carla/ego_vehicle/odometry', odom_msg, now_ros_time)
            except Exception:
                pass

            # 3. /carla/ego_vehicle/speedometer (m/s)
            curr_speed = float(infos[0].get("velocity", 0.0))
            speed_msg = Float32(data=curr_speed)
            if publish_ros and 'speedometer' in publishers:
                publishers['speedometer'].publish(speed_msg)
            if bag is not None:
                bag.write('/carla/ego_vehicle/speedometer', speed_msg, now_ros_time)

            # 4. /carla/ego_vehicle/steering_angle
            steer_msg = Float32(data=steer)
            if publish_ros and 'steering' in publishers:
                publishers['steering'].publish(steer_msg)
            if bag is not None:
                bag.write('/carla/ego_vehicle/steering_angle', steer_msg, now_ros_time)

            # 5. /carla/ego_vehicle/vehicle_status
            if CarlaEgoVehicleControl is not None:
                status_msg = CarlaEgoVehicleControl()
                status_msg.throttle = float(throttle)
                status_msg.steer = float(steer)
                status_msg.brake = float(brake)
                status_msg.hand_brake = False
                status_msg.reverse = False
                status_msg.manual_gear_shift = False
                status_msg.gear = 1
                if publish_ros and 'vehicle_status' in publishers:
                    publishers['vehicle_status'].publish(status_msg)
                if bag is not None:
                    bag.write('/carla/ego_vehicle/vehicle_status', status_msg, now_ros_time)

        if step_idx < 15 or step_idx % 20 == 0:
            speed = float(infos[0].get("velocity", 0.0))
            v_goal = float(infos[0].get("v_goal", 0.0))
            dist = float(infos[0].get("center_distance", 0.0))
            fps = 1.0 / max(step_dt, 1e-4)
            print(
                f"[Step {step_idx:4d}] Steer: {steer:+.3f} | Throttle: {throttle:+.3f} | "
                f"Speed: {speed * 3.6:4.1f} km/h (Goal: {v_goal * 3.6:4.1f}) | Dist: {dist:+.2f} m | "
                f"dt: {step_dt*1000:.1f}ms ({fps:.1f} FPS)"
            )

        if dones[0]:
            print(f"[Direct-RLStudio] Episode finished at step {step_idx}. Resetting...")
            obs = env.reset()

    print("\n--- Summary ---")
    print(f"Steer range: [{min(steer_history):.3f}, {max(steer_history):.3f}] | Mean: {np.mean(steer_history):.3f} | Std: {np.std(steer_history):.3f}")
    print(f"Throttle range: [{min(throttle_history):.3f}, {max(throttle_history):.3f}] | Mean: {np.mean(throttle_history):.3f}")

    # Close bag if active
    if bag is not None:
        try:
            bag.close()
            print(f"[Direct-RLStudio] Rosbag closed successfully: {bag_filename}")
        except Exception as e:
            print(f"[Direct-RLStudio] Error closing bag: {e}")

    # Process BehaviorMetrics
    if HAVE_METRICS and os.path.exists(bag_filename):
        print(f"[Direct-RLStudio] Calculating BehaviorMetrics via metrics_carla...")
        try:
            if app_config is not None:
                cfg = app_config
            else:
                class MinimalConfig:
                    def __init__(self):
                        self.task = 'follow_lane'
                        self.robot_type = 'carla'
                        self.save_snapshots = False
                cfg = MinimalConfig()

            experiment_metrics = {
                'timestamp': time_str,
                'town': town,
                'world_launch_file': current_world_tail,
                'brain_file': current_brain_tail,
                'model': os.path.basename(resolved_model_path),
                'experiment_model': os.path.basename(resolved_model_path).replace('.zip', ''),
                'total_steps': steps,
                'mean_step_time_ms': float(np.mean(step_times) * 1000),
                'clockwise': bool(clockwise),
            }

            metrics_prefix = os.path.join(output_dir, time_str)
            computed_metrics = metrics_carla.get_metrics(
                experiment_metrics=experiment_metrics,
                experiment_metrics_bag_filename=bag_filename,
                map_waypoints=map_waypoints,
                experiment_metrics_filename=metrics_prefix,
                config=cfg,
                waypoints_info=waypoints_info,
                clockwise=clockwise
            )

            metrics_json_path = os.path.join(output_dir, f"{time_str}.json")
            with open(metrics_json_path, 'w') as jf:
                clean_dict = {}
                for k, v in computed_metrics.items():
                    try:
                        json.dumps(v)
                        clean_dict[k] = v
                    except Exception:
                        clean_dict[k] = str(v)
                json.dump(clean_dict, jf, indent=2)

            print(f"[Direct-RLStudio] Metrics successfully generated and stored in: {metrics_json_path}")
            if "effective_completed_distance" in computed_metrics:
                print(f"  * Completed Distance: {computed_metrics.get('completed_distance', 0.0):.2f} m")
                print(f"  * Effective Distance: {computed_metrics.get('effective_completed_distance', 0.0):.2f} m")
                print(f"  * Average Speed:      {computed_metrics.get('average_speed', 0.0):.2f} km/h")
                print(f"  * Mean Deviation:     {computed_metrics.get('mean_position_deviation', 0.0):.3f} m")
                print(f"  * Max Deviation:      {computed_metrics.get('max_position_deviation', 0.0):.3f} m")
                print(f"  * Completed Laps:     {computed_metrics.get('completed_laps', 0)}")
        except Exception as e:
            print(f"[Direct-RLStudio] Error generating BehaviorMetrics: {e}")
            import traceback
            traceback.print_exc()

    env.close()

    if roscore_proc is not None:
        try:
            roscore_proc.terminate()
        except Exception:
            pass

    print("[Direct-RLStudio] Finished evaluation.")


def extract_town_from_world(world_str):
    """
    Extract CARLA town name (e.g. Town02, Town10) from launch file or world name.
    """
    import re
    match = re.search(r'town_?(\d+)', world_str, re.IGNORECASE)
    if match:
        town_num = int(match.group(1))
        return f"Town{town_num:02d}"
    if "town" in world_str.lower():
        # Fallback search
        for t in ["Town01", "Town02", "Town03", "Town04", "Town05", "Town06", "Town07", "Town08", "Town09", "Town10"]:
            if t.lower() in world_str.lower():
                return t
    return "Town02"


def run_benchmark_suite(config_path, port=2000, model_path_override=None, start_roscore=False, use_ros_control=False):
    """
    Runs a benchmark suite from a YAML config file (e.g. default_carla_benchmark_acc_basic_vs_sota_sync.yml)
    looping across worlds, brains, and repetitions, recording bags, JSONs, and plots in BehaviorMetrics folders.
    """
    print(f"[Direct-RLStudio] Loading benchmark configuration from: {config_path}")
    with open(config_path, "r") as f:
        bench_yaml = yaml.safe_load(f)

    app_config = None
    try:
        from utils.configuration import Config
        app_config = Config(config_path)
    except Exception as e:
        print(f"[Direct-RLStudio] Note: Could not instantiate BehaviorMetrics Config: {e}")

    # Extract brains and model paths
    behaviors = bench_yaml.get("Behaviors", {}).get("Robot", {})
    brain_paths = behaviors.get("BrainPath", ["brains/CARLA/acc/brain_carla_s2r_acc_eval.py"])
    if not isinstance(brain_paths, list):
        brain_paths = [brain_paths]

    params = behaviors.get("Parameters", {})
    config_params = params.get("Config", {})
    if isinstance(config_params, list) and len(config_params) > 0:
        cfg_model_path = config_params[0].get("ModelPath", None)
    elif isinstance(config_params, dict):
        cfg_model_path = config_params.get("ModelPath", None)
    else:
        cfg_model_path = None

    model_path = model_path_override or cfg_model_path

    simulation = bench_yaml.get("Simulation", {})
    worlds = simulation.get("World", ["configs/CARLA/CARLA_launch_files/town_02_anticlockwise_sync.launch"])
    if not isinstance(worlds, list):
        worlds = [worlds]

    experiment = bench_yaml.get("Experiment", {})
    repetitions = experiment.get("Repetitions", 1)
    timeouts = experiment.get("Timeout", [1200])
    if not isinstance(timeouts, list):
        timeouts = [timeouts]

    stats_out = bench_yaml.get("Stats", {}).get("Out", "./")

    print(f"[Direct-RLStudio] Benchmark plan:")
    print(f"  * Worlds: {len(worlds)} -> {worlds}")
    print(f"  * Brains: {len(brain_paths)} -> {brain_paths}")
    print(f"  * Repetitions: {repetitions}")
    print(f"  * Model: {model_path}")
    print(f"  * Output dir: {stats_out}")

    exp_counter = 0
    total_experiments = len(worlds) * len(brain_paths) * repetitions

    for world_idx, world_path in enumerate(worlds):
        town_name = extract_town_from_world(world_path)
        world_tail = os.path.basename(world_path)
        timeout_steps = timeouts[world_idx] if world_idx < len(timeouts) else timeouts[0]
        # In synchronous CARLA, fixed delta is ~0.1s or 0.05s. If timeout is 1200 seconds, steps = timeout / delta.
        # But in default configs, 1200 is already the step limit or second count. Let's use timeout_steps as steps directly.
        steps = int(timeout_steps) if timeout_steps is not None else 1200

        for brain_idx, brain_path in enumerate(brain_paths):
            brain_tail = os.path.basename(brain_path)

            for rep_idx in range(repetitions):
                exp_counter += 1
                print(f"\n=======================================================")
                print(f"[Direct-RLStudio] [Exp {exp_counter}/{total_experiments}] World: {town_name} ({world_tail}), Brain: {brain_tail}, Rep: {rep_idx + 1}/{repetitions}")
                print(f"=======================================================\n")

                time_str = time.strftime("%Y%m%d-%H%M%S")
                dir_name = f"{time_str}_{brain_tail}_{world_tail}"
                rep_output_dir = os.path.join(stats_out, dir_name)

                try:
                    run_eval(
                        port=port,
                        town=town_name,
                        steps=steps,
                        record_bag=True,
                        publish_ros=True,
                        output_dir=rep_output_dir,
                        model_path=model_path,
                        start_roscore=start_roscore,
                        brain_name=brain_tail,
                        world_name=world_tail,
                        app_config=app_config,
                        use_ros_control=use_ros_control
                    )
                except KeyboardInterrupt:
                    print("\n[Direct-RLStudio] Benchmark interrupted by user.")
                    return
                except Exception as e:
                    print(f"[Direct-RLStudio] Error during experiment {exp_counter}: {e}")
                    import traceback
                    traceback.print_exc()

    print(f"\n[Direct-RLStudio] All {total_experiments} benchmark experiments completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Direct RL-Studio Evaluation Mimic with ROS and BehaviorMetrics")
    parser.add_argument("-c", "--config", type=str, default=None, help="Path to YAML benchmark configuration file (e.g. default_carla_benchmark_acc_basic_vs_sota_sync.yml)")
    parser.add_argument("-s", "--script", action="store_true", default=False, help="Run in script / benchmark mode using --config")
    parser.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", 4013)), help="CARLA world port")
    parser.add_argument("--town", type=str, default="Town02", help="CARLA Town (default: Town02, overridden if --config provided)")
    parser.add_argument("--steps", type=int, default=1200, help="Steps to execute (overridden if --config provided)")
    parser.add_argument("--model-path", type=str, default=None, help="Explicit path to SAC model .zip (overrides config)")
    parser.add_argument("--start-roscore", action="store_true", default=False, help="Automatically launch roscore in background if not running")
    parser.add_argument("--record-bag", action="store_true", default=True, help="Record rosbag with telemetry")
    parser.add_argument("--no-bag", dest="record_bag", action="store_false", help="Disable rosbag recording")
    parser.add_argument("--publish-ros", action="store_true", default=True, help="Publish telemetry to ROS topics")
    parser.add_argument("--no-ros-pub", dest="publish_ros", action="store_false", help="Disable live ROS publishing")
    parser.add_argument("--use-ros-control", action="store_true", default=False, help="Publish /carla/ego_vehicle/vehicle_control_cmd via ROS")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for rosbag, JSON, and plots")
    args = parser.parse_args()

    if args.config:
        run_benchmark_suite(
            config_path=args.config,
            port=args.port,
            model_path_override=args.model_path,
            start_roscore=args.start_roscore,
            use_ros_control=args.use_ros_control
        )
    else:
        run_eval(
            port=args.port,
            town=args.town,
            steps=args.steps,
            record_bag=args.record_bag,
            publish_ros=args.publish_ros,
            output_dir=args.output_dir,
            model_path=args.model_path,
            start_roscore=args.start_roscore,
            use_ros_control=args.use_ros_control
        )
