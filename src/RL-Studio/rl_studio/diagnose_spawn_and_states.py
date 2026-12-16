import sys
import time
import os
from unittest.mock import MagicMock

# Set matplotlib backend to Agg for headless execution before any other imports
import matplotlib
matplotlib.use('Agg')

# Mock cv_bridge so we can import it in the virtual environment without ROS/system paths
sys.modules['cv_bridge'] = MagicMock()

# Import cv2 and mock GUI functions to prevent Qt display initialization in headless mode
import cv2
cv2.imshow = MagicMock()
cv2.waitKey = MagicMock()
cv2.namedWindow = MagicMock()
cv2.destroyAllWindows = MagicMock()
cv2.destroyWindow = MagicMock()

import yaml
import carla
import numpy as np

# Load config
config_path = "config/config_training_followlane_bs_sac_f1_carla_s2r_acc.yaml"
with open(config_path, "r") as f:
    config_file = yaml.load(f, Loader=yaml.FullLoader)

from rl_studio import config_loader
config_loader.set_config_path(config_path)

from rl_studio.agents.f1.loaders import LoadEnvVariablesSACCarla
parsed_config = LoadEnvVariablesSACCarla(config_file)
env_params = parsed_config.environment

# Force headless and specific port overrides
env_params["enable_gui"] = False
env_params["carla_client"] = 4013
env_params["manager_port"] = 8039
env_params["seed"] = 42

from rl_studio.envs.carla.followlane.followlane_carla_s2r_acc import FollowLaneCarlaS2RACC

# Create environment
print("Initializing FollowLaneCarlaS2RACC Environment...")
env = FollowLaneCarlaS2RACC(**env_params)
print(f"Environment observation space: {env.observation_space}")

# Get all spawn points from config and filter to Town04 and Town10HD
spawn_points_dict = {k: v for k, v in env_params["spawn_points"].items() if k in ["Town04", "Town10HD"]}
print(f"\n--- DIAGNOSTICS: Testing Town04 and Town10HD ---")

# Connect directly to CARLA to check server-side actor counts
client = carla.Client("localhost", 4013)
client.set_timeout(60.0)
world = client.get_world()

for town_name, points in spawn_points_dict.items():
    if not points:
        continue
    # Use the stable 4th spawn point (index 3) of Town10HD to prevent initial spawn collisions
    sp = points[3] if len(points) > 3 else points[0]
    p_idx = 3 if len(points) > 3 else 0
    print("\n" + "="*80)
    print(f"Testing Town {town_name} with Spawn Point {p_idx+1}/{len(points)}: {sp}")
    print("="*80)
    
    # Force the environment to spawn exactly at this coordinate
    env.spawn_points = {town_name: [sp]}
    env.alternate_pose = True # force spawning at the configured point
    env.current_town_index = 0
    env.town = town_name
    env.towns = [town_name]
    
    # Record baseline actor counts before reset
    actors_start = len(world.get_actors())
    
    # 1. Reset Environment
    try:
        print("[RESET] Starting reset...")
        obs, info = env.reset()
        print(f"[RESET] Succeeded! Observation Shape: {obs.shape}")
        
        # Validate observation length and LiDAR distance index
        assert obs.shape == (28,), f"Expected shape (28,), got {obs.shape}"
        lidar_distance_val = obs[-3]
        print(f"[STATE VALIDATION] State vector size is exactly 28. LiDAR element index -3: {lidar_distance_val:.4f} (1.0000 = far away)")
        
        # Measure initial lane offset
        lane_side, lane_offset, lane_alignment = env.get_lane_position(env.car, env.map)
        print(f"[LANE DIAGNOSTICS] Spawning side: {lane_side} | Offset: {lane_offset:.4f}m")
        if abs(lane_offset) > 1.0:
            print(f"🛑 WARNING: starts already clashing with the deviation threshold (>1.0m)!")
        else:
            print(f"✅ Starts safely inside the lane bounds (<1.0m).")
            
        # 2. Run 2 steps to verify speed cap, LiDAR scans, and TM front car movement
        print("[STEPS] Simulating 2 steps...")
        for step in range(2):
            # Take a neutral action [throttle=0.5, steer=0.0]
            obs, reward, done, truncated, params = env.step([0.5, 0.0])
            fv_speed_str = "N/A"
            if getattr(env, "front_vehicle", None):
                fv_vel = env.front_vehicle.get_velocity()
                fv_speed = (fv_vel.x**2 + fv_vel.y**2 + fv_vel.z**2)**0.5
                fv_speed_str = f"{fv_speed:.2f} m/s"
            print(f"  Step {step+1}: Ego Velocity: {env.v_ego:.2f} m/s | Lead Velocity: {env.v_lead:.2f} m/s | Front Distance: {env.lidar_front_distance:.2f}m | Front Actual Speed: {fv_speed_str}")
            if done:
                print(f"  🛑 Episode ended prematurely on step {step+1}!")
                break
                
        # 3. Check active actor count before cleanup
        actors_before = len(world.get_actors())
        vehicles_before = len(world.get_actors().filter("vehicle.*"))
        sensors_before = len(world.get_actors().filter("sensor.*"))
        print(f"[ACTOR TRACING] Before Cleanup - Total Actors: {actors_before} | Vehicles: {vehicles_before} | Sensors: {sensors_before}")
        
    except Exception as e:
        print(f"❌ Town {town_name} Spawn Point {p_idx+1} Failed: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # 4. Run Cleanup and trace leak prevention
        print("[CLEANUP] Cleaning up episode actors...")
        env.close()
        
        time.sleep(1.0) # wait for CARLA destruction
        actors_after = len(world.get_actors())
        vehicles_after = len(world.get_actors().filter("vehicle.*"))
        sensors_after = len(world.get_actors().filter("sensor.*"))
        print(f"[ACTOR TRACING] After Cleanup  - Total Actors: {actors_after} | Vehicles: {vehicles_after} | Sensors: {sensors_after}")
        
        # Verify complete actor cleanup
        leaked_vehicles = vehicles_before - vehicles_after if 'vehicles_before' in locals() else 0
        leaked_sensors = sensors_before - sensors_after if 'sensors_before' in locals() else 0
        print(f"[CLEANUP VERIFICATION] Purged Vehicles during cleanup: {leaked_vehicles} | Purged Sensors: {leaked_sensors}")
        if vehicles_after > 0:
            # Note: Traffic can spawn other cars, but let's see
            print(f"ℹ️ Active vehicles left on server: {vehicles_after} (e.g. background town traffic or other clients)")
        else:
            print("✅ All spawned vehicles completely destroyed on server! Zero leaks.")
            
print("\n" + "="*80)
print("Diagnostics Complete!")
print("="*80)
