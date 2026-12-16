import os
import time
import subprocess
import glob
import sys
import datetime
import argparse

# Inject CARLA to path if needed or rely on existing environment
import carla

import yaml

def take_snapshot(port, save_path, map_name):
    print(f"[{datetime.datetime.now()}] Attempting to take a snapshot on port {port}...")
    try:
        client = carla.Client("localhost", port)
        client.set_timeout(15.0)
        world = client.get_world()
        
        blueprint_library = world.get_blueprint_library()
        camera_bp = blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', '1920')
        camera_bp.set_attribute('image_size_y', '1080')
        camera_bp.set_attribute('fov', '110')
        
        # Calculate the center of the map using all valid spawn points
        spawn_points = world.get_map().get_spawn_points()
        if spawn_points:
            center_x = sum([sp.location.x for sp in spawn_points]) / len(spawn_points)
            center_y = sum([sp.location.y for sp in spawn_points]) / len(spawn_points)
            center_loc = carla.Location(x=center_x, y=center_y, z=0.0)
        else:
            center_loc = carla.Location(0, 0, 0)

        # Put it 300m high facing down
        transform = carla.Transform(
            carla.Location(x=center_loc.x, y=center_loc.y, z=300.0),
            carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0)
        )
        
        camera = world.spawn_actor(camera_bp, transform)
        
        image_captured = False
        def image_callback(image):
            nonlocal image_captured
            if not image_captured:
                image.save_to_disk(save_path)
                image_captured = True

        camera.listen(image_callback)
        
        timeout = 10
        while not image_captured and timeout > 0:
            time.sleep(1)
            timeout -= 1
            
        camera.stop()
        camera.destroy()
        
        if image_captured:
            print(f"[{datetime.datetime.now()}] Snapshot successfully saved to {save_path}")
        else:
            print(f"[{datetime.datetime.now()}] Failed to capture image (timeout).")
            
    except Exception as e:
        print(f"[{datetime.datetime.now()}] Error taking snapshot: {e}")

def main():
    parser = argparse.ArgumentParser(description="BehaviorMetrics CARLA Benchmark Orchestrator")
    parser.add_argument('--draw-spawn-points', action='store_true', help='Draw colored points at all valid CARLA spawn locations on the map before taking the snapshot.')
    args = parser.parse_args()

    carla_port = int(os.environ.get('CARLA_PORT', 2000))
    
    print(f"connecting to port {carla_port}")
    
    # Grab all town configs
    configs = sorted(glob.glob("configs/CARLA/default_carla_benchmark_yolop_town*.yml"))
    if not configs:
        print("No YOLOP benchmark configurations found in configs/CARLA/")
        sys.exit(1)
        
    snapshots_dir = "benchmark_snapshots"
    os.makedirs(snapshots_dir, exist_ok=True)
    
    # 10 minutes per benchmark
    duration_seconds = 600 

    print(f"Found {len(configs)} configs to run. Each will run for {duration_seconds} seconds.")

    for config in configs:
        config_name = os.path.basename(config)
        print(f"\n{'='*60}")
        print(f"[{datetime.datetime.now()}] STARTING BENCHMARK: {config_name}")
        print(f"{'='*60}")
        
        # Start driver_carla.py in headless script mode
        # Make sure to copy current environment (which includes CARLA_PORT)
        env = os.environ.copy()
        
        proc = subprocess.Popen(
            ["python", "driver_carla.py", "-c", config, "-s"], 
            env=env
        )
        
        # Wait 30 seconds to allow ROS, CARLA bridge, and the map to fully load
        print(f"[{datetime.datetime.now()}] Waiting 30s for the simulation to boot...")
        time.sleep(30)
        
        # If requested, draw the spawn points right after boot
        if args.draw_spawn_points:
            print(f"[{datetime.datetime.now()}] Drawing colored spawn points on the map...")
            try:
                client = carla.Client("localhost", carla_port)
                client.set_timeout(10.0)
                world = client.get_world()
                spawn_points = world.get_map().get_spawn_points()
                for sp in spawn_points:
                    point_loc = sp.location + carla.Location(z=1.0)
                    world.debug.draw_point(point_loc, size=0.5, color=carla.Color(r=255, g=0, b=0), life_time=3600.0)
            except Exception as e:
                print(f"[{datetime.datetime.now()}] Error drawing spawn points: {e}")

        # Wait for the remaining 10 minutes
        print(f"[{datetime.datetime.now()}] Benchmark running. Waiting up to 10 minutes...")
        try:
            # wait() will return if the script naturally finishes all repetitions
            # Otherwise it will TimeoutExpired after 10 minutes
            proc.wait(timeout=duration_seconds - 30)
            print(f"[{datetime.datetime.now()}] Benchmark finished naturally before 10 minutes.")
        except subprocess.TimeoutExpired:
            print(f"[{datetime.datetime.now()}] 10 minutes reached. Taking final snapshot and terminating benchmark.")
            
        # Check if config says SaveBEV is true
        try:
            with open(config, 'r') as f:
                config_yaml = yaml.safe_load(f)
            save_bev = config_yaml.get('Behaviors', {}).get('Experiment', {}).get('SaveBEV', True)
        except Exception as e:
            print(f"Failed to parse config {config}: {e}")
            save_bev = True

        if save_bev:
            # Take a snapshot right at the end to capture all the painted perception points
            snapshot_path = os.path.join(snapshots_dir, f"{config_name.replace('.yml', '')}.png")
            take_snapshot(carla_port, snapshot_path, config_name)
        else:
            print(f"[{datetime.datetime.now()}] Skipping final BEV snapshot based on config.")
        
        # Now safely kill the driver_carla.py process if it's still running
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                
        # Give ROS nodes a moment to cleanly shut down
        time.sleep(10)

    print(f"\n[{datetime.datetime.now()}] ALL BENCHMARKS COMPLETED.")

if __name__ == '__main__':
    main()
