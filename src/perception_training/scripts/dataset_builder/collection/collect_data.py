import os
import sys
import glob
import time
import argparse
import random
import carla
import numpy as np
import cv2
import json

try:
    import carla
except ImportError:
    print("Warning: CARLA Python API not found. Please ensure it is installed or in your PYTHONPATH.")

def is_curve(gt_points, threshold=15.0):
    """
    Determines if a 2D centerline is a curve by calculating the maximum
    perpendicular deviation (chord-to-curve distance) of the points.
    """
    if len(gt_points) < 5:
        return False
    p_first = np.array(gt_points[0])
    p_last = np.array(gt_points[-1])
    line_vec = p_last - p_first
    line_len = np.linalg.norm(line_vec)
    if line_len == 0:
        return False
    line_unit = line_vec / line_len
    max_dist = 0.0
    for pt in gt_points:
        v = np.array(pt) - p_first
        proj_len = np.dot(v, line_unit)
        perp_vec = v - proj_len * line_unit
        perp_dist = np.linalg.norm(perp_vec)
        if perp_dist > max_dist:
            max_dist = perp_dist
    return max_dist > threshold

def get_ground_truth_centers(vehicle, carla_map, camera_transform, width, height, fov=80):
    """
    Computes 2D camera-space projected lane centerline coordinates by 
    traversing forward CARLA map waypoints from the ego vehicle's location.
    """
    try:
        sys.path.append("/home/ruben/Desktop/unibotics/src/RL-Studio")
        from rl_studio.envs.carla.utils.ground_truth.camera_geometry import get_matrix_global, project_polyline, get_intrinsic_matrix, create_lane_lines
        
        wp = carla_map.get_waypoint(vehicle.get_location())
        if wp is None:
            return []
            
        center_list, _, _, _ = create_lane_lines(wp, exclude_junctions=False, only_turns=False)
        if center_list is None or len(center_list) == 0:
            return []
            
        trafo_matrix_vehicle_to_cam = np.array(camera_transform.get_inverse_matrix())
        trafo_matrix_global_to_camera = get_matrix_global(vehicle, trafo_matrix_vehicle_to_cam)
        K = get_intrinsic_matrix(fov, width, height)
        
        projected_center = project_polyline(center_list, trafo_matrix_global_to_camera, K)
        
        # Filter visible points inside the image bounds
        visible_points = []
        for pt in projected_center:
            x, y = int(pt[0]), int(pt[1])
            if 0 <= x < width and 0 <= y < height:
                visible_points.append([x, y])
                
        return visible_points
    except Exception as e:
        print(f"Error extracting ground truth centers: {e}")
        return []

def process_rgb(image, output_dir, frame_idx):
    image.save_to_disk(os.path.join(output_dir, f'rgb_{frame_idx:06d}.png'))

def process_segmentation(image, output_dir, visual_dir, frame_idx):
    # Save raw (invisible tags)
    image.save_to_disk(os.path.join(output_dir, f'seg_{frame_idx:06d}.png'), carla.ColorConverter.Raw)
    # Save visual (CityScapes colors)
    image.save_to_disk(os.path.join(visual_dir, f'vis_{frame_idx:06d}.png'), carla.ColorConverter.CityScapesPalette)

def load_world_with_retry(client, town, max_retries=3):
    for i in range(max_retries):
        try:
            print(f"Attempting to load {town} (Try {i+1}/{max_retries})...")
            client.set_timeout(120.0) # Very high timeout for massive maps like Town04/05
            
            world = client.load_world(town)
            time.sleep(5.0) # Robust sleep for simulator to be ready
            
            # Re-fetch world and verify it is responsive
            world = client.get_world()
            
            # Set settings
            settings = world.get_settings()
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = 0.1
            world.apply_settings(settings)
            
            # Final check: try to get a blueprint library to confirm responsiveness
            world.get_blueprint_library()
            
            return world
        except Exception as e:
            print(f"Failed to load {town}: {e}. Retrying in 10s...")
            time.sleep(10)
    return None

def randomize_weather(world):
    print(">>> Randomizing Shadows/Lighting (Dry Asphalt, No Rain)...")
    weather = world.get_weather()
    
    # Randomize Sun azimuth to cover all shadow angles
    weather.sun_azimuth_angle = random.uniform(0.0, 360.0)
    
    # Randomize Sun elevation (8.0 to 90.0)
    # Low angles (8-25) produce long, sharp shadows. Medium/high angles (35-75) produce standard shadows.
    weather.sun_altitude_angle = random.choice([8.0, 15.0, 25.0, 35.0, 50.0, 75.0])
    
    # Vary cloudiness to change shadow sharpness (cloudy = soft shadows, sunny = hard shadows)
    weather.cloudiness = random.uniform(0.0, 100.0)
    
    # Disable rain/wetness completely as requested
    weather.precipitation = 0.0
    weather.precipitation_deposits = 0.0
    weather.precipitation_wind_intensity = 0.0
    weather.wetness = 0.0
    
    # Optional fog for slight atmospheric contrast
    weather.fog_density = random.choice([0.0, 0.0, 5.0, 15.0])
    
    world.set_weather(weather)

def main(args):
    towns = args.towns.split(',')
    failures_per_town = args.target_failures // len(towns)
    
    # Initialize Client ONCE per process to prevent C++ core dumps
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)

    # Initialize YOLOP model online if failure tracking is enabled
    if args.eval_failures:
        print(">>> Initializing YOLOP model for online failure tracking...")
        sys.path.append("/home/ruben/Desktop/unibotics/src/RL-Studio")
        from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import init_model, detect_lines
        # Ensure we pass the absolute path for weights loading
        init_model(os.path.abspath(args.weights))

    # Setup failures directory if enabled
    if args.eval_failures:
        failures_dir = os.path.join(args.out_dir, "failures")
        fail_rgb_dir = os.path.join(failures_dir, "rgb")
        fail_da_dir = os.path.join(failures_dir, "da_gt")
        fail_ll_dir = os.path.join(failures_dir, "ll_gt")
        for d in [fail_rgb_dir, fail_da_dir, fail_ll_dir]:
            os.makedirs(d, exist_ok=True)

    # Track overall failures collected
    total_failures_collected = 0

    for town in towns:
        actor_list = []
        try:
            world = load_world_with_retry(client, town)
            if world is None:
                print(f"Skipping {town} due to persistent connection errors.")
                continue

            blueprint_library = world.get_blueprint_library()

            # Spawn Ego Vehicle
            vehicle_bp = random.choice(blueprint_library.filter('vehicle.tesla.model3'))
            
            # Apply initial extreme weather
            randomize_weather(world)
            
            # Get default spawn points, but advance them 20 meters to avoid starting exactly at semaphores
            carla_map = world.get_map()
            raw_spawn_points = carla_map.get_spawn_points()
            spawn_points = []
            for sp in raw_spawn_points:
                wp = carla_map.get_waypoint(sp.location)
                next_wps = wp.next(20.0)
                if next_wps:
                    # Maintain safe z-height to prevent falling through or getting stuck in the map
                    new_transform = next_wps[0].transform
                    new_transform.location.z += 2.0  
                    spawn_points.append(new_transform)
                else:
                    spawn_points.append(sp)

            spawn_point = random.choice(spawn_points) if spawn_points else carla.Transform(carla.Location(z=2))
            vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
            
            # Retry spawning if failed
            if vehicle is None:
                for _ in range(10):
                    spawn_point = random.choice(spawn_points)
                    vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
                    if vehicle: break

            if vehicle is None:
                print(f"Failed to spawn vehicle in {town}.")
                continue
                
            actor_list.append(vehicle)
            
            # Setup Traffic Manager
            tm_port = args.port + 6000
            tm = client.get_trafficmanager(tm_port)
            tm.set_synchronous_mode(True)
            
            # Configure Autopilot or Manual Control depending on noise option
            if args.noise:
                print(">>> Custom Lateral Control Noise enabled. Overriding autopilot...")
                vehicle.set_autopilot(False)
            else:
                vehicle.set_autopilot(True, tm.get_port())
                # Force the car to ignore traffic lights so it never stops at intersections
                tm.ignore_lights_percentage(vehicle, 100)
                tm.ignore_signs_percentage(vehicle, 100)
                tm.ignore_vehicles_percentage(vehicle, 100)
                tm.auto_lane_change(vehicle, True)

            # Setup RGB Camera
            camera_bp = blueprint_library.find('sensor.camera.rgb')
            camera_bp.set_attribute('image_size_x', str(args.width))
            camera_bp.set_attribute('image_size_y', str(args.height))
            camera_bp.set_attribute('fov', str(args.fov))
            camera_transform = carla.Transform(carla.Location(x=args.cam_x, y=args.cam_y, z=args.cam_z), carla.Rotation(pitch=args.cam_pitch, yaw=0.0, roll=0.0))
            camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)
            actor_list.append(camera)

            # Setup Semantic Segmentation Camera
            seg_camera_bp = blueprint_library.find('sensor.camera.semantic_segmentation')
            seg_camera_bp.set_attribute('image_size_x', str(args.width))
            seg_camera_bp.set_attribute('image_size_y', str(args.height))
            seg_camera_bp.set_attribute('fov', str(args.fov))
            seg_camera = world.spawn_actor(seg_camera_bp, camera_transform, attach_to=vehicle)
            actor_list.append(seg_camera)

            # Ensure town-specific output directories exist
            town_dir = os.path.join(args.out_dir, town)
            rgb_dir = os.path.join(town_dir, "rgb")
            seg_dir = os.path.join(town_dir, "seg")
            vis_dir = os.path.join(town_dir, "seg_check")
            for d in [rgb_dir, seg_dir, vis_dir]:
                os.makedirs(d, exist_ok=True)

            # Use a variable to track the number of saved standard frames
            saved_frames = 0
            # Track failure frames collected for this town specifically
            town_failures_collected = 0
            town_curves_collected = 0
            town_straights_collected = 0
            
            curves_target = int(failures_per_town * 0.6) # 60% curves
            straights_target = failures_per_town - curves_target # 40% straights
            
            # Dictionary to store ground truth labels for labels.json
            town_labels = {}
            
            # Use queues instead of listen callbacks
            import queue
            image_queue = queue.Queue()
            seg_queue = queue.Queue()

            camera.listen(image_queue.put)
            seg_camera.listen(seg_queue.put)

            print(f"Mining {failures_per_town} curve failures (Dry asphalt, varied shadows) from {town}...")
            
            ticks_per_second = int(1.0 / 0.1) # fixed_delta_seconds is 0.1
            tick_count = 0
            stuck_ticks = 0
            
            # Persistent noise walk variables
            lateral_noise = 0.0
            
            # We loop until we hit our exact target number of failure cases for this town
            # (or up to a safety max limit of 4000 total simulated steps per town)
            max_simulated_steps = 4000
            
            while town_failures_collected < failures_per_town and tick_count < max_simulated_steps:
                # Apply custom lateral noise controller if enabled
                if args.noise:
                    try:
                        # 1. Proportional path following
                        v_trans = vehicle.get_transform()
                        wp = carla_map.get_waypoint(v_trans.location)
                        next_wps = wp.next(10.0) # Look ahead 10 meters
                        if next_wps:
                            target_loc = next_wps[0].transform.location
                            # Transform target to vehicle local coordinate system using inverse matrix
                            matrix = np.array(v_trans.get_inverse_matrix())
                            p_hom = np.array([target_loc.x, target_loc.y, target_loc.z, 1.0])
                            local_p = np.dot(matrix, p_hom)
                            # Proportional steer based on lateral Y offset (local_p[1])
                            steer = np.clip(0.3 * local_p[1], -1.0, 1.0)
                        else:
                            steer = 0.0

                        # 2. Add slowly varying lateral drift noise
                        if tick_count % ticks_per_second == 0:
                            # Random walk update
                            lateral_noise += random.uniform(-0.35, 0.35)
                            lateral_noise = np.clip(lateral_noise, -0.7, 0.7)
                        
                        steer = np.clip(steer + lateral_noise, -1.0, 1.0)

                        # 3. Simple Proportional Speed Control (Keep at 18 km/h / 5.0 m/s)
                        target_speed = 5.0
                        vel = vehicle.get_velocity()
                        current_speed = (vel.x**2 + vel.y**2 + vel.z**2)**0.5
                        speed_error = target_speed - current_speed
                        
                        throttle = np.clip(0.5 * speed_error, 0.0, 1.0)
                        brake = np.clip(-0.5 * speed_error, 0.0, 1.0)
                        
                        vehicle.apply_control(carla.VehicleControl(throttle=throttle, steer=steer, brake=brake))
                    except Exception as control_err:
                        print(f"Error in manual noise control: {control_err}")

                vel = vehicle.get_velocity()
                speed = (vel.x**2 + vel.y**2 + vel.z**2)**0.5
                if speed < 0.5:
                    stuck_ticks += 1
                else:
                    stuck_ticks = 0
                    
                is_stuck = stuck_ticks > (5 * ticks_per_second)
                is_routine = (saved_frames > 0 and saved_frames % 50 == 0 and tick_count % ticks_per_second == 0)
                
                if is_stuck or is_routine:
                    new_spawn = random.choice(spawn_points)
                    vehicle.set_transform(new_spawn)
                    
                    forward_vec = new_spawn.get_forward_vector()
                    vehicle.set_target_velocity(carla.Vector3D(forward_vec.x * 5.0, forward_vec.y * 5.0, forward_vec.z * 5.0))
                    
                    if not args.noise:
                        vehicle.set_autopilot(True, tm.get_port())
                    else:
                        vehicle.set_autopilot(False)
                        lateral_noise = 0.0 # reset drift noise
                    
                    # Randomize shadows/lighting whenever we teleport
                    randomize_weather(world)
                        
                    if is_stuck:
                        print(f"[{town}] Vehicle got stuck! Anti-stuck teleport triggered.")
                        stuck_ticks = 0
                    else:
                        print(f"[{town}] Teleported to a new random location.")

                world.tick()
                
                try:
                    rgb_img = image_queue.get(timeout=2.0)
                    seg_img = seg_queue.get(timeout=2.0)
                except queue.Empty:
                    print("Warning: Sensor data timeout.")
                    continue
                
                # Only process 1 frame per second
                if tick_count % ticks_per_second == 0:
                    # Tweak Check 1: Exclude intersections and car off-road
                    wp = carla_map.get_waypoint(vehicle.get_location())
                    if wp is None:
                        continue
                    
                    # Exclude intersections/junctions
                    if wp.is_junction:
                        continue
                        
                    # Exclude off-road lane types
                    if wp.lane_type != carla.LaneType.Driving:
                        continue
                        
                    # Exclude vehicle off centerline (lateral distance > 3.0m)
                    lateral_dist = vehicle.get_location().distance(wp.transform.location)
                    if lateral_dist > 3.0:
                        continue
                        
                    # Convert to class mask to check for "no road" presence
                    seg_array = np.frombuffer(seg_img.raw_data, dtype=np.dtype("uint8"))
                    seg_array = np.reshape(seg_array, (seg_img.height, seg_img.width, 4))
                    seg_class = seg_array[:, :, 2] # Red channel
                    road_pixels_check = np.sum((seg_class == 7) | (seg_class == 6))
                    
                    # Exclude frames with no road (threshold: 15,000 pixels)
                    if road_pixels_check < 15000:
                        continue
                        
                    process_rgb(rgb_img, rgb_dir, saved_frames)
                    process_segmentation(seg_img, seg_dir, vis_dir, saved_frames)
                    
                    # Convert to numpy array for processing / GT centers extraction
                    array = np.frombuffer(rgb_img.raw_data, dtype=np.dtype("uint8"))
                    array = np.reshape(array, (rgb_img.height, rgb_img.width, 4))
                    img_bgr = array[:, :, :3]
                    
                    # Extract ground truth center points
                    gt_points = get_ground_truth_centers(vehicle, carla_map, camera_transform, args.width, args.height, fov=args.fov)
                    frame_key = f"rgb_{saved_frames:06d}"
                    town_labels[frame_key] = gt_points
                    
                    if args.eval_failures:
                        # Convert to class mask for segmentation GT extraction
                        seg_array = np.frombuffer(seg_img.raw_data, dtype=np.dtype("uint8"))
                        seg_array = np.reshape(seg_array, (seg_img.height, seg_img.width, 4))
                        seg_class = seg_array[:, :, 2] # Red channel
                        
                        # Filter 1: Check road pixel count to prevent saving off-road images (e.g. grass, walls)
                        road_pixels = np.sum((seg_class == 7) | (seg_class == 6))
                        
                        # Filter 2: Check curvature of the ground truth centerline
                        has_curve = is_curve(gt_points, threshold=args.curve_threshold)
                        
                        # Decide if we want to evaluate this frame based on remaining targets
                        should_evaluate = False
                        if has_curve and town_curves_collected < curves_target:
                            should_evaluate = True
                        elif not has_curve and town_straights_collected < straights_target:
                            should_evaluate = True
                            
                        if road_pixels >= args.min_road_pixels and should_evaluate:
                            # Run YOLOP online evaluation
                            from rl_studio.envs.carla.utils.perceptions_benchmark_automatic import detect_lines
                            detect_lines_results = detect_lines(img_bgr, "yolop_v1_clean_optimized", "none", "dummy_path",
                                                                prev_left_contour=None, prev_right_contour=None)
                            center_lanes = detect_lines_results[2]
                            
                            is_success = False
                            avg_error = float('inf')
                            points_compared = 0
                            
                            if gt_points and center_lanes is not None and len(center_lanes) > 0:
                                total_error = 0
                                for det_p in center_lanes:
                                    y_diffs = np.abs(np.array(gt_points)[:, 1] - det_p[1])
                                    if len(y_diffs) > 0:
                                        closest_idx = np.argmin(y_diffs)
                                        if y_diffs[closest_idx] < 15:
                                            error = abs(gt_points[closest_idx][0] - det_p[0])
                                            total_error += error
                                            points_compared += 1
                                avg_error = total_error / points_compared if points_compared > 0 else float('inf')
                                if avg_error < 45 and points_compared > 0:
                                    is_success = True
                            
                            if not is_success:
                                # Save to failures directory
                                filename_prefix = f"fail_{town}_{saved_frames:06d}"
                                
                                # 1. Save RGB
                                cv2.imwrite(os.path.join(fail_rgb_dir, f"{filename_prefix}.png"), img_bgr)
                                # 2. Save Drivable Area GT (Close morphology applied)
                                da_gt = ((seg_class == 7) | (seg_class == 6)).astype(np.uint8) * 255
                                kernel_da = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
                                da_gt = cv2.morphologyEx(da_gt, cv2.MORPH_CLOSE, kernel_da)
                                cv2.imwrite(os.path.join(fail_da_dir, f"{filename_prefix}.png"), da_gt)
                                # 3. Save Lines GT
                                ll_gt = (seg_class == 6).astype(np.uint8) * 255
                                cv2.imwrite(os.path.join(fail_ll_dir, f"{filename_prefix}.png"), ll_gt)
                                
                                if has_curve:
                                    town_curves_collected += 1
                                else:
                                    town_straights_collected += 1
                                    
                                town_failures_collected += 1
                                total_failures_collected += 1
                                fail_type = "Curve" if has_curve else "Straight/Visual"
                                print(f"[ONLINE EVAL] {fail_type} failure mined ({town_failures_collected}/{failures_per_town} [Curves: {town_curves_collected}/{curves_target}, Straights: {town_straights_collected}/{straights_target}] in {town}): frame {saved_frames:06d}! Error: {avg_error:.2f} px. Road pixels: {road_pixels}.")
                    
                    saved_frames += 1
                    
                tick_count += 1
            
            print(f"Waiting for disk writes to complete for {town}...")
            time.sleep(2.0)
            
            # Save labels.json at the end of collection for this town
            with open(os.path.join(town_dir, "labels.json"), "w") as f:
                json.dump(town_labels, f, indent=4)
            print(f"[{town}] Saved ground truth labels to labels.json. Successfully mined {town_failures_collected} failures.")
            
        except Exception as e:
            print(f"Error in {town}: {e}")
        finally:
            print(f"Cleaning up actors in {town}...")
            try:
                curr_world = client.get_world()
                settings = curr_world.get_settings()
                settings.synchronous_mode = False
                curr_world.apply_settings(settings)
            except:
                pass
            for actor in actor_list:
                if actor.is_alive:
                    actor.destroy()
    
    print(f"Multi-town data collection completed. Mined a total of {total_failures_collected} failure curves.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='CARLA Data Collection Script')
    parser.add_argument('--host', default='127.0.0.1', help='CARLA server host')
    parser.add_argument('--port', default=2000, type=int, help='CARLA server port')
    parser.add_argument('--towns', default='Town03,Town04', help='Comma-separated list of CARLA towns')
    parser.add_argument('--frames', default=1000, type=int, help='Safety max simulated frames per town')
    parser.add_argument('--width', default=1280, type=int, help='Image width')
    parser.add_argument('--height', default=720, type=int, help='Image height')
    parser.add_argument('--fov', default=110, type=int, help='Camera field of view in degrees')
    parser.add_argument('--cam-x', default=0.3, type=float, help='Camera X offset relative to vehicle')
    parser.add_argument('--cam-y', default=0.0, type=float, help='Camera Y offset relative to vehicle')
    parser.add_argument('--cam-z', default=2.5, type=float, help='Camera Z offset relative to vehicle')
    parser.add_argument('--cam-pitch', default=-1.0, type=float, help='Camera pitch in degrees')
    parser.add_argument('--out_dir', default='datasets/raw_data', help='Output directory')
    parser.add_argument('--noise', action='store_true', help='Add steering/lane offset noise during collection')
    parser.add_argument('--eval-failures', action='store_true', help='Compare YOLOP with ground truth and save failure cases')
    parser.add_argument('--weights', default='models/yolop/retrained_yolop_models/weights/retrained_v1.pth', help='Path to YOLOP weight file')
    parser.add_argument('--min-road-pixels', default=50000, type=int, help='Minimum road pixels to keep the frame (prevents offroad)')
    parser.add_argument('--curve-threshold', default=15.0, type=float, help='Minimum perpendicular deviation of chord to classify as curve')
    parser.add_argument('--target-failures', default=1000, type=int, help='Total number of failure cases to collect across all towns')
    args = parser.parse_args()
    main(args)
