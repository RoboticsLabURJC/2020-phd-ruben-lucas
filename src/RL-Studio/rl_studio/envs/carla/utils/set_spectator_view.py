import sys
import os

# Prevent local package shadowing (since the script is in envs/carla/utils,
# Python can mistakenly import envs/carla/ as the 'carla' module).
# We sanitize sys.path and prioritize virtual environment site-packages.
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)          # .../envs/carla
grandparent_dir = os.path.dirname(parent_dir)      # .../envs
great_grandparent_dir = os.path.dirname(grandparent_dir) # .../rl_studio

# Remove local shadowing directories from sys.path
sys.path = [p for p in sys.path if os.path.abspath(p) not in (current_dir, parent_dir, grandparent_dir, great_grandparent_dir)]

# Prioritize virtual environment's site-packages to ensure the compiled CARLA module is found first
venv_site_packages = os.path.abspath(os.path.join(os.path.dirname(sys.executable), "..", "lib", "python3.8", "site-packages"))
if os.path.exists(venv_site_packages):
    sys.path.insert(0, venv_site_packages)

# Now it is completely safe to import the real CARLA simulation library
try:
    import carla
except ImportError as ie:
    print(f"Error: Could not import compiled CARLA library! {ie}")
    print(f"sys.path: {sys.path}")
    sys.exit(1)

def main():
    # 1. Connect to CARLA on port 2000
    print("Connecting to CARLA on port 2000...")
    try:
        client = carla.Client('localhost', 2000)
        client.set_timeout(10.0)
    except Exception as e:
        print(f"Error connecting to CARLA: {e}")
        sys.exit(1)

    # 2. Launch the Town I want
    # COMMENT OUT the line below to skip loading a town and print the spectator view instead:
    # target_town = "Town03"

    try:
        # If target_town is defined, load the world
        print(f"Loading target world: {target_town}...")
        client.load_world(target_town)
        print(f"Successfully loaded {target_town}!")
    except NameError:
        # 3. If commenting the line in which Town is set, print the spectator view
        print("\ntarget_town configuration line is commented out! Retrieving spectator view instead...\n")
        try:
            world = client.get_world()
            # bp = world.get_blueprint_library().find('static.prop.streetbarrier')
            bp = world.get_blueprint_library().find('static.prop.ironplank')

            # Get spectator location and transform
            spectator = world.get_spectator()
            spec_transform = spectator.get_transform()
            spec_location = spec_transform.location
            spec_rotation = spec_transform.rotation

            # ==========================
            # Location Source Selection (Option B)
            # ==========================
            USE_MANUAL_COORDINATE = False  # Set to True to use MANUAL_XYZ below, False for spectator camera
            MANUAL_XYZ = (143.58, 237.39, 0.50)  # Your custom coordinates (e.g. Town10 intersection)

            if USE_MANUAL_COORDINATE:
                target_location = carla.Location(x=MANUAL_XYZ[0], y=MANUAL_XYZ[1], z=MANUAL_XYZ[2])
                print(f"Using manual target location: {MANUAL_XYZ}")
            else:
                target_location = spec_location
                print("Using spectator camera location as target.")

            # Get the waypoint at target's location to find lane direction and ground z-level
            spec_waypoint = world.get_map().get_waypoint(target_location, project_to_road=True)
            wp_loc = spec_waypoint.transform.location

            print(f"Waypoint at: x={wp_loc.x:.2f}, y={wp_loc.y:.2f}, z={wp_loc.z:.2f}")
            print(
                f"Rotation: pitch={spec_rotation.pitch:.2f}, yaw={spec_rotation.yaw:.2f}, roll={spec_rotation.roll:.2f}")

            # uncomment this to just print the location!
            exit(0)

            world = client.get_world()
            # bp = world.get_blueprint_library().find("static.prop.streetbarrier")
            bp = world.get_blueprint_library().find("static.prop.ironplank")

            # ==========================
            # Tunable parameters
            # ==========================
            # Dynamically use the selected target location to avoid map dependency
            START_LOCATIONS = [
                (target_location.x, target_location.y, target_location.z),
            ]

            # Town06
            # START_LOCATIONS = [
            #     (22.58, 251.39, 0.50),
            # ]

            #Town10HD
            START_LOCATIONS = [
                (108.65, 45.39, 0.50),
            #     (-24.03, -68.39, 0.00),
            #     (-113.03, -2.39, 0.00),
            ]

            LATERAL_OFFSET = 1.8  # + = move to the right, - = move to the left
            BARRIER_SPACING = 2.0  # meters
            TOTAL_DISTANCE = 40.0  # meters
            USE_DRAW_LINE = False   # True = draw yellow line, False = spawn planks
            PLACE_SINGLE_OBJECT_AT_SPECTATOR = True  # True = spawn exactly 1 object at spectator's position on the ground, False = standard line/barrier spawn

            # ==========================

            if PLACE_SINGLE_OBJECT_AT_SPECTATOR:
                print("Spawning exactly 1 object at spectator location on the ground...")
                spawn_loc = carla.Location(
                    x=wp_loc.x,
                    y=wp_loc.y,
                    z=wp_loc.z + 0.1
                )
                spawn_rot = spec_waypoint.transform.rotation
                spawn_transform = carla.Transform(spawn_loc, spawn_rot)
                world.spawn_actor(bp, spawn_transform)
                print("Single object spawning complete.")
                # Clear START_LOCATIONS to bypass the standard line/barrier loop safely
                START_LOCATIONS = []

            for START_X, START_Y, START_Z in START_LOCATIONS:

                print(f"Starting at ({START_X:.2f}, {START_Y:.2f}, {START_Z:.2f})")

                start_location = carla.Location(
                    x=START_X,
                    y=START_Y,
                    z=START_Z
                )

                current_waypoint = world.get_map().get_waypoint(
                    start_location,
                    project_to_road=True
                )

                if current_waypoint is None:
                    print(f"Could not recover waypoint for ({START_X}, {START_Y})")
                    continue

                # Initialize previous location for line drawing
                prev_location = None
                if USE_DRAW_LINE:
                    start_transform = current_waypoint.transform
                    start_right = start_transform.get_right_vector()
                    prev_location = carla.Location(
                        x=start_transform.location.x + start_right.x * LATERAL_OFFSET,
                        y=start_transform.location.y + start_right.y * LATERAL_OFFSET,
                        z=start_transform.location.z + 0.1,
                    )

                for distance in range(0, int(TOTAL_DISTANCE), int(BARRIER_SPACING)):

                    next_wps = current_waypoint.next(BARRIER_SPACING)
                    if not next_wps:
                        print(f"No waypoint after {distance} m")
                        break
                    if len(next_wps) == 1:
                        current_waypoint = next_wps[0]
                    else:
                        current_yaw = current_waypoint.transform.rotation.yaw
                        best_wp = next_wps[0]
                        min_yaw_diff = 360.0
                        for wp in next_wps:
                            diff = abs(wp.transform.rotation.yaw - current_yaw) % 360
                            diff = diff if diff <= 180 else 360 - diff
                            if diff < min_yaw_diff:
                                min_yaw_diff = diff
                                best_wp = wp
                        current_waypoint = best_wp

                    # previous_wps = current_waypoint.previous(BARRIER_SPACING)
                    # if not previous_wps:
                    #     print(f"No waypoint before {distance} m")
                    #     break
                    # if len(previous_wps) == 1:
                    #     current_waypoint = previous_wps[0]
                    # else:
                    #     current_yaw = current_waypoint.transform.rotation.yaw
                    #     best_wp = previous_wps[0]
                    #     min_yaw_diff = 360.0
                    #     for wp in previous_wps:
                    #         diff = abs(wp.transform.rotation.yaw - current_yaw) % 360
                    #         diff = diff if diff <= 180 else 360 - diff
                    #         if diff < min_yaw_diff:
                    #             min_yaw_diff = diff
                    #             best_wp = wp
                    #     current_waypoint = best_wp

                    transform = current_waypoint.transform
                    right = transform.get_right_vector()

                    location = carla.Location(
                        x=transform.location.x + right.x * LATERAL_OFFSET,
                        y=transform.location.y + right.y * LATERAL_OFFSET,
                        z=transform.location.z + 0.1,
                    )

                    if USE_DRAW_LINE:
                        if prev_location is not None:
                            world.debug.draw_line(
                                prev_location,
                                location,
                                thickness=0.15,
                                color=carla.Color(80, 80, 80), # Natural white line
                                life_time=-1.0,
                                persistent_lines=True
                            )
                        prev_location = location
                    else:
                        barrier_transform = carla.Transform(
                            location,
                            transform.rotation
                        )
                        world.spawn_actor(bp, barrier_transform)

            print("Done.")

        except Exception as e:
            print(f"Error retrieving spectator view: {e}")
    except Exception as e:
        print(f"Error loading world: {e}")

if __name__ == '__main__':
    main()
