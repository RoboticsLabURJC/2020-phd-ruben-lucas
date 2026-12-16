import argparse
import os
import sys
import threading
import time
import rospy
from shapely.lib import length

from utils import environment
from utils.colors import Colors
from utils.configuration import Config
from utils.logger import logger
from utils.tmp_world_generator import tmp_world_generator
from utils.constants import CARLA_TOWNS_TIMEOUTS, get_clean_map_name

def check_args(argv):
    parser = argparse.ArgumentParser(description='Neural Behaviors Suite',
                                     epilog='Enjoy the program! :)')

    parser.add_argument('-c',
                        '--config',
                        type=str,
                        action='append',
                        required=True,
                        help='{}Path to the configuration file in YML format.{}'.format(
                            Colors.OKBLUE, Colors.ENDC))

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('-g',
                       '--gui',
                       action='store_true',
                       help='{}Load the GUI (Graphic User Interface). Requires PyQt5 installed{}'.format(
                           Colors.OKBLUE, Colors.ENDC))

    group.add_argument('-t',
                       '--tui',
                       action='store_true',
                       help='{}Load the TUI (Terminal User Interface). Requires npyscreen installed{}'.format(
                           Colors.OKBLUE, Colors.ENDC))

    group.add_argument('-s',
                       '--script',
                       action='store_true',
                       help='{}Run Behavior Metrics as script{}'.format(
                           Colors.OKBLUE, Colors.ENDC))

    parser.add_argument('-r',
                        '--random',
                        action='store_true',
                        help='{}Run Behavior Metrics F1 with random spawning{}'.format(
                            Colors.OKBLUE, Colors.ENDC))

    parser.add_argument('-world_counter',
                        type=str,
                        action='append',
                        help='{}World counter{}'.format(
                            Colors.OKBLUE, Colors.ENDC))

    parser.add_argument('-brain_counter',
                        type=str,
                        action='append',
                        help='{}Brain counter{}'.format(
                            Colors.OKBLUE, Colors.ENDC))
    
    parser.add_argument('-repetition_counter',
                        type=str,
                        action='append',
                        help='{}Repetition counter{}'.format(
                            Colors.OKBLUE, Colors.ENDC))

    parser.add_argument('-client_port',
                        type=int,
                        action='append',
                        help='{}Carla client port{}'.format(
                            Colors.OKBLUE, Colors.ENDC))

    args = parser.parse_args()

    config_data = {'config': None, 'gui': None, 'tui': None, 'script': None, 'random': False, 'world_counter': 0, 'brain_counter': 0, 'repetition_counter': 0}
    if args.config:
        config_data['config'] = []
        for config_file in args.config:
            if not os.path.isfile(config_file):
                parser.error('{}No such file {} {}'.format(Colors.FAIL, config_file, Colors.ENDC))

        config_data['config'] = args.config

    if args.gui:
        config_data['gui'] = args.gui

    if args.tui:
        config_data['tui'] = args.tui

    if args.script:
        config_data['script'] = args.script

    if args.random:
        config_data['random'] = args.random

    if args.world_counter:
        config_data['world_counter'] = args.world_counter
    
    if args.brain_counter:
        config_data['brain_counter'] = args.brain_counter

    if args.repetition_counter:
        config_data['repetition_counter'] = args.repetition_counter

    if args.client_port:
        config_data['client_port'] = args.client_port
    else:
        config_data['client_port'] = [os.environ.get('CARLA_PORT', '2000')]

    return config_data

def main():
    config_data = check_args(sys.argv)

    # Robustly cleanup any lingering CARLA actors from previous failed/interrupted runs
    try:
        import carla
        client_port = config_data.get('client_port', 2000)
        client_port = int(client_port[0]) if isinstance(client_port, list) else int(client_port)
        client = carla.Client('localhost', client_port)
        client.set_timeout(5.0)
        world = client.get_world()
        for actor in world.get_actors():
            if 'vehicle' in actor.type_id or 'sensor' in actor.type_id or 'barrier' in actor.type_id or 'prop' in actor.type_id:
                try:
                    actor.destroy()
                except Exception:
                    pass
        print("[script_manager_carla] Successfully cleaned up lingering CARLA actors.")
    except Exception as e:
        print(f"[script_manager_carla] Warning: Could not connect to CARLA for pre-run cleanup: {e}")

    if config_data.get('gui'):
        from PyQt5.QtWidgets import QApplication
        if QApplication.instance() is None:
            app = QApplication(sys.argv)

    from pilot_carla import PilotCarla
    from utils.controller_carla import ControllerCarla

    app_configuration = Config(config_data['config'][0])

    world_counter = config_data.get('world_counter', 0)
    world_counter = int(world_counter[0]) if isinstance(world_counter, list) else int(world_counter)

    brain_counter = config_data.get('brain_counter', 0)
    brain_counter = int(brain_counter[0]) if isinstance(brain_counter, list) else int(brain_counter)

    repetition_counter = config_data.get('repetition_counter', 0)
    repetition_counter = int(repetition_counter[0]) if isinstance(repetition_counter, list) else int(repetition_counter)
    
    # client_port from argparse with action='append' comes as a list, and from command line it's often a string list
    client_port = config_data['client_port']
    if isinstance(client_port, list) and len(client_port) > 0:
        client_port = int(client_port[0])
    else:
        client_port = int(os.environ.get('CARLA_PORT', 2000))

    logger.info(str(world_counter) + ' ' + str(brain_counter) + ' ' + str(repetition_counter))

    world = app_configuration.current_world[world_counter]
    brain = app_configuration.brain_path[brain_counter]
    experiment_model = app_configuration.experiment_model[brain_counter]

    brain_kwargs = None
    if 'Config' in app_configuration.brain_kwargs:
        config_files = app_configuration.brain_kwargs['Config']
        if config_files and len(config_files) == len(app_configuration.brain_path):
            brain_kwargs = app_configuration.brain_kwargs['Config'][brain_counter]
        else:
            print("Not loading models from config since they are not properly informed")
    
    label = None
    if app_configuration.spawn_points:
       # spawn_point = app_configuration.spawn_points[world_counter][repetition_counter]
        try:
            if isinstance(app_configuration.spawn_points[world_counter], list):
                sp_data = app_configuration.spawn_points[world_counter][repetition_counter % len(app_configuration.spawn_points[world_counter])]
            else:
                sp_data = app_configuration.spawn_points[world_counter]
            
            if isinstance(sp_data, dict):
                sp = sp_data['spawn']
                label = sp_data.get('label')
            else:
                sp = sp_data
                label = None
        except Exception:
            sp = None
            label = None
        
        if getattr(app_configuration, 'enable_orientation_alternation', False):
            if not os.path.exists('orientation_flag.txt'):
                with open('orientation_flag.txt', 'w') as f:
                    f.write('1')
            
            with open('orientation_flag.txt', 'r') as f:
                flag = f.read().strip()
            
            if flag == '0':
                # Flip orientation
                parts = [p.strip() for p in sp.split(',')]
                if len(parts) == 6:
                    yaw = float(parts[5])
                    yaw = (yaw + 180) % 360
                    if yaw > 180: yaw -= 360
                    parts[5] = f"{yaw:.2f}"
                    sp = ", ".join(parts)
                    if label:
                        if 'c' in label and 'ac' not in label:
                             label = label.replace('c', 'ac')
                        elif 'ac' in label:
                             label = label.replace('ac', 'c')
                        else:
                             label = label + "_alt"
                
                with open('orientation_flag.txt', 'w') as f:
                    f.write('1')
            else:
                with open('orientation_flag.txt', 'w') as f:
                    f.write('0')

        environment.launch_env(world, random_spawn_point=app_configuration.experiment_random_spawn_point, carla_simulator=True, config_spawn_point=sp)
    else:
        environment.launch_env(world, random_spawn_point=app_configuration.experiment_random_spawn_point, carla_simulator=True)
    fixed_orientation = None
    if not getattr(app_configuration, 'alternate_direction', True):
        if 'anticlockwise' in world:
            fixed_orientation = 'anticlockwise'
        elif 'clockwise' in world:
            fixed_orientation = 'clockwise'
            
    is_sync = "sync" in world.lower()
    intersections = getattr(app_configuration, 'intersections', False)
    controller = ControllerCarla(port=[client_port], repetition_counter=repetition_counter, fixed_orientation=fixed_orientation, custom_spawn_point=sp if 'sp' in locals() else None, label=label, synchronous=is_sync, intersections=intersections)

    # Launch control
    pilot = PilotCarla(app_configuration, controller, brain, experiment_model=experiment_model, brain_kwargs=brain_kwargs)
    pilot.daemon = True
    pilot.start()
    logger.info('Executing app')
    controller.resume_pilot()
    controller.unpause_carla_simulation()
    controller.record_metrics(app_configuration.stats_out, world_counter=world_counter, brain_counter=brain_counter, repetition_counter=repetition_counter)
    if app_configuration.use_world_timeouts:
        experiment_timeout = CARLA_TOWNS_TIMEOUTS[get_clean_map_name(controller.carla_map.name)]
    else:
        experiment_timeout = app_configuration.experiment_timeouts[world_counter]
    max_waits = app_configuration.max_waits[world_counter]

    waits = 0

    try:
        start_time = time.time()
        while not pilot.done and (time.time() - start_time) < experiment_timeout:
            time.sleep(1)
    except KeyboardInterrupt:
        print("KeyboardInterrupt detected. Stopping early...")
        interrupted = True

    print("out")

    # Force save final BEV snapshot if the brain supports it (handles early stops/timeouts)
    if app_configuration.save_bev and hasattr(pilot.brains.active_brain, '_save_spectator_snapshot') and not getattr(pilot.brains.active_brain, 'final_bev_saved', False):
        try:
            # print("Taking final BEV snapshot before exiting...")
            # pilot.brains.active_brain._save_spectator_snapshot("bev_end.png")
            pilot.brains.active_brain.final_bev_saved = True
        except Exception as e:
            print(f"Error saving final BEV: {e}")

    controller.stop_recording_metrics()
    controller.pilot.stop()
    controller.stop_pilot()
    controller.pause_carla_simulation()

    # Force stop and destroy any spawned camera actors in the brain to avoid C++ std::terminate() crashes
    try:
        if hasattr(pilot, 'brains') and hasattr(pilot.brains, 'active_brain'):
            brain = pilot.brains.active_brain
            if hasattr(brain, 'cleanup') and callable(brain.cleanup):
                logger.info("Calling brain.cleanup() to stop and destroy all brain actors/sensors...")
                brain.cleanup()
            if hasattr(brain, 'rgb_camera_actor') and brain.rgb_camera_actor:
                logger.info("Destroying brain's custom RGB camera actor...")
                try:
                    brain.rgb_camera_actor.stop()
                except Exception:
                    pass
                try:
                    brain.rgb_camera_actor.destroy()
                except Exception:
                    pass
                brain.rgb_camera_actor = None
            if hasattr(brain, 'seg_camera_actor') and brain.seg_camera_actor:
                logger.info("Destroying brain's semantic segmentation camera actor...")
                try:
                    brain.seg_camera_actor.stop()
                except Exception:
                    pass
                try:
                    brain.seg_camera_actor.destroy()
                except Exception:
                    pass
                brain.seg_camera_actor = None
                logger.info("Brain's camera actors destroyed successfully.")
    except Exception as e:
        logger.warning(f"Could not destroy brain camera actor: {e}")

    # Disable synchronous mode on CARLA to prevent deadlock/hang on next run
    try:
        if hasattr(controller, 'world'):
            logger.info("Disabling CARLA synchronous mode before exiting...")
            settings = controller.world.get_settings()
            if settings.synchronous_mode:
                settings.synchronous_mode = False
                controller.world.apply_settings(settings)
                logger.info("CARLA synchronous mode disabled successfully.")
    except Exception as e:
        logger.warning(f"Could not disable CARLA synchronous mode: {e}")

    logger.info('closing all processes...')
    controller.pilot.kill()
    environment.close_ros_and_simulators()
    
    # Wait for pilot to finish with timeout to prevent hangs
    kill_timeout = 10
    kill_start = time.time()
    while not controller.pilot.execution_completed and (time.time() - kill_start) < kill_timeout:
        time.sleep(1)
    
    if not controller.pilot.execution_completed:
        logger.warning("Pilot thread did not exit cleanly within timeout.")

    if 'interrupted' in locals() and interrupted:
        os._exit(130)

    # Use os._exit(0) to bypass C++ client / ROS thread atexit destruction race conditions
    os._exit(0)

if __name__ == '__main__':
    main()
    os._exit(0)