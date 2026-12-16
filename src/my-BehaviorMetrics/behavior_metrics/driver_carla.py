import carla
import argparse
import glob
import json
import os
import re
import sys
import time
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd

from pilot_carla import PilotCarla
from utils import environment
from utils import metrics_carla
from utils.colors import Colors
from utils.configuration import Config
from utils.controller_carla import ControllerCarla
from utils.logger import logger
from utils.traffic import TrafficManager
# from scripts import plot_tensorboard_perc_histogram

import matplotlib.pyplot as plt
import pandas as pd

from pilot_carla import PilotCarla
from utils import environment
from utils import metrics_carla
from utils.colors import Colors
from utils.configuration import Config
from utils.controller_carla import ControllerCarla
from utils.logger import logger
from utils.traffic import TrafficManager
# from scripts import plot_tensorboard_perc_histogram


def check_args(argv):
    """Function that handles argument checking and parsing.

    Arguments:
        argv {list} -- list of arguments from command line.

    Returns:
        dict -- dictionary with the detected configuration.
    """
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

    args = parser.parse_args()

    config_data = {'config': None, 'gui': None, 'tui': None, 'script': None, 'random': False}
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

    return config_data

def main_win(configuration, controller):
    """shows the Qt main window of the application

    Arguments:
        configuration {Config} -- configuration instance for the application
        controller {Controller} -- controller part of the MVC model of the application
    """
    try:
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtCore import QTimer
        import signal
        from ui.gui.views_controller import ParentWindow, ViewsController

        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
        
        # Allow Ctrl+C to close the application gracefully and execute cleanup
        signal.signal(signal.SIGINT, lambda *args: app.quit())
        timer = QTimer()
        timer.start(500)
        timer.timeout.connect(lambda: None)

        main_window = ParentWindow()

        views_controller = ViewsController(main_window, configuration, controller)
        views_controller.show_main_view(True)

        main_window.show()

        app.exec_()
    except Exception as e:
        logger.error(e)

def is_config_correct(app_configuration):
    is_correct = True
    if app_configuration.experiment_timeouts is not None and len(app_configuration.current_world) != len(app_configuration.experiment_timeouts):
        logger.error('Config error: Worlds number is not equal to experiment timeouts')
        is_correct = False
    if hasattr(app_configuration, 'experiment_model') and app_configuration.experiment_model is not None and len(app_configuration.brain_path) != len(app_configuration.experiment_model):
        logger.error('Config error: Brains number is not equal to experiment models')
        is_correct = False

    return is_correct

def generate_agregated_experiments_metrics(experiments_starting_time, experiments_elapsed_times, app_configuration):
    result = metrics_carla.get_aggregated_experiments_list(experiments_starting_time)

    experiments_starting_time_dt = datetime.fromtimestamp(experiments_starting_time)
    experiments_starting_time_str = str(experiments_starting_time_dt.strftime("%Y%m%d-%H%M%S")) + '_experiments_metrics'

    os.mkdir(experiments_starting_time_str)

    experiments_metrics_and_titles = [
        {
            'metric': 'line_speeds_by_waypoint',
            'title': 'speed by waypoint'
        },
        {
            'metric': 'histogram_speeds',
            'title': 'Experiment speed histograms'
        },
        {
            'metric': 'histogram_position_deviations',
            'title': 'Experiment position_deviations histograms'
        },
        {
            'metric': 'histogram_position_deviations_with_sign',
            'title': 'Experiment position_deviations_with_sign histograms'
        },
        {
            'metric': 'experiment_total_simulated_time',
            'title': 'Experiment total simulated time per experiment'
        },
        {
            'metric': 'position_deviation_total_err',
            'title': 'Position deviation total error per experiment'
        },
        {
            'metric': 'effective_completed_distance',
            'title': 'Effective completed distance per experiment'
        },
        {
            'metric': 'experiment_total_real_time',
            'title': 'Experiment total real time per experiment'
        },
        {
            'metric': 'suddenness_distance_control_commands',
            'title': 'Suddennes distance control commands per experiment'
        },
        {
            'metric': 'suddenness_distance_throttle',
            'title': 'Suddennes distance throttle per experiment'
        },
        {
            'metric': 'suddenness_distance_steer',
            'title': 'Suddennes distance steer per experiment'
        },
        {
            'metric': 'suddenness_distance_brake_command',
            'title': 'Suddennes distance brake per experiment'
        },
        {
            'metric': 'suddenness_distance_control_command_per_km',
            'title': 'Suddennes distance control commands per km per experiment'
        },
        {
            'metric': 'suddenness_distance_throttle_per_km',
            'title': 'Suddennes distance throttle per km per experiment'
        },
        {
            'metric': 'suddenness_distance_steer_per_km',
            'title': 'Suddennes distance steer per km per experiment'
        },
        {
            'metric': 'suddenness_distance_brake_command_per_km',
            'title': 'Suddennes distance brake per km per experiment'
        },
        {
            'metric': 'brain_iterations_frequency_simulated_time',
            'title': 'Brain itertions frequency simulated time per experiment'
        },
        {
            'metric': 'mean_brain_iterations_simulated_time',
            'title': 'Mean brain iterations simulated time per experiment'
        }, 
        {
            'metric': 'gpu_mean_inference_time',
            'title': 'GPU mean inference time per experiment'
        }, 
        {
            'metric': 'mean_brain_iterations_real_time',
            'title': 'Mean brain iterations real time per experiment'
        },
        {
            'metric': 'target_brain_iterations_real_time',
            'title': 'Target brain iterations real time per experiment'
        },
        {
            'metric': 'completed_distance',
            'title': 'Total distance per experiment'
        },
        {
            'metric': 'average_speed',
            'title': 'Average speed per experiment'
        },
        {
            'metric': 'max_speed',
            'title': 'Max speed per experiment'
        },
        {
            'metric': 'collisions',
            'title': 'Total collisions per experiment'
        },
        {
            'metric': 'lane_invasions',
            'title': 'Total lane invasions per experiment'
        },
        {
            'metric': 'position_deviation_mean',
            'title': 'Mean position deviation per experiment'
        },
        {
            'metric': 'position_deviation_mean_per_km',
            'title': 'Mean position deviation per km per experiment'
        },
        {
            'metric': 'gpu_inference_frequency',
            'title': 'GPU inference frequency per experiment'
        },
        {
            'metric': 'brain_iterations_frequency_real_time',
            'title': 'Brain frequency per experiment'
        },
        {
            'metric': 'collisions_per_km',
            'title': 'Collisions per km per experiment'
        },
        {
            'metric': 'lane_invasions_per_km',
            'title': 'Lane invasions per experiment'
        },
        {
            'metric': 'suddenness_distance_speed',
            'title': 'Suddenness distance speed per experiment'
        },
        {
            'metric': 'suddenness_distance_speed_per_km',
            'title': 'Suddenness distance speed per km per experiment'
        },
        
        {
            'metric': 'completed_laps',
            'title': 'Completed laps per experiment'
        },
    ]

    if app_configuration.task == 'follow_lane_traffic':
        experiments_metrics_and_titles.append(
            {
                'metric': 'dangerous_distance_pct_km',
                'title': 'Percentage of dangerous distance per km'
            },
            {
                'metric': 'close_distance_pct_km',
                'title': 'Percentage of close distance per km'
            },
            {
                'metric': 'medium_distance_pct_km',
                'title': 'Percentage of medium distance per km'
            },
            {
                'metric': 'great_distance_pct_km',
                'title': 'Percentage of great distance per km'
            },
        )

    metrics_carla.get_all_experiments_aggregated_metrics(result, experiments_starting_time_str, experiments_metrics_and_titles)
    metrics_carla.get_per_model_aggregated_metrics(result, experiments_starting_time_str, experiments_metrics_and_titles)
    metrics_carla.get_all_experiments_aggregated_metrics_boxplot(result, experiments_starting_time_str, experiments_metrics_and_titles)

    with open(experiments_starting_time_str + '/' + 'experiment_elapsed_times.json', 'w') as f:
        json.dump(experiments_elapsed_times, f)

    df = pd.DataFrame(experiments_elapsed_times)
    fig = plt.figure(figsize=(20,10))
    df['elapsed_time'].plot.bar()
    plt.title('Experiments elapsed time || Experiments total time: ' + str(experiments_elapsed_times['total_experiments_elapsed_time']) + ' secs.')
    fig.tight_layout()
    plt.xticks(rotation=90)
    plt.savefig(experiments_starting_time_str + '/' + 'experiment_elapsed_times.png')
    plt.close()

def cleanup_broken_folders(root='./'):
    """Removes folders that don't contain a valid .bag or .json file."""
    import shutil
    folders = [f for f in glob.glob(os.path.join(root, '*/')) if not f.endswith('_experiments_metrics/')]
    for folder in folders:
        # Ignore non-timestamped folders (like utils, brains, etc.)
        folder_name = os.path.basename(folder.rstrip('/'))
        if not re.match(r'^\d{8}-\d{6}', folder_name):
            continue
            
        has_bag = len(glob.glob(os.path.join(folder, '*.bag'))) > 0
        has_json = len(glob.glob(os.path.join(folder, '*.json'))) > 0
        
        if not has_bag and not has_json:
            logger.info(f"Cleaning up empty/broken experiment folder: {folder}")
            try:
                shutil.rmtree(folder)
            except Exception as e:
                logger.error(f"Failed to delete {folder}: {e}")

def main():
    """Main function for the app. Handles creation and destruction of every element of the application."""
    import sys
    import subprocess

    config_data = check_args(sys.argv)
    app_configuration = Config(config_data['config'][0])
    
    # Pre-cleanup before starting the batch
    cleanup_broken_folders()

    try:
        if not config_data['script']:
            if app_configuration.task not in ['follow_lane', 'follow_lane_traffic']:
                logger.info('Selected task does not support --gui. Try use --script instead. Killing program...')
                sys.exit(-1)
            
            world = app_configuration.current_world[0] if isinstance(app_configuration.current_world, list) else app_configuration.current_world
            
            # Retrieve the spawn point from configuration if available in GUI mode
            sp = None
            if app_configuration.spawn_points:
                try:
                    if isinstance(app_configuration.spawn_points[0], list):
                        sp_data = app_configuration.spawn_points[0][0]
                    else:
                        sp_data = app_configuration.spawn_points[0]
                    
                    if isinstance(sp_data, dict):
                        sp = sp_data['spawn']
                    else:
                        sp = sp_data
                except Exception:
                    sp = None

            environment.launch_env(world, random_spawn_point=app_configuration.experiment_random_spawn_point, carla_simulator=True, config_spawn_point=sp)
            intersections = getattr(app_configuration, 'intersections', False)
            controller = ControllerCarla(custom_spawn_point=sp, intersections=intersections)
            traffic_manager = TrafficManager(app_configuration.number_of_vehicle, 
                                            app_configuration.number_of_walker, 
                                            app_configuration.percentage_walker_running, 
                                            app_configuration.percentage_walker_crossing,
                                            app_configuration.async_mode)
            traffic_manager.generate_traffic()

            # Launch control
            brain_path = app_configuration.brain_path[0] if isinstance(app_configuration.brain_path, list) else app_configuration.brain_path
            if hasattr(app_configuration, 'experiment_model') and app_configuration.experiment_model is not None:
                experiment_model = app_configuration.experiment_model[0] if isinstance(app_configuration.experiment_model, list) else app_configuration.experiment_model
                pilot = PilotCarla(app_configuration, controller, brain_path, experiment_model=experiment_model)
            else:
                pilot = PilotCarla(app_configuration, controller, brain_path)
            pilot.daemon = True
            pilot.start()
            logger.info('Executing app')
            try:
                main_win(app_configuration, controller)
            except KeyboardInterrupt:
                logger.info('KeyboardInterrupt called in main loop!')
                
            logger.info('closing all processes...')
            traffic_manager.destroy()
            pilot.kill_event.set()
            environment.close_ros_and_simulators()
        else:
            if is_config_correct(app_configuration):
                if app_configuration.task == 'follow_lane':
                    experiments_starting_time = time.time()
                    experiment_counter = 0
                    experiments_elapsed_times = {'experiment_counter': [], 'elapsed_time': []}
                    experiments_information = {'world_counter': {}}
                    carla_port_env = os.environ.get('CARLA_PORT', '2000')
                    client_port = os.environ.get('CARLA_PORT', app_configuration.client_port)
                    for world_counter, world in enumerate(app_configuration.current_world):
                        experiments_information['world_counter'][world_counter] = {'brain_counter': {}}
                        for brain_counter, brain in enumerate(app_configuration.brain_path):
                            experiments_information['world_counter'][world_counter]['brain_counter'][brain_counter] = {'repetition_counter': {}}
                            for repetition_counter in range(app_configuration.experiment_repetitions):
                                success = -1
                                experiment_attempts = 0
                                while success != 0:                    
                                    experiments_information['world_counter'][world_counter]['brain_counter'][brain_counter]['repetition_counter'][repetition_counter] = experiment_attempts
                                    cmd = [
                                        sys.executable, "script_manager_carla.py",
                                        "-c", config_data['config'][0],
                                        "-s",
                                        "-world_counter", str(world_counter),
                                        "-brain_counter", str(brain_counter),
                                        "-repetition_counter", str(repetition_counter),
                                        "-client_port", str(client_port)
                                    ]
                                    logger.info(f"Launching: {' '.join(cmd)}")
                                    logger.info("Experiment attempt: " + str(experiment_attempts+1))
                                    logger.info(f"Running model {app_configuration.brain_path[brain_counter]} on world {world}")
                                    
                                    current_experiment_starting_time = time.time()
                                    env = os.environ.copy()
                                    env['CARLA_PORT'] = carla_port_env
                                    
                                    try:
                                        # Use subprocess.run to better handle signals and return codes
                                        result = subprocess.run(cmd, env=env)
                                        success = result.returncode
                                    except KeyboardInterrupt:
                                        logger.info('KeyboardInterrupt detected! Shutting down...')
                                        environment.close_ros_and_simulators()
                                        sys.exit(1)

                                    time.sleep(5)
                                    if success in [130, -2, -15]:
                                        root = './'
                                        folders = list(os.walk(root))[1:]
                                        for folder in folders:
                                            if len(folder[0].split('/')) == 2 and not folder[1] and not folder[2]:
                                                logger.info("Removing empty folder: " + folder[0])
                                                os.rmdir(folder[0])
                                    
                                        logger.info('KeyboardInterrupt detected in child! Shutting down...')
                                        environment.close_ros_and_simulators()
                                        sys.exit(1)
                                    
                                    # Cleanup any folders left behind by the crash before repeating or continuing
                                    cleanup_broken_folders()

                                    if success != 0 and experiment_attempts < 5:
                                        experiment_attempts += 1
                                        logger.error(f"Experiment failed with code {success}. Attempt {experiment_attempts}/5. Repeating...")
                                    elif success != 0 and experiment_attempts >= 5:
                                        success = 0
                                        logger.error("Too many failed attempts for this experiment. Skipping.")
                                    else:
                                        experiments_elapsed_times['experiment_counter'].append(experiment_counter)
                                        experiments_elapsed_times['elapsed_time'].append(time.time() - current_experiment_starting_time)
                                        experiment_counter += 1
                                    logger.info("Python process finished.")

                                logger.info('Experiments information: ')
                                logger.info(experiments_information)
                                logger.info('Last experiment folder: ')
                                logger.info(max(glob.glob(os.path.join('./', '*/')), key=os.path.getmtime))
                elif app_configuration.task == 'follow_route':

                    experiments_starting_time = time.time()
                    experiment_counter = 0
                    experiments_elapsed_times = {'experiment_counter': [], 'elapsed_time': []}
                    
                    for world_counter, world in enumerate(app_configuration.current_world):
                        for brain_counter, brain in enumerate(app_configuration.brain_path):
                            for route_counter in range(app_configuration.num_routes):
                                success = -1
                                experiment_attempts = 0
                                while success != 0:
                                    cmd = [
                                        sys.executable, "test_suite_manager_carla.py",
                                        "-c", config_data['config'][0],
                                        "-s",
                                        "-world_counter", str(world_counter),
                                        "-brain_counter", str(brain_counter),
                                        "-route_counter", str(route_counter)
                                    ]
                                    logger.info(f"Launching: {' '.join(cmd)}")
                                    logger.info("Experiment attempt: " + str(experiment_attempts+1))
                                    
                                    current_experiment_starting_time = time.time()
                                    carla_port_env = os.environ.get('CARLA_PORT', '2000')
                                    env = os.environ.copy()
                                    env['CARLA_PORT'] = carla_port_env
                                    
                                    try:
                                        result = subprocess.run(cmd, env=env)
                                        success = result.returncode
                                    except KeyboardInterrupt:
                                        logger.info('KeyboardInterrupt detected! Shutting down...')
                                        environment.close_ros_and_simulators()
                                        sys.exit(1)
                                        
                                    print('success: ', success)
                                    if success != 0:
                                        root = './'
                                        folders = list(os.walk(root))[1:]
                                        for folder in folders:
                                            if len(folder[0].split('/')) == 2 and not folder[1] and not folder[2]:
                                                logger.info("Removing empty folder: " + folder[0])
                                                os.rmdir(folder[0])
                                    if success in [1, 2, 130, 512]:
                                        logger.info(f'Process exited with code {success}. Likely interrupted. Killing program...')
                                        environment.close_ros_and_simulators()
                                        sys.exit(1)
                                    elif success != 0 and experiment_attempts < 5:
                                        experiment_attempts += 1
                                        logger.info("Python process finished with error! Repeating experiment")
                                    elif success != 0 and experiment_attempts >= 5:
                                        success = 0
                                        logger.info("Too many failed attempts for this experiment.")
                                    else:
                                        experiments_elapsed_times['experiment_counter'].append(experiment_counter)
                                        experiments_elapsed_times['elapsed_time'].append(time.time() - current_experiment_starting_time)
                                        experiment_counter += 1
                                    logger.info("Python process finished.")
                                
                                logger.info('Last experiment folder: ')
                                logger.info(max(glob.glob(os.path.join('./', '*/')), key=os.path.getmtime))
                else:
                    logger.info('Invalid task type. Try "follow_route", "follow_lane" or "follow_lane_traffic". Killing program...')
                    sys.exit(-1)
                experiments_elapsed_times['total_experiments_elapsed_time'] = time.time() - experiments_starting_time
                generate_agregated_experiments_metrics(experiments_starting_time, experiments_elapsed_times, app_configuration)
    except KeyboardInterrupt:
        logger.info("[INTERRUPT] Main loop interrupted by user. Cleaning up...")
        environment.close_ros_and_simulators()
        sys.exit(1)
    except Exception as e:
        logger.error(f"[ERROR] An unexpected error occurred: {e}")
        environment.close_ros_and_simulators()
        sys.exit(1)

    if app_configuration.experiment_random_spawn_point == True or app_configuration.task == 'follow_route':
        if os.path.isfile('tmp_circuit.launch'):
            os.remove('tmp_circuit.launch')
    logger.info('DONE! Bye, bye :)')
                    

if __name__ == '__main__':
    main()
    sys.exit(0)
