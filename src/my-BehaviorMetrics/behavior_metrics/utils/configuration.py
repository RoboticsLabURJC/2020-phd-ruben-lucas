#!/usr/bin/env python

"""This module contains all the configuration data of the application.

This module is capable of create configuration profiles and store them as well as load data from yaml configuration
files specified at launch time.

This program is free software: you can redistribute it and/or modify it under
the terms of the GNU General Public License as published by the Free Software
Foundation, either version 3 of the License, or (at your option) any later
version.
This program is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU General Public License along with
this program. If not, see <http://www.gnu.org/licenses/>.
"""

import yaml

from utils.colors import Colors
from utils.constants import ROOT_PATH

__author__ = 'fqez'
__contributors__ = []
__license__ = 'GPLv3'


class Config:
    """This class handles all the configuration of the application

    It's able to load and save configuration profiles in yaml format.

    Attributes:
        empty {bool} -- Flag to determine if a configuration file was passed to the application
        congif_data {dict} -- Configuration read from the YAML file.
    """

    def __init__(self, config_file):
        """Constructor of the class

        Arguments:
            config_file {str} -- YAML configuration file path
        """

        self.empty = True
        if config_file:
            config_data = self.__get_config_data(config_file)

            if config_data:
                self.initialize_configuration(config_data)
                self.empty = False
        else:
            self.initialize_empty_configuration()
            self.empty = True

    def __get_config_data(self, config_file):
        """ Read YAML file into python dict"""

        try:
            with open(config_file) as file:
                cfg = yaml.safe_load(file)
        except yaml.YAMLError as e:
            raise SystemExit('{}Error: Cannot read/parse YML file. Check YAML syntax: {}.{}'.format(
                Colors.FAIL, e, Colors.ENDC))

        return cfg

    def initialize_empty_configuration(self):

        self.brain_path = None
        self.robot_type = None

        self.actuators = None
        self.sensors = None

        self.current_world = None
        self.layout = {}

        self.dataset_in = None
        self.dataset_out = None

        self.stats_out = None

        self.experiment_timeouts = None
        self.max_waits = None

        self.task = None
        self.test_suite = None
        self.num_routes = None
        self.randomize_routes = None

    def initialize_configuration(self, config_data):
        """Initialize the configuration of the application based on a YAML profile file

        Arguments:
            config_data {dict} -- Configuration data read from the YAML file
        """
        # --- INITIALIZE DEFAULTS ---
        self.brain_path = None
        self.environment = None
        self.robot_type = None
        self.pilot_time_cycle = 300
        self.current_world = None
        self.task = 'follow_lane'
        self.test_suite = None
        self.num_routes = 0
        self.randomize_routes = True
        self.waypoint_publisher_path = None
        self.real_time_update_rate = 1000
        self.async_mode = True
        self.actuators = None
        self.sensors = None
        self.layout = {}
        self.dataset_in = None
        self.dataset_out = None
        self.stats_out = None
        self.stats_perfect_lap = None
        self.save_snapshots = True
        self.save_bev = True
        self.brain_kwargs = {}
        self.experiment_model = None
        self.experiment_name = "Exp"
        self.experiment_description = "Desc"
        self.max_waits = [1]
        self.experiment_timeouts = None
        self.use_world_timeouts = False
        self.alternate_direction = True
        self.experiment_repetitions = 1
        self.client_port = 2000
        self.experiment_random_spawn_point = False
        self.spawn_points = []
        self.enable_orientation_alternation = False
        self.intersections = False
        self.number_of_vehicle = 0
        self.number_of_walker = 0
        self.percentage_walker_running = 0.0
        self.percentage_walker_crossing = 0.0

        robot = config_data['Behaviors']['Robot']
        self.brain_path = robot['BrainPath']
        if not isinstance(self.brain_path, list):
            self.brain_path = [self.brain_path]

        self.environment = robot.get('Environment', None)
        self.robot_type = robot['Type']
        self.pilot_time_cycle = robot['PilotTimeCycle']
        self.current_world = config_data['Behaviors']['Simulation']['World']
        if not isinstance(self.current_world, list):
            self.current_world = [self.current_world]

        if 'Task' in config_data['Behaviors']['Simulation']:
            self.task = config_data['Behaviors']['Simulation']['Task']

        if self.task == 'follow_route' and 'TestSuite' in config_data['Behaviors']['Simulation']:
            self.test_suite = config_data['Behaviors']['Simulation']['TestSuite']
            
        if self.task == 'follow_route' and 'NumRoutes' in config_data['Behaviors']['Simulation']:
            self.num_routes = config_data['Behaviors']['Simulation']['NumRoutes']

        if self.task == 'follow_route' and 'RandomizeRoutes' in config_data['Behaviors']['Simulation']:
            self.randomize_routes = config_data['Behaviors']['Simulation']['RandomizeRoutes']

        if 'WaypointPublisher' in config_data['Behaviors']['Simulation']:
            self.waypoint_publisher_path = config_data['Behaviors']['Simulation']['WaypointPublisher']

        if 'RealTimeUpdateRate' in config_data['Behaviors']['Simulation']:
            self.real_time_update_rate = config_data['Behaviors']['Simulation']['RealTimeUpdateRate']

        if 'AsyncMode' in robot:
            self.async_mode = robot['AsyncMode']
        self.actuators = robot['Actuators']
        self.sensors = robot['Sensors']

        self.layout = self.create_layout_from_cfg(config_data['Behaviors']['Layout'])

        self.dataset_in = config_data['Behaviors']['Dataset']['In']
        self.dataset_out = config_data['Behaviors']['Dataset']['Out']

        self.stats_out = config_data['Behaviors']['Stats']['Out']
        self.stats_perfect_lap = config_data['Behaviors']['Stats']['PerfectLap']

        if 'brain_kwargs' in config_data['Behaviors']['Robot'] and isinstance(config_data['Behaviors']['Robot']['brain_kwargs'], dict):
            for param, value in config_data['Behaviors']['Robot']['brain_kwargs'].items():
                self.brain_kwargs[param] = value

        if 'Parameters' in config_data['Behaviors']['Robot']:
            if 'Model' in config_data['Behaviors']['Robot']['Parameters']:
                self.experiment_model = config_data['Behaviors']['Robot']['Parameters']['Model']
                if not isinstance(self.experiment_model, list):
                    self.experiment_model = [self.experiment_model]
            for param in config_data['Behaviors']['Robot']['Parameters']:
                if param != 'Model':
                    self.brain_kwargs[param] = config_data['Behaviors']['Robot']['Parameters'][param]

        if 'Experiment' in config_data['Behaviors']:
            self.experiment_name = config_data['Behaviors']['Experiment'].get('Name', "Exp")
            self.experiment_description = config_data['Behaviors']['Experiment'].get('Description', "Desc")
            if 'MaxWaits' in config_data['Behaviors']['Experiment']:
                self.max_waits = config_data['Behaviors']['Experiment']['MaxWaits']
                if not isinstance(self.max_waits, list):
                    self.max_waits = [self.max_waits]
            if 'Timeout' in config_data['Behaviors']['Experiment']:
                self.experiment_timeouts = config_data['Behaviors']['Experiment']['Timeout']
                if not isinstance(self.experiment_timeouts, list):
                    self.experiment_timeouts = [self.experiment_timeouts]
                self.use_world_timeouts = config_data['Behaviors']['Experiment'].get('UseWorldTimeouts', False)
            if 'Repetitions' in config_data['Behaviors']['Experiment']:
                self.experiment_repetitions = config_data['Behaviors']['Experiment']['Repetitions']
            if 'SaveSnapshots' in config_data['Behaviors']['Experiment']:
                self.save_snapshots = config_data['Behaviors']['Experiment']['SaveSnapshots']
            if 'SaveBEV' in config_data['Behaviors']['Experiment']:
                self.save_bev = config_data['Behaviors']['Experiment']['SaveBEV']
            self.client_port = config_data['Behaviors']['Experiment'].get('clientPort', 2000)

        if self.experiment_timeouts is None:
            self.experiment_timeouts = [3600] * len(self.current_world)
        
        if self.experiment_model is None:
            self.experiment_model = [None] * len(self.brain_path)

        if not isinstance(self.max_waits, list):
             self.max_waits = [1] * len(self.current_world)
        elif len(self.max_waits) != len(self.current_world):
             self.max_waits = [self.max_waits[0]] * len(self.current_world)

        if 'AlternateDirection' in config_data['Behaviors']['Simulation']:
            self.alternate_direction = config_data['Behaviors']['Simulation']['AlternateDirection']
        if 'RandomSpawnPoint' in config_data['Behaviors']['Simulation']:
            self.experiment_random_spawn_point = config_data['Behaviors']['Simulation']['RandomSpawnPoint']
        if 'SpawnPoints' in config_data['Behaviors']['Simulation']:
            self.spawn_points = config_data['Behaviors']['Simulation']['SpawnPoints']
        if 'EnableOrientationAlternation' in config_data['Behaviors']['Simulation']:
            self.enable_orientation_alternation = config_data['Behaviors']['Simulation']['EnableOrientationAlternation']
        
        if 'Intersections' in config_data['Behaviors']['Simulation']:
            self.intersections = config_data['Behaviors']['Simulation']['Intersections']
        elif 'intersections' in config_data['Behaviors']['Simulation']:
            self.intersections = config_data['Behaviors']['Simulation']['intersections']
        elif 'Intersections' in config_data['Behaviors']['Experiment']:
            self.intersections = config_data['Behaviors']['Experiment']['Intersections']
        elif 'intersections' in config_data['Behaviors']['Experiment']:
            self.intersections = config_data['Behaviors']['Experiment']['intersections']

        if 'NumberOfVehicle' in config_data['Behaviors']['Simulation']:
            self.number_of_vehicle = config_data['Behaviors']['Simulation']['NumberOfVehicle']
        if 'NumberOfWalker' in config_data['Behaviors']['Simulation']:
            self.number_of_walker = config_data['Behaviors']['Simulation']['NumberOfWalker']
        if 'PercentagePedestriansRunning' in config_data['Behaviors']['Simulation']:
            self.percentage_walker_running = config_data['Behaviors']['Simulation']['PercentagePedestriansRunning']
        if 'PercentagePedestriansCrossing' in config_data['Behaviors']['Simulation']:
            self.percentage_walker_crossing = config_data['Behaviors']['Simulation']['PercentagePedestriansCrossing']


        if self.robot_type == 'f1rl':
            self.action_set = robot['Parameters']['action_set']
            self.gazebo_positions_set = robot['Parameters']['gazebo_positions_set']
            self.alpha = robot['Parameters']['alpha']
            self.gamma = robot['Parameters']['gamma']
            self.epsilon = robot['Parameters']['epsilon']
            self.total_episodes = robot['Parameters']['total_episodes']
            self.epsilon_discount = robot['Parameters']['epsilon_discount']
            self.env = robot['Parameters']['env']

    def create_layout_from_cfg(self, cfg):
        """Creates the configuration for the layout of the sensors view panels specified from configuration file

        Arguments:
            cfg {list} -- List of positions for each sensor panel read from configuration file

        Returns:
            dict -- configuration info transformed in a dictionary
        """

        layout = {}
        for frame in cfg:
            layout[cfg[frame]['Name']] = (cfg[frame]['Geometry'], cfg[frame]['Data'])

        return layout

    def create_layout_from_gui(self, cfg):
        """Creates the configuration for the layout of the sensor view panels specified from GUI

        Arguments:
            cfg {list} -- List of positions for each sensor panels obtained from GUI.
        """
        for frame in cfg:
            name = 'frame_' + str(frame[-1])
            self.layout[name] = (frame[:-1], 'rgbimage')  # default datatype

    def robot_type_set(self, robot_type):
        """Set the type of robot that will be used.

        Arguments:
            robot_type {str} -- Type of supported robot (f1, drone, turtlebot, ...)
        """
        self.robot_type = robot_type
        self.create_sensors_actuators(robot_type)

    def create_sensors_actuators(self, robot_type):
        """Create configuration for an specific robot selected from GUI.

        Arguments:
            robot_type {str} -- Type of supported robot (f1, drone, turtlebot, ...)
        """

        robot_config_path = ROOT_PATH + '/robot/configurations/' + robot_type + '.yml'
        cfg = self.__get_config_data(robot_config_path)
        robot = cfg['Robot']
        self.sensors = robot['Sensors']
        self.actuators = robot['Actuators']

    def change_frame_name(self, old, new):
        """Change the identificator of the frame in the GUI.

        Arguments:
            old {str} -- Old name of the frame
            new {str} -- New name for the frame
        """
        self.layout[new] = self.layout.pop(old)
