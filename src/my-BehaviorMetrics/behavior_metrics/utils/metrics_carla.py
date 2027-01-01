#!/usr/bin/env python

"""This module contains the metrics manager.
This module is in charge of generating metrics for a brain execution.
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
import random
import traceback
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shutil
import time
import os
import rosbag
import re

from bagpy import bagreader
from utils.logger import logger
from scripts import plot_tensorboard_perc_histogram
from scipy.spatial import cKDTree

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import math
import carla

PLOTS_FONTSIZE=30

def circuit_distance_completed(checkpoints, lap_point):
    previous_point = []
    diameter = 0
    for i, point in enumerate(checkpoints):
        current_point = np.array([point['pose.pose.position.x'], point['pose.pose.position.y']])
        if i != 0:
            dist = (previous_point - current_point) ** 2
            dist = np.sum(dist, axis=0)
            dist = np.sqrt(dist)
            diameter += dist
        if point is lap_point:
            break
        previous_point = current_point
    return diameter

from scipy.spatial import cKDTree

def get_metrics(experiment_metrics, experiment_metrics_bag_filename, map_waypoints, experiment_metrics_filename, config, waypoints_info, clockwise):

    # waypoint_xy = np.array([
    #     [wp.transform.location.x, wp.transform.location.y]
    #     for wp in map_waypoints
    # ])
    # kdtree = cKDTree(waypoint_xy)

    time_counter = 5
    while not os.path.exists(experiment_metrics_bag_filename):
        time.sleep(1)
        time_counter -= 1
        if time_counter <= 0:
            print(f"ERROR: {experiment_metrics_bag_filename} doesn't exist!")
            experiment_metrics['clockwise'] = bool(clockwise)
            return experiment_metrics

    try:
        bag_reader = bagreader(experiment_metrics_bag_filename)
    except Exception as e:
        print(f"ERROR reading bag {experiment_metrics_bag_filename}: {e}")
        experiment_metrics['clockwise'] = bool(clockwise)
        return experiment_metrics

    csv_files = []
    for topic in bag_reader.topics:
        data = bag_reader.message_by_topic(topic)
        csv_files.append(data)

    data_file = experiment_metrics_bag_filename.split('.bag')[0] + '/carla-ego_vehicle-odometry.csv'
    dataframe_pose = pd.read_csv(data_file)
    checkpoints = []
    for index, row in dataframe_pose.iterrows():
        checkpoints.append(row)

    if config.task == 'follow_lane_traffic':
        data_file = experiment_metrics_bag_filename.split('.bag')[0] + '/carla-npc_vehicle_1-odometry.csv'
        dataframe_pose = pd.read_csv(data_file)
        checkpoints_2 = []
        for index, row in dataframe_pose.iterrows():
            checkpoints_2.append(row)

    data_file = experiment_metrics_bag_filename.split('.bag')[0] + '/clock.csv'
    dataframe_clock = pd.read_csv(data_file)
    clock_points = []
    for index, row in dataframe_clock.iterrows():
        clock_points.append(row)
    start_clock = clock_points[0]
    seconds_start = start_clock['clock.secs']
    seconds_end = clock_points[len(clock_points) - 1]['clock.secs']

    collision_points = []
    if '/carla/ego_vehicle/collision' in bag_reader.topics:
        data_file = experiment_metrics_bag_filename.split('.bag')[0] + '/carla-ego_vehicle-collision.csv'
        dataframe_collision = pd.read_csv(data_file)
        for index, row in dataframe_collision.iterrows():
            collision_points.append(row)

    lane_invasion_points = []
    if '/carla/ego_vehicle/lane_invasion' in bag_reader.topics:
        data_file = experiment_metrics_bag_filename.split('.bag')[0] + '/carla-ego_vehicle-lane_invasion.csv'
        dataframe_lane_invasion = pd.read_csv(data_file, on_bad_lines='skip')
        for index, row in dataframe_lane_invasion.iterrows():
            lane_invasion_points.append(row)

    data_file = experiment_metrics_bag_filename.split('.bag')[0] + '/carla-ego_vehicle-speedometer.csv'
    dataframe_speedometer = pd.read_csv(data_file)
    speedometer_points = []
    for index, row in dataframe_speedometer.iterrows():
        speedometer_points.append(row)

    data_file = experiment_metrics_bag_filename.split('.bag')[0] + '/carla-ego_vehicle-vehicle_status.csv'
    dataframe_vehicle_status = pd.read_csv(data_file)
    vehicle_status_points = []
    brake_points = []
    checkpoints_steer = []
    for index, row in dataframe_vehicle_status.iterrows():
        vehicle_status_points.append(row)
        if row["control.brake"] > 0:
            action_applied = -row["control.brake"]
        else:
            action_applied = row["control.throttle"]
        brake_points.append(action_applied)
        checkpoints_steer.append(row["control.steer"])

    perception_points = []
    if '/carla/ego_vehicle/perception_status' in bag_reader.topics:
        data_file = experiment_metrics_bag_filename.split('.bag')[0] + '/carla-ego_vehicle-perception_status.csv'
        dataframe_perception = pd.read_csv(data_file)
        for index, row in dataframe_perception.iterrows():
            perception_points.append(row)

    perception_error_points = []
    if '/carla/ego_vehicle/perception_error' in bag_reader.topics:
        data_file = experiment_metrics_bag_filename.split('.bag')[0] + '/carla-ego_vehicle-perception_error.csv'
        dataframe_perception_error = pd.read_csv(data_file)
        for index, row in dataframe_perception_error.iterrows():
            perception_error_points.append(row)

    control_error_points = []
    if '/carla/ego_vehicle/control_error' in bag_reader.topics:
        data_file = experiment_metrics_bag_filename.split('.bag')[0] + '/carla-ego_vehicle-control_error.csv'
        dataframe_control_error = pd.read_csv(data_file)
        for index, row in dataframe_control_error.iterrows():
            control_error_points.append(row)

    if len(checkpoints) > 1:
        starting_point = checkpoints[0]
        starting_point = (starting_point['pose.pose.position.x'], -starting_point['pose.pose.position.y'])
        experiment_metrics['starting_point'] = starting_point
        experiment_metrics = get_distance_completed(experiment_metrics, checkpoints)
        experiment_metrics = get_average_speed(experiment_metrics, speedometer_points, checkpoints, waypoints_info, clockwise)
        experiment_metrics = get_suddenness_control_commands(experiment_metrics, vehicle_status_points)
        experiment_metrics, collisions_checkpoints = get_collisions(experiment_metrics, collision_points, dataframe_pose)
        experiment_metrics, lane_invasion_checkpoints = get_lane_invasions(experiment_metrics, lane_invasion_points, dataframe_pose)
        experiment_metrics['experiment_total_simulated_time'] = seconds_end - seconds_start
        if config.task == 'follow_lane_traffic':
            experiment_metrics = get_distance_other_vehicle(experiment_metrics, checkpoints, checkpoints_2)

        if 'bird_eye_view_images' in experiment_metrics:
            experiment_metrics['bird_eye_view_images_per_second'] = experiment_metrics['bird_eye_view_images'] / experiment_metrics['experiment_total_simulated_time']
            experiment_metrics['bird_eye_view_unique_images_per_second'] = experiment_metrics['bird_eye_view_unique_images'] / experiment_metrics['experiment_total_simulated_time']

        logger.info("getting position deviation and completed distance")

        experiment_metrics = get_position_deviation_and_effective_completed_distance(
            experiment_metrics, checkpoints, map_waypoints, experiment_metrics_filename,
            speedometer_points, collisions_checkpoints, lane_invasion_checkpoints,
            brake_points, checkpoints_steer, waypoints_info, clockwise, perception_points,
            perception_error_points, control_error_points)
        experiment_metrics['completed_laps'] = get_completed_laps(checkpoints, starting_point)
        # shutil.rmtree(experiment_metrics_bag_filename.split('.bag')[0])
        return experiment_metrics
    else:
        return {}

def get_completed_laps(checkpoints, starting_point):
    points_to_start_count = 50
    completed_laps = 0
    for x, checkpoint in enumerate(checkpoints):
        if points_to_start_count > 0:
            points_to_start_count -= 1
        else:
            point_1 = np.array([checkpoint['pose.pose.position.x'], checkpoint['pose.pose.position.y']])
            point_2 = np.array([starting_point[0], starting_point[1]])
            dist = (point_2 - point_1) ** 2
            dist = np.sum(dist, axis=0)
            dist = np.sqrt(dist)
            if dist < 0.5:
                completed_laps += 1
                points_to_start_count = 50
    
    return completed_laps

def get_distance_completed(experiment_metrics, checkpoints):
    end_point = checkpoints[len(checkpoints) - 1]
    experiment_metrics['completed_distance'] = circuit_distance_completed(checkpoints, end_point)
    return experiment_metrics


def get_average_speed(experiment_metrics, speedometer_points, checkpoints, waypoints_info, clockwise):
    """
    Assign speeds to the nearest waypoint and determine direction (right/left)
    """
    previous_speed = 0
    speedometer_points_sum = 0
    suddenness_distance_speeds = []
    speed_points = []

    speeds_by_waypoint = []
    waypoint_order = []

    # Pre-calculate checkpoint times and locations for fast lookup
    chk_times = np.array([c['Time'] for c in checkpoints])
    chk_x = np.array([c['pose.pose.position.x'] for c in checkpoints])
    chk_y = np.array([-c['pose.pose.position.y'] for c in checkpoints]) # FLIP ROS Y TO CARLA Y

    for i, point in enumerate(speedometer_points):
        speed_point = point.data * 3.6  # km/h
        speedometer_points_sum += speed_point
        suddenness_distance_speed = abs(speed_point - previous_speed)
        suddenness_distance_speeds.append(suddenness_distance_speed)
        previous_speed = speed_point
        speed_points.append(speed_point)

        # Find nearest checkpoint by time
        chk_idx = np.abs(chk_times - point['Time']).argmin()
        agent_location = (chk_x[chk_idx], chk_y[chk_idx])

        # Find closest waypoint (brute force)
        distances = [
            math.sqrt((wp['transform'].location.x - agent_location[0]) ** 2 +
                      (wp['transform'].location.y - agent_location[1]) ** 2)
            for wp in waypoints_info
        ]
        closest_idx = int(np.argmin(distances))
        speeds_by_waypoint.append(speed_point)
        waypoint_order.append(closest_idx)

    if len(speedometer_points) == 0:
        experiment_metrics['average_speed'] = 0
        experiment_metrics['suddenness_distance_speed'] = 0
        experiment_metrics['max_speed'] = 0
        experiment_metrics['min_speed'] = 0
        experiment_metrics['speeds'] = []
        experiment_metrics['speeds_by_waypoint'] = []
        experiment_metrics['waypoint_order'] = []
        experiment_metrics['waypoints_info_colors'] = [wp['color'] for wp in waypoints_info]
        experiment_metrics['clockwise'] = bool(clockwise)
        return experiment_metrics

    experiment_metrics['average_speed'] = speedometer_points_sum / len(speedometer_points)
    experiment_metrics['suddenness_distance_speed'] = sum(suddenness_distance_speeds) / len(suddenness_distance_speeds)
    experiment_metrics['max_speed'] = max(speed_points)
    experiment_metrics['min_speed'] = min(speed_points)
    experiment_metrics['speeds'] = speed_points
    experiment_metrics['speeds_by_waypoint'] = speeds_by_waypoint
    experiment_metrics['waypoint_order'] = waypoint_order
    experiment_metrics['waypoints_info_colors'] = [wp['color'] for wp in waypoints_info]
    experiment_metrics['clockwise'] = bool(clockwise)

    return experiment_metrics

def get_suddenness_control_commands(experiment_metrics, vehicle_status_points):
    previous_commanded_throttle = 0
    previous_commanded_steer = 0
    previous_commanded_brake = 0
    suddenness_distance_control_commands = []
    suddenness_distance_throttle = []
    suddenness_distance_steer = []
    suddenness_distance_brake_command = []

    for point in vehicle_status_points:
        throttle = point['control.throttle']
        steer = point['control.steer']
        brake_command = point['control.brake']

        a = np.array((throttle, steer, brake_command))
        b = np.array((previous_commanded_throttle, previous_commanded_steer, previous_commanded_brake))
        distance = np.linalg.norm(a - b)
        suddenness_distance_control_commands.append(distance)

        a = np.array((throttle))
        b = np.array((previous_commanded_throttle))
        distance_throttle = np.linalg.norm(a - b)
        suddenness_distance_throttle.append(distance_throttle)

        a = np.array((steer))
        b = np.array((previous_commanded_steer))
        distance_steer = np.linalg.norm(a - b)
        suddenness_distance_steer.append(distance_steer)

        a = np.array((brake_command))
        b = np.array((previous_commanded_brake))
        distance_brake_command = np.linalg.norm(a - b)
        suddenness_distance_brake_command.append(distance_brake_command)

        previous_commanded_throttle = throttle
        previous_commanded_steer = steer
        previous_commanded_brake = brake_command

    if len(vehicle_status_points) == 0:
        experiment_metrics['suddenness_distance_control_commands'] = 0
        experiment_metrics['suddenness_distance_throttle'] = 0
        experiment_metrics['suddenness_distance_steer'] = 0
        experiment_metrics['suddenness_distance_brake_command'] = 0
        return experiment_metrics

    experiment_metrics['suddenness_distance_control_commands'] = sum(suddenness_distance_control_commands) / len(suddenness_distance_control_commands)
    experiment_metrics['suddenness_distance_throttle'] = sum(suddenness_distance_throttle) / len(suddenness_distance_throttle)
    experiment_metrics['suddenness_distance_steer'] = sum(suddenness_distance_steer) / len(suddenness_distance_steer)
    experiment_metrics['suddenness_distance_brake_command'] = sum(suddenness_distance_brake_command) / len(suddenness_distance_brake_command)
    return experiment_metrics


def get_collisions(experiment_metrics, collision_points, df_checkpoints):
    collisions_checkpoints = []
    collisions_checkpoints_different = []
    collisions_actors_different = []
    previous_collisions_checkpoints_x, previous_collisions_checkpoints_y = 0, 0
    for point in collision_points:
        idx = (df_checkpoints['Time'] - point['Time']).abs().idxmin()
        collision_point = df_checkpoints.iloc[idx]
        collisions_checkpoints.append(collision_point)
        point_1 = np.array([collision_point['pose.pose.position.x'], collision_point['pose.pose.position.y']])
        point_2 = np.array([previous_collisions_checkpoints_x, previous_collisions_checkpoints_y])
        dist = (point_2 - point_1) ** 2
        dist = np.sum(dist, axis=0)
        dist = np.sqrt(dist)
        if dist > 1:
            collisions_checkpoints_different.append(collision_point)
            collisions_actors_different.append(point['other_actor_id'])
        previous_collisions_checkpoints_x, previous_collisions_checkpoints_y = collision_point['pose.pose.position.x'], collision_point['pose.pose.position.y']

    experiment_metrics['collisions'] = len(collisions_checkpoints_different)
    experiment_metrics['collision_actor_ids'] = collisions_actors_different
    experiment_metrics['collision_coordinates'] = [
        {"x": cp['pose.pose.position.x'], "y": -cp['pose.pose.position.y']}
        for cp in collisions_checkpoints_different
    ]
    return experiment_metrics, collisions_checkpoints

def get_lane_invasions(experiment_metrics, lane_invasion_points, df_checkpoints):
    lane_invasion_checkpoints = []
    lane_invasion_checkpoints_different = []
    previous_lane_invasion_checkpoints_x, previous_lane_invasion_checkpoints_y = 0, 0
    previous_time = 0
    for point in lane_invasion_points:
        idx = (df_checkpoints['Time'] - point['Time']).abs().idxmin()
        lane_invasion_point = df_checkpoints.iloc[idx]

        lane_invasion_checkpoints.append(lane_invasion_point)
        point_1 = np.array([lane_invasion_point['pose.pose.position.x'], lane_invasion_point['pose.pose.position.y']])
        point_2 = np.array([previous_lane_invasion_checkpoints_x, previous_lane_invasion_checkpoints_y])
        dist = (point_2 - point_1) ** 2
        dist = np.sum(dist, axis=0)
        dist = np.sqrt(dist)
        if dist > 1 and point['Time'] - previous_time > 0.5:
            lane_invasion_checkpoints_different.append(lane_invasion_point)
        previous_time = point['Time']
        previous_lane_invasion_checkpoints_x, previous_lane_invasion_checkpoints_y = lane_invasion_point['pose.pose.position.x'], lane_invasion_point['pose.pose.position.y']

    experiment_metrics['lane_invasions'] = len(lane_invasion_checkpoints_different)

    # Store the exact coordinates to replicate the scenarios later
    experiment_metrics['lane_invasion_coordinates'] = [
        {"x": cp['pose.pose.position.x'], "y": -cp['pose.pose.position.y']} 
        for cp in lane_invasion_checkpoints_different
    ]

    return experiment_metrics, lane_invasion_checkpoints


# def get_brake_points(experiment_metrics, brake_points, df_checkpoints):
#     brake_checkpoints = []
#     brake_checkpoints_different = []
#     previous_brake_checkpoints_x, previous_brake_checkpoints_y = 0, 0
#     previous_time = 0
#     for point in brake_points:
#         idx = (df_checkpoints['Time'] - point['Time']).abs().idxmin()
#         brake_point = df_checkpoints.iloc[idx]
#
#         brake_checkpoints.append(point)
#         point_1 = np.array([brake_point['pose.pose.position.x'], brake_point['pose.pose.position.y']])
#         point_2 = np.array([previous_brake_checkpoints_x, previous_brake_checkpoints_y])
#         dist = (point_2 - point_1) ** 2
#         dist = np.sum(dist, axis=0)
#         dist = np.sqrt(dist)
#         if dist > 1 and point['Time'] - previous_time > 0.5:
#             brake_checkpoints_different.append(brake_point)
#         previous_time = point['Time']
#         previous_brake_checkpoints_x, previous_brake_checkpoints_y = brake_point['pose.pose.position.x'], brake_point['pose.pose.position.y']
#
#     experiment_metrics['brakes'] = len(brake_checkpoints)
#     return experiment_metrics, brake_checkpoints


def find_closest_waypoints(checkpoints_array, map_waypoints_array, chunk_size=10000):
    N = len(checkpoints_array)
    M = len(map_waypoints_array)
    best_indices = np.zeros(N, dtype=np.int32)
    min_dists = np.full(N, np.inf)

    for start_idx in range(0, M, chunk_size):
        end_idx = min(start_idx + chunk_size, M)
        map_chunk = map_waypoints_array[start_idx:end_idx]  # (chunk_size, 3)

        # Compute distance matrix: (N, chunk_size)
        distances = np.linalg.norm(checkpoints_array[:, None, :] - map_chunk[None, :, :], axis=2)

        # Find where current distances are better
        closer = distances < min_dists[:, None]
        new_min_dists = distances.min(axis=1)
        new_indices = distances.argmin(axis=1) + start_idx

        update_mask = closer.any(axis=1)
        min_dists[update_mask] = new_min_dists[update_mask]
        best_indices[update_mask] = new_indices[update_mask]

    return best_indices


def get_position_deviation_and_effective_completed_distance(
        experiment_metrics, checkpoints, map_waypoints, experiment_metrics_filename,
        speedometer, collision_points, lane_invasion_checkpoints,
        brake_checkpoints, checkpoints_steer, waypoints_info, right, perception_points=None,
        perception_error_points=None, control_error_points=None):

    map_waypoints_tuples = []
    map_waypoints_tuples_x = []
    map_waypoints_tuples_y = []
    for waypoint in map_waypoints:
        # Standardize to raw CARLA coordinates for consistent distance calculation
        map_waypoints_tuples_x.append(waypoint.transform.location.x)
        map_waypoints_tuples_y.append(waypoint.transform.location.y)
        map_waypoints_tuples.append((waypoint.transform.location.x, waypoint.transform.location.y))

    checkpoints_tuples = []
    checkpoints_tuples_x = []
    checkpoints_tuples_y = []
    checkpoints_speeds = []
    checkpoints_perception = []
    checkpoints_perception_error = []
    checkpoints_control_error = []
    
    # Pre-calculate perception times and values for faster lookup
    if perception_points:
        p_times = np.array([p['Time'] for p in perception_points])
        p_values = np.array([p['data'] for p in perception_points])
    else:
        p_times = None

    if perception_error_points:
        pe_times = np.array([pe['Time'] for pe in perception_error_points])
        pe_values = np.array([pe['data'] for pe in perception_error_points])
    else:
        pe_times = None

    if control_error_points:
        ce_times = np.array([ce['Time'] for ce in control_error_points])
        ce_values = np.array([ce['data'] for ce in control_error_points])
    else:
        ce_times = None

    # Pre-calculate speedometer times and data for fast lookup
    if speedometer:
        s_times = np.array([s['Time'] for s in speedometer])
        s_values = np.array([s['data'] for s in speedometer])
    else:
        s_times = None

    for i, point in enumerate(checkpoints):
        # FLIP ROS Y TO CARLA Y (-point['pose.pose.position.y'])
        # speedometer lookup by time
        if s_times is not None:
            s_idx = np.abs(s_times - point['Time']).argmin()
            current_speed = s_values[s_idx] * 3.6
        else:
            current_speed = 0.0

        current_checkpoint = np.array([point['pose.pose.position.x'],
                                       -point['pose.pose.position.y'],
                                       current_speed])
        
        # Standardized to raw CARLA coordinates
        checkpoint_x = current_checkpoint[0]
        checkpoint_y = current_checkpoint[1]

        checkpoints_tuples_x.append(checkpoint_x)
        checkpoints_tuples_y.append(checkpoint_y)
        checkpoints_speeds.append(current_checkpoint[2])
        
        # Find nearest perception status
        if p_times is not None:
            idx = np.abs(p_times - point['Time']).argmin()
            checkpoints_perception.append(p_values[idx])
        else:
            checkpoints_perception.append(1.0) # Default to Green if no data

        # Find nearest perception error
        if pe_times is not None:
            idx = np.abs(pe_times - point['Time']).argmin()
            checkpoints_perception_error.append(pe_values[idx])
        else:
            checkpoints_perception_error.append(0.0)

        # Find nearest control error
        if ce_times is not None:
            idx = np.abs(ce_times - point['Time']).argmin()
            checkpoints_control_error.append(ce_values[idx])
        else:
            checkpoints_control_error.append(0.0)

        checkpoints_tuples.append((checkpoint_x, checkpoint_y, current_checkpoint[2]))

    logger.info("got checkpoints")

    # Correlation Analysis
    if pe_times is not None and ce_times is not None:
        try:
            pe_arr = np.array(checkpoints_perception_error)
            ce_arr = np.array(checkpoints_control_error)
            # Pearson Correlation
            if len(pe_arr) > 1 and np.std(pe_arr) > 0 and np.std(ce_arr) > 0:
                correlation = np.corrcoef(pe_arr, ce_arr)[0, 1]
                experiment_metrics['perception_control_correlation'] = float(correlation)
                logger.info(f"Perception-Control Correlation: {correlation:.4f}")
                create_perception_performance_correlation_plot(pe_arr, ce_arr, correlation, experiment_metrics_filename)
        except Exception as e:
            logger.error(f"Error calculating correlation: {e}")

    checkpoints_array = np.array(checkpoints_tuples)[:, :2]  # (N,2)
    map_waypoints_array = np.array(map_waypoints_tuples)     # (M,2)

    num_checkpoints = checkpoints_array.shape[0]
    num_waypoints = map_waypoints_array.shape[0]

    best_checkpoint_points = np.zeros_like(checkpoints_array)
    best_indices = np.zeros(num_checkpoints, dtype=int) # Store index of closest waypoint
    min_dists = np.full(num_checkpoints, np.inf)
    min_dists_with_sign = np.full(num_checkpoints, np.inf)  

    covered_checkpoints = []

    # Process in chunks for memory
    for start_idx in range(0, num_waypoints, 10000):
        end_idx = min(start_idx + 10000, num_waypoints)
        map_chunk = map_waypoints_array[start_idx:end_idx]

        distances_chunk = np.linalg.norm(
            checkpoints_array[:, np.newaxis, :] - map_chunk[np.newaxis, :, :], axis=2
        )

        is_closer = distances_chunk < min_dists[:, np.newaxis]
        
        for i in range(num_checkpoints):
            if is_closer[i].any():
                chunk_best_idx = distances_chunk[i].argmin()
                min_dists[i] = distances_chunk[i, chunk_best_idx]
                best_indices[i] = start_idx + chunk_best_idx
                best_checkpoint_points[i] = map_chunk[chunk_best_idx]

    # Compute signed deviation
    for i, (cx, cy) in enumerate(checkpoints_array):
        wx, wy = best_checkpoint_points[i]
        w_idx = best_indices[i]
        
        # Take next waypoint for direction (wrap-around if needed)
        # MUST use w_idx, not i!
        wx_next, wy_next = map_waypoints_array[(w_idx + 1) % num_waypoints]

        lane_vec = np.array([wx_next - wx, wy_next - wy])
        car_vec = np.array([cx - wx, cy - wy])

        # Cross product z-component
        cross = lane_vec[0]*car_vec[1] - lane_vec[1]*car_vec[0]
        sign = np.sign(cross)  # +1 = right, -1 = left

        min_dists_with_sign[i] = min_dists[i] * sign

    best_checkpoint_points_x = best_checkpoint_points[:, 0].tolist()
    best_checkpoint_points_y = best_checkpoint_points[:, 1].tolist()

    for i, dist in enumerate(min_dists):
        best_x, best_y = best_checkpoint_points[i, :2]
        if dist < 1:
            if not covered_checkpoints or (
                    covered_checkpoints[-1][0] != best_x or covered_checkpoints[-1][1] != best_y):
                covered_checkpoints.append((best_x, best_y))

    # --- LOGICAL LANE INVASION CALCULATION (Option 1) ---
    # Determine lane invasion events logically when vehicle center deviation (min_dists)
    # exceeds 1.20 meters (representing half lane width 1.75m minus half car width 0.9m + curve safety buffer of 0.35m).
    # This completely eliminates false positives caused by OpenDRIVE-to-visual mesh curves mismatches.
    logical_lane_invasion_checkpoints = []
    in_invasion_state = False
    
    for idx, dist in enumerate(min_dists):
        if abs(dist) > 1.20:
            if not in_invasion_state:
                in_invasion_state = True
                logical_lane_invasion_checkpoints.append(checkpoints[idx])
        else:
            in_invasion_state = False
            
    # Clear and update the in-place lane_invasion_checkpoints reference for visual map plotting
    lane_invasion_checkpoints.clear()
    lane_invasion_checkpoints.extend(logical_lane_invasion_checkpoints)
    
    # Overwrite the experiment metrics to reflect highly robust logical lane invasions
    experiment_metrics['lane_invasions'] = len(logical_lane_invasion_checkpoints)
    experiment_metrics['lane_invasion_coordinates'] = [
        {"x": cp['pose.pose.position.x'], "y": -cp['pose.pose.position.y']} 
        for cp in logical_lane_invasion_checkpoints
    ]

    experiment_metrics['effective_completed_distance'] = len(covered_checkpoints)*0.5
    experiment_metrics['position_deviation_mean'] = sum(min_dists) / len(min_dists) if len(min_dists) > 0 else 0
    experiment_metrics['position_deviation_max'] = max(min_dists) if len(min_dists) > 0 else 0
    experiment_metrics['position_deviation_total_err'] = sum(min_dists)

    dist_km = (experiment_metrics['effective_completed_distance']/1000)
    if dist_km > 0:
        experiment_metrics['position_deviation_mean_per_km'] = (
            experiment_metrics['position_deviation_mean'] / dist_km
        )
        experiment_metrics['collisions_per_km'] = (
            experiment_metrics['collisions'] / dist_km
            if experiment_metrics['collisions'] > 0 else 0
        )
        experiment_metrics['lane_invasions_per_km'] = (
            experiment_metrics['lane_invasions'] / dist_km
            if experiment_metrics['lane_invasions'] > 0 else 0
        )
        experiment_metrics['suddenness_distance_control_command_per_km'] = (
            experiment_metrics['suddenness_distance_control_commands'] / dist_km
        )
        experiment_metrics['suddenness_distance_throttle_per_km'] = (
            experiment_metrics['suddenness_distance_throttle'] / dist_km
        )
        experiment_metrics['suddenness_distance_steer_per_km'] = (
            experiment_metrics['suddenness_distance_steer'] / dist_km
        )
        experiment_metrics['suddenness_distance_brake_command_per_km'] = (
            experiment_metrics['suddenness_distance_brake_command'] / dist_km
        )
        experiment_metrics['suddenness_distance_speed_per_km'] = (
            experiment_metrics['suddenness_distance_speed'] / dist_km
        )
    else:
        experiment_metrics['position_deviation_mean_per_km'] = 0
        experiment_metrics['collisions_per_km'] = 0
        experiment_metrics['lane_invasions_per_km'] = 0
        experiment_metrics['suddenness_distance_control_command_per_km'] = 0
        experiment_metrics['suddenness_distance_throttle_per_km'] = 0
        experiment_metrics['suddenness_distance_steer_per_km'] = 0
        experiment_metrics['suddenness_distance_brake_command_per_km'] = 0
        experiment_metrics['suddenness_distance_speed_per_km'] = 0

    starting_point_map = (checkpoints_tuples_x[0], checkpoints_tuples_y[0])

    experiment_metrics['position_deviations'] = min_dists.tolist()
    experiment_metrics['position_deviations_with_sign'] = min_dists_with_sign.tolist()  # <-- NEW

    logger.info("creating maps")
    create_experiment_maps(
        experiment_metrics, experiment_metrics_filename,
        map_waypoints_tuples_x, map_waypoints_tuples_y,
        best_checkpoint_points_x, best_checkpoint_points_y,
        checkpoints_tuples_x, checkpoints_tuples_y,
        checkpoints_speeds, collision_points,
        lane_invasion_checkpoints, brake_checkpoints,
        min_dists, checkpoints_steer
    )
    logger.info("creating histograms")
    create_histograms_plot(experiment_metrics, experiment_metrics_filename, "signed deviation", min_dists_with_sign, x_around_0=True, x_axis=[-1.05, 1.05], x_bins=21)
    create_histograms_plot(experiment_metrics, experiment_metrics_filename, "deviation", min_dists)
    create_histograms_plot(experiment_metrics, experiment_metrics_filename, "speed", checkpoints_speeds)
    logger.info("creating speed line")
    create_speed_line_plot(
        experiment_metrics, experiment_metrics_filename,
        checkpoints_speeds, checkpoints, waypoints_info, right
    )
    return experiment_metrics

def create_histograms_plot(experiment_metrics,
                           experiment_metrics_filename,
                           metric_name,
                           checkpoints,
                           x_around_0=False,
                           x_axis=None,
                           x_bins=100):
    city = experiment_metrics['carla_map'].split('/')[-1]
    metricname = f"{metric_name}_histogram"
    fig, ax = plt.subplots(figsize=(10, 5))
    model_label = experiment_metrics.get('experiment_model') or "default"
    title = f"{metric_name} Histogram ({model_label} - {city})"
    ax.set_title(title)

    plot_tensorboard_perc_histogram.plot_histogram_from_metric_lists(
        ax,
        metricname,
        title,
        comp_1={'tag': model_label, 'metrics': checkpoints},
        # comp_2={'tag': '', 'metrics': {'speeds': []}},  # Empty placeholders
        # comp_3={'tag': '', 'metrics': {'speeds': []}},
        x_around_0=x_around_0,
        x_axis=x_axis,
        x_bins=x_bins
    )
    fig.tight_layout()
    filename = f"{experiment_metrics_filename}_{metricname}.png"
    fig.savefig(filename)
    plt.close()

def create_speed_line_plot(experiment_metrics,
                           experiment_metrics_filename,
                           checkpoints_speeds,
                           checkpoints,
                           waypoints_info,
                           right):
    """
        Assign speeds to the nearest waypoint and determine direction (right/left)
        """
    city = experiment_metrics['carla_map'].split('/')[-1]
    previous_speed = 0
    speedometer_points_sum = 0
    suddenness_distance_speeds = []
    speed_points = []

    speeds_by_waypoint = []
    waypoint_order = []

    for i, point in enumerate(checkpoints_speeds):
        speed_point = point  # km/h
        speedometer_points_sum += speed_point
        suddenness_distance_speed = abs(speed_point - previous_speed)
        suddenness_distance_speeds.append(suddenness_distance_speed)
        previous_speed = speed_point
        speed_points.append(speed_point)

        agent_location = (
            checkpoints[i]['pose.pose.position.x'],
            - checkpoints[i]['pose.pose.position.y']
        # Note that ros is publishing y in opposite sign than Carla transfomrs
        )

        # Find closest waypoint (brute force)
        distances = [
            math.sqrt((wp['transform'].location.x - agent_location[0]) ** 2 +
                      (wp['transform'].location.y - agent_location[1]) ** 2)
            for wp in waypoints_info
        ]
        closest_idx = int(np.argmin(distances))
        speeds_by_waypoint.append(speed_point)
        waypoint_order.append(closest_idx)

    waypoints_info_colors = [wp['color'] for wp in waypoints_info]
    waypoint_colors = [dict_to_color(color) for color in waypoints_info_colors]

    model_label = experiment_metrics.get('experiment_model') or "default"
    plot_sparse_line(
        y_values=speeds_by_waypoint,
        waypoint_order=waypoint_order,
        waypoint_colors=waypoint_colors,
        direction_right=right,
        title=f"speeds progress ({model_label} - {city})",
        x_label='position index',
        y_label='speeds',
        save_path=f"{experiment_metrics_filename}_lineplot.png"
    )

    return experiment_metrics

def create_experiment_maps(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y, best_checkpoint_points_x, best_checkpoint_points_y, checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, collision_points, lane_invasion_checkpoints, brake_checkpoints, min_dists, checkpoints_steer):
    difference_x = 0
    difference_y = 0
    starting_point_landmark = 0
    while difference_x < 1 and difference_y < 1 and starting_point_landmark < len(checkpoints_tuples_x)-1:
        difference_x = abs(checkpoints_tuples_x[starting_point_landmark] - checkpoints_tuples_x[0])
        difference_y = abs(checkpoints_tuples_y[starting_point_landmark] - checkpoints_tuples_y[0])
        if difference_x < 1 and difference_y < 1:
            starting_point_landmark += 1

    difference_x = 0
    difference_y = 0
    finish_point_landmark = len(checkpoints_tuples_x)-1
    while difference_x < 1 and difference_y < 1 and finish_point_landmark > 0:
        difference_x = abs(checkpoints_tuples_x[finish_point_landmark] - checkpoints_tuples_x[len(checkpoints_tuples_x)-1])
        difference_y = abs(checkpoints_tuples_y[finish_point_landmark] - checkpoints_tuples_y[len(checkpoints_tuples_x)-1])
        if difference_x < 1 and difference_y < 1:
            finish_point_landmark -= 1

    # create_brake_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y,
    #                  checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark,
    #                  finish_point_landmark, collision_points, brake_checkpoints)
    # create_rewards_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y,
    #                  checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark,
    #                  finish_point_landmark, collision_points, brake_checkpoints, min_dists, checkpoints_steer)
    # create_steer_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y,
    #                  checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark,
    #                  finish_point_landmark, collision_points, brake_checkpoints, min_dists, checkpoints_steer)
    # logger.info("creating dist map")
    # create_dist_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y,
    #                  checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark,
    #                  finish_point_landmark, collision_points, brake_checkpoints, min_dists, checkpoints_steer)
    # create_speed_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y,
    #                 checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark,
    #                 finish_point_landmark, collision_points, brake_checkpoints, min_dists, checkpoints_steer)
    
    logger.info("creating debugging map")
    create_debugging_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y, checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark, finish_point_landmark, None)
    
    if experiment_metrics.get('collisions', 0) > 0:
        logger.info("creating collisions map")
        create_collisions_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y, checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark, finish_point_landmark, collision_points)
    if experiment_metrics.get('lane_invasions', 0) > 0:
        logger.info("creating lane invasions map")
        create_lane_invasions_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y, checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark, finish_point_landmark, lane_invasion_checkpoints)


def convert_ros_checkpoint_to_carla_checkpoint(experiment_metrics, current_checkpoint):
    # Standardized to raw CARLA coordinates for consistent mapping
    # FLIP ROS Y TO CARLA Y
    checkpoint_x = current_checkpoint[0]
    checkpoint_y = -current_checkpoint[1]
    return checkpoint_x, checkpoint_y


def create_debugging_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y, checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark, finish_point_landmark, checkpoints_perception=None):
    fig = plt.figure(figsize=(30, 30))
    ax = fig.add_subplot()
    colors = ["#00FF00", "#FF0000", "#000000"]
    ax.scatter(map_waypoints_tuples_x, map_waypoints_tuples_y, s=10, c='b', marker="s", label='Map waypoints')
    
    if checkpoints_perception is not None:
        # Use Green for 1.0 (Correct) and Red for 0.0 (Flawed)
        c_mapped = ['#00FF00' if p > 0.5 else '#FF0000' for p in checkpoints_perception]
        plot = ax.scatter(checkpoints_tuples_x, checkpoints_tuples_y, s=10, c=c_mapped, marker="o", label='Experiment Trajectory (Green: Correct, Red: Flawed)')
    else:
        plot = ax.scatter(checkpoints_tuples_x, checkpoints_tuples_y, s=10, c=checkpoints_speeds, cmap='hot_r', marker="o",
                      label='Experiment waypoints', vmin=0,
                      vmax=(experiment_metrics['max_speed'] if experiment_metrics['max_speed'] > 30 else 30))
        fig.colorbar(plot, shrink=0.5)

    ax.scatter(checkpoints_tuples_x[0], checkpoints_tuples_y[0], s=200, marker="o", color=colors[0],
               label='Experiment starting point')
    ax.scatter(checkpoints_tuples_x[starting_point_landmark], checkpoints_tuples_y[starting_point_landmark], s=100,
               marker="o", color=colors[2])
    ax.scatter(checkpoints_tuples_x[len(checkpoints_tuples_x) - 1], checkpoints_tuples_y[len(checkpoints_tuples_x) - 1],
               s=200, marker="o", color=colors[1], label='Experiment finish point')
    ax.scatter(checkpoints_tuples_x[finish_point_landmark], checkpoints_tuples_y[finish_point_landmark], s=100,
               marker="o", color=colors[2])
    fig.colorbar(plot, shrink=0.5)
    plt.legend(bbox_to_anchor=(1.04, 1), loc='upper left', prop={'size': 20})

    # full_text = ''
    # for key, value in experiment_metrics.items():
    #     # print(key, value)
    #     full_text += ' * ' + str(key) + ' : ' + str(value) + '\n'
    # plt.figtext(0.1, 0.01, full_text, wrap=True, horizontalalignment='left', fontsize=PLOTS_FONTSIZE)

    plt.grid(True)
    # plt.subplots_adjust(bottom=0.4)
    plt.title(experiment_metrics.get('experiment_model', 'default'), fontsize=PLOTS_FONTSIZE)
    fig.savefig(experiment_metrics_filename + 'debug.png', dpi=fig.dpi)


def create_collisions_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y, checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark, finish_point_landmark, collision_points):
    collision_checkpoints_tuples_x = []
    collision_checkpoints_tuples_y = []
    for i, point in enumerate(collision_points):
        current_checkpoint = np.array([point['pose.pose.position.x'], point['pose.pose.position.y']])
        checkpoint_x, checkpoint_y = convert_ros_checkpoint_to_carla_checkpoint(experiment_metrics, current_checkpoint)
        collision_checkpoints_tuples_x.append(checkpoint_x)
        collision_checkpoints_tuples_y.append(checkpoint_y)


    fig = plt.figure(figsize=(30,30))
    ax = fig.add_subplot()
    colors=["#00FF00", "#FF0000", "#000000"]
    ax.scatter(map_waypoints_tuples_x, map_waypoints_tuples_y, s=10, c='b', marker="s", label='Map waypoints')
    plot = ax.scatter(checkpoints_tuples_x, checkpoints_tuples_y, s=10, c=checkpoints_speeds, cmap='hot_r', marker="o", label='Experiment waypoints', vmin=0, vmax=(experiment_metrics['max_speed'] if experiment_metrics['max_speed']>30 else 30))
    ax.scatter(checkpoints_tuples_x[0], checkpoints_tuples_y[0], s=200, marker="o", color=colors[0], label='Experiment starting point')
    ax.scatter(checkpoints_tuples_x[starting_point_landmark], checkpoints_tuples_y[starting_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(checkpoints_tuples_x[len(checkpoints_tuples_x)-1], checkpoints_tuples_y[len(checkpoints_tuples_x)-1], s=200, marker="o", color=colors[1], label='Experiment finish point')
    ax.scatter(checkpoints_tuples_x[finish_point_landmark], checkpoints_tuples_y[finish_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(collision_checkpoints_tuples_x, collision_checkpoints_tuples_y, s=200, marker="o", color='y', label='Collisions')

    fig.colorbar(plot, shrink=0.5)
    plt.legend(bbox_to_anchor=(1.04, 1), loc='upper left', prop={'size': 20})
    plt.grid(True)
    model_label = experiment_metrics.get('experiment_model') or "default"
    plt.title(model_label + ' Collisions', fontsize=PLOTS_FONTSIZE)
    fig.savefig(experiment_metrics_filename + '_collisions.png', dpi=fig.dpi)

def create_speed_map(experiment_metrics, experiment_metrics_filename,
                     map_waypoints_tuples_x, map_waypoints_tuples_y,
                     checkpoints_tuples_x, checkpoints_tuples_y,
                     checkpoints_speeds,
                     starting_point_landmark, finish_point_landmark):

    fig = plt.figure(figsize=(30, 30))
    ax = fig.add_subplot()
    colors = ["#00FF00", "#FF0000", "#000000"]

    # Plot base map waypoints
    ax.scatter(map_waypoints_tuples_x, map_waypoints_tuples_y,
               s=10, c='#ADD8E6', marker="s", label='Map waypoints')

    # Plot experiment waypoints colored by speed
    plot = ax.scatter(checkpoints_tuples_x, checkpoints_tuples_y,
                      s=10, c=checkpoints_speeds, cmap='cool', marker="o",
                      label='Experiment waypoints', vmin=0)

    # Mark key points
    ax.scatter(checkpoints_tuples_x[0], checkpoints_tuples_y[0],
               s=200, marker="o", color=colors[0], label='Experiment starting point')
    ax.scatter(checkpoints_tuples_x[starting_point_landmark],
               checkpoints_tuples_y[starting_point_landmark],
               s=100, marker="o", color=colors[2])
    ax.scatter(checkpoints_tuples_x[-1], checkpoints_tuples_y[-1],
               s=200, marker="o", color=colors[1], label='Experiment finish point')
    ax.scatter(checkpoints_tuples_x[finish_point_landmark],
               checkpoints_tuples_y[finish_point_landmark],
               s=100, marker="o", color=colors[2])

    # Colorbar and styling
    fig.colorbar(plot, shrink=0.5, label="Speed (m/s)")
    plt.legend(bbox_to_anchor=(1.04, 1), loc='upper left', prop={'size': 20})
    plt.grid(True)
    model_label = experiment_metrics.get('experiment_model') or "default"
    plt.title(model_label + ' Speeds', fontsize=PLOTS_FONTSIZE)

    # Save the figure
    fig.savefig(experiment_metrics_filename + '_speeds.png', dpi=fig.dpi)

def create_dist_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y, checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark, finish_point_landmark, lane_invasion_checkpoints, brake_checkpoints, min_dists, checkpoints_steer):
    brake_checkpoints_tuples_x = []
    brake_checkpoints_tuples_y = []

    x = len(checkpoints_tuples_y) - len(brake_checkpoints)

    if x > 0:
        checkpoints_tuples_x = checkpoints_tuples_x[:-x]
        checkpoints_tuples_y = checkpoints_tuples_y[:-x]
    elif x < 0:
        min_dists = min_dists[:-x]

    min_len = min(len(checkpoints_tuples_x), len(checkpoints_tuples_y), len(min_dists))
    checkpoints_tuples_x = checkpoints_tuples_x[:min_len]
    checkpoints_tuples_y = checkpoints_tuples_y[:min_len]
    min_dists = min_dists[:min_len]

    fig = plt.figure(figsize=(30,30))
    ax = fig.add_subplot()
    colors=["#00FF00", "#FF0000", "#000000"]
    ax.scatter(map_waypoints_tuples_x, map_waypoints_tuples_y, s=10, c='#ADD8E6', marker="s", label='Map waypoints')
    plot = ax.scatter(checkpoints_tuples_x, checkpoints_tuples_y, s=10, c=min_dists, cmap='hot_r', marker="o", label='Experiment waypoints', vmin=-0.2, vmax=0.2)
    ax.scatter(checkpoints_tuples_x[0], checkpoints_tuples_y[0], s=200, marker="o", color=colors[0], label='Experiment starting point')
    ax.scatter(checkpoints_tuples_x[starting_point_landmark], checkpoints_tuples_y[starting_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(checkpoints_tuples_x[len(checkpoints_tuples_x)-1], checkpoints_tuples_y[len(checkpoints_tuples_x)-1], s=200, marker="o", color=colors[1], label='Experiment finish point')
    ax.scatter(checkpoints_tuples_x[finish_point_landmark], checkpoints_tuples_y[finish_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(brake_checkpoints_tuples_x, brake_checkpoints_tuples_y, s=200, marker="o", color='y', label='Steer')

    fig.colorbar(plot, shrink=0.5)
    plt.legend(bbox_to_anchor=(1.04, 1), loc='upper left', prop={'size': 20})
    plt.grid(True)
    model_label = experiment_metrics.get('experiment_model') or "default"
    plt.title(model_label + ' Dists', fontsize=PLOTS_FONTSIZE)
    fig.savefig(experiment_metrics_filename + '_dists.png', dpi=fig.dpi)


def create_steer_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y, checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark, finish_point_landmark, lane_invasion_checkpoints, brake_checkpoints, min_dists, checkpoints_steer):
    brake_checkpoints_tuples_x = []
    brake_checkpoints_tuples_y = []

    x = len(checkpoints_tuples_y) - len(brake_checkpoints)

    if x > 0:
        checkpoints_tuples_x = checkpoints_tuples_x[:-x]
        checkpoints_tuples_y = checkpoints_tuples_y[:-x]
    elif x < 0:
        checkpoints_steer = checkpoints_steer[:-x]

    fig = plt.figure(figsize=(30,30))
    ax = fig.add_subplot()
    colors=["#00FF00", "#FF0000", "#000000"]
    ax.scatter(map_waypoints_tuples_x, map_waypoints_tuples_y, s=10, c='#ADD8E6', marker="s", label='Map waypoints')
    plot = ax.scatter(checkpoints_tuples_x, checkpoints_tuples_y, s=10, c=checkpoints_steer, cmap='hot_r', marker="o", label='Experiment waypoints', vmin=-0.2, vmax=0.2)
    ax.scatter(checkpoints_tuples_x[0], checkpoints_tuples_y[0], s=200, marker="o", color=colors[0], label='Experiment starting point')
    ax.scatter(checkpoints_tuples_x[starting_point_landmark], checkpoints_tuples_y[starting_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(checkpoints_tuples_x[len(checkpoints_tuples_x)-1], checkpoints_tuples_y[len(checkpoints_tuples_x)-1], s=200, marker="o", color=colors[1], label='Experiment finish point')
    ax.scatter(checkpoints_tuples_x[finish_point_landmark], checkpoints_tuples_y[finish_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(brake_checkpoints_tuples_x, brake_checkpoints_tuples_y, s=200, marker="o", color='y', label='Steer')

    fig.colorbar(plot, shrink=0.5)
    plt.legend(bbox_to_anchor=(1.04, 1), loc='upper left', prop={'size': 20})
    plt.grid(True)
    model_label = experiment_metrics.get('experiment_model') or "default"
    plt.title(model_label + ' Steer', fontsize=PLOTS_FONTSIZE)
    fig.savefig(experiment_metrics_filename + '_steer.png', dpi=fig.dpi)

def create_rewards_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y, checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark, finish_point_landmark, lane_invasion_checkpoints, brake_checkpoints, min_dists, checkpoints_steer):
    brake_checkpoints_tuples_x = []
    brake_checkpoints_tuples_y = []

    x = len(checkpoints_tuples_y) - len(brake_checkpoints)

    if x > 0:
        checkpoints_tuples_x = checkpoints_tuples_x[:-x]
        checkpoints_tuples_y = checkpoints_tuples_y[:-x]
    elif x < 0:
        checkpoints_speeds = checkpoints_speeds[:-x]
        min_dists = min_dists[:-x]
        checkpoints_steer = checkpoints_steer[:-x]

    d_rewards = np.power(1 - min_dists, 1)  # Element-wise power operation

    checkpoints_speeds = np.array(checkpoints_speeds)  # Ensure this is a NumPy array
    d_rewards = np.array(d_rewards)  # Ensure d_rewards is a NumPy array
    checkpoints_steer = np.array(checkpoints_steer)

    # Calculate rewards
    rewards = np.log(checkpoints_speeds) * np.power(d_rewards, (checkpoints_speeds / 5) + 1)
    # rewards -= 5 * checkpoints_steer

    fig = plt.figure(figsize=(30,30))
    ax = fig.add_subplot()
    colors=["#00FF00", "#FF0000", "#000000"]
    ax.scatter(map_waypoints_tuples_x, map_waypoints_tuples_y, s=10, c='#ADD8E6', marker="s", label='Map waypoints')
    plot = ax.scatter(checkpoints_tuples_x, checkpoints_tuples_y, s=10, c=rewards, cmap='hot_r', marker="o", label='Experiment waypoints', vmin=0, vmax=3)
    ax.scatter(checkpoints_tuples_x[0], checkpoints_tuples_y[0], s=200, marker="o", color=colors[0], label='Experiment starting point')
    ax.scatter(checkpoints_tuples_x[starting_point_landmark], checkpoints_tuples_y[starting_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(checkpoints_tuples_x[len(checkpoints_tuples_x)-1], checkpoints_tuples_y[len(checkpoints_tuples_x)-1], s=200, marker="o", color=colors[1], label='Experiment finish point')
    ax.scatter(checkpoints_tuples_x[finish_point_landmark], checkpoints_tuples_y[finish_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(brake_checkpoints_tuples_x, brake_checkpoints_tuples_y, s=200, marker="o", color='y', label='Rewards')

    fig.colorbar(plot, shrink=0.5)
    plt.legend(bbox_to_anchor=(1.04, 1), loc='upper left', prop={'size': 20})
    plt.grid(True)
    model_label = experiment_metrics.get('experiment_model') or "default"
    plt.title(model_label + ' Rewards', fontsize=PLOTS_FONTSIZE)
    fig.savefig(experiment_metrics_filename + '_rewards.png', dpi=fig.dpi)

def create_brake_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y, checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark, finish_point_landmark, lane_invasion_checkpoints, brake_checkpoints):
    brake_checkpoints_tuples_x = []
    brake_checkpoints_tuples_y = []

    x = len(checkpoints_tuples_y) - len(brake_checkpoints)

    if x > 0:
        checkpoints_tuples_x = checkpoints_tuples_x[:-x]
        checkpoints_tuples_y = checkpoints_tuples_y[:-x]
    elif x < 0:
        brake_checkpoints = brake_checkpoints[:-x]


    fig = plt.figure(figsize=(30,30))
    ax = fig.add_subplot()
    colors=["#00FF00", "#FF0000", "#000000"]
    ax.scatter(map_waypoints_tuples_x, map_waypoints_tuples_y, s=10, c='#ADD8E6', marker="s", label='Map waypoints')
    plot = ax.scatter(checkpoints_tuples_x, checkpoints_tuples_y, s=10, c=brake_checkpoints, cmap='hot_r', marker="o", label='Experiment waypoints', vmin=-1, vmax=1)
    ax.scatter(checkpoints_tuples_x[0], checkpoints_tuples_y[0], s=200, marker="o", color=colors[0], label='Experiment starting point')
    ax.scatter(checkpoints_tuples_x[starting_point_landmark], checkpoints_tuples_y[starting_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(checkpoints_tuples_x[len(checkpoints_tuples_x)-1], checkpoints_tuples_y[len(checkpoints_tuples_x)-1], s=200, marker="o", color=colors[1], label='Experiment finish point')
    ax.scatter(checkpoints_tuples_x[finish_point_landmark], checkpoints_tuples_y[finish_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(brake_checkpoints_tuples_x, brake_checkpoints_tuples_y, s=200, marker="o", color='y', label='action')

    fig.colorbar(plot, shrink=0.5)
    plt.legend(bbox_to_anchor=(1.04, 1), loc='upper left', prop={'size': 20})
    plt.grid(True)
    model_label = experiment_metrics.get('experiment_model') or "default"
    plt.title(model_label + ' Action', fontsize=PLOTS_FONTSIZE)
    fig.savefig(experiment_metrics_filename + '_speed_action.png', dpi=fig.dpi)

def create_lane_invasions_map(experiment_metrics, experiment_metrics_filename, map_waypoints_tuples_x, map_waypoints_tuples_y, checkpoints_tuples_x, checkpoints_tuples_y, checkpoints_speeds, starting_point_landmark, finish_point_landmark, lane_invasion_checkpoints):
    lane_invasion_checkpoints_tuples_x = []
    lane_invasion_checkpoints_tuples_y = []
    for i, point in enumerate(lane_invasion_checkpoints):
        current_checkpoint = np.array([point['pose.pose.position.x'], point['pose.pose.position.y']])
        checkpoint_x, checkpoint_y = convert_ros_checkpoint_to_carla_checkpoint(experiment_metrics, current_checkpoint)
        lane_invasion_checkpoints_tuples_x.append(checkpoint_x)
        lane_invasion_checkpoints_tuples_y.append(checkpoint_y)


    fig = plt.figure(figsize=(30,30))
    ax = fig.add_subplot()
    colors=["#00FF00", "#FF0000", "#000000"]
    ax.scatter(map_waypoints_tuples_x, map_waypoints_tuples_y, s=10, c='b', marker="s", label='Map waypoints')
    plot = ax.scatter(checkpoints_tuples_x, checkpoints_tuples_y, s=10, c=checkpoints_speeds, cmap='hot_r', marker="o", label='Experiment waypoints', vmin=0, vmax=(experiment_metrics['max_speed'] if experiment_metrics['max_speed']>30 else 30))
    ax.scatter(checkpoints_tuples_x[0], checkpoints_tuples_y[0], s=200, marker="o", color=colors[0], label='Experiment starting point')
    ax.scatter(checkpoints_tuples_x[starting_point_landmark], checkpoints_tuples_y[starting_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(checkpoints_tuples_x[len(checkpoints_tuples_x)-1], checkpoints_tuples_y[len(checkpoints_tuples_x)-1], s=200, marker="o", color=colors[1], label='Experiment finish point')
    ax.scatter(checkpoints_tuples_x[finish_point_landmark], checkpoints_tuples_y[finish_point_landmark], s=100, marker="o", color=colors[2])
    ax.scatter(lane_invasion_checkpoints_tuples_x, lane_invasion_checkpoints_tuples_y, s=200, marker="o", color='y', label='Lane invasions')

    fig.colorbar(plot, shrink=0.5)
    plt.legend(bbox_to_anchor=(1.04, 1), loc='upper left', prop={'size': 20})
    plt.grid(True)
    model_label = experiment_metrics.get('experiment_model') or "default"
    plt.title(model_label + ' Lane invasions', fontsize=PLOTS_FONTSIZE)
    fig.savefig(experiment_metrics_filename + '_lane_invasion.png', dpi=fig.dpi)


def create_map_legend(fig, all_maps, maps_colors):
    color_handles = [
        plt.Line2D([0], [0], color=maps_colors.get(m, 'gray'), lw=8, label=m) for m in all_maps
    ]
    fig.legend(
        handles=color_handles,
        fontsize=PLOTS_FONTSIZE,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.02),
        ncol=len(all_maps)
    )

    # Add a new legend on the left
    # balance_info = [
    #     "1. Clockwise and anticlockwise balance",
    #     "2. Multiple initial locations",
    #     "3. Multiple cities",
    #     "4. Initial speeds balance",
    #     "5. Initial locations balance"
    # ]
    # balance_text = "\n".join(balance_info)
    # fig.text(0.01, 0.5, balance_text, fontsize=PLOTS_FONTSIZE, transform=fig.transFigure, va='center', ha='left')


def get_tensorboard_comparisons(experiments_starting_time, base_dir='./logs/Tensorboard'):
    comparisons = []

    # DDPG, SAC, PPO subdirs
    for algo in ['ddpg', 'sac', 'ppo', 'td3']:
        algo_path = os.path.join(base_dir, algo)
        if not os.path.exists(algo_path):
            continue

        valid_log_dirs = []

        # Walk only one level deep
        for item in os.listdir(algo_path):
            full_path = os.path.join(algo_path, item)

            # Check if it's a valid timestamped directory
            if os.path.isdir(full_path) and re.match(r'^\d{8}-\d{6}$', item):
                # Check modification time
                if os.stat(full_path).st_mtime > experiments_starting_time:
                    # Calculate total directory size
                    total_size = 0
                    for dirpath, dirnames, filenames in os.walk(full_path):
                        for f in filenames:
                            try:
                                fp = os.path.join(dirpath, f)
                                total_size += os.path.getsize(fp)
                            except FileNotFoundError:
                                continue

                    # Filter: skip folders smaller than 500 bytes
                    if total_size >= 500:
                        valid_log_dirs.append(os.path.abspath(full_path))
                    else:
                        print(f"Skipping small folder: {full_path} ({total_size} bytes)")

        if valid_log_dirs:
            comparisons.append({
                'log_dir': sorted(valid_log_dirs),
                'tag': algo.upper()
            })

    return comparisons

def get_aggregated_experiments_list(experiments_starting_time, path='./'):
    current_experiment_folders = []
    root = path
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath == root:
            # only process immediate children of root
            for d in dirnames:
                folder_path = os.path.join(root, d)
                folder_name = d
                if os.listdir(folder_path) \
                        and experiments_starting_time < os.stat(folder_path).st_mtime \
                        and re.match(r"^202\d+.*\.launch$", folder_name):
                    current_experiment_folders.append((folder_path, [], os.listdir(folder_path)))
            break  # stop walking deeper

    current_experiment_folders.sort()

    dataframes = []
    for folder in current_experiment_folders:
        try:
            # Match the main metrics JSON or reprocessed version
            # Naming convention: YYYYMMDD-HHMMSS.json or YYYYMMDD-HHMMSS_reprocessed.json
            r = re.compile(r"^\d{8}-\d{6}(_reprocessed)?\.json$")
            json_list = sorted(list(filter(r.match, folder[2])), reverse=True) # Prioritize _reprocessed

            if not json_list:
                print(f"No json file found in {folder[0]}")
                continue
            json_path = os.path.join(folder[0], json_list[0])
            df = pd.read_json(json_path, orient='index').T
            if 'experiment_model' not in df.columns or df['experiment_model'].isnull().values.any():
                print(f"Corrupted data: 'experiment_model' is missing or NaN in {json_path}")
            df['source_file'] = json_path
            dataframes.append(df)
        except Exception as e:
            print(f"Broken experiment: {folder[0]} - {e}")
            # traceback.print_exc()
            # shutil.rmtree(folder[0])

    if not dataframes:
        return pd.DataFrame()

    result = pd.concat(dataframes, ignore_index=True)
    if 'experiment_model' in result.columns and not result['experiment_model'].empty:
        result.index = result['experiment_model'].values.tolist()
    else:
        result.index = ['default'] * len(result)
        
    # if 'collisions' in result.columns:
    #     collision_mask = result['collisions'] > 0
    #     columns_to_clear = [
    #         'position_deviation_mean', 'position_deviation_max', 'effective_completed_distance', 
    #         'suddenness_distance_control_commands', 'suddenness_distance_throttle', 
    #         'suddenness_distance_steer', 'suddenness_distance_brake_command',
    #         'suddenness_distance_control_command_per_km', 'suddenness_distance_throttle_per_km',
    #         'suddenness_distance_steer_per_km', 'suddenness_distance_brake_command_per_km',
    #         'completed_distance', 'average_speed', 'position_deviation_mean_per_km',
    #         'suddenness_distance_speed', 'suddenness_distance_speed_per_km'
    #     ]
    #     for col in columns_to_clear:
    #         if col in result.columns:
    #             result.loc[collision_mask, col] = float("nan")

    return result

def get_maps_colors():
    from collections import defaultdict
    maps_colors = defaultdict(lambda: 'gray', {
        'Carla/Maps/Town01': 'red',
        'Carla/Maps/Town01_Opt': 'red',
        'Town01': 'red',
        'Carla/Maps/Town02': 'green',
        'Town02': 'green',
        'Carla/Maps/Town02_Opt': 'green',
        'Carla/Maps/Town03': 'blue',
        'Town03': 'blue',
        'Carla/Maps/Town04': 'purple',
        'Town04': 'purple',
        'Carla/Maps/Town05': 'orange',
        'Town05': 'orange',
        'Carla/Maps/Town06': 'pink',
        'Town06': 'pink',
        'Carla/Maps/Town07': 'brown',
        'Town07': 'brown',
        'Carla/Maps/Town10HD': 'yellow',
        'Town10HD': 'yellow',
        'default': 'gray'
    })
    return maps_colors



def get_all_experiments_aggregated_metrics(result, experiments_starting_time_str, experiments_metrics_and_titles):
    maps_colors = get_maps_colors()
    models = result['experiment_model'].unique() if 'experiment_model' in result else ['default']
    all_maps = result['carla_map'].unique() if 'carla_map' in result else ['default']

    for experiment_metric_and_title in experiments_metrics_and_titles:
        metric_name = experiment_metric_and_title['metric']
        if 'histogram_' in metric_name or 'line_' in metric_name or 'cdf_' in metric_name:
            continue

        fig, axes = plt.subplots(1, len(models), figsize=(40, 10), sharey=True)
        if len(models) == 1:
            axes = [axes]  # ensure iterable

        for ax, model in zip(axes, models):
            if 'experiment_model' in result:
                model_data = result[result['experiment_model'] == model]
            else:
                model_data = result
                
            if metric_name not in model_data.columns:
                print(f"Skipping metric {metric_name} as it is missing from the data.")
                continue
                
            bar_values = model_data[metric_name]
            maps = model_data['carla_map'] if 'carla_map' in model_data else ['default'] * len(bar_values)

            for i, (height, map_name) in enumerate(zip(bar_values, maps)):
                ax.bar(
                    i,
                    height,
                    color=maps_colors.get(map_name, 'gray'),
                    linewidth=0
                )

            ax.set_title(model, fontsize=PLOTS_FONTSIZE)
            ax.set_xticks([])
            if 'label' in model_data.columns:
                labels = [str(label) if label is not None else ('c' if clockwise else 'ac') 
                          for label, clockwise in zip(model_data['label'], model_data['clockwise'])]
            elif 'clockwise' in model_data.columns:
                labels = ['c' if clockwise else 'ac' for clockwise in model_data['clockwise']]  # list of 'r' or 'l' for each bar
            else:
                labels = ['ac'] * len(model_data)
            ax.set_xticks(range(len(labels)))  # numeric positions
            ax.set_xticklabels(labels, rotation=0, ha='right')
            ax.tick_params(axis='y', labelsize=40)
            ax.tick_params(axis='x', labelsize=25, rotation=50)

        # Add figure title
        fig.suptitle(experiment_metric_and_title['title'], fontsize=PLOTS_FONTSIZE, y=1.02)

        # Adjust layout to make space for the legend below the subplots
        fig.tight_layout(rect=[0, 0.05, 1, 0.95])

        # Add global legend below the subplots
        create_map_legend(fig, all_maps, maps_colors)

        plt.savefig(f"{experiments_starting_time_str}/{metric_name}.png", bbox_inches='tight')
        plt.close()

def plot_sparse_lines(models_data,
                     direction_right,
                     title,
                     x_label,
                     y_label,
                     save_path,
                     max_gap=50):
    """
    Plot multiple models' sparse lines on the same figure.

    models_data: list of dicts, each with:
        {
            "model_name": str,
            "y_values": list or np.array,
            "waypoint_order": list of ints,
            "waypoint_colors": list of carla.Color
        }
    direction_right: bool
    max_gap: maximum allowed jump between consecutive waypoints before breaking the line
    """
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True)

    # pick distinct colors for each model
    colors = plt.cm.get_cmap("tab10", len(models_data))

    for idx, model in enumerate(models_data):
        model_name = model["model_name"]
        y_values = model["y_values"]
        waypoint_order = model["waypoint_order"]
        std_values = model["std_values"]  # <-- available now
        color = colors(idx)  # consistent color picked from the colormap

        if not waypoint_order or len(waypoint_order) == 0:
            print(f"Warning: waypoint_order is empty for model {model_name}. Skipping line plotting.")
            continue

        # --- Break line into segments when gap is too large ---
        segments_x = []
        segments_y = []
        current_x = [waypoint_order[0]]
        current_y = [y_values[0]]

        for prev_wp, prev_y, wp, y in zip(
            waypoint_order[:-1], y_values[:-1],
            waypoint_order[1:], y_values[1:]
        ):
            if abs(wp - prev_wp) <= max_gap:  # "consecutive enough"
                current_x.append(wp)
                current_y.append(y)
            else:
                # Save current segment and start new one
                segments_x.append(current_x)
                segments_y.append(current_y)
                current_x = [wp]
                current_y = [y]
        # Add last segment
        segments_x.append(current_x)
        segments_y.append(current_y)

        # Plot each segment as a separate line
        for seg_x, seg_y in zip(segments_x, segments_y):
            ax.plot(seg_x, seg_y,
                    linewidth=1.5,
                    color=colors(idx),
                    label=model_name if seg_x == segments_x[0] else "")
            # Fill between with the same segment x-values
            seg_y = np.array(seg_y)
            seg_std = np.array(std_values[:len(seg_y)])  # align std_values with this segment
            ax.fill_between(
                seg_x,
                seg_y - seg_std,
                seg_y + seg_std,
                color=color,
                alpha=0.2
            )

        # --- Sector strip above plot (one for all models) ---
        # Find model with longest waypoint_order
        longest_model = max(models_data, key=lambda m: len(m["waypoint_order"]))
        waypoint_order = longest_model["waypoint_order"]
        waypoint_colors = longest_model["waypoint_colors"]

        total = max(waypoint_order) + 1 if waypoint_order else 0
        rgb_array = np.zeros((1, total, 3), dtype=np.float32)

        for i in range(total):
            if i < len(waypoint_colors):
                c = waypoint_colors[i]
            else:
                c = carla.Color(128, 128, 128)  # fallback gray
            rgb_array[0, i] = [c.r / 255.0, c.g / 255.0, c.b / 255.0]

        # Single band
        ax_activity = ax.inset_axes([0.0, 1.01, 1.0, 0.05])
        ax_activity.imshow(rgb_array, aspect="auto", extent=[0, total, 0, 1])
        ax_activity.set_xticks([])
        ax_activity.set_yticks([])
        ax_activity.set_xlim(ax.get_xlim())

    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close()


def plot_sparse_line(y_values, waypoint_order, direction_right, waypoint_colors, title, x_label, y_label, save_path, max_gap=50):
    """
    y_values: list of speeds in order (duplicates allowed)
    waypoint_order: list of waypoint indices in the same order as y_values
    max_gap: maximum allowed jump between consecutive waypoints before breaking the line
    """
    if not waypoint_order or not y_values:
        return

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True)

    total_map_waypoints = len(waypoint_colors)

    # --- Break line into segments when gap is too large ---
    segments_x = []
    segments_y = []
    current_x = [waypoint_order[0]]
    current_y = [y_values[0]]

    for i in range(1, len(waypoint_order)):
        prev_wp = waypoint_order[i-1]
        wp = waypoint_order[i]
        val = y_values[i]
        
        # Calculate shortest gap accounting for circular wrap-around
        gap = abs(wp - prev_wp)
        if total_map_waypoints > 0:
            gap = min(gap, abs(wp - prev_wp + total_map_waypoints), abs(wp - prev_wp - total_map_waypoints))

        if gap <= max_gap:
            current_x.append(wp)
            current_y.append(val)
        else:
            # Save current segment and start new one
            segments_x.append(current_x)
            segments_y.append(current_y)
            current_x = [wp]
            current_y = [val]
            
    # Add last segment
    segments_x.append(current_x)
    segments_y.append(current_y)

    # Plot each segment as a separate line
    for seg_x, seg_y in zip(segments_x, segments_y):
        ax.plot(seg_x, seg_y, linewidth=1.5, color="blue")

    # Start and End markers (temporally first and last points)
    # We plot them at their respective waypoint indices
    ax.scatter(waypoint_order[0], y_values[0],
               color="green", s=100, label="Experiment Start", zorder=5, marker='o', edgecolors='black')
    ax.scatter(waypoint_order[-1], y_values[-1],
               color="red", s=100, label="Experiment End", zorder=5, marker='X', edgecolors='black')

    # --- Sector strip above plot ---
    ax_activity = ax.inset_axes([0.0, 1.01, 1.0, 0.05])  # strip above plot
    total = total_map_waypoints if total_map_waypoints > 0 else (max(waypoint_order) + 1)
    rgb_array = np.zeros((1, total, 3), dtype=np.float32)

    for i in range(total):
        if i < len(waypoint_colors):
            c = waypoint_colors[i]
        else:
            c = carla.Color(128, 128, 128)  # fallback gray
        rgb_array[0, i] = [c.r / 255.0, c.g / 255.0, c.b / 255.0]

    ax_activity.imshow(rgb_array, aspect="auto", extent=[0, total, 0, 1])
    ax_activity.set_xticks([])
    ax_activity.set_yticks([])
    ax_activity.set_xlim(ax.get_xlim())

    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close()

def dict_to_color(data: dict) -> carla.Color:
    return carla.Color(r=data['r'], g=data['g'], b=data['b'])

def get_per_model_aggregated_metrics(result, experiments_starting_time_str, experiments_metrics_and_titles):
    maps_colors = get_maps_colors()
    if 'experiment_model' in result:
        unique_experiment_models = result['experiment_model'].unique()
        # Ensure they are strings and replace None with 'default'
        unique_experiment_models = [str(m) if m is not None else 'default' for m in unique_experiment_models]
    else:
        unique_experiment_models = ['default']

    for unique_experiment_model in unique_experiment_models:
        if 'experiment_model' in result:
            unique_model_experiments = result.loc[result['experiment_model'].eq(unique_experiment_model)]
        else:
            unique_model_experiments = result
        
        colors = [maps_colors[i] if i in maps_colors else 'blue' for i in unique_model_experiments.get('carla_map', ['default']*len(unique_model_experiments))]

        for experiment_metric_and_title in experiments_metrics_and_titles:
            metric = experiment_metric_and_title['metric']

            if metric.startswith('line_') or 'histogram_' in metric or 'cdf_' in metric:
                # Plot per model-town line plot
                # for idx, row in unique_model_experiments.iterrows():
                #     city = row['carla_map'].split('/')[-1]
                #     metricname = metric.replace('line_', '')
                #     y_values = row[metricname]
                #
                #     if not isinstance(y_values, (list, np.ndarray)):
                #         continue
                #     waypoint_colors = [dict_to_color(color) for color in row['waypoints_info_colors']]
                #     plot_sparse_line(
                #         y_values=row[metricname],
                #         waypoint_order=row['waypoint_order'],
                #         waypoint_colors=waypoint_colors,
                #         direction_right= row['clockwise'],
                #         title=f"{experiment_metric_and_title['title']} Progress ({unique_experiment_model} - {city})",
                #         x_label=experiment_metric_and_title.get('x_axis_label', 'Index'),
                #         y_label=experiment_metric_and_title.get('y_axis_label', metricname),
                #         save_path=f"{experiments_starting_time_str}/{unique_experiment_model}_{city}_{metricname}_lineplot.png"
                #     )
                continue
            else:
                # Normal barplot
                fig = plt.figure(figsize=(40, 10))
                try:
                    ax = unique_model_experiments[metric].plot.bar(color=colors)
                except KeyError:
                    print(f"Skipping metric {metric} as it is missing from the data.")
                    continue
                except TypeError:
                    print(f"Error plotting metric: {metric} for model: {unique_experiment_model}")
                    print("Data:")
                    print(unique_model_experiments[metric])
                    if 'source_file' in unique_model_experiments.columns:
                        print("Source files for this model:")
                        print(unique_model_experiments['source_file'].unique())
                    plt.close(fig)
                    continue

                # Title and labels with bigger font
                plt.title(
                    experiment_metric_and_title['title'] + ' with ' + unique_experiment_model,
                    fontsize=PLOTS_FONTSIZE
                )
                ax.set_xlabel(ax.get_xlabel(), fontsize=PLOTS_FONTSIZE)
                ax.set_ylabel(ax.get_ylabel(), fontsize=PLOTS_FONTSIZE)

                # Ticks
                plt.xticks(rotation=90, fontsize=PLOTS_FONTSIZE)
                plt.yticks(fontsize=PLOTS_FONTSIZE)

                # Legend
                create_map_legend(fig, unique_model_experiments['carla_map'].unique(), maps_colors)
                fig.tight_layout(rect=[0, 0, 0.85, 1])  # leave space on the right
                filename = f"{experiments_starting_time_str}/{unique_experiment_model}_{metric}.png"
                plt.savefig(filename)
                plt.close()
    # Stack all runs (list of lists) into array shape (n_runs, n_waypoints)


from collections import defaultdict
import numpy as np

def get_all_experiments_aggregated_metrics_boxplot(result, experiments_starting_time_str, experiments_metrics_and_titles):
    try:
        maps_colors = get_maps_colors()
        
        if 'experiment_model' in result:
            unique_models = [str(m) if m is not None else 'default' for m in result['experiment_model'].unique()]
        else:
            unique_models = ['default']
            
        model_colors = {model: color for model, color in zip(unique_models,
                                                             ['blue', 'green', 'red', 'cyan', 'magenta', 'yellow', 'black', 'white'])}

        for experiment_metric_and_title in experiments_metrics_and_titles:
            print(f"plotting {experiment_metric_and_title['metric']} boxplot")

            fig, ax = plt.subplots(figsize=(40, 10))
            dataframes = []
            max_value = 0

            if 'line_' in experiment_metric_and_title['metric']:
                metricname = experiment_metric_and_title['metric'].replace('line_', '')

                if 'experiment_model' in result:
                    models = [str(m) if m is not None else 'default' for m in result['experiment_model'].unique()]
                else:
                    models = ['default']
                
                maps = result['carla_map'].unique() if 'carla_map' in result else ['default']
                
                for model_name in models:
                    for carla_map in maps:
                        # Safely get possible clockwise values
                        cw_values = result['clockwise'].unique() if 'clockwise' in result.columns else [True]
                        
                        for clockwise in cw_values:
                            carla_map_name = carla_map.split('/')[-1] if isinstance(carla_map, str) else str(carla_map)

                            # Safely get Series for carla_map and clockwise
                            res_map = result['carla_map'] if 'carla_map' in result.columns else pd.Series(['default'] * len(result), index=result.index)
                            res_cw = result['clockwise'] if 'clockwise' in result.columns else pd.Series([True] * len(result), index=result.index)

                            # Filter rows belonging to this model + map + clockwise
                            if 'experiment_model' in result.columns:
                                filtered = result.loc[
                                    (result['experiment_model'] == model_name) &
                                    (res_map == carla_map) &
                                    (res_cw == clockwise)
                                    ]
                            else:
                                filtered = result.loc[
                                    (res_map == carla_map) &
                                    (res_cw == clockwise)
                                    ]

                            if filtered.empty:
                                continue

                            # Each waypoint_id → list of speeds across runs
                            speeds_by_wp = defaultdict(list)

                            for _, row in filtered.iterrows():
                                speeds = row[metricname]  # list of floats
                                wp_ids = row["waypoint_order"]  # list of ints, same length as speeds
                                waypoint_colors = [ dict_to_color(c) for c in row["waypoints_info_colors"] ]
                                # filter out first and last 100 values

                                # OJO! To remove start and end 0 speeds
                                speeds = speeds[200:-200]
                                wp_ids = wp_ids[200:-200]

                                # title = f"{experiment_metric_and_title['title']} Progress ({carla_map} - {'CW' if clockwise else 'ACW'})"
                                # save_path = f"/home/ruben/Desktop/{carla_map.split('/')[-1]}_{'cw' if clockwise else 'acw'}_{metricname}_{random.randint(1, 1000)}.png"
                                # print(f"plotting {carla_map}_{'cw' if clockwise else 'acw'}_{metricname}_{random.randint(1, 1000)}")
                                # plot_sparse_line(
                                #     y_values=speeds,
                                #     waypoint_order=wp_ids,
                                #     waypoint_colors=waypoint_colors,
                                #     direction_right=True,
                                #     title=title,
                                #     x_label='position index',
                                #     y_label='speeds',
                                #     save_path=save_path,
                                # )
                                for wp, s in zip(wp_ids, speeds):
                                    speeds_by_wp[wp].append(s)

                            averages = {}
                            std_devs = {}

                            for wp, values in speeds_by_wp.items():
                                values = np.array(values, dtype=float)
                                averages[wp] = np.mean(values)
                                std_devs[wp] = np.std(values)


                            # reference_order = filtered['waypoint_order'].iloc[0]
                            # waypoint_ids = reference_order
                            all_wps = sorted(speeds_by_wp.keys())
                            wp_to_idx = {wp: i for i, wp in enumerate(all_wps)}

                            avg_values = np.array([averages[wp] for wp in all_wps])
                            std_values = np.array([std_devs[wp] for wp in all_wps])

                            # Use relative indices for plotting
                            waypoint_order_relative = [wp_to_idx[wp] for wp in all_wps]

                            com_dict = {
                                'model_name': model_name,
                                'carla_map': carla_map_name,
                                'clockwise': clockwise,
                                model_name + '-' + carla_map_name: {
                                    'avg': avg_values,
                                    'std': std_values,
                                    'waypoint_order': waypoint_order_relative,
                                    'waypoint_colors': filtered['waypoints_info_colors'].iloc[0]
                                }
                            }

                            dataframes.append(com_dict)

                grouped = defaultdict(list)
                for row in dataframes:
                    key = (row['carla_map'], row['clockwise'])
                    grouped[key].append(row)

                # Iterate over each city + direction
                for (city, clockwise), rows in grouped.items():
                    models_data = []
                    for row in rows:
                        model = row['model_name']
                        values_dict = row[model + '-' + city]
                        models_data.append({
                            "model_name": model,
                            "y_values": values_dict['avg'],
                            "std_values": values_dict['std'],
                            "waypoint_order": values_dict['waypoint_order'],
                            "waypoint_colors": [dict_to_color(c) for c in values_dict['waypoint_colors']]
                        })

                    title = f"{experiment_metric_and_title['title']} Progress ({city} - {'CW' if clockwise else 'ACW'})"
                    save_path = f"{experiments_starting_time_str}/{city}_{'cw' if clockwise else 'acw'}_{metricname}_lineplot.png"
                    print(f"plotting {city}_{'cw' if clockwise else 'acw'}_{metricname}")
                    plot_sparse_lines(
                        models_data=models_data,
                        direction_right=clockwise,
                        title=title,
                        x_label="Waypoint",
                        y_label="Speed",
                        save_path=save_path
                    )
                continue
            if 'histogram_' in experiment_metric_and_title['metric'] or 'cdf_' in experiment_metric_and_title['metric']:
                is_cdf = 'cdf_' in experiment_metric_and_title['metric']
                prefix = 'cdf_' if is_cdf else 'histogram_'
                
                if 'experiment_model' in result:
                    models = [str(m) if m is not None else 'default' for m in result['experiment_model'].unique()]
                else:
                    models = ['default']
                maps = result['carla_map'].unique() if 'carla_map' in result else ['default']
                
                for model_name in models:
                    metricname = experiment_metric_and_title['metric'].replace(prefix, '')
                    for carla_map in maps:
                        carla_map_name = carla_map.split('/')[-1] if isinstance(carla_map, str) else str(carla_map)
                        if 'experiment_model' in result:
                            sub_df = result.loc[
                                    (result['experiment_model'] == model_name) &
                                    (result.get('carla_map', 'default') == carla_map)
                                ]
                        else:
                            sub_df = result.loc[
                                    (result.get('carla_map', 'default') == carla_map)
                                ]
                        
                        # Filter out collided runs for deviation metrics (both histogram and cdf)
                        # if 'deviation' in metricname and 'collisions' in sub_df.columns:
                        #     sub_df = sub_df[sub_df['collisions'] == 0]
                            
                        filtered_sublist = sub_df[metricname].tolist()
                        
                        com_dict = {
                            'model_name': model_name,
                            model_name + '-' + carla_map_name: [item for sublist in filtered_sublist for item in sublist],
                            'carla_map': carla_map_name
                        }
                        df = pd.DataFrame(data=com_dict)
                        dataframes.append(df)
                        max_value = max(max_value, df[model_name + '-' + carla_map_name].max())

                # Plot per model-town histogram
                # for row in dataframes:
                #     try:
                #         city = row['carla_map'][0]
                #         model = row['model_name'][0]
                #         metricname = experiment_metric_and_title['metric'].replace('histogram_', '')
                #         fig, ax = plt.subplots(figsize=(10, 5))
                #         title = f"{experiment_metric_and_title['title']} Histogram ({model} - {city})"
                #         ax.set_title(title)
                #
                #         plot_tensorboard_perc_histogram.plot_histogram_from_metric_lists(
                #             ax,
                #             metricname,
                #             experiment_metric_and_title['title'],
                #             comp_1={'tag': model, 'metrics': row[model + '-' + city]},
                #             # comp_2={'tag': '', 'metrics': {'speeds': []}},  # Empty placeholders
                #             # comp_3={'tag': '', 'metrics': {'speeds': []}},
                #             x_around_0=True if 'sign' in metricname else False
                #         )
                #
                #         # fig.tight_layout()
                #         filename = f"{experiments_starting_time_str}/{model}_{city}_{metricname}.png"
                #         fig.savefig(filename)
                #         plt.close()
                #     except Exception:
                #         print("OJO!!! Couldn't plot histogram!!")
                # continue
                city_to_models = defaultdict(list)
                for df in dataframes:
                    try:
                        city = df['carla_map'][0]
                        city_to_models[city].append(df)
                    except Exception as e:
                        print(f"OJO!!! Error when building data for plots for city '{city}' — {e}")
                    finally:
                        continue

            # Plot one combined plot per city
                for city, city_dfs in city_to_models.items():
                    try:
                        fig, ax = plt.subplots(figsize=(10, 5))
                        metricname = experiment_metric_and_title['metric'].replace(prefix, '')
                        title = f"{experiment_metric_and_title['title']} ({city})"
                        ax.set_title(title)

                        # Collect all comps for this city
                        comps = []
                        for df in city_dfs:
                            model = df['model_name'][0]
                            comp_dict = {
                                'tag': model,
                                'metrics': df[f"{model}-{city}"]
                            }
                            comps.append(comp_dict)

                        if is_cdf:
                            for comp in comps:
                                tag = comp['tag']
                                data = np.array(comp['metrics'])
                                if len(data) > 0:
                                    # Plot CDF of absolute values
                                    abs_data = np.abs(data)
                                    sorted_data = np.sort(abs_data)
                                    yvals = np.arange(1, len(sorted_data) + 1) / float(len(sorted_data))
                                    ax.plot(sorted_data, yvals, label=tag, linewidth=2.5)
                            ax.set_xlabel("Absolute Deviation (m)")
                            ax.set_ylabel("Cumulative Probability")
                            ax.set_xlim(0, 1.05)
                            ax.set_ylim(0, 1.05)
                            ax.grid(True, linestyle='--', alpha=0.6)
                            ax.legend(loc="lower right")
                            filename = f"{experiments_starting_time_str}/combined_{city}_{metricname}_cdf.png"
                            fig.savefig(filename)
                            plt.close()
                        else:
                            # Plot up to 4 models per city
                            if len(comps) >= 1:
                                comp_1 = comps[0]
                                comp_2 = comps[1] if len(comps) > 1 else None
                                comp_3 = comps[2] if len(comps) > 2 else None
                                comp_4 = comps[3] if len(comps) > 3 else None

                                plot_tensorboard_perc_histogram.plot_histogram_from_metric_lists(
                                    ax,
                                    metricname,
                                    experiment_metric_and_title['title'],
                                    comp_1=comp_1,
                                    comp_2=comp_2,
                                    comp_3=comp_3,
                                    comp_4=comp_4,
                                    x_around_0=True if 'sign' in metricname else False,
                                    x_axis=[-1.05, 1.05] if 'deviation' in metricname else None,
                                    x_bins = 31
                                )
                                filename = f"{experiments_starting_time_str}/combined_{city}_{metricname}.png"
                                fig.savefig(filename)
                                plt.close()
                    except Exception as e:
                        print(f"OJO!!! Couldn't plot histogram/CDF for city '{city}' — {e}")

                continue

            if 'experiment_model' in result:
                models = [str(m) if m is not None else 'default' for m in result['experiment_model'].unique()]
            else:
                models = ['default']
            maps = result['carla_map'].unique() if 'carla_map' in result else ['default']
            metricname = experiment_metric_and_title['metric']

            # --- Build figure ---
            fig, axes = plt.subplots(1, len(maps), figsize=(10 * len(maps), 10), sharey=True)
            if len(maps) == 1:
                axes = [axes]

            # --- Plot each map's section ---
            for ax, carla_map in zip(axes, maps):
                map_df_list = []
                for model_name in models:
                    if 'experiment_model' in result:
                        filtered = result.loc[
                            (result['experiment_model'] == model_name) &
                            (result.get('carla_map', 'default') == carla_map)
                        ]
                    else:
                        filtered = result.loc[(result.get('carla_map', 'default') == carla_map)]
                    if not filtered.empty:
                        data = filtered[metricname].dropna().values
                        if len(data) > 0:
                            map_df_list.append(data)
                        else:
                            map_df_list.append([])
                    else:
                        map_df_list.append([])
                
                bp = ax.boxplot(
                    map_df_list,
                    patch_artist=True,
                    showfliers=True,
                    sym='k.'
                )

                # Set box colors by model
                for patch, model_name in zip(bp['boxes'], models):
                    patch.set_facecolor(model_colors[model_name])

                # Titles and labels
                ax.set_title(carla_map.split('/')[-1], fontsize=PLOTS_FONTSIZE)
                ax.set_xticks(range(1, len(models) + 1))
                ax.set_xticklabels(models, rotation=45, ha='right', fontsize=PLOTS_FONTSIZE)
                ax.tick_params(axis='y', labelsize=30)
                ax.grid(True, linestyle='--', alpha=0.5)

            # --- Global labels and legend ---
            fig.suptitle(
                f"{experiment_metric_and_title['title']} boxplot",
                fontsize=PLOTS_FONTSIZE + 10
            )

            # Create legend (colors by model)
            color_handles = [
                plt.Line2D([0], [0], color=model_colors[m], lw=8, label=m) for m in models
            ]
            fig.legend(
                handles=color_handles,
                fontsize=PLOTS_FONTSIZE,
                loc='upper center',
                bbox_to_anchor=(0.5, 0.02),
                ncol=len(models)
            )

            fig.tight_layout(rect=[0, 0.05, 1, 0.95])

            # --- Adjust y-axis limits ---
            max_value = result[metricname].max()
            if metricname == 'position_deviation_mean' and max_value > 0:
                from matplotlib.ticker import FixedLocator, FuncFormatter
                positive_vals = result[metricname][result[metricname] > 0]
                if not positive_vals.empty:
                    y_min = max(0.01, positive_vals.min() * 0.8)
                    y_max = max_value * 1.4
                    candidate_ticks = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
                    ticks = [t for t in candidate_ticks if y_min <= t <= y_max]
                    for ax in axes:
                        ax.set_yscale('log')
                        ax.set_ylim(y_min, y_max)
                        if ticks:
                            ax.yaxis.set_major_locator(FixedLocator(ticks))
                            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
                        ax.grid(True, which='both', linestyle='--', alpha=0.4)
                    axes[0].set_ylabel('Mean Position Deviation (m, log scale)', fontsize=30)
            elif max_value > 0:
                for ax in axes:
                    ax.set_ylim(0, max_value + max_value * 0.1)

            # --- Save figure ---
            plt.savefig(
                f"{experiments_starting_time_str}/{experiment_metric_and_title['metric']}_boxplot.png",
                bbox_inches='tight'
            )
            plt.close()

    except Exception as e:
        print(f"OJO! Any metric was not plotted because of error")
        traceback.print_exc()


def get_distance_other_vehicle(experiment_metrics, checkpoints, checkpoints_2):
    dangerous_distance = 0  
    close_distance = 0
    medium_distance = 0
    great_distance = 0
    total_distance = 0
    
    dangerous_distance_pct_km = 0  
    close_distance_pct_km = 0
    medium_distance_pct_km = 0
    great_distance_pct_km = 0
    total_distance_pct_km = 0

    for i, (point, point_2) in enumerate(zip(checkpoints, checkpoints_2)):
        current_checkpoint = np.array([point['pose.pose.position.x'], point['pose.pose.position.y']])
        current_checkpoint_2 = np.array([point_2['pose.pose.position.x'], point_2['pose.pose.position.y']])
        
        if i != 0:
            distance_front = np.linalg.norm(current_checkpoint - current_checkpoint_2)
            distance = np.linalg.norm(previous_point - current_checkpoint)

            # Analyzing
            if 20 < distance_front < 50:
                great_distance += distance
                total_distance += distance
            elif 15 < distance_front <= 20:
                medium_distance += distance
                total_distance += distance
            elif 6 < distance_front <= 15:
                close_distance += distance
                total_distance += distance
            elif distance_front <= 6:
                dangerous_distance += distance
                total_distance += distance
                
        previous_point = current_checkpoint
            
    experiment_metrics['dangerous_distance_km'] = dangerous_distance
    experiment_metrics['close_distance_km'] = close_distance
    experiment_metrics['medium_distance_km'] = medium_distance
    experiment_metrics['great_distance_km'] = great_distance
    experiment_metrics['total_distance_to_front_car'] = total_distance
    
    experiment_metrics['dangerous_distance_pct_km'] = (total_distance and dangerous_distance / total_distance or 0) * 100
    experiment_metrics['close_distance_pct_km'] = (total_distance and close_distance / total_distance or 0) * 100
    experiment_metrics['medium_distance_pct_km'] = (total_distance and medium_distance / total_distance or 0) * 100
    experiment_metrics['great_distance_pct_km'] = (total_distance and great_distance / total_distance or 0) * 100
    
    return experiment_metrics
def create_perception_performance_correlation_plot(perception_errors, control_errors, correlation, save_path):
    """
    Generates a scatter plot visualizing the correlation between perception error (1-mIoU) 
    and control error (Lateral Deviation).
    """
    try:
        plt.figure(figsize=(12, 10))
        plt.scatter(perception_errors, control_errors, alpha=0.5, c='blue', edgecolors='none', s=20)
        
        # Fit a trend line if possible
        if len(perception_errors) > 1:
            z = np.polyfit(perception_errors, control_errors, 1)
            p = np.poly1d(z)
            plt.plot(perception_errors, p(perception_errors), "r--", alpha=0.8, label=f"Trend (r={correlation:.3f})")

        plt.title(f"Perception-Performance Correlation\nPearson r = {correlation:.3f}", fontsize=20)
        plt.xlabel("Perception Error (1 - mIoU)", fontsize=16)
        plt.ylabel("Control Error (Lateral Deviation [m])", fontsize=16)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend()
        
        plot_filename = os.path.join(os.path.dirname(save_path), "perception_control_correlation.png")
        plt.savefig(plot_filename)
        plt.close()
        logger.info(f"Saved correlation plot to {plot_filename}")
    except Exception as e:
        logger.error(f"Failed to create correlation plot: {e}")
