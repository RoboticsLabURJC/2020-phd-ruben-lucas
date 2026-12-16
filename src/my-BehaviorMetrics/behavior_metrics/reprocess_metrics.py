import os
import json
import glob
import pandas as pd
import sys
import argparse

# Add the project root to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from utils import metrics_carla
from utils.configuration import Config as Configuration

class MockLocation:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x = x
        self.y = y
        self.z = z

class MockTransform:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.location = MockLocation(x, y, z)

class MockWaypoint:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.transform = MockTransform(x, y, z)

def get_map_waypoints(map_name):
    map_number_str = ''.join(filter(str.isdigit, map_name))
    if not map_number_str:
        return None
    map_number = int(map_number_str)
    
    # Use script's parent directory to find carla_maps_waypoints
    script_dir = os.path.dirname(os.path.abspath(__file__))
    waypoints_file = os.path.join(script_dir, "carla_maps_waypoints", f"carla_map_{map_number:02d}_waypoints.csv")
    
    if not os.path.exists(waypoints_file):
        print(f"  Warning: {waypoints_file} not found.")
        return None
    df = pd.read_csv(waypoints_file, index_col=0)
    map_waypoints = []
    for index, row in df.iterrows():
        map_waypoints.append(MockWaypoint(x=row['0'], y=row['1'], z=0))
    return map_waypoints

def convert_bag_to_json(experiment_path):
    print(f"Processing: {experiment_path}")
    bag_files = glob.glob(os.path.join(experiment_path, '*.bag'))
    if not bag_files:
        print(f"  No .bag file found in {experiment_path}")
        return
    bag_file = bag_files[0]
    
    is_clockwise = 'clockwise' in experiment_path.lower()
    
    json_files = glob.glob(os.path.join(experiment_path, '*.json'))
    json_files = [f for f in json_files if not any(x in f for x in ['_converted.json', '_reprocessed.json', '.dots.json'])]
    
    # Determine model from folder name (High Priority for reprocessing)
    folder_name = os.path.basename(experiment_path.rstrip('/'))
    inferred_model = "default"
    if 'benchmark_landau' in folder_name: inferred_model = "landau"
    elif 'benchmark_yolop_cnn' in folder_name: inferred_model = "yolop_cnn"
    elif 'benchmark_yolop' in folder_name: inferred_model = "yolop"
    elif 'sb_sac_yolop' in folder_name: inferred_model = "sb_sac_yolop"

    if not json_files:
        print(f"  No main .json file found in {experiment_path}, using default data.")
        inferred_map = "Town02"
        if 'town_02' in folder_name.lower(): inferred_map = "Town02"
        elif 'town_06' in folder_name.lower(): inferred_map = "Town06"
        elif 'town_04' in folder_name.lower(): inferred_map = "Town04"
        
        experiment_metrics = {
            "carla_map": inferred_map, 
            "timestamp": os.path.basename(bag_file).replace('.bag', ''), 
            "experiment_configuration": {},
            "experiment_model": inferred_model,
            "clockwise": is_clockwise
        }
    else:
        json_file = json_files[0]
        with open(json_file, 'r') as f:
            experiment_metrics = json.load(f)
        
        if isinstance(experiment_metrics, list):
            if len(experiment_metrics) > 0 and isinstance(experiment_metrics[0], dict):
                experiment_metrics = experiment_metrics[0]
            else:
                experiment_metrics = {"carla_map": "Town02"}

    # Force fix missing or null essential keys
    if 'timestamp' not in experiment_metrics:
        experiment_metrics['timestamp'] = os.path.basename(bag_file).replace('.bag', '')
    
    if not experiment_metrics.get('experiment_model'):
        experiment_metrics['experiment_model'] = inferred_model
        
    if not experiment_metrics.get('carla_map'):
        experiment_metrics['carla_map'] = "Town02"
        if 'town_02' in folder_name.lower(): experiment_metrics['carla_map'] = "Town02"
        elif 'town_06' in folder_name.lower(): experiment_metrics['carla_map'] = "Town06"
        
    if 'clockwise' not in experiment_metrics:
        experiment_metrics['clockwise'] = is_clockwise

    map_waypoints = get_map_waypoints(experiment_metrics.get('carla_map', 'Town02'))
    if not map_waypoints:
        print(f"  Could not find waypoints for {experiment_metrics.get('carla_map')}")
        return
        
    waypoints_info = [{'transform': wp.transform, 'color': {'r':255, 'g':0, 'b':0}} for wp in map_waypoints]
    
    config = Configuration(None)
    if 'experiment_configuration' in experiment_metrics:
        config.__dict__.update(experiment_metrics['experiment_configuration'])
    
    experiment_metrics_filename = os.path.join(experiment_path, experiment_metrics['timestamp'])
    
    updated_metrics = metrics_carla.get_metrics(
        experiment_metrics, bag_file, map_waypoints, experiment_metrics_filename, config, waypoints_info, is_clockwise
    )

    if updated_metrics:
        output_json_path = os.path.join(experiment_path, experiment_metrics['timestamp'] + '_reprocessed.json')
        with open(output_json_path, 'w') as f: json.dump(updated_metrics, f, indent=4)
        print(f"  Done -> {output_json_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Reprocess experiments metrics from bags.")
    parser.add_argument("path", help="Path to experiment folder or parent folder containing multiple experiments.")
    args = parser.parse_args()
    
    target_path = args.path
    if os.path.isdir(target_path):
        if glob.glob(os.path.join(target_path, "*.bag")):
            try:
                convert_bag_to_json(target_path)
            except Exception as e:
                print(f"  Error processing {target_path}: {e}")
        else:
            subdirs = sorted(glob.glob(os.path.join(target_path, "*/")))
            for d in subdirs:
                if 'perfect_bags' in d: continue
                if glob.glob(os.path.join(d, "*.bag")):
                    try:
                        convert_bag_to_json(d)
                    except Exception as e:
                        print(f"  Error processing {d}: {e}")
