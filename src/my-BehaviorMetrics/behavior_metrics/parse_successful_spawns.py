import json
import glob
import os

import sys

# Find all JSON metric files in the specified directory (or current directory by default)
target_dir = sys.argv[1] if len(sys.argv) > 1 else "."
search_pattern = os.path.join(target_dir, "**/*.json")
metric_files = glob.glob(search_pattern, recursive=True)

print(f"{'Town':<15} | {'Folder':<70} | {'Status':<8} | {'Collisions':<10} | {'Lane Invasions':<14} | {'Distance (m)':<12} | {'Avg Speed (km/h)':<16} | {'Initial Spawn Point'}")
print("-" * 190)

for file in metric_files:
    try:
        with open(file, 'r') as f:
            data = json.load(f)
            
            # Check if this is a behavior metrics output file
            if 'termination cause' in data or 'collisions' in data:
                town = data.get('carla_map', 'Unknown')
                
                # Extract map name from path like 'Carla/Maps/Town02_Opt'
                if '/' in town:
                    town = town.split('/')[-1]

                cause = data.get('termination cause', 'N/A')
                collisions = data.get('collisions', -1)
                spawn = data.get('spawn_point', 'Not Recorded')
                
                folder_name = os.path.basename(os.path.dirname(file))
                lane_invasions = data.get('lane_invasions', 'N/A')
                distance = data.get('completed_distance', 'N/A')
                avg_speed = data.get('average_speed', 'N/A')
                
                # Format floats if they exist
                if isinstance(distance, float):
                    distance = f"{distance:.2f}"
                if isinstance(avg_speed, float):
                    # Carla speed is usually in km/h or m/s, assuming the metrics log the raw number
                    avg_speed = f"{avg_speed:.2f}"
                
                # Only list successful runs (collisions == 0 or cause is success/timeout)
                if cause in ['success', 'time out'] or collisions == 0:
                    print(f"{town:<15} | {folder_name:<70} | {cause:<8} | {collisions:<10} | {lane_invasions:<14} | {distance:<12} | {avg_speed:<16} | {spawn}")
    except Exception as e:
        pass
