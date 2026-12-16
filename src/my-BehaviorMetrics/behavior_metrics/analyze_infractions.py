import json
import glob
import os
import sys

# Find all JSON metric files in the specified directory (or current directory by default)
target_dir = sys.argv[1] if len(sys.argv) > 1 else "."
search_pattern = os.path.join(target_dir, "**/*.json")
metric_files = glob.glob(search_pattern, recursive=True)

print(f"{'Town':<15} | {'Folder':<70} | {'Type':<15} | {'Coordinates (x, y)'}")
print("-" * 150)

for file in metric_files:
    try:
        with open(file, 'r') as f:
            data = json.load(f)
            
            # Check if this is a behavior metrics output file
            if 'carla_map' in data:
                town = data.get('carla_map', 'Unknown').split('/')[-1]
                folder_name = os.path.basename(os.path.dirname(file))
                
                # Extract Collisions
                collisions = data.get('collision_coordinates', [])
                for coord in collisions:
                    print(f"{town:<15} | {folder_name:<70} | {'COLLISION':<15} | {coord['x']:.2f}, {coord['y']:.2f}")
                
                # Extract Lane Invasions
                invasions = data.get('lane_invasion_coordinates', [])
                for coord in invasions:
                    print(f"{town:<15} | {folder_name:<70} | {'LANE_INVASION':<15} | {coord['x']:.2f}, {coord['y']:.2f}")
    except Exception:
        pass
