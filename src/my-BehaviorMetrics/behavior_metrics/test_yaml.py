import yaml
import sys

yaml_str = """
Simulation:
    World: [
        configs/CARLA/CARLA_launch_files/town_02_anticlockwise_sync.launch,
        configs/CARLA/CARLA_launch_files/town_06_anticlockwise_sync.launch
    ]
    SpawnPoints: [
        [
            "151.96, 105.44, 0.21, -0.00, 0.06, -179.90",
            "171.96, 105.43, 0.21, -0.00, 0.06, -179.37"
        ],
        [
            "-193.02, -22.15, -0.01, 0.00, 0.06, -179.90",
            "-193.02, -22.15, -0.01, 0.00, 0.06, 178.45"
        ]
    ]
"""
try:
    d = yaml.safe_load(yaml_str)
    print(d['Simulation']['SpawnPoints'][0][0])
    print("YAML parses lists of lists correctly.")
except Exception as e:
    print("Error:", e)
