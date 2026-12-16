import sys
import yaml
from utils.configuration import Config

config_data = {'config': ['configs/CARLA/default_carla_multiple_sync.yml']}
c = Config(config_data['config'][0])
print("spawn_points:", c.spawn_points)
