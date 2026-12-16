print("Checking pilot")
import yaml

with open('configs/CARLA/default_carla_sb_sac_yolop.yml', 'r') as f:
    d = yaml.safe_load(f)
    print("LogLocations in kwargs:", 'LogLocations' in d['Behaviors']['brain_kwargs'])
    print("LogLocations in Parameters:", 'LogLocations' in d['Behaviors']['Parameters'])
