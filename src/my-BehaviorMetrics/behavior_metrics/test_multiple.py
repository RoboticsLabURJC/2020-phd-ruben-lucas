import yaml
d = yaml.safe_load(open('configs/CARLA/default_carla_multiple_sync.yml'))
print("Repetitions in multiple:", d['Behaviors']['Experiment']['Repetitions'])
