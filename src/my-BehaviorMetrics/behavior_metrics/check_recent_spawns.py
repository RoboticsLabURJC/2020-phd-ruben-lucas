import glob
import json
import os

folders = sorted(glob.glob('202605*'), key=os.path.getmtime, reverse=True)[:10]
for folder in folders:
    jsons = glob.glob(os.path.join(folder, '*.json'))
    for jf in jsons:
        with open(jf, 'r') as f:
            data = json.load(f)
            # Find spawn point info
            spawn = data.get('spawn_point')
            start_pt = data.get('starting_point')
            print(f"{folder} -> Config Spawn: {spawn} | Actual Start: {start_pt}")
