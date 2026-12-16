import re

with open('script_manager_carla.py', 'r') as f:
    content = f.read()
print("script manager reps handling:", 'repetition_counter' in content)
