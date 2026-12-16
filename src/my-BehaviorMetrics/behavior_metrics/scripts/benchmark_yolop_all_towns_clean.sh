#!/bin/bash

# Script to run YOLOPv2 Clean benchmarks across all towns sequentially
# Uses the multi-world configuration and script_manager_carla

# Activate the user's virtual environment
source /home/ruben/Desktop/my-BehaviorMetrics/.venv/bin/activate

# Source ROS environment to prevent cv_bridge/ROS Bridge ImportErrors
source /opt/ros/noetic/setup.bash
if [ -f /home/ruben/carla-ros_ws/devel/setup.bash ]; then
    source /home/ruben/carla-ros_ws/devel/setup.bash
fi

CONFIG_FILE="configs/CARLA/default_carla_benchmark_yolop_all_towns_clean.yml"

echo "Starting YOLOPv2 Clean Benchmark Suite..."
echo "Configuration: $CONFIG_FILE"

python3 driver_carla.py -c $CONFIG_FILE -s

echo "Benchmarks completed."
