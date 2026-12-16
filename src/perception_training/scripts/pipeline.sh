#!/usr/bin/env bash

# Full end-to-end automation pipeline

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

fi

echo "======================================"
echo "    YOLOPv2-Carla Pipeline            "
echo "======================================"

# 1. Collect Data
echo "[1/3] Collecting Data from CARLA..."
python3 -u ../data_collection/collect_data.py --frames 10000

# 2. Convert Data
echo "[2/3] Converting Data to YOLOP format..."
python3 -u ../data_conversion/convert_to_yolop.py

# 3. Train
echo "[3/3] Training YOLOP..."
bash train.sh

echo "======================================"
echo "    Pipeline Finished                 "
echo "======================================"
