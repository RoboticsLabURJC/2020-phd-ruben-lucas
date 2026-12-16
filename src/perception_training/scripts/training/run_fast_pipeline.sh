#!/usr/bin/env bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Configure logging
if [ -t 1 ]; then
    exec > >(awk '{ print "[" strftime("%Y-%m-%d %H:%M:%S") "]", $0; fflush(); }') 2>&1
else
    exec > >(awk '{ print "[" strftime("%Y-%m-%d %H:%M:%S") "]", $0; fflush(); }') 2>&1
fi

cd "$PROJECT_ROOT"

echo "======================================"
echo "    YOLOPv2-Carla Fast Pipeline       "
echo "    (Skipping Data Collection)        "
echo "======================================"

# 2. Convert Data
echo "[1/2] Converting dataset to YOLOP format with new RANSAC Lane processing..."
python3 -u data_conversion/convert_to_yolop.py \
    --input_dir datasets/raw_data \
    --output_dir datasets/yolop_dataset

if [ $? -ne 0 ]; then
    echo "Error during data conversion. Aborting pipeline."
    exit 1
fi

# 3. Train
echo "[2/2] Starting Training Phase (Lane Line Only, Encoder Unfrozen)..."
bash scripts/train.sh

echo "======================================"
echo "    Pipeline Execution Completed      "
echo "    (Training is running in bg)       "
echo "======================================"
