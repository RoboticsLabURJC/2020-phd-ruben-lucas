#!/usr/bin/env bash

# Recompile dataset with Main CARLA + TuLane + Hard Curve Failures, then run Retraining

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="/home/ruben/Desktop/unibotics/src/yolopV2-Carla"
cd "$PROJECT_ROOT"

echo "=========================================================="
echo " Preparing Active Learning Dataset for YOLOP Fine-Tuning  "
echo "=========================================================="

# 1. Clean the target YOLOP dataset directory
echo ">>> [1/5] Cleaning standard dataset directory..."
rm -rf datasets/yolop_dataset/*
mkdir -p datasets/yolop_dataset/images/{train,val}
mkdir -p datasets/yolop_dataset/da_seg_annotations/{train,val}
mkdir -p datasets/yolop_dataset/ll_seg_annotations/{train,val}
mkdir -p datasets/yolop_dataset/det_annotations/{train,val}

# 2. Convert standard CARLA data WITH Lane Lines
echo ">>> [2/5] Converting standard CARLA data with Lane Lines..."
python3 -u scripts/dataset_builder/conversion/convert_to_yolop.py \
    --input_dir datasets/raw_data \
    --output_dir datasets/yolop_dataset \
    --towns Town01,Town02,Town04,Town06 \
    --include_ll

# 3. Merge real-world TuLane dataset
echo ">>> [3/5] Merging TuLane dataset..."
python3 scripts/dataset_builder/conversion/merge_external_dataset.py \
    --external_path CARLALANE_dataset/CARLANE/TuLane \
    --yolop datasets/yolop_dataset \
    --exclude_real

# 4. Merge our 482 hard failure curves
echo ">>> [4/5] Merging 482 hard failure curves into the dataset..."
/home/ruben/Desktop/unibotics/src/RL-Studio/.newEnv/bin/python3 scripts/dataset_builder/conversion/merge_failures_to_dataset.py \
    --src_dir datasets/raw_data/failures \
    --dest_dir datasets/yolop_dataset

# 5. Launch Phase 2 Retraining with low LR and 30 epochs
echo ">>> [5/5] Launching Phase 2 Retraining..."

# Find the highest retrained_v*.pth version on disk dynamically
WEIGHTS_DIR="models/yolop/retrained_yolop_models/weights"
LATEST_WEIGHTS=""
MAX_V=0

for f in "$WEIGHTS_DIR"/retrained_v*.pth; do
    if [ -f "$f" ]; then
        # Extract version number
        FILENAME=$(basename "$f")
        V_NUM=$(echo "$FILENAME" | grep -oP '(?<=retrained_v)\d+')
        if [ ! -z "$V_NUM" ] && [ "$V_NUM" -gt "$MAX_V" ]; then
            MAX_V=$V_NUM
            LATEST_WEIGHTS="$f"
        fi
    fi
done

if [ "$MAX_V" -gt 0 ]; then
    echo ">>> Selected latest active baseline model weights dynamically: $LATEST_WEIGHTS (v$MAX_V)"
else
    LATEST_WEIGHTS="models/yolop/retrained_yolop_models/weights/retrained_v1.pth"
    if [ ! -f "$LATEST_WEIGHTS" ]; then
        LATEST_WEIGHTS="models/yolop/retrained_yolop_models/weights/End-to-end.pth"
    fi
    echo ">>> No retrained weights found. Falling back to baseline weight: $LATEST_WEIGHTS"
fi

# Run Phase 2 retraining using the selected weights as the base
bash scripts/training/retrain_phase2.sh \
    --weights "$LATEST_WEIGHTS" \
    --dataset_dir datasets/yolop_dataset \
    --epochs 30 \
    --lr 0.00005
