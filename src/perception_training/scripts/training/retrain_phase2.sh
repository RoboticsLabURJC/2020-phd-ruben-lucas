#!/usr/bin/env bash

# Script to restart/run ONLY Phase 2 (Lane Lines with TuLane or CARLA Continuous)
# using existing Phase 1 weights.

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

EPOCHS=50
TULANE_PATH="CARLALANE_dataset/CARLANE/TuLane"
# Default Phase 1 weights verified previously
PHASE1_WEIGHTS="runs/BddDataset/_2026-04-03-13-40/epoch-50.pth" 
DATASET_DIR="datasets/yolop_dataset"
CUSTOM_DATASET=0

while [[ "$#" -gt 0 ]]; do
    PARAM=$(echo "$1" | xargs)
    case $PARAM in
        --tulane-path) TULANE_PATH="$2"; shift ;;
        --epochs) EPOCHS="$2"; shift ;;
        --weights) PHASE1_WEIGHTS="$2"; shift ;;
        --dataset_dir) DATASET_DIR="$2"; CUSTOM_DATASET=1; shift ;;
        --lr) LR="$2"; shift ;;
        --cpu) FORCE_CPU=1 ;;
        *) echo "Unknown parameter passed: '$PARAM'"; exit 1 ;;
    esac
    shift
done

echo "=========================================================="
echo " Starting Phase 2 Retraining (Lane Lines ONLY)            "
echo " Dataset: $DATASET_DIR"
if [ "$FORCE_CPU" = "1" ]; then
    echo " Mode: CPU ONLY"
fi
echo "=========================================================="

if [ "$CUSTOM_DATASET" -eq 0 ]; then
    echo ">>> [1/5] Cleaning the training dataset directory..."
    rm -rf datasets/yolop_dataset/*
    mkdir -p datasets/yolop_dataset/images/{train,val}
    mkdir -p datasets/yolop_dataset/da_seg_annotations/{train,val}
    mkdir -p datasets/yolop_dataset/ll_seg_annotations/{train,val}
    mkdir -p datasets/yolop_dataset/det_annotations/{train,val}

    echo ">>> [2/5] Merging TuLane into the dataset (ONLY SYNTHETIC, excluding real images)..."
    python3 scripts/merge_external_dataset.py --external_path "$TULANE_PATH" --yolop datasets/yolop_dataset --exclude_real
else
    echo ">>> [1/5] Using Custom Dataset ($DATASET_DIR), skipping default cleanup."
    echo ">>> [2/5] Skipping TuLane merge, using provided dataset..."
fi

echo ">>> [3/5] Generating empty JSONs for Object Detection loader..."
mkdir -p "$DATASET_DIR/det_annotations/train"
mkdir -p "$DATASET_DIR/det_annotations/val"
for split in train val; do
    for img in "$DATASET_DIR"/images/$split/*.png; do
        if [ -f "$img" ]; then
            filename="${img##*/}"
            echo '{"frames": [{"objects": []}]}' > "$DATASET_DIR/det_annotations/$split/${filename%.*}.json"
        fi
    done
done

# Convert to absolute path and verify file existence
if [ ! -f "$PHASE1_WEIGHTS" ]; then
    # Try relative to project root
    if [ -f "$PROJECT_ROOT/$PHASE1_WEIGHTS" ]; then
        PHASE1_WEIGHTS="$PROJECT_ROOT/$PHASE1_WEIGHTS"
    else
        echo "ERROR: Weights file '$PHASE1_WEIGHTS' not found!"
        exit 1
    fi
fi
ABS_WEIGHTS=$(realpath "$PHASE1_WEIGHTS")

echo ">>> [4/5] Updating config to point to Phase 1 weights and correct dataset..."
echo "    Weights: $ABS_WEIGHTS"
sed -i "s|_C\.MODEL\.PRETRAINED = .*|_C.MODEL.PRETRAINED = \"$ABS_WEIGHTS\"|" models/yolop/retrained_yolop_models/lib/config/carla.py

if [ ! -z "$LR" ]; then
    echo "    Learning Rate: $LR"
    sed -i "s|_C\.TRAIN\.LR0 = .*|_C.TRAIN.LR0 = $LR|" models/yolop/retrained_yolop_models/lib/config/carla.py
fi

# Update paths in carla.py
REL_DATASET_DIR="../../../$DATASET_DIR"
sed -i "s|_C\.DATASET\.DATAROOT = .*|_C.DATASET.DATAROOT = '${REL_DATASET_DIR}/images'|" models/yolop/retrained_yolop_models/lib/config/carla.py
sed -i "s|_C\.DATASET\.LABELROOT = .*|_C.DATASET.LABELROOT = '${REL_DATASET_DIR}/det_annotations'|" models/yolop/retrained_yolop_models/lib/config/carla.py
sed -i "s|_C\.DATASET\.MASKROOT = .*|_C.DATASET.MASKROOT = '${REL_DATASET_DIR}/da_seg_annotations'|" models/yolop/retrained_yolop_models/lib/config/carla.py
sed -i "s|_C\.DATASET\.LANEROOT = .*|_C.DATASET.LANEROOT = '${REL_DATASET_DIR}/ll_seg_annotations'|" models/yolop/retrained_yolop_models/lib/config/carla.py

echo ">>> [5/5] Launching Phase 2 Training..."
cd models/yolop/retrained_yolop_models
if [ "$FORCE_CPU" = "1" ]; then
    CUDA_VISIBLE_DEVICES="" python3 tools/train.py --lane-only --epochs $EPOCHS
else
    python3 tools/train.py --lane-only --epochs $EPOCHS
fi

# Unconditional auto-promotion is disabled to prevent inferior models from overwriting the baselines.
LATEST_RUN=$(ls -td runs/BddDataset/*/ | head -n 1 | sed 's|/$||')
FINAL_WEIGHTS="$LATEST_RUN/epoch-${EPOCHS}.pth"
if [ ! -f "$FINAL_WEIGHTS" ]; then
    FINAL_WEIGHTS="runs/BddDataset/checkpoint.pth"
fi

echo ">>> Retraining Complete. Checkpoint is saved at: models/yolop/retrained_yolop_models/$FINAL_WEIGHTS"
echo ">>> To audit and promote this model based on metric improvements, please run:"
echo "    python3 scripts/benchmarks/benchmark_ultimate.py --baseline models/yolop/retrained_yolop_models/weights/retrained_v14.pth --new_model models/yolop/retrained_yolop_models/$FINAL_WEIGHTS"

echo "=========================================================="
echo " Phase 2 Retraining Completed!                            "
echo "=========================================================="
