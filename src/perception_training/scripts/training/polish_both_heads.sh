#!/usr/bin/env bash

# Sequential Dual-Head Polish Script for YOLOP on CARLA
# Purpose: Micro-surgically optimizes BOTH Drivable Area (DA) and Lane Lines (LL)
# sequentially, preventing catastrophic forgetting while pushing both heads to peak mIoU.

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

# Default configuration
DA_EPOCHS=15
LL_EPOCHS=30
DA_LR="0.00002"
LL_LR="0.00001"
TOWNS="Town01,Town02,Town04,Town06"

echo "=========================================================="
echo "          YOLOP DUAL-HEAD PRECISION POLISH PIPELINE        "
echo "=========================================================="

# 1. Dynamic Weight Resolution: Find the highest retrained_v*.pth version on disk
WEIGHTS_DIR="models/yolop/retrained_yolop_models/weights"
LATEST_WEIGHTS=""
MAX_V=0

for f in "$WEIGHTS_DIR"/retrained_v*.pth; do
    if [ -f "$f" ]; then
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
    LATEST_WEIGHTS="models/yolop/retrained_yolop_models/weights/End-to-end.pth"
    echo ">>> No retrained weights found. Starting from baseline: $LATEST_WEIGHTS"
fi

# 2. Recompile Dataset
echo ">>> [1/5] Recompiling joint CARLA + TuLane + Failures Dataset..."
rm -rf datasets/yolop_dataset/*
mkdir -p datasets/yolop_dataset/images/{train,val}
mkdir -p datasets/yolop_dataset/da_seg_annotations/{train,val}
mkdir -p datasets/yolop_dataset/ll_seg_annotations/{train,val}
mkdir -p datasets/yolop_dataset/det_annotations/{train,val}

# Convert standard CARLA data WITH Lane Lines
python3 -u scripts/dataset_builder/conversion/convert_to_yolop.py \
    --input_dir datasets/raw_data \
    --output_dir datasets/yolop_dataset \
    --towns "$TOWNS" \
    --include_ll

# Merge real-world TuLane dataset
python3 scripts/dataset_builder/conversion/merge_external_dataset.py \
    --external_path CARLALANE_dataset/CARLANE/TuLane \
    --yolop datasets/yolop_dataset

# Merge curated curvy failure curves
python3 scripts/dataset_builder/conversion/merge_failures_to_dataset.py \
    --src_dir datasets/raw_data/failures \
    --dest_dir datasets/yolop_dataset

# Merge newly mined failures (if any exist)
if [ -d "datasets/active_raw_data/failures" ]; then
    python3 scripts/dataset_builder/conversion/merge_failures_to_dataset.py \
        --src_dir datasets/active_raw_data/failures \
        --dest_dir datasets/yolop_dataset
fi

# ==========================================================
# PHASE 1 POLISH: DRIVABLE AREA ONLY
# ==========================================================
echo ">>> [2/5] Initiating Phase 1 Polish (Drivable Area ONLY)..."
echo "    Starting Weights: $LATEST_WEIGHTS"
echo "    DA Learning Rate: $DA_LR"
echo "    DA Epochs: $DA_EPOCHS"

ABS_WEIGHTS=$(realpath "$LATEST_WEIGHTS")
CARLA_CONFIG="models/yolop/retrained_yolop_models/lib/config/carla.py"

# Configure Config for Phase 1
sed -i "s|_C\.MODEL\.PRETRAINED = .*|_C.MODEL.PRETRAINED = \"$ABS_WEIGHTS\"|" "$CARLA_CONFIG"
sed -i "s|_C\.TRAIN\.LR0 = .*|_C.TRAIN.LR0 = $DA_LR|" "$CARLA_CONFIG"
sed -i "s|_C\.LOSS\.DA_SEG_GAIN = .*|_C.LOSS.DA_SEG_GAIN = 1.2|" "$CARLA_CONFIG"
sed -i "s|_C\.TRAIN\.BATCH_SIZE_PER_GPU = .*|_C.TRAIN.BATCH_SIZE_PER_GPU = 2|" "$CARLA_CONFIG"

# Point dataset roots correctly
REL_DATASET_DIR="../../../datasets/yolop_dataset"
sed -i "s|_C\.DATASET\.DATAROOT = .*|_C.DATASET.DATAROOT = '${REL_DATASET_DIR}/images'|" "$CARLA_CONFIG"
sed -i "s|_C\.DATASET\.LABELROOT = .*|_C.DATASET.LABELROOT = '${REL_DATASET_DIR}/det_annotations'|" "$CARLA_CONFIG"
sed -i "s|_C\.DATASET\.MASKROOT = .*|_C.DATASET.MASKROOT = '${REL_DATASET_DIR}/da_seg_annotations'|" "$CARLA_CONFIG"
sed -i "s|_C\.DATASET\.LANEROOT = .*|_C.DATASET.LANEROOT = '${REL_DATASET_DIR}/ll_seg_annotations'|" "$CARLA_CONFIG"

cd models/yolop/retrained_yolop_models
python3 tools/train.py --drivable-only --epochs "$DA_EPOCHS"
cd "$PROJECT_ROOT"

# Locate newest Phase 1 weights
LATEST_RUN_PHASE1=$(ls -td models/yolop/retrained_yolop_models/runs/BddDataset/*/ | head -n 1 | sed 's|/$||')
PHASE1_POLISHED_WEIGHTS="$LATEST_RUN_PHASE1/epoch-${DA_EPOCHS}.pth"

if [ ! -f "$PHASE1_POLISHED_WEIGHTS" ]; then
    # Fallback to general checkpoint
    PHASE1_POLISHED_WEIGHTS="models/yolop/retrained_yolop_models/runs/BddDataset/checkpoint.pth"
fi
ABS_PHASE1_WEIGHTS=$(realpath "$PHASE1_POLISHED_WEIGHTS")

# ==========================================================
# PHASE 2 POLISH: LANE LINES ONLY
# ==========================================================
echo ">>> [3/5] Initiating Phase 2 Polish (Lane Lines ONLY)..."
echo "    Polished DA Weights: $ABS_PHASE1_WEIGHTS"
echo "    LL Learning Rate: $LL_LR"
echo "    LL Epochs: $LL_EPOCHS"

# Configure Config for Phase 2
sed -i "s|_C\.MODEL\.PRETRAINED = .*|_C.MODEL.PRETRAINED = \"$ABS_PHASE1_WEIGHTS\"|" "models/yolop/retrained_yolop_models/lib/config/carla.py"
sed -i "s|_C\.TRAIN\.LR0 = .*|_C.TRAIN.LR0 = $LL_LR|" "models/yolop/retrained_yolop_models/lib/config/carla.py"
sed -i "s|_C\.LOSS\.DA_SEG_GAIN = .*|_C.LOSS.DA_SEG_GAIN = 0.8|" "models/yolop/retrained_yolop_models/lib/config/carla.py"

cd models/yolop/retrained_yolop_models
python3 tools/train.py --lane-only --epochs "$LL_EPOCHS"
cd "$PROJECT_ROOT"

# Locate newest Phase 2 weights
LATEST_RUN_PHASE2=$(ls -td models/yolop/retrained_yolop_models/runs/BddDataset/*/ | head -n 1 | sed 's|/$||')
FINAL_POLISHED_WEIGHTS="$LATEST_RUN_PHASE2/epoch-${LL_EPOCHS}.pth"

if [ ! -f "$FINAL_POLISHED_WEIGHTS" ]; then
    FINAL_POLISHED_WEIGHTS="models/yolop/retrained_yolop_models/runs/BddDataset/checkpoint.pth"
fi

# ==========================================================
# PROMOTION AUDIT & BENCHMARKING
# ==========================================================
echo ">>> [4/5] Running Ultimate Benchmark to audit performance improvements..."
python3 scripts/benchmarks/benchmark_ultimate.py --baseline "$LATEST_WEIGHTS" --new_model "$FINAL_POLISHED_WEIGHTS"

echo ">>> [5/5] Auditing benchmark results to check for genuine metric improvements..."
AUDIT_RESULT=$(python3 -c "
import os, sys
report_path = 'scripts/benchmark_results/ultimate_report.md'
if not os.path.exists(report_path):
    sys.exit(1)
with open(report_path, 'r') as f:
    lines = f.readlines()
baseline_metrics = {}
new_metrics = {}
for line in lines:
    if 'Baseline (' in line:
        parts = [p.strip() for p in line.split('|') if p.strip()]
        if len(parts) >= 4:
            baseline_metrics['da'] = float(parts[1])
            baseline_metrics['ll'] = float(parts[2])
            baseline_metrics['success'] = float(parts[3].replace('%', ''))
    elif 'New Retrained (' in line:
        parts = [p.strip() for p in line.split('|') if p.strip()]
        if len(parts) >= 4:
            new_metrics['da'] = float(parts[1])
            new_metrics['ll'] = float(parts[2])
            new_metrics['success'] = float(parts[3].replace('%', ''))

if not baseline_metrics or not new_metrics:
    sys.exit(1)

da_preserved = new_metrics['da'] >= (baseline_metrics['da'] - 0.01) # Allow 1% fluctuation
ll_improved = new_metrics['ll'] > baseline_metrics['ll']
success_improved = new_metrics['success'] > baseline_metrics['success']

if da_preserved and (ll_improved or success_improved):
    print('PROMO_OK')
    sys.exit(0)
else:
    print('PROMO_REJECTED')
    sys.exit(0) # Keep exit code 0 so bash doesn't fail, but we parse the output string
" 2>/dev/null)

if [ "$AUDIT_RESULT" = "PROMO_OK" ]; then
    NEXT_V=$((MAX_V + 1))
    PROMOTED_WEIGHTS="$WEIGHTS_DIR/retrained_v${NEXT_V}.pth"
    
    echo "🟢 SUCCESS: Polished model outperformed baseline! Promoting to: retrained_v${NEXT_V}.pth"
    cp "$FINAL_POLISHED_WEIGHTS" "$PROMOTED_WEIGHTS"
    
    # Overwrite standard inference baseline for external/ROS scripts
    echo ">>> Overwriting baseline weights/End-to-end.pth with polished upgrades..."
    cp "$FINAL_POLISHED_WEIGHTS" "models/yolop/retrained_yolop_models/weights/End-to-end.pth"
    
    # Also push upgrades directly to RL-Studio environment folder if sibling exists
    RL_STUDIO_WEIGHTS="../../RL-Studio/rl_studio/envs/carla/utils/yolop/weights/End-to-end.pth"
    if [ -f "$RL_STUDIO_WEIGHTS" ] || [ -d "../../RL-Studio" ]; then
        echo ">>> Pushing upgraded weights directly to RL-Studio environment..."
        mkdir -p "$(dirname "$RL_STUDIO_WEIGHTS")"
        cp "$FINAL_POLISHED_WEIGHTS" "$RL_STUDIO_WEIGHTS"
    fi
    
    echo "=========================================================="
    echo " Dual-Head Precision Polish Sequence Completed!           "
    echo " Polished Weights Promoted to: retrained_v${NEXT_V}.pth    "
    echo "=========================================================="
else
    echo "🔴 REJECTED: Polished model did not exceed previous benchmarks. Reverting..."
    echo ">>> No files were overwritten or promoted. Your baseline remains at retrained_v${MAX_V}.pth."
    echo "=========================================================="
    echo " Dual-Head Precision Polish Sequence Completed!           "
    echo " Status: REJECTED (No improvement detected)                "
    echo "=========================================================="
fi
