#!/usr/bin/env bash

# Hybrid Training Script for YOLOP (CARLA + TuLane)
# Purpose: Maximizes CARLA lane line performance by combining synthetic data
# with TuLane real-world data at a balanced ~1:1 effective ratio.

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

TOWNS_STR="Town01,Town02,Town06,Town10HD"
TULANE_PATH="CARLALANE_dataset/CARLANE/TuLane"
EPOCHS=100
PHASE1_WEIGHTS="weights/End-to-end.pth"

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --towns) TOWNS_STR="$2"; shift ;;
        --epochs) EPOCHS="$2"; shift ;;
        --weights) PHASE1_WEIGHTS="$2"; shift ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done

LOG_FILE="$SCRIPT_DIR/hybrid_tulane_train.log"
> "$LOG_FILE"

log() {
    local msg="[$(date +'%Y-%m-%d %H:%M:%S')] $1"
    echo "$msg" | tee -a "$LOG_FILE"
}

log "==============================================="
log "  Phase 2 Hybrid Training (CARLA + TuLane)     "
log "==============================================="

# 1. Clean and Prepare YOLOP Dataset directories
log ">>> Cleaning dataset directories..."
rm -rf scripts/data_conversion/yolop_hybrid_ultimate/*
mkdir -p scripts/data_conversion/yolop_hybrid_ultimate/images/{train,val}
mkdir -p scripts/data_conversion/yolop_hybrid_ultimate/da_seg_annotations/{train,val}
mkdir -p scripts/data_conversion/yolop_hybrid_ultimate/ll_seg_annotations/{train,val}
mkdir -p scripts/data_conversion/yolop_hybrid_ultimate/det_annotations/{train,val}

# 2. Convert existing CARLA raw data (Includes Drivable Area AND Lane Lines this time)
log ">>> Converting CARLA data (DA + LL)..."
python3 -u data_conversion/convert_to_yolop.py \
    --input_dir datasets/raw_data_ultimate \
    --output_dir scripts/data_conversion/yolop_hybrid_ultimate \
    --towns "$TOWNS_STR" \
    --include_ll 2>&1 | tee -a "$LOG_FILE"

# 3. Merge TuLane Dataset
log ">>> Integrating TuLane real-world data..."
python3 scripts/merge_external_dataset.py \
    --external_path "$TULANE_PATH" \
    --yolop scripts/data_conversion/yolop_hybrid_ultimate 2>&1 | tee -a "$LOG_FILE"

# 4. Generate dummy JSON Object Detection annotations
log ">>> Generating dummy Object Detection annotations for hybrid set..."
mkdir -p scripts/data_conversion/yolop_hybrid_ultimate/det_annotations/{train,val}
for split in train val; do
    for img in scripts/data_conversion/yolop_hybrid_ultimate/images/$split/*.png; do
        if [ -f "$img" ]; then
            filename=$(basename -- "$img")
            echo '{"frames": [{"objects": []}]}' > "scripts/data_conversion/yolop_hybrid_ultimate/det_annotations/$split/${filename%.*}.json"
        fi
    done
done

# 5. Launch Training
log ">>> Launching Phase 2 Training (Lane Lines ONLY, Encoder Frozen)..."
cd "$PROJECT_ROOT/models/yolop/retrained_yolop_models"

# Use explicitly provided, known-good original model weights
# (Configurable via --weights argument)

if [ ! -f "$PROJECT_ROOT/models/yolop/retrained_yolop_models/$PHASE1_WEIGHTS" ] && [ ! -f "$PHASE1_WEIGHTS" ]; then
    log "ERROR: The required baseline weights were not found at $PHASE1_WEIGHTS!"
    log "Aborting training to prevent random initialization."
    exit 1
fi

log ">>> Using explicit baseline weights: $PHASE1_WEIGHTS"
sed -i "s|_C\.MODEL\.PRETRAINED = .*|_C.MODEL.PRETRAINED = \"$PHASE1_WEIGHTS\"|" lib/config/carla.py

python3 tools/train.py --lane-only --epochs $EPOCHS 2>&1 | tee -a "$LOG_FILE"

log "==============================================="
log "  Hybrid Training Complete!                    "
log "==============================================="
