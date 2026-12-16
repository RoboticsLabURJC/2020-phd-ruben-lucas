#!/usr/bin/env bash

# Sequential 2-Phase Training Script (Drivable Area -> Hybrid Lane Lines)

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

TOWNS_STR="Town01,Town02,Town03,Town04,Town06,Town10HD"
TULANE_PATH="CARLALANE_dataset/CARLANE/TuLane"
EPOCHS=100
SKIP_DEMO=0

while [[ "$#" -gt 0 ]]; do
    PARAM=$(echo "$1" | xargs)
    case $PARAM in
        --towns) TOWNS_STR="$2"; shift ;;
        --tulane-path) TULANE_PATH="$2"; shift ;;
        --epochs) EPOCHS="$2"; shift ;;
        --skip-demo) SKIP_DEMO=1 ;;
        *) echo "Unknown parameter passed: '$PARAM'"; exit 1 ;;
    esac
    shift
done

LOG_FILE="$SCRIPT_DIR/sequential_train.log"
> "$LOG_FILE"

log() {
    local msg="[$(date +'%Y-%m-%d %H:%M:%S')] $1"
    echo "$msg" | tee -a "$LOG_FILE"
}

log "================================================="
log "  Sequential 2-Phase Training Started (HYBRID)   "
log "================================================="

# Reset PRETRAINED weights for Phase 1 to start fresh from BDD100k
sed -i 's|_C\.MODEL\.PRETRAINED = .*|_C.MODEL.PRETRAINED = "weights/End-to-end.pth"|' "$PROJECT_ROOT/models/yolop/retrained_yolop_models/lib/config/carla.py"

# =========================================================================
# PHASE 1: Drivable Area & Encoder Tuning (CARLA ONLY)
# =========================================================================
log ">>> PHASE 1: Preparing CARLA Drivable Area Dataset..."
python3 -u data_conversion/convert_to_yolop.py \
    --input_dir datasets/raw_data \
    --output_dir datasets/yolop_dataset \
    --towns "$TOWNS_STR" 2>&1 | tee -a "$LOG_FILE"

log ">>> PHASE 1: Generating dummy Object Detection annotations..."
mkdir -p datasets/yolop_dataset/det_annotations/train
mkdir -p datasets/yolop_dataset/det_annotations/val
for split in train val; do
    for img in datasets/yolop_dataset/images/$split/*.png; do
        if [ -f "$img" ]; then
            filename=$(basename -- "$img")
            echo '{"frames": [{"objects": []}]}' > "datasets/yolop_dataset/det_annotations/$split/${filename%.*}.json"
        fi
    done
done

log ">>> PHASE 1: Launching Training (Encoder + Drivable Area)..."
cd "$PROJECT_ROOT/models/yolop/retrained_yolop_models"
python3 tools/train.py --drivable-only --epochs $EPOCHS 2>&1 | tee -a "$LOG_FILE"

# Find the best weights from Phase 1
LATEST_RUN=$(ls -td runs/BddDataset/*/ | head -n 1 | sed 's|/$||')
PHASE1_WEIGHTS="$LATEST_RUN/epoch-${EPOCHS}.pth"

if [ ! -f "$PHASE1_WEIGHTS" ]; then
    log "Error: Phase 1 weights not found at $PHASE1_WEIGHTS. Aborting Phase 2."
    exit 1
fi
log ">>> PHASE 1 Complete. Saved weights to $PHASE1_WEIGHTS"

cd "$PROJECT_ROOT"

# VISUAL COMPARISON PHASE 1
if [ $SKIP_DEMO -eq 0 ]; then
    log ">>> Launching Visual Comparison for Phase 1 (Drivable Area)..."
    bash scripts/compare_models.sh "$PROJECT_ROOT/models/yolop/retrained_yolop_models/$PHASE1_WEIGHTS" "visual_test_phase1" 2>&1 | tee -a "$LOG_FILE"
fi

# =========================================================================
# PHASE 2: Lane Lines (CARLA Pseudo-Labels + TuLane HYBRID)
# =========================================================================
log ">>> PHASE 2: Cleaning dataset and preparing Hybrid Data..."
rm -rf datasets/yolop_dataset/*
mkdir -p datasets/yolop_dataset/images/{train,val}
mkdir -p datasets/yolop_dataset/da_seg_annotations/{train,val}
mkdir -p datasets/yolop_dataset/ll_seg_annotations/{train,val}
mkdir -p datasets/yolop_dataset/det_annotations/{train,val}

log ">>> PHASE 2: Converting CARLA data WITH Lane Line Pseudo-Labels..."
python3 -u data_conversion/convert_to_yolop.py \
    --input_dir datasets/raw_data \
    --output_dir datasets/yolop_dataset \
    --towns "$TOWNS_STR" \
    --include_ll 2>&1 | tee -a "$LOG_FILE"

log ">>> PHASE 2: Integrating TuLane real-world data..."
python3 scripts/merge_external_dataset.py --external_path "$TULANE_PATH" --yolop datasets/yolop_dataset 2>&1 | tee -a "$LOG_FILE"

log ">>> PHASE 2: Generating dummy Object Detection annotations for hybrid set..."
mkdir -p datasets/yolop_dataset/det_annotations/{train,val}
for split in train val; do
    for img in datasets/yolop_dataset/images/$split/*.png; do
        if [ -f "$img" ]; then
            filename=$(basename -- "$img")
            echo '{"frames": [{"objects": []}]}' > "datasets/yolop_dataset/det_annotations/$split/${filename%.*}.json"
        fi
    done
done

log ">>> PHASE 2: Launching Training (Lane Lines ONLY, Encoder Frozen)..."
cd "$PROJECT_ROOT/models/yolop/retrained_yolop_models"

# Update config to load Phase 1 weights!
sed -i "s|_C\.MODEL\.PRETRAINED = .*|_C.MODEL.PRETRAINED = \"$PHASE1_WEIGHTS\"|" lib/config/carla.py

python3 tools/train.py --lane-only --epochs $EPOCHS 2>&1 | tee -a "$LOG_FILE"

log "======================================"
log "  Sequential 2-Phase Training Complete"
log "======================================"

if [ $SKIP_DEMO -eq 0 ]; then
    log ">>> Launching Visual Comparison..."
    LATEST_RUN_PHASE2=$(ls -td runs/BddDataset/*/ | head -n 1 | sed 's|/$||')
    FINAL_WEIGHTS="$LATEST_RUN_PHASE2/epoch-${EPOCHS}.pth"
    
    if [ -f "$FINAL_WEIGHTS" ]; then
        cd "$PROJECT_ROOT"
        bash scripts/compare_models.sh "$PROJECT_ROOT/models/yolop/retrained_yolop_models/$FINAL_WEIGHTS" "visual_test_phase2" 2>&1 | tee -a "$LOG_FILE"
    else
        log "Warning: Could not find final weights at $FINAL_WEIGHTS for visual comparison."
    fi
fi
