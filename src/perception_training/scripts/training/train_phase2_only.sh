#!/usr/bin/env bash
# Phase 2 ONLY (Lane Lines)

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

TOWNS_STR="Town01_Hard_LL"
TULANE_PATH="CARLALANE_dataset/CARLANE/TuLane"
EPOCHS=10
LR_OVERRIDE="0.00001"
BASE_WEIGHTS=""

while [[ "$#" -gt 0 ]]; do
    PARAM=$(echo "$1" | xargs)
    case $PARAM in
        --towns) TOWNS_STR="$2"; shift ;;
        --tulane-path) TULANE_PATH="$2"; shift ;;
        --epochs) EPOCHS="$2"; shift ;;
        --lr) LR_OVERRIDE="$2"; shift ;;
        --weights) BASE_WEIGHTS="$2"; shift ;;
        *) echo "Unknown parameter passed: '$PARAM'"; exit 1 ;;
    esac
    shift
done

if [ -z "$BASE_WEIGHTS" ]; then
    echo "Error: You must provide the weights from Phase 1 using --weights"
    exit 1
fi

LOG_FILE="$SCRIPT_DIR/phase2_only.log"
> "$LOG_FILE"

log() {
    local msg="[$(date +'%Y-%m-%d %H:%M:%S')] $1"
    echo "$msg" | tee -a "$LOG_FILE"
}

log "================================================="
log "  Phase 2 ONLY Training (Lane Lines)             "
log "  Towns: $TOWNS_STR | Epochs: $EPOCHS            "
log "  Weights: $BASE_WEIGHTS                         "
log "================================================="

# Set LR
log "Applying learning rate override: $LR_OVERRIDE"
sed -i "s|_C\.TRAIN\.LR0 = .*|_C.TRAIN.LR0 = $LR_OVERRIDE|" "$PROJECT_ROOT/models/yolop/retrained_yolop_models/lib/config/carla.py"

# Lower batch size to prevent CUDA OOM
sed -i "s|_C\.TRAIN\.BATCH_SIZE_PER_GPU = .*|_C.TRAIN.BATCH_SIZE_PER_GPU = 2|" "$PROJECT_ROOT/models/yolop/retrained_yolop_models/lib/config/carla.py"
sed -i "s|_C\.TEST\.BATCH_SIZE_PER_GPU = .*|_C.TEST.BATCH_SIZE_PER_GPU = 2|" "$PROJECT_ROOT/models/yolop/retrained_yolop_models/lib/config/carla.py"

# Convert to absolute path and verify file existence
if [ ! -f "$BASE_WEIGHTS" ]; then
    if [ -f "$PROJECT_ROOT/$BASE_WEIGHTS" ]; then
        BASE_WEIGHTS="$PROJECT_ROOT/$BASE_WEIGHTS"
    else
        log "ERROR: Weights file '$BASE_WEIGHTS' not found!"
        exit 1
    fi
fi
ABS_WEIGHTS=$(realpath "$BASE_WEIGHTS")

# Update config to load Phase 1 weights
log "Setting pretrained model to: $ABS_WEIGHTS"
# Need to use an absolute path or correct relative path for the config
sed -i "s|_C\.MODEL\.PRETRAINED = .*|_C.MODEL.PRETRAINED = \"$ABS_WEIGHTS\"|" "$PROJECT_ROOT/models/yolop/retrained_yolop_models/lib/config/carla.py"

log ">>> Preparing Data Environment..."
rm -rf datasets/yolop_dataset/*
mkdir -p datasets/yolop_dataset/images/{train,val}
mkdir -p datasets/yolop_dataset/da_seg_annotations/{train,val}
mkdir -p datasets/yolop_dataset/ll_seg_annotations/{train,val}
mkdir -p datasets/yolop_dataset/det_annotations/{train,val}

log ">>> Converting CARLA data WITH Lane Line Pseudo-Labels..."
python3 -u data_conversion/convert_to_yolop.py \
    --input_dir datasets/raw_data \
    --output_dir datasets/yolop_dataset \
    --towns "$TOWNS_STR" \
    --include_ll 2>&1 | tee -a "$LOG_FILE"

# NOTE: We skip integrating TuLane here because the goal is to fine-tune 
# specifically on the hard CARLA examples. If we dilute this 30-image batch
# with thousands of TuLane images, the fine-tuning effect will be lost.

log ">>> Generating dummy Object Detection annotations..."
mkdir -p datasets/yolop_dataset/det_annotations/train
mkdir -p datasets/yolop_dataset/det_annotations/val
for split in train val; do
    for img_path in datasets/yolop_dataset/images/$split/*.png; do
        if [ -f "$img_path" ]; then
            filename=$(basename -- "$img_path")
            basename_no_ext="${filename%.*}"
            echo '{"frames": [{"objects": []}]}' > "datasets/yolop_dataset/det_annotations/$split/${basename_no_ext}.json"
        fi
    done
done

log ">>> Launching Training (Lane Lines ONLY, Encoder Frozen)..."
cd "$PROJECT_ROOT/models/yolop/retrained_yolop_models"
python3 tools/train.py --lane-only --epochs $EPOCHS 2>&1 | tee -a "$LOG_FILE"

LATEST_RUN=$(ls -td runs/BddDataset/*/ | head -n 1 | sed 's|/$||')
FINAL_WEIGHTS="$LATEST_RUN/epoch-${EPOCHS}.pth"
log ">>> Training complete. Best weights should be at: $FINAL_WEIGHTS"
