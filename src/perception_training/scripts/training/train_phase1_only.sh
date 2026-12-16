#!/usr/bin/env bash
# Phase 1 ONLY (Drivable Area)

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

TOWNS_STR="Town01"
EPOCHS=10
LR_OVERRIDE=""
BASE_WEIGHTS="weights/End-to-end.pth"

while [[ "$#" -gt 0 ]]; do
    PARAM=$(echo "$1" | xargs)
    case $PARAM in
        --towns) TOWNS_STR="$2"; shift ;;
        --epochs) EPOCHS="$2"; shift ;;
        --lr) LR_OVERRIDE="$2"; shift ;;
        --weights) BASE_WEIGHTS="$2"; shift ;;
        *) echo "Unknown parameter passed: '$PARAM'"; exit 1 ;;
    esac
    shift
done

LOG_FILE="$SCRIPT_DIR/phase1_only.log"
> "$LOG_FILE"

log() {
    local msg="[$(date +'%Y-%m-%d %H:%M:%S')] $1"
    echo "$msg" | tee -a "$LOG_FILE"
}

log "================================================="
log "  Phase 1 ONLY Training (Drivable Area)          "
log "  Towns: $TOWNS_STR | Epochs: $EPOCHS            "
log "  Weights: $BASE_WEIGHTS                         "
log "================================================="

# Set LR if override provided
if [ -n "$LR_OVERRIDE" ]; then
    log "Applying learning rate override: $LR_OVERRIDE"
    sed -i "s|_C\.TRAIN\.LR0 = .*|_C.TRAIN.LR0 = $LR_OVERRIDE|" "$PROJECT_ROOT/models/yolop/retrained_yolop_models/lib/config/carla.py"
fi

# Lower batch size to prevent CUDA OOM
sed -i "s|_C\.TRAIN\.BATCH_SIZE_PER_GPU = .*|_C.TRAIN.BATCH_SIZE_PER_GPU = 4|" "$PROJECT_ROOT/models/yolop/retrained_yolop_models/lib/config/carla.py"
sed -i "s|_C\.TEST\.BATCH_SIZE_PER_GPU = .*|_C.TEST.BATCH_SIZE_PER_GPU = 4|" "$PROJECT_ROOT/models/yolop/retrained_yolop_models/lib/config/carla.py"
sed -i "s|_C\.WORKERS = .*|_C.WORKERS = 8|" "$PROJECT_ROOT/models/yolop/retrained_yolop_models/lib/config/carla.py"

# Reset PRETRAINED weights to ensure we start from the checkpoint
sed -i "s|_C\.MODEL\.PRETRAINED = .*|_C.MODEL.PRETRAINED = \"$BASE_WEIGHTS\"|" "$PROJECT_ROOT/models/yolop/retrained_yolop_models/lib/config/carla.py"

log ">>> Preparing CARLA Drivable Area Dataset..."
python3 -u data_conversion/convert_to_yolop.py \
    --input_dir datasets/raw_data \
    --output_dir datasets/yolop_dataset \
    --towns "$TOWNS_STR" 2>&1 | tee -a "$LOG_FILE"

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

log ">>> Launching Training (Encoder + Drivable Area)..."
cd "$PROJECT_ROOT/models/yolop/retrained_yolop_models"
python3 tools/train.py --drivable-only --epochs $EPOCHS 2>&1 | tee -a "$LOG_FILE"

LATEST_RUN=$(ls -td runs/BddDataset/*/ | head -n 1 | sed 's|/$||')
PHASE1_WEIGHTS="$LATEST_RUN/epoch-${EPOCHS}.pth"
log ">>> Training complete. Best weights should be at: $PHASE1_WEIGHTS"
