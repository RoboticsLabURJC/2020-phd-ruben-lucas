#!/usr/bin/env bash

# Training Script for YOLOP on CARLA data

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

cd "$PROJECT_ROOT"

# Parse arguments
TOWNS_STR=""
SKIP_CONVERSION=0
SKIP_DEMO=0
MULANE_PATH="datasets/MuLane" # Default expected path
INCLUDE_LL=0
TRAIN_ARGS=""

LOG_FILE="$SCRIPT_DIR/train.log"

log() {
    local msg="[$(date +'%Y-%m-%d %H:%M:%S')] $1"
    echo "$msg" | tee -a "$LOG_FILE"
}

while [[ "$#" -gt 0 ]]; do
    PARAM=$(echo "$1" | xargs)
    case $PARAM in
        --towns) TOWNS_STR="$2"; shift ;;
        --skip-conversion) SKIP_CONVERSION=1 ;;
        --skip-demo) SKIP_DEMO=1 ;;
        --mulane-path) MULANE_PATH="$2"; shift ;;
        --include-ll) INCLUDE_LL=1 ;;
        --pretrained) PRETRAINED_PATH="$2"; shift ;;
        --lane-only) TRAIN_ARGS="$TRAIN_ARGS --lane-only" ;;
        --drivable-only) TRAIN_ARGS="$TRAIN_ARGS --drivable-only" ;;
        --da-head-only) TRAIN_ARGS="$TRAIN_ARGS --da-head-only" ;;
        --epochs) TRAIN_ARGS="$TRAIN_ARGS --epochs $2"; shift ;;
        *) log "Unknown parameter passed: '$PARAM'"; exit 1 ;;
    esac
    shift
done

if [ -n "$PRETRAINED_PATH" ]; then
    log ">> Updating default.py to load custom weights from: $PRETRAINED_PATH"
    sed -i "s|_C\.MODEL\.PRETRAINED = .*|_C.MODEL.PRETRAINED = \"$PRETRAINED_PATH\"|" models/yolop/retrained_yolop_models/lib/config/default.py
fi

log "======================================"
log "    YOLOPv2-Carla Training Restart    "
log "======================================"

# 1. Handle Dataset Preparation
if [ $SKIP_CONVERSION -eq 0 ]; then
    log ">> Preparing YOLOP dataset..."
    
    # If towns were specified, use them. If not, use all available towns in raw_data
    CONV_ARGS="--input_dir datasets/raw_data --output_dir datasets/yolop_dataset"
    if [ -n "$TOWNS_STR" ]; then
        CONV_ARGS="$CONV_ARGS --towns $TOWNS_STR"
    fi
    
    # Include LL from CARLA only if explicitly requested
    if [ $INCLUDE_LL -eq 1 ]; then
        log ">> Including CARLA Lane Line annotations..."
        CONV_ARGS="$CONV_ARGS --include_ll"
    else
        log ">> Using CARLA only for Drivable Area (Lane Lines will be imported from MuLane)..."
    fi

    python3 -u data_conversion/convert_to_yolop.py $CONV_ARGS 2>&1 | awk '{ print "[" strftime("%Y-%m-%d %H:%M:%S") "]", $0; fflush(); }' | tee -a "$LOG_FILE"
        
    if [ $? -ne 0 ]; then
        log "Error during data conversion. Aborting training."
        exit 1
    fi

    # 2. Integrate External Datasets for Lane Lines if CARLA LL was not included
    if [ $INCLUDE_LL -eq 0 ]; then
        if [ -d "$MULANE_PATH" ]; then
            python3 scripts/merge_external_dataset.py --external_path "$MULANE_PATH" --yolop datasets/yolop_dataset 2>&1 | awk '{ print "[" strftime("%Y-%m-%d %H:%M:%S") "]", $0; fflush(); }' | tee -a "$LOG_FILE"
        else
            log "Warning: MuLane path '$MULANE_PATH' not found. Training will proceed with empty LL masks."
        fi
    fi
else
    log ">> Skipping data conversion. Training on existing dataset..."
fi

# 3. Kill any currently running training process
if [ -f "$SCRIPT_DIR/train.pid" ]; then
    OLD_PID=$(cat "$SCRIPT_DIR/train.pid")
    if ps -p $OLD_PID > /dev/null; then
        log "[1/4] Stopping existing training process (PID: $OLD_PID)..."
        kill -9 $OLD_PID 2>/dev/null
    else
        log "[1/4] No active training process found."
    fi
    rm -f "$SCRIPT_DIR/train.pid"
else
    log "[1/4] No active training process found."
fi

# 4. Generate dummy JSON annotations to satisfy the YOLOP object detection loader
log "[2/4] Verifying and generating dummy Object Detection annotations..."
mkdir -p "$SCRIPT_DIR/data_conversion/yolop_dataset/det_annotations/train"
mkdir -p "$SCRIPT_DIR/data_conversion/yolop_dataset/det_annotations/val"

for img in "$SCRIPT_DIR"/data_conversion/yolop_dataset/images/train/*.png; do
    if [ -f "$img" ]; then
        filename=$(basename -- "$img")
        echo '{"frames": [{"objects": []}]}' > "$SCRIPT_DIR/data_conversion/yolop_dataset/det_annotations/train/${filename%.*}.json"
    fi
done

for img in "$SCRIPT_DIR"/data_conversion/yolop_dataset/images/val/*.png; do
    if [ -f "$img" ]; then
        filename=$(basename -- "$img")
        echo '{"frames": [{"objects": []}]}' > "$SCRIPT_DIR/data_conversion/yolop_dataset/det_annotations/val/${filename%.*}.json"
    fi
done

# 5. Navigate to the training directory
log "[3/4] Preparing YOLOP environment..."
cd "$PROJECT_ROOT/models/yolop/retrained_yolop_models"

# 6. Launch the training script
log "[4/4] Launching YOLOP training... (Args: $TRAIN_ARGS)"
log "Note: Training is running in the foreground so you can view logs. Press Ctrl+C to stop."
python3 tools/train.py $TRAIN_ARGS 2>&1 | awk '{ print "[" strftime("%Y-%m-%d %H:%M:%S") "]", $0; fflush(); }' | tee -a "$LOG_FILE"
TRAIN_PID=$!
echo $TRAIN_PID > "$SCRIPT_DIR/train.pid"

log "======================================"
log "SUCCESS: Training process finished!"
log "======================================"

# =========================================================================
# VISUAL COMPARISON
# =========================================================================
if [ $SKIP_DEMO -eq 0 ]; then
    log ">>> Launching Visual Comparison..."
    # Identify the correct weights to use
    # If --epochs was provided, use that. Otherwise default to 50 (or whatever YOLOP defaults to)
    EPOCH_COUNT=$(echo "$TRAIN_ARGS" | grep -oP '(?<=--epochs )\d+' || echo "50")
    
    cd "$PROJECT_ROOT/models/yolop/retrained_yolop_models"
    LATEST_RUN=$(ls -td runs/BddDataset/* | head -n 1)
    FINAL_WEIGHTS="$LATEST_RUN/epoch-${EPOCH_COUNT}.pth"
    
    # Convert to absolute path so compare_models.sh doesn't get confused
    ABSOLUTE_WEIGHTS="$PROJECT_ROOT/models/yolop/retrained_yolop_models/$FINAL_WEIGHTS"
    
    if [ -f "$ABSOLUTE_WEIGHTS" ]; then
        cd "$PROJECT_ROOT"
        bash scripts/compare_models.sh "$ABSOLUTE_WEIGHTS" 2>&1 | tee -a "$LOG_FILE"
    else
        log "Warning: Could not find final weights at $ABSOLUTE_WEIGHTS for visual comparison."
    fi
else
    log ">>> Skipping visual comparison (--skip-demo provided)."
fi
