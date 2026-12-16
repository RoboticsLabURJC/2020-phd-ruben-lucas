#!/usr/bin/env bash

# Full end-to-end automation pipeline for YOLOP on CARLA

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

cd "$PROJECT_ROOT"

# Parse arguments
TOWNS_STR="Town01,Town02,Town03,Town04"
CARLA_PORT=2000
INCLUDE_LL=0
MULANE_PATH="datasets/MuLane"
TASK_ARGS=""

LOG_FILE="$SCRIPT_DIR/train.log"

log() {
    local msg="[$(date +'%Y-%m-%d %H:%M:%S')] $1"
    echo "$msg" | tee -a "$LOG_FILE"
}

while [[ "$#" -gt 0 ]]; do
    PARAM=$(echo "$1" | xargs)
    case $PARAM in
        --towns) TOWNS_STR="$2"; shift ;;
        --port) CARLA_PORT="$2"; shift ;;
        --include-ll) INCLUDE_LL=1 ;;
        --mulane-path) MULANE_PATH="$2"; shift ;;
        --lane-only) TASK_ARGS="$TASK_ARGS --lane-only" ;;
        --drivable-only) TASK_ARGS="$TASK_ARGS --drivable-only" ;;
        --epochs) TASK_ARGS="$TASK_ARGS --epochs $2"; shift ;;
        *) log "Unknown parameter passed: '$PARAM'"; exit 1 ;;
    esac
    shift
done

IFS=',' read -r -a TOWNS <<< "$TOWNS_STR"

log "======================================"
log "    YOLOPv2-Carla Full Pipeline       "
log "======================================"

# 1. Collect Data across specified towns to ensure diversity
log "[1/3] Collecting frames across Towns (${TOWNS_STR}) on port ${CARLA_PORT}..."

# Clean up raw data for the specifically requested towns to start fresh
for TOWN in "${TOWNS[@]}"; do
    log "Cleaning up existing raw data for $TOWN..."
    rm -rf "datasets/raw_data/$TOWN"
done

# Run each town in a completely isolated Python process
for TOWN in "${TOWNS[@]}"; do
    log "======================================"
    log "Starting Data Collection for $TOWN"
    log "======================================"
    
    python3 -u scripts/dataset_builder/collection/collect_data.py \
        --host 127.0.0.1 \
        --port $CARLA_PORT \
        --towns $TOWN \
        --frames 1000 \
        --out_dir datasets/raw_data 2>&1 | awk '{ print "[" strftime("%Y-%m-%d %H:%M:%S") "]", $0; fflush(); }' | tee -a "$LOG_FILE"

    # Check for core dumps / C++ exceptions
    if [ $? -ne 0 ]; then
        log "Warning: Python process crashed during $TOWN."
        log "Waiting 15 seconds for CARLA server to stabilize before the next map..."
        sleep 15
    else
        log "Success: Finished gathering data for $TOWN. Proceeding..."
        sleep 5
    fi
done

# 2. Convert Data
log "[2/3] Converting dataset to YOLOP format for towns: ${TOWNS_STR}..."
CONV_ARGS="--input_dir datasets/raw_data --output_dir datasets/yolop_dataset --towns $TOWNS_STR"
if [ $INCLUDE_LL -eq 1 ]; then
    CONV_ARGS="$CONV_ARGS --include_ll"
fi

python3 -u scripts/dataset_builder/conversion/convert_to_yolop.py $CONV_ARGS 2>&1 | awk '{ print "[" strftime("%Y-%m-%d %H:%M:%S") "]", $0; fflush(); }' | tee -a "$LOG_FILE"

if [ $? -ne 0 ]; then
    log "Error during data conversion. Aborting pipeline."
    exit 1
fi

# 3. Train
log "[3/3] Starting Training Phase..."
TRAIN_ARGS="--skip-conversion"
if [ $INCLUDE_LL -eq 1 ]; then
    TRAIN_ARGS="$TRAIN_ARGS --include-ll"
else
    TRAIN_ARGS="$TRAIN_ARGS --mulane-path $MULANE_PATH"
fi

TRAIN_ARGS="$TRAIN_ARGS $TASK_ARGS"

bash scripts/training/train_yolop.sh $TRAIN_ARGS

log "======================================"
log "    Pipeline Execution Completed      "
log "======================================"
