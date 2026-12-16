#!/usr/bin/env bash

# Automated Retraining Orchestrator Flow
# Monitors the background collection process, prepares the YOLOP failures dataset,
# and triggers Phase 2 Lane Lines retraining once complete.

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="/home/ruben/Desktop/unibotics/src/yolopV2-Carla"
cd "$PROJECT_ROOT"

COLLECTION_PID=$1
if [ -z "$COLLECTION_PID" ]; then
    echo "Usage: bash scripts/run_automated_retrain_flow.sh <collection_pid>"
    exit 1
fi

echo "=========================================================="
echo " Starting Automated Retraining Orchestrator Flow          "
echo " Monitoring Collection PID: $COLLECTION_PID"
echo "=========================================================="

# 1. Wait for collection process to finish
while kill -0 "$COLLECTION_PID" 2>/dev/null; do
    sleep 15
done

echo ">>> [1/3] Data Collection Complete. Compiling failures YOLOP dataset..."
/home/ruben/Desktop/unibotics/src/RL-Studio/.newEnv/bin/python3 scripts/dataset_builder/conversion/prepare_failures_dataset.py

echo ">>> [2/3] Failure YOLOP Dataset successfully compiled. Starting Phase 2 Retraining..."
# Run Phase 2 retraining using our retrained_v1.pth weights as the base, training on failures_yolop_dataset
bash scripts/training/retrain_phase2.sh \
    --weights models/yolop/retrained_yolop_models/weights/retrained_v1.pth \
    --dataset_dir datasets/failures_yolop_dataset \
    --epochs 30 \
    --lr 0.00005

echo ">>> [3/3] Training complete!"
echo "=========================================================="
echo " Automated Retraining Flow Completed Successfully!        "
echo "=========================================================="
