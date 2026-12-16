#!/usr/bin/env bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"

LOG_FILE="$SCRIPT_DIR/ultimate_sequential.log"
> "$LOG_FILE"
log() { echo "[$(date +'%H:%M:%S')] $1" | tee -a "$LOG_FILE"; }

log "=========================================================="
log " ULTIMATE SEQUENTIAL PIPELINE (Unfrozen Encoder -> Fixed LL)"
log "=========================================================="

# Set dataset config to use our curvy balanced set
sed -i 's/yolop_hard_negatives/yolop_curvy_balanced/g' models/yolop/retrained_yolop_models/lib/config/carla.py
sed -i 's/yolop_hard_negatives/yolop_curvy_balanced/g' models/yolop/retrained_yolop_models/lib/config/default.py

# =========================================================================
# PHASE 1: Drivable Area & ENCODER Tuning (Unfrozen Backbone)
# =========================================================================
log ">>> PHASE 1: Training Encoder + Drivable Area Head..."

# Ensure we start from the clean BDD100k baseline so the Encoder learns CARLA from scratch
sed -i 's|_C\.MODEL\.PRETRAINED = .*|_C.MODEL.PRETRAINED = "weights/End-to-end.pth"|' models/yolop/retrained_yolop_models/lib/config/carla.py

# Using the built-in --drivable-only flag. 
# As we verified earlier, this trains Encoder + DA Head, while freezing the LL Head.
bash scripts/train.sh \
    --skip-conversion \
    --drivable-only \
    --epochs 50 2>&1 | tee -a "$LOG_FILE"

# Find the best weights from Phase 1
LATEST_RUN_P1=$(ls -td models/yolop/retrained_yolop_models/runs/BddDataset/*/ | head -n 1 | sed 's|/$||')
PHASE1_WEIGHTS="$LATEST_RUN_P1/epoch-50.pth"

if [ ! -f "$PHASE1_WEIGHTS" ]; then
    log "ERROR: Phase 1 weights not found at $PHASE1_WEIGHTS. Aborting Phase 2."
    exit 1
fi
log ">>> PHASE 1 Complete. Encoder has 'CARLA Eyes'. Weights saved to $PHASE1_WEIGHTS"


# =========================================================================
# PHASE 2: Rebuilding Lane Lines (Frozen Encoder)
# =========================================================================
log ">>> PHASE 2: Training Lane Lines ONLY (Locking the new CARLA Encoder)..."

# Now we start from the Phase 1 weights we just created
sed -i "s|_C\.MODEL\.PRETRAINED = .*|_C.MODEL.PRETRAINED = \"$PHASE1_WEIGHTS\"|" models/yolop/retrained_yolop_models/lib/config/carla.py

# Using --lane-only. 
# This freezes the Encoder (preserving Phase 1's CARLA eyes) and DA Head, and ONLY trains the LL Head.
bash scripts/train.sh \
    --skip-conversion \
    --lane-only \
    --epochs 50 2>&1 | tee -a "$LOG_FILE"

log "=========================================================="
log " ULTIMATE SEQUENTIAL PIPELINE COMPLETE!"
log "=========================================================="

# Clean up visualizations to save space
bash scripts/cleanup_runs.sh