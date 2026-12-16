#!/usr/bin/env bash

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

if [ -z "$1" ]; then
    echo "Usage: bash scripts/compare_models.sh <path_to_new_weights.pth>"
    exit 1
fi

NEW_WEIGHTS="$1"
BASELINE_WEIGHTS="$PROJECT_ROOT/models/yolop/retrained_yolop_models/weights/End-to-end.pth"

# Run the master unified benchmark script
python3 scripts/benchmark_one_model.py "$BASELINE_WEIGHTS" "$NEW_WEIGHTS"
