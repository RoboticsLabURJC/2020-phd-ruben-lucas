#!/usr/bin/env bash

# Helper script to launch TensorBoard for visualizing YOLOP training metrics

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "======================================"
echo "    Launching TensorBoard             "
echo "======================================"
echo "Go to: http://localhost:6006 in your browser"
echo "(Press Ctrl+C to stop the server)"
echo "======================================"

tensorboard --logdir "$PROJECT_ROOT/models/yolop/retrained_yolop_models/runs" --port 6006
