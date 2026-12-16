#!/usr/bin/env bash

# Script to clean up YOLOP training runs
# 1. Removes the 'visualization' folder in every run
# 2. Removes all .pth files except the one with the highest epoch number in each run

RUNS_DIR="models/yolop/retrained_yolop_models/runs/BddDataset"

if [ ! -d "$RUNS_DIR" ]; then
    echo "Directory $RUNS_DIR not found."
    exit 1
fi

echo "Starting cleanup in $RUNS_DIR..."

for run in "$RUNS_DIR"/*; do
    if [ -d "$run" ]; then
        run_name=$(basename "$run")
        echo "Processing run: $run_name"
        
        # 1. Remove visualizations
        if [ -d "$run/visualization" ]; then
            echo "  Removing visualization folder..."
            rm -rf "$run/visualization"
        fi
        
        # 2. Handle models
        # Find the highest epoch number using a simple loop to avoid subshells if needed
        # but here we are in a bash script file, not a direct command.
        last_epoch_file=$(ls "$run"/epoch-*.pth 2>/dev/null | sort -V | tail -n 1)
        
        if [ -n "$last_epoch_file" ]; then
            last_epoch_name=$(basename "$last_epoch_file")
            echo "  Keeping latest model: $last_epoch_name"
            
            # Remove all other epoch-*.pth files
            for pth in "$run"/epoch-*.pth; do
                if [ "$pth" != "$last_epoch_file" ]; then
                    rm "$pth"
                fi
            done
            
            # Remove final_state.pth since we have the epoch-N.pth
            if [ -f "$run/final_state.pth" ]; then
                rm "$run/final_state.pth"
            fi
        else
            echo "  No epoch-*.pth files found in this run."
        fi
    fi
done

echo "Cleanup complete."
