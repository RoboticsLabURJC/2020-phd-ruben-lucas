#!/bin/bash

LOG_FILE="continuous_pipeline.log"

echo "==========================================================" > $LOG_FILE
echo "[$(date)] STEP 1: Starting Dataset Conversion" >> $LOG_FILE
echo "==========================================================" >> $LOG_FILE

python3 data_conversion/convert_to_yolop.py \
    --input_dir datasets/raw_data \
    --output_dir datasets/yolop_dataset_continuous \
    --include_ll >> $LOG_FILE 2>&1

if [ $? -ne 0 ]; then
    echo "[$(date)] ERROR: Dataset conversion failed! Check the logs above." >> $LOG_FILE
    exit 1
fi

echo "[$(date)] Dataset conversion successful." >> $LOG_FILE
echo "" >> $LOG_FILE
echo "==========================================================" >> $LOG_FILE
echo "[$(date)] STEP 2: Starting Phase 2 Retraining" >> $LOG_FILE
echo "==========================================================" >> $LOG_FILE

bash scripts/retrain_phase2.sh \
    --dataset_dir datasets/yolop_dataset_continuous \
    --epochs 50 \
    --lr 0.00005 >> $LOG_FILE 2>&1

if [ $? -ne 0 ]; then
    echo "[$(date)] ERROR: Phase 2 Retraining failed! Check the logs above." >> $LOG_FILE
    exit 1
fi

echo "==========================================================" >> $LOG_FILE
echo "[$(date)] SUCCESS: Entire pipeline finished!" >> $LOG_FILE
echo "==========================================================" >> $LOG_FILE
