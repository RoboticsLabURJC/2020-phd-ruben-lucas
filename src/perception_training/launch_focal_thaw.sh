#!/usr/bin/env bash

# 1. Activate Focal Loss (Gamma = 2.0)
sed -i 's/_C.LOSS.FL_GAMMA = 0.0/_C.LOSS.FL_GAMMA = 2.0/g' models/yolop/retrained_yolop_models/lib/config/carla.py

# 2. Lower Learning Rate to a "micro-polish" level to protect existing features
sed -i 's/_C.TRAIN.LR0 = 0.0001/_C.TRAIN.LR0 = 0.000005/g' models/yolop/retrained_yolop_models/lib/config/carla.py
sed -i 's/_C.TRAIN.LR0 = 0.00005/_C.TRAIN.LR0 = 0.000005/g' models/yolop/retrained_yolop_models/lib/config/carla.py

# 3. Base it on the Excellence model
EXCELLENCE_MODEL="models/yolop/retrained_yolop_models/runs/BddDataset/_2026-05-24-13-04/epoch-50.pth"

# 4. Launch the Thawing Pass (No frozen flags!)
bash scripts/training/train_yolop.sh \
    --skip-conversion \
    --epochs 20 \
    --pretrained "$EXCELLENCE_MODEL" > scripts/focal_thaw.out 2>&1

# 5. Restore settings for future runs
sed -i 's/_C.LOSS.FL_GAMMA = 2.0/_C.LOSS.FL_GAMMA = 0.0/g' models/yolop/retrained_yolop_models/lib/config/carla.py
sed -i 's/_C.TRAIN.LR0 = 0.000005/_C.TRAIN.LR0 = 0.0001/g' models/yolop/retrained_yolop_models/lib/config/carla.py
