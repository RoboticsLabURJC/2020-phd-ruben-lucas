#!/usr/bin/env bash

# 1. Activate Focal Loss (Gamma = 2.0) to aggressively target shadow gaps
sed -i 's/_C.LOSS.FL_GAMMA = 0.0/_C.LOSS.FL_GAMMA = 2.0/g' models/yolop/retrained_yolop_models/lib/config/carla.py

# 2. Lower Learning Rate to a "micro-polish" level
sed -i 's/_C.TRAIN.LR0 = 0.0001/_C.TRAIN.LR0 = 0.00001/g' models/yolop/retrained_yolop_models/lib/config/carla.py
sed -i 's/_C.TRAIN.LR0 = 0.00005/_C.TRAIN.LR0 = 0.00001/g' models/yolop/retrained_yolop_models/lib/config/carla.py

# 3. Ensure the bug override is in place (don't delete Det Head)
sed -i 's/_C.TRAIN.ENC_SEG_ONLY = True/_C.TRAIN.ENC_SEG_ONLY = False/g' models/yolop/retrained_yolop_models/lib/config/default.py
sed -i 's/_C.TRAIN.ENC_SEG_ONLY = True/_C.TRAIN.ENC_SEG_ONLY = False/g' models/yolop/retrained_yolop_models/lib/config/carla.py

# 4. Base it on the M7 Excellence model
M7_MODEL="/home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/envs/carla/utils/yolop/weights/retrained_7_excellence_2026_05_24.pth"

# 5. Launch the SURGICAL Thawing Pass
# CRITICAL: We use --da-head-only. This freezes the Encoder and Lane Lines!
bash scripts/training/train_yolop.sh \
    --skip-conversion \
    --da-head-only \
    --epochs 20 \
    --pretrained "$M7_MODEL" > scripts/surgical_focal.out 2>&1

# 6. Restore settings
sed -i 's/_C.LOSS.FL_GAMMA = 2.0/_C.LOSS.FL_GAMMA = 0.0/g' models/yolop/retrained_yolop_models/lib/config/carla.py
sed -i 's/_C.TRAIN.LR0 = 0.00001/_C.TRAIN.LR0 = 0.0001/g' models/yolop/retrained_yolop_models/lib/config/carla.py
sed -i 's/_C.TRAIN.ENC_SEG_ONLY = False/_C.TRAIN.ENC_SEG_ONLY = True/g' models/yolop/retrained_yolop_models/lib/config/default.py
