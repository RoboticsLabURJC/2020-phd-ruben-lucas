#!/usr/bin/env bash

# 1. Lower HSV augmentation so contrast remains sharp for Lane Lines
sed -i 's/_C.DATASET.HSV_V = 0.8/_C.DATASET.HSV_V = 0.2/g' models/yolop/retrained_yolop_models/lib/config/carla.py

# 2. Restore normal Lane Line confidence penalty
sed -i 's/_C.LOSS.SEG_POS_WEIGHT = 0.2/_C.LOSS.SEG_POS_WEIGHT = 0.8/g' models/yolop/retrained_yolop_models/lib/config/carla.py

# 3. Maintain the Drivable Area gap-filling weight
sed -i 's/_C.LOSS.DA_SEG_GAIN = 0.8/_C.LOSS.DA_SEG_GAIN = 0.8/g' models/yolop/retrained_yolop_models/lib/config/carla.py

# 4. Use the Shadow-Mastered model (retrained_6) as the base
# We know the folder from our earlier checks: _2026-05-22-18-53
ROBUST_MODEL="models/yolop/retrained_yolop_models/runs/BddDataset/_2026-05-22-18-53/epoch-30.pth"

# 5. Launch the Final Lane-Only Polish
bash scripts/training/train_yolop.sh \
    --skip-conversion \
    --lane-only \
    --epochs 50 \
    --pretrained "$ROBUST_MODEL" > scripts/excellence_polish.out 2>&1
