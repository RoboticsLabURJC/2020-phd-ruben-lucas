#!/usr/bin/env bash

# Lower learning rate dramatically for a fine-tune polish
sed -i 's/_C.TRAIN.LR0 = 0.00005/_C.TRAIN.LR0 = 0.00001/g' models/yolop/retrained_yolop_models/lib/config/carla.py
sed -i 's/cfg.TRAIN.LR0 = 0.00005/cfg.TRAIN.LR0 = 0.00001/g' models/yolop/retrained_yolop_models/lib/config/carla.py

# Launch training using the script
bash scripts/train.sh \
    --skip-conversion \
    --da-head-only \
    --epochs 30 \
    --pretrained models/yolop/retrained_yolop_models/weights/drivable_refinement_End-to-end.pth

# Restore learning rate
sed -i 's/_C.TRAIN.LR0 = 0.00001/_C.TRAIN.LR0 = 0.00005/g' models/yolop/retrained_yolop_models/lib/config/carla.py
sed -i 's/cfg.TRAIN.LR0 = 0.00001/cfg.TRAIN.LR0 = 0.00005/g' models/yolop/retrained_yolop_models/lib/config/carla.py
