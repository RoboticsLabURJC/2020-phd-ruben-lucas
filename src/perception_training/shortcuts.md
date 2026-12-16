# YOLOPv2-Carla Command Shortcuts

### 1. Hybrid Retraining (CARLA + TuLane)
Use this to maximize lane line performance in CARLA by combining synthetic and real data.
```bash
bash scripts/train_hybrid_tulane.sh
```

### 2. Phase 2 Only Retraining
Use this to specifically target Lane Lines if you already have valid Phase 1 weights.
```bash
bash scripts/retrain_phase2.sh --epochs 50
```

### 3. Track Training Progress (Logs)
Use these commands to watch the training happen in real-time.

Watch the main bash script log (shows data conversion and setup):
```bash
tail -f scripts/hybrid_tulane_train.log
```

Watch the active PyTorch training log (loss, speed, epochs):
```bash
# This automatically finds and tails the newest YOLOP log file
tail -f $(ls -td models/yolop/retrained_yolop_models/runs/BddDataset/* | head -n 1)/*_train.log
```

### 4. Inference Demo
Run the model on a folder of images to see visual results.
```bash
python3 models/yolop/retrained_yolop_models/tools/demo.py \
    --source scripts/manual_tests/ \
    --weights models/yolop/retrained_yolop_models/weights/End-to-end.pth \
    --save-dir scripts/manual_tests_result/
```
*Note: Replace `--weights` with your new model path to check your training progress.*

### 5. Visual Comparison of Models
Generate a side-by-side comparison of Ground Truth, Original YOLOP, and your Retrained Model.
```bash
bash scripts/compare_models.sh <path_to_your_model.pth> <output_folder_name>
```
*Example:*
```bash
bash scripts/compare_models.sh models/yolop/retrained_yolop_models/runs/BddDataset/_2026-04-23-21-23/epoch-100.pth final_comparison
```

### 6. Precision Polish
Run this after a long training session to surgically refine the lane boundaries at a very low learning rate.
```bash
bash scripts/precision_polish.sh
```