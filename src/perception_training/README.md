# Perception Training — YOLOP Fine-Tuning & Evaluation

Two-phase sequential YOLOP fine-tuning and evaluation pipeline for Table 3 of *"Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms"* (see the [main README](../../README.md)).

Only the YOLOP scripts and `models/yolop/` belong to this paper. `models/other_models/` (SegFormer, PersFormer, MapTR) and `scripts/training/autonomous_optimizer.py` are separate experiments and can be ignored.

## Dataset & Training Setup

- **Training set:** 4,000 CARLA frames (`Town01`, `Town03`, `Town04`, 1280×720, $\text{FOV}_h = 110^\circ$, 80/20 train/val split with `random_state=42`) combined with real-world **TuLane** samples.
- **Test set (unseen):** 1,000 CARLA frames from `Town02`, `Town06`, and `Town10HD` (94.44% DA IoU, 31.28% LL IoU, 76.11% Global mIoU) and 2,000 TuLane images (38.92% LL IoU).
- **Two-phase sequential fine-tuning:**
  1. **Phase 1:** Fine-tunes the Encoder + Drivable Area head on CARLA.
  2. **Phase 2:** Freezes the Encoder, Drivable Area head, Detection head, and BatchNorm running statistics (`eval()` mode) to prevent catastrophic forgetting, and fine-tunes only the Lane-Line head (`lr0 = 5e-5`, cosine decay, Adam, batch size 2).
- **Weights:** Final weights (`End-to-end.pth`) are exported to `src/RL-Studio/rl_studio/envs/carla/utils/yolop/weights/End-to-end.pth` and hosted on [Hugging Face](https://huggingface.co/roboticslaburjc/cav_followlane_benchmark/).

## Directory Overview

```text
perception_training/
├── datasets/                  # Raw and YOLOP-formatted CARLA + TuLane datasets
├── models/yolop/              # YOLOP fine-tuning codebase, configs, and weights
└── scripts/
    ├── dataset_builder/       # CARLA data collection & binary mask conversion
    ├── training/              # Two-phase sequential fine-tuning scripts
    └── benchmarks/            # CARLA & TuLane IoU and tracking evaluation scripts
```

## Running Fine-Tuning & Evaluation

Run from `src/perception_training/`:

```bash
# Two-phase sequential fine-tuning (Encoder+DA, then Lane-Line head)
bash scripts/training/train_sequential.sh

# Quantitative evaluation on CARLA test images
python3 scripts/benchmarks/evaluate_demo.py

# Full CARLA segmentation + centerline tracking benchmark (saves ultimate_report.md)
python3 scripts/benchmarks/benchmark_ultimate.py

# Real-world TuLane benchmark
python3 scripts/benchmarks/benchmark_tulane.py
```

To compare two specific checkpoints visually or quantitatively:

```bash
python3 scripts/benchmarks/benchmark_ultimate.py \
  --baseline <baseline_weights.pth> \
  --new_model <finetuned_weights.pth>

python3 scripts/benchmarks/benchmark_one_model.py \
  <baseline_weights.pth> <finetuned_weights.pth>
```
