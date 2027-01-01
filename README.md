# Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms

Code, configurations, and reproduction instructions for the paper *"Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms"*.

This repository also contains other PhD work (see the [PhD blog](https://roboticslaburjc.github.io/2020-phd-ruben-lucas/)). Only the three folders below under `src/` are part of this paper; all other directories (`src/openAI_exercises/`, `src/roboticsLab_exercises/`, `docs/`, and any `ongoing_tests/` or `other_models/` subfolders) can be ignored.

## Repository Structure

- **[`src/RL-Studio/`](src/RL-Studio/README.md)** — DRL policy training in CARLA (Phase 1 benchmark, 5-factor variety ablation, and Phase 2 perception-based SAC).
- **[`src/my-BehaviorMetrics/`](src/my-BehaviorMetrics/README.md)** — Closed-loop CARLA evaluation across unseen towns (`Town02`, `Town06`, `Town10HD`), Pure Pursuit-PID baseline, latency logging, and statistical analysis.
- **[`src/perception_training/`](src/perception_training/README.md)** — CARLA + TuLane dataset preparation, two-phase YOLOP fine-tuning, and perception benchmarks.

## Pretrained Models & Datasets

Trained checkpoints, fine-tuned YOLOP weights (`End-to-end.pth`), evaluation logs, and datasets are hosted on Hugging Face:

- **Models & Logs:** https://huggingface.co/roboticslaburjc/cav_followlane_benchmark/
- **Datasets:** https://huggingface.co/datasets/roboticslaburjc/cav_followlane_benchmark

```bash
huggingface-cli download roboticslaburjc/cav_followlane_benchmark --local-dir ./cav_followlane_artifacts
```

## Software Environment

- Ubuntu 20.04, ROS Noetic (10 Hz)
- CARLA `0.9.15`
- Python 3.8, PyTorch `2.2.0` (CUDA 12.4), Stable-Baselines3 `2.4.1`

Dependencies per module: [`src/RL-Studio/requirements.txt`](src/RL-Studio/requirements.txt), [`src/my-BehaviorMetrics/requirements.txt`](src/my-BehaviorMetrics/requirements.txt), [`src/perception_training/requirements.txt`](src/perception_training/requirements.txt).

## Paper Tables & Code Mapping

| Paper Item | Description | Location |
| :--- | :--- | :--- |
| **Table 2, Fig. 4** | Phase 1 DRL training (`PPO`, `DDPG`, `TD3`, `SAC`; `Town01/03/04`; seeds `1, 42, 888, 1234`) | [`src/RL-Studio/rl_studio/config/cav_paper/section_4_1_algorithms_benchmark/`](src/RL-Studio/rl_studio/config/cav_paper/section_4_1_algorithms_benchmark/) |
| **Table 3** | YOLOP two-phase fine-tuning & CARLA/TuLane test evaluation | [`src/perception_training/scripts/training/train_sequential.sh`](src/perception_training/scripts/training/train_sequential.sh), [`scripts/benchmarks/evaluate_demo.py`](src/perception_training/scripts/benchmarks/evaluate_demo.py) |
| **Table 4** | Perception-action latency breakdown ($N=395$ frames, 100 ms budget) | [`brain_carla_sb_sac_yolop.py`](src/my-BehaviorMetrics/behavior_metrics/brains/CARLA/followlane_yolop/brain_carla_sb_sac_yolop.py), [`eval_yolop_sac.yml`](src/my-BehaviorMetrics/behavior_metrics/configs/CARLA/cav_paper/section_4_3_perception_comparison/eval_yolop_sac.yml), [`analyze_perception_latency.py`](src/my-BehaviorMetrics/behavior_metrics/utils/analyze_perception_latency.py) |
| **Tables 5 & 6** | Phase 1 unseen-town evaluation (`Town02/06/10HD`), Pure Pursuit-PID baseline, statistical tests | [`src/my-BehaviorMetrics/behavior_metrics/configs/CARLA/cav_paper/section_4_1_algorithms_benchmark/`](src/my-BehaviorMetrics/behavior_metrics/configs/CARLA/cav_paper/section_4_1_algorithms_benchmark/), [`analyze_stats.py`](src/my-BehaviorMetrics/behavior_metrics/utils/analyze_stats.py) |
| **Table 7** | 5-factor training-variety ablation (Setups 1–5) | Train: [`section_4_2_variety_ablation/`](src/RL-Studio/rl_studio/config/cav_paper/section_4_2_variety_ablation/) · Eval: [`eval_ablation_all_setups.yml`](src/my-BehaviorMetrics/behavior_metrics/configs/CARLA/cav_paper/section_4_2_variety_ablation/eval_ablation_all_setups.yml) |
| **Table 8, Figs. 14–15** | Phase 2 pruned-intersection GT vs. YOLOP (`gt_sac`, `yolop_sac`, `gt_pid`, `yolop_pid`) | Train: [`section_4_3_perception_comparison/`](src/RL-Studio/rl_studio/config/cav_paper/section_4_3_perception_comparison/) · Eval: [`run_section_4_3_eval.sh`](src/my-BehaviorMetrics/behavior_metrics/run_section_4_3_eval.sh) |

## Quick Start

### 1. Recompute tables from downloaded logs (no CARLA needed)

```bash
# Tables 5–8 and statistical tests (Kruskal-Wallis / Mann-Whitney U)
python3 src/my-BehaviorMetrics/behavior_metrics/utils/analyze_stats.py \
  --base-dir ./cav_followlane_artifacts/logs/evaluations

# Table 4 latency breakdown (N=395 frames)
python3 src/my-BehaviorMetrics/behavior_metrics/utils/analyze_perception_latency.py \
  ./cav_followlane_artifacts/logs/latency/latency_20261215-090921.json
```

### 2. Run closed-loop evaluation in CARLA

Start CARLA `0.9.15` on port `2000`, then run from `src/my-BehaviorMetrics/behavior_metrics/`:

```bash
cd src/my-BehaviorMetrics/behavior_metrics
python3 driver_carla.py -c configs/CARLA/cav_paper/section_4_1_algorithms_benchmark/eval_sac.yml -s
bash run_section_4_3_eval.sh
```

See [`src/my-BehaviorMetrics/README.md`](src/my-BehaviorMetrics/README.md) for all evaluation suites.

### 3. Train DRL policies or fine-tune YOLOP

```bash
# DRL training example (SAC, seed 42)
cd src/RL-Studio/rl_studio
python3 rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/train_sac_42.yaml

# YOLOP two-phase fine-tuning & evaluation
cd src/perception_training
bash scripts/training/train_sequential.sh
python3 scripts/benchmarks/evaluate_demo.py
```

See [`src/RL-Studio/README.md`](src/RL-Studio/README.md) and [`src/perception_training/README.md`](src/perception_training/README.md) for full details.
