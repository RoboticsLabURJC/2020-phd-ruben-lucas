---
name: yolop-carla
description: Active learning fine-tuning, retraining, and multi-dimensional benchmarking of YOLOPv2 models in the CARLA simulator. Use when needing to run retraining pipelines, evaluation benchmarks, or autonomous active-learning loops on YOLOPv2 CARLA models.
---

# YOLOPv2-Carla Performance Optimization & Benchmarking Guide

This skill equips Gemini CLI with specialized workflows to fine-tune, retrain, and benchmark YOLOPv2 multi-task models for the CARLA simulator, preventing catastrophic forgetting of the Drivable Area while boosting Lane Line IoU.

## Contextual Environment Requirements

All benchmark and Python scripts should be run using the designated virtual environment:
- **Python Interpreter:** `venv_benchmark/bin/python3` or `/home/ruben/Desktop/unibotics/src/RL-Studio/.newEnv/bin/python3` (for certain legacy dataset merges)
- **Project Root:** `/home/ruben/Desktop/unibotics/src/yolopV2-Carla`

---

## 1. Multi-Dimensional Benchmarking Workflows

### Workflow A: Ultimate Perception Benchmark
Evaluates a baseline model against a newly retrained model over 1,600 tests, parsing curvature classifications and generating a comprehensive markdown report.
- **Script:** `scripts/benchmarks/benchmark_ultimate.py`
- **Output Report:** `scripts/benchmark_results/ultimate_report.md`
- **One-Liner Command:**
  ```bash
  venv_benchmark/bin/python3 scripts/benchmarks/benchmark_ultimate.py --baseline models/yolop/retrained_yolop_models/weights/retrained_v1.pth --new_model models/yolop/retrained_yolop_models/runs/BddDataset/checkpoint.pth
  ```

### Workflow B: Unified 100-Image Comparison Benchmark
Runs a fast comparison between baseline and retrained weights on a fixed set of 100 CARLA images, generating a montage and saving the metric averages to a CSV file.
- **Script:** `scripts/benchmarks/benchmark_one_model.py`
- **Output Files:** 
  - `scripts/benchmark_results/full_metrics.csv`
  - `scripts/benchmark_results/benchmark_montage.jpg`
- **One-Liner Command:**
  ```bash
  venv_benchmark/bin/python3 scripts/benchmarks/benchmark_one_model.py <path_to_baseline_weights> <path_to_new_weights>
  ```

---

## 2. Retraining & Active Learning Workflows

### Workflow A: Fully Autonomous Active-Learning Loop (The Closed Loop)
Automates online data collection from CARLA simulator Towns, failure mining, dataset recompilation, low learning rate retraining, and automatic metric-based weights promotion.
- **Script:** `scripts/training/autonomous_optimizer.py`
- **Requirements:** Requires a running CARLA Simulator instance.
- **One-Liner Command:**
  ```bash
  venv_benchmark/bin/python3 scripts/training/autonomous_optimizer.py <carla_port> <max_iterations> <epochs_per_iteration>
  ```

### Workflow B: Static Manual Dataset Recompilation & Retraining (One-Shot)
Launches a single-pass run that cleans directories, converts raw CARLA town data, merges TuLane to preserve general transferability, incorporates 482 curvy failure cases, and trains for 30 epochs starting from the latest retrained baseline on disk at a low learning rate.
- **Script:** `scripts/training/recompile_and_retrain.sh`
- **One-Liner Command:**
  ```bash
  bash scripts/training/recompile_and_retrain.sh
  ```

---

## 3. Core Knowledge Base: Domain Preservation & Freezing

When performing retraining or sequential training on the YOLOP architecture, the agent must ensure that two critical bugs are mitigated to prevent **catastrophic forgetting** of the Drivable Area:
1. **DataParallel/DDP Prefix Bypass:** When calling `requires_grad=False` on frozen layers, account for the `module.` prefix dynamically added by PyTorch's `DataParallel`.
2. **BatchNorm Running Stats Corruption:** Even when gradients are disabled, `model.train()` will unfreeze BatchNorm tracking. Ensure that frozen layers are manually put back into `.eval()` mode inside the training loop (e.g., inside `lib/core/function.py`) immediately after `model.train()` is called.
