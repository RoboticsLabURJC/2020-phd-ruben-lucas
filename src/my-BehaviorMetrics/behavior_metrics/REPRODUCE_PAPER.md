# Reproducibility Guide: Autonomous Lane-Following & Perception Benchmark (CAV 2026)

This document provides explicit instructions to replicate and benchmark the experiments presented in our manuscript:
> *"Bridging the Reality Gap in Vision-Based Deep Reinforcement Learning for Autonomous Vehicles: A Modular Framework under Perception Noise and Hardware Latency"*

---

## 1. Experimental Architecture & Assets Overview

The paper benchmarks continuous lane-following policies under closed-loop simulation in CARLA across unseen towns (`Town02`, `Town06`, and `Town10HD`):
- **DRL Algorithms Benchmark (Section 4.1, Table 1)**: DDPG, PPO, SAC, and TD3 evaluated across 12 variant seeds in both clockwise and anti-clockwise circuits.
- **Variety Contribution / Ablation Study (Section 4.2, Table 2)**: 5 ablated policy setups isolating initial position variety, turn balance, complex geometries (Town03), sharp curve exposure (Town01), and speed randomization.
- **Perception vs. Ground Truth (Section 4.3, Table 3)**: SAC control performance evaluated under ground truth perception (`gt_sac`) vs fine-tuned vision-based multi-task perception (`yolop_sac`).
- **Computational Latency & Real-Time Loop Budget (Section 3.5, Table 4)**: Benchmarking perception inference, coordinate extraction, and overall perception-to-action cycle duration.

All trained checkpoints, launch files, and brain executors are available locally within this repository:
- **Trained Model Checkpoints**:
  - `yolop_sac` (stacked, FOV 110): `src/RL-Studio/rl_studio/best_checkpoints/yolop/sac/stacked/fov110/yolop_sac.zip`
  - `gt_sac` (ground truth): `src/RL-Studio/rl_studio/best_checkpoints/yolop/sac/ground_truth/gt_sac.zip`
  - Baselines (PPO, DDPG, TD3, SAC): `src/RL-Studio/rl_studio/best_checkpoints/10points/optimal/`
- **Brain Controllers**:
  - YOLOP Vision Agent: `brains/CARLA/followlane_yolop/brain_carla_sac_benchmark_yolop_stacked.py`
  - YOLOP Async/Real-Time Agent: `brains/CARLA/followlane_yolop/brain_carla_sac_benchmark_yolop_stacked_async_rt.py`
  - Ground-Truth DRL Agents: `brains/CARLA/followlane/brain_carla_sb_{sac,ppo,ddpg,td3}.py`

---

## 2. Quick Verification / Smoke Test (1 Repetition per Town)

To verify that all components, world launch files, models, and metric logging pipelines function seamlessly without running the full 30 repetitions:

### A. Synchronous Mode Smoke Test (Town02, Town06, Town10HD)
```bash
# Ensure CARLA is running on port 2000
# Run the synchronous evaluation test suite (1 rep per town):
python3 test_suite_manager_carla.py -c configs/CARLA/test_paper_cav_smoke_sync.yml
```

### B. Asynchronous Mode Smoke Test (Realistic ROS message-passing)
```bash
# Run the asynchronous evaluation test suite (1 rep per town):
python3 test_suite_manager_carla.py -c configs/CARLA/test_paper_cav_smoke_async.yml
```

### C. Compile Metrics Summary
```bash
python3 generate_metrics_summary.py
```
This generates `metrics_summary.md` detailing:
- Success Rate (%)
- Collisions (avg)
- Lane Invasions (avg)
- Mean Lateral Deviation (m)
- Lateral Deviation P95 and P99 (m)
- Average and Peak Speeds (km/h)

---

## 3. Full Paper Benchmark Replication

To reproduce the exact tables and distributions from the manuscript:

### 3.1. Vision-Based Perception vs. Ground Truth Benchmark (Table 3)
Edit `configs/CARLA/default_carla_multiple_stacked_sync.yml`:
- Set `Repetitions: 30`
- Uncomment all three evaluation towns (`Town02`, `Town06`, and `Town10HD` launch files).
- Run:
```bash
python3 test_suite_manager_carla.py -c configs/CARLA/default_carla_multiple_stacked_sync.yml
```

### 3.2. DRL Algorithm Comparison (Table 1)
Run the baseline evaluation suite with each trained policy (`SAC`, `PPO`, `TD3`, `DDPG`):
```bash
# Evaluate baseline DRL models using default_carla_multiple_sync.yml
python3 test_suite_manager_carla.py -c configs/CARLA/default_carla_multiple_sync.yml
```

---

## 4. Measuring Perception & Control Loop Latencies (Mean, P95, P99)

The paper establishes a real-time cycle budget of **100 ms (10 FPS)** with an average perception-to-action latency of **88.0 ms** (Section 3.5).

The brain logging tracks both:
1. **Perception Latency ($T_{\text{perc}}$)**: Time spent during YOLOP inference and centerlane coordinate extraction.
2. **Total Loop Cycle Latency ($T_{\text{cycle}}$)**: End-to-end iteration duration including sensor acquisition, policy inference, and actuation.

During execution (or when `PerformanceLogs: true` is enabled in config), periodic updates and end-of-run statistics output:
- `Mean Latency (ms)`
- `P95 Latency (ms)`
- `P99 Latency (ms)`
- `Max Latency (ms)`
- `Effective Execution Frequency (Hz)`
