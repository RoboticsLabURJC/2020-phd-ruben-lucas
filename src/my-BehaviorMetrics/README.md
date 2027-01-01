# BehaviorMetrics — Closed-Loop Evaluation & Analysis

Closed-loop CARLA evaluation runner, inference brains, and statistical/latency scripts for *"Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms"* (see the [main README](../../README.md)).

All evaluations run across unseen towns (`Town02`, `Town06`, `Town10HD`) with 30 repetitions per condition. All commands below are run from `src/my-BehaviorMetrics/behavior_metrics/` with CARLA `0.9.15` running on port `2000` (`-s` runs headless script mode).

## Key Brains & Checkpoints

- **Phase 1 & Ablation DRL brains:** `brains/CARLA/followlane/brain_carla_sb_{sac,ppo,ddpg,td3}.py`
- **Phase 2 GT & YOLOP SAC brain (also logs Table 4 latency):** `brains/CARLA/followlane_yolop/brain_carla_sb_sac_yolop.py`
- **Pure Pursuit-PID baseline:** `brains/CARLA/brain_carla_pure_pursuit_pid.py`
- **Trained checkpoints:** `src/RL-Studio/rl_studio/best_checkpoints/cav_paper/` (or downloaded from [Hugging Face](https://huggingface.co/roboticslaburjc/cav_followlane_benchmark/))

## Quick Smoke Test (1 Repetition per Town)

```bash
cd src/my-BehaviorMetrics/behavior_metrics
python3 driver_carla.py -c configs/CARLA/test_paper_cav_smoke_async.yml -s
```

## Full Paper Evaluations

### Section 4.1 — Phase 1 DRL Benchmark & Pure Pursuit-PID (Tables 5 & 6)

```bash
python3 driver_carla.py -c configs/CARLA/cav_paper/section_4_1_algorithms_benchmark/eval_sac.yml -s
python3 driver_carla.py -c configs/CARLA/cav_paper/section_4_1_algorithms_benchmark/eval_ppo.yml -s
python3 driver_carla.py -c configs/CARLA/cav_paper/section_4_1_algorithms_benchmark/eval_ddpg.yml -s
python3 driver_carla.py -c configs/CARLA/cav_paper/section_4_1_algorithms_benchmark/eval_td3.yml -s
python3 driver_carla.py -c configs/CARLA/cav_paper/section_4_1_algorithms_benchmark/eval_gt_pid_pure.yml -s
```

### Section 4.2 — 5-Factor Variety Ablation (Table 7)

```bash
python3 driver_carla.py -c configs/CARLA/cav_paper/section_4_2_variety_ablation/eval_ablation_all_setups.yml -s
```

### Section 4.3 — Ground Truth vs. YOLOP Perception (Table 8, Figs. 14–15)

Run all four conditions (`gt_sac`, `yolop_sac`, `gt_pid`, `yolop_pid`) sequentially:

```bash
bash run_section_4_3_eval.sh
```

Or run them individually:

```bash
python3 driver_carla.py -c configs/CARLA/cav_paper/section_4_3_perception_comparison/eval_gt_sac.yml -s
python3 driver_carla.py -c configs/CARLA/cav_paper/section_4_3_perception_comparison/eval_yolop_sac.yml -s
python3 driver_carla.py -c configs/CARLA/cav_paper/section_4_3_perception_comparison/eval_gt_pid_pure.yml -s
python3 driver_carla.py -c configs/CARLA/cav_paper/section_4_3_perception_comparison/eval_yolop_pid_pure.yml -s
```

## Statistical Tables & Latency Analysis (Tables 4–8)

```bash
# Recompute Tables 5–8 and Kruskal-Wallis / Mann-Whitney U tests
python3 utils/analyze_stats.py --base-dir <path_to_evaluation_logs>

# Optional: split metrics by route orientation (Clockwise vs. Anticlockwise)
python3 utils/analyze_stats.py --base-dir <path_to_evaluation_logs> --orientation all

# Recompute Table 4 latency breakdown (Mean, P95, P99, Max, Hz; N=395 frames)
python3 utils/analyze_perception_latency.py <path_to_latency_json>
```

When `PerformanceLogs: true` is set in the YAML config, `brain_carla_sb_sac_yolop.py` records both perception latency (YOLOP inference + centerline extraction) and total perception-to-action cycle time against the 100 ms (10 Hz) budget.
