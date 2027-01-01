# RL-Studio — DRL Training

DRL training environments, configurations, and checkpoints for *"Continuous Control for Vision-Based Lane Following: Benchmarking Deep Reinforcement Learning Algorithms"* (see the [main README](../../README.md)).

Only the `cav_paper/` subdirectories inside `rl_studio/config/`, `rl_studio/best_checkpoints/`, and `rl_studio/best_logs/` belong to this paper. Any `ongoing_tests/` folders are unrelated experiments.

All commands below are run from `src/RL-Studio/rl_studio/` with CARLA `0.9.15` running on port `2000`.

## Section 4.1 — Phase 1 DRL Benchmark (Table 2, Fig. 4)

Trains `SAC`, `PPO`, `DDPG`, and `TD3` across `Town01`, `Town03`, and `Town04` using 4 seeds (`1`, `42`, `888`, `1234`, corresponding to filename suffixes `""`, `_42`, `_888`, `_1234`; 3 runs per seed = 48 runs total).

```bash
python3 rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/train_sac.yaml
python3 rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/train_sac_42.yaml
python3 rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/train_ppo.yaml
python3 rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/train_ddpg.yaml
python3 rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/train_td3.yaml
```

Single-run inference check:
```bash
python3 rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/inference_sac.yaml
```

Checkpoints: `rl_studio/best_checkpoints/cav_paper/section_4_1_algorithms_benchmark/{SAC,PPO,DDPG,TD3}/`  
Logs: `rl_studio/best_logs/cav_paper/section_4_1_algorithms_benchmark/`

## Section 4.2 — 5-Factor Variety Ablation (Table 7)

Ablates each training-variety factor on SAC:

| Setup | Ablated Factor | Training Config | Checkpoint |
| :--- | :--- | :--- | :--- |
| Baseline | None (full variety) | `train_baseline_sac.yaml` | `sac_baseline_full_variety.zip` |
| Setup 1 | Fixed spawn position (`random_direction: false`) | `train_setup1_fixed_position_sac.yaml` | `sac_setup1_fixed_position.zip` |
| Setup 2 | Unbalanced turns (`compensated_inits: false`) | `train_setup2_unbalanced_turns_sac.yaml` | `sac_setup2_unbalanced_turns.zip` |
| Setup 3 | No complex town (`Town03` removed) | `train_setup3_no_complex_towns_sac.yaml` | `sac_setup3_just_town01.zip`, `sac_setup3_just_town04.zip` |
| Setup 4 | No sharp curves (`Town01` removed) | `train_setup4_no_abrupt_curves_sac.yaml` | `sac_setup4_without_town01.zip` |
| Setup 5 | No speed randomization (`random_speeds: false`) | `train_setup5_no_speed_randomization_sac.yaml` | `sac_setup5_no_init_speeds.zip` |

```bash
python3 rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_baseline_sac.yaml
python3 rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_setup1_fixed_position_sac.yaml
python3 rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_setup2_unbalanced_turns_sac.yaml
python3 rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_setup3_no_complex_towns_sac.yaml
python3 rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_setup4_no_abrupt_curves_sac.yaml
python3 rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_setup5_no_speed_randomization_sac.yaml
```

Checkpoints: `rl_studio/best_checkpoints/cav_paper/section_4_2_variety_ablation/`

## Section 4.3 — Ground Truth vs. YOLOP Perception (Table 8)

Trains SAC with 3-frame stacking and horizon ROI crop under ground-truth waypoints (`gt_sac`) and fine-tuned YOLOP lane lines (`yolop_sac`):

```bash
python3 rl-studio.py -f config/cav_paper/section_4_3_perception_comparison/train_gt_sac.yaml
python3 rl-studio.py -f config/cav_paper/section_4_3_perception_comparison/train_yolop_sac.yaml
```

Checkpoints (`rl_studio/best_checkpoints/cav_paper/section_4_3_perception_comparison/`): `gt_based_model.zip`, `yolop_based_model.zip`.

## Closed-Loop Evaluation

For the 30-run unseen-town evaluations (`Town02`, `Town06`, `Town10HD`) and statistical tables, see [`../my-BehaviorMetrics/README.md`](../my-BehaviorMetrics/README.md).
