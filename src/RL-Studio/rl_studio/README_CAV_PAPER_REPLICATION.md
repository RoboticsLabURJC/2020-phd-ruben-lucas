# CAV Manuscript (MTAP 2026) Paper Replication Guide

> **Paper Title:** *Autonomous Vehicle Lane-Following via Off-Policy Deep Reinforcement Learning and Multi-Task Vision Perception*  
> **Source Manuscript:** [`CAV_manuscript.tex`](file:///home/ruben/Desktop/unibotics/docs/assets/articles/2026_article_attempt/MTAP/attempt_2/CAV_manuscript.tex)

---

## 1. System Architecture & Role Separation

Replication of the paper experiments is cleanly decoupled across two dedicated frameworks:

1. **RL-Studio (`src/RL-Studio/rl_studio`)**:
   - Dedicated environment for **training** Deep Reinforcement Learning (DRL) policies in CARLA.
   - Generates trained policy checkpoints (`checkpoints/`, `best_checkpoints/`) and training convergence tensorboard/episode logs (`logs/`, `best_logs/`).
   - Supports single-run inference validation checks.

2. **BehaviorMetrics (BM)**:
   - Dedicated benchmark platform for **closed-loop evaluation** and statistical verification.
   - Executes $N = 30$ independent runs per town/circuit condition.
   - Computes statistical metrics: Success Rate (%), Collisions, Lane Invasions, Average / Max Speed, and Mean Lateral Deviation.
   - Generates boxplots and evaluation summary bags.

---

## 2. Directory Structure

The repository is organized to cleanly separate verified assets for paper replication from ongoing / historical research tests:

```
rl_studio/
├── config/
│   ├── cav_paper/                                # Paper replication configs
│   │   ├── section_4_1_algorithms_benchmark/     # SAC, PPO, DDPG, TD3
│   │   ├── section_4_2_variety_ablation/         # Full variety vs Setups 1-5
│   │   └── section_4_3_perception_comparison/    # gt_sac vs yolop_sac
│   └── ongoing_tests/                            # Active & non-paper experiments
│       ├── orchestrators/                        # training-orchestrator configs
│       ├── acc_s2r/                              # Adaptive Cruise Control & Sim-to-Real
│       ├── segformer_bev/                        # SegFormer & BEV experiments
│       └── legacy_followlane/                    # Prior monolithic configs
├── agents/
│   ├── cav_paper/                                # Shortcuts to paper agents
│   └── ongoing_tests/                            # ACC, JSRL, Lagrangian agents
├── algorithms/
│   ├── cav_paper/                                # SAC, PPO, DDPG, TD3 algorithms
│   └── ongoing_tests/                            # Experimental / auxiliary algorithms
├── best_checkpoints/                             # Verified model checkpoints
│   ├── cav_paper/                                # Dedicated paper checkpoints with clear names
│   │   ├── section_4_1_algorithms_benchmark/     # Optimal & multiseed models
│   │   ├── section_4_2_variety_ablation/         # Setup 1-5 ablation models
│   │   └── section_4_3_perception_comparison/    # GT & YOLOP models
│   └── ongoing_tests/                            # Historical runs (10points, 20points, acc, yolop)
└── best_logs/                                    # Verified logs & BM execution bags
    ├── cav_paper/                                # Dedicated paper logs
    │   ├── section_4_1_algorithms_benchmark/     # Training curves & 30-run BM evaluations
    │   ├── section_4_2_variety_ablation/         # Ablation training curves
    │   └── section_4_3_perception_comparison/    # Perception benchmark runs
    └── ongoing_tests/                            # Historical 20points & test logs
```

---

## 3. Paper Section Replication Details

### Section 4.1: Algorithms Benchmark
*Compares SAC, PPO, DDPG, and TD3 across Town02, Town06, and Town10HD (Table 3, Figure 8).*

#### A. Training Execution (RL-Studio)
To train an algorithm from scratch:
```bash
# Soft Actor-Critic (SAC)
python rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/train_sac.yaml

# Proximal Policy Optimization (PPO)
python rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/train_ppo.yaml

# Deep Deterministic Policy Gradient (DDPG)
python rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/train_ddpg.yaml

# Twin Delayed DDPG (TD3)
python rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/train_td3.yaml
```

#### B. Associated Optimal Checkpoints & Logs
| Algorithm | Checkpoint (`best_checkpoints/cav_paper/section_4_1_algorithms_benchmark/`) | Training Log (`best_logs/cav_paper/section_4_1_algorithms_benchmark/training_curves/`) | Evaluation BM Runs (`best_logs/cav_paper/section_4_1_algorithms_benchmark/evaluation_runs/`) |
| :--- | :--- | :--- | :--- |
| **SAC** | [`seed42/1127_best_model.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_1_algorithms_benchmark/SAC/seed42/1127_best_model.zip) | `sac_10points_optimal/` | `*brain_carla_sb_sac*` |
| **PPO** | [`seed1/1123_model_1840000_steps.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_1_algorithms_benchmark/PPO/seed1/1123_model_1840000_steps.zip) | `ppo_10points_optimal/` | `*brain_carla_sb_ppo*` |
| **DDPG** | [`seed1/1128_best_model.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_1_algorithms_benchmark/DDPG/seed1/1128_best_model.zip) | `ddpg_10points_optimal/` | `*brain_carla_sb_ddpg*` |
| **TD3** | [`seed1/1202_model_1490000_steps_20251203-204355.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_1_algorithms_benchmark/TD3/seed1/1202_model_1490000_steps_20251203-204355.zip) | `td3/` | `*brain_carla_sb_td3*` |

#### Multiseed Robustness Verification (Table 4 & Figure 8):
Additional verified seeds are available under `best_checkpoints/cav_paper/section_4_1_algorithms_benchmark/`:
- **SAC**: `seed1/`, `seed42/`, `seed888/`, `seed1234/` (3 versions each)
- **PPO**: `seed1/`, `seed42/`, `seed880/`, `seed1234/` (3 versions each)
- **DDPG**: `seed1/`, `seed42/`, `seed888/`, `seed1234/` (3 versions each)
- **TD3**: `seed1/`, `seed42/`, `seed888/`, `seed1234/` (3 versions each)

#### C. Inference Verification (RL-Studio)
```bash
python rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/inference_sac.yaml
python rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/inference_ppo.yaml
python rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/inference_ddpg.yaml
python rl-studio.py -f config/cav_paper/section_4_1_algorithms_benchmark/inference_td3.yaml
```

---

### Section 4.2: Variety Contribution (Ablation Study)
*Investigates the individual contribution of environmental and initialization variety factors {A, B, C, D, E} on SAC (Table 4, Figure 9).*

| Setup | Description | Ablated Factor | Config File | Associated Checkpoint (`best_checkpoints/cav_paper/section_4_2_variety_ablation/`) |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline** | Full Variety: {A, B, C, D, E} | None | [`train_baseline_sac.yaml`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/config/cav_paper/section_4_2_variety_ablation/train_baseline_sac.yaml) | [`sac_baseline_full_variety.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_2_variety_ablation/sac_baseline_full_variety.zip) |
| **Setup 1** | Fixed Spawn Position | A (`random_direction: false`) | [`train_setup1_fixed_position_sac.yaml`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/config/cav_paper/section_4_2_variety_ablation/train_setup1_fixed_position_sac.yaml) | [`sac_setup1_fixed_position.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_2_variety_ablation/sac_setup1_fixed_position.zip) |
| **Setup 2** | Unbalanced Turn Distribution | B (`compensated_inits: false`) | [`train_setup2_unbalanced_turns_sac.yaml`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/config/cav_paper/section_4_2_variety_ablation/train_setup2_unbalanced_turns_sac.yaml) | [`sac_setup2_unbalanced_turns.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_2_variety_ablation/sac_setup2_unbalanced_turns.zip) |
| **Setup 3** | Complex Town Geometry Exposure | C (`town: [Town01, Town04]`) | [`train_setup3_no_complex_towns_sac.yaml`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/config/cav_paper/section_4_2_variety_ablation/train_setup3_no_complex_towns_sac.yaml) | [`sac_setup3_just_town01.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_2_variety_ablation/sac_setup3_just_town01.zip), [`sac_setup3_just_town04.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_2_variety_ablation/sac_setup3_just_town04.zip) |
| **Setup 4** | Abrupt Curve Exposure | D (`town: [Town03, Town04]`) | [`train_setup4_no_abrupt_curves_sac.yaml`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/config/cav_paper/section_4_2_variety_ablation/train_setup4_no_abrupt_curves_sac.yaml) | [`sac_setup4_without_town01.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_2_variety_ablation/sac_setup4_without_town01.zip) |
| **Setup 5** | Initial Speed Randomization | E (`random_speeds: false`) | [`train_setup5_no_speed_randomization_sac.yaml`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/config/cav_paper/section_4_2_variety_ablation/train_setup5_no_speed_randomization_sac.yaml) | [`sac_setup5_no_init_speeds.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_2_variety_ablation/sac_setup5_no_init_speeds.zip) |

#### Training Commands:
```bash
python rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_baseline_sac.yaml
python rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_setup1_fixed_position_sac.yaml
python rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_setup2_unbalanced_turns_sac.yaml
python rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_setup3_no_complex_towns_sac.yaml
python rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_setup4_no_abrupt_curves_sac.yaml
python rl-studio.py -f config/cav_paper/section_4_2_variety_ablation/train_setup5_no_speed_randomization_sac.yaml
```

---

### Section 4.3: Impact of DL-Based Lane Perception vs Ground Truth
*Compares ideal state ceiling (`gt_sac`) against realistic vision-based lane following (`yolop_sac`) on intersection-filtered circuits (Table 5, Figures 10, 11).*

| Agent | Perception Pipeline | Config File | Associated Checkpoint (`best_checkpoints/cav_paper/section_4_3_perception_comparison/`) |
| :--- | :--- | :--- | :--- |
| **`gt_sac`** | Ground-Truth Waypoint Perception | [`train_gt_sac.yaml`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/config/cav_paper/section_4_3_perception_comparison/train_gt_sac.yaml) | [`gt_sac_ground_truth.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_3_perception_comparison/gt_sac_ground_truth.zip) |
| **`yolop_sac`** | Fine-Tuned YOLOP Lane Lines | [`train_yolop_sac.yaml`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/config/cav_paper/section_4_3_perception_comparison/train_yolop_sac.yaml) | [`yolop_sac_vision_fov110.zip`](file:///home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/best_checkpoints/cav_paper/section_4_3_perception_comparison/yolop_sac_vision_fov110.zip) |

#### Inference Verification:
```bash
python rl-studio.py -f config/cav_paper/section_4_3_perception_comparison/inference_gt_sac.yaml
python rl-studio.py -f config/cav_paper/section_4_3_perception_comparison/inference_yolop_sac.yaml
```

---

## 4. BehaviorMetrics (BM) Evaluation Workflow

To replicate the 30-run statistical distributions and boxplots reported in the paper:
1. Ensure the CARLA simulator server is running (`Town02`, `Town06`, or `Town10HD`).
2. Load the corresponding policy checkpoint from `best_checkpoints/cav_paper/`.
3. Launch the BehaviorMetrics evaluation suite targeting the town circuit.
4. Output bags, trajectories, and statistics are stored in `best_logs/cav_paper/section_4_1_algorithms_benchmark/evaluation_runs/`.
