---

    1 # 🏎️ RL-Studio: Carla ACC and Lane Tracking Training Guide
    2
    3 This guide contains the exact training commands and configuration details for running the three distinct approaches:
    4 1. **Approach 1:** Single-Network Pure Lane-Tracking with Randomized Speed Target (`v_goal` multiplier)
    5 2. **Approach 2:** Single-Network SOTA Kinematic Safe ACC (End-to-End Steering, Gas, and Brake)
    6 3. **Approach 3:** Hierarchical 2-Agent RL (Pre-trained Steering + Trained longitudinal ACC Speed Planner)
    7
    8 ---
    9
   10 ## 🛠️ Global Protections Implemented
   11 * **Inference Mode Protection:** If `mode` is set to `inference` in any YAML, `random_v_goal_multiplier` is automatically forced to `False` and overridden.
   12 * **Hierarchical Mode Protection:** The `FollowLaneCarlaHierarchicalACC` constructor contains an explicit override to enforce `random_v_goal_multiplier = False` and keep
      speed targets perfectly smooth.
   13
   14 ---
   15
   16 ## 🎯 1. Approach 1: Single-Network Lane Tracking with Speed Randomization
   17
   18 Trains a single SAC agent on Town 04 to learn end-to-end lane tracking while adhering to a randomized target speed `v_goal` (uniformly scaled per episode between $0.6$ and
      $1.4$), breaking spurious spatial-to-velocity correlations.
   19
   20 * **Environment Register:** `followlane_carla_s2r`
   21 * **Network Architecture:** `[256, 256]` (SAC Option A)
   22 * **Active Configurations:** 
   23   * `config/config_orchestrator_Town04.yaml` (Orchestration config)
   24   * `config/config_training_followlane_bs_sac_f1_carla_s2r.yaml` (Training variables)
   25
   26 ### 🚀 Launch Training Command
  python3 training-orchestrator.py --config config/config_orchestrator_Town04.yaml

    1
    2 ---
    3
    4 ## 🛡️ 2. Approach 2: Single-Network SOTA Kinematic ACC
    5
    6 Trains a single end-to-end SAC agent utilizing a standalone headway-based Kinematic Safety Adaptive Cruise Controller as an upper speed limit governor, along with
      continuous exponential Time-To-Collision (TTC) warning-zone penalties.
    7
    8 * **Environment Register:** `followlane_carla_s2r_acc_sota`
    9 * **Network Architecture:** `[256, 256]` (SAC Option A)
   10 * **Active Configurations:**
   11   * Create/use an orchestrator config mapping to the sota environment:
  Save as: config/config_orchestrator_Town04_sota_acc.yaml
      experiments:
         - config: config/config_training_followlane_bs_sac_f1_carla_s2r.yaml
          carla:
            carla_client: 4013
          carla_environments:
            followlane_carla_s2r_acc_sota:  # Launches the newly registered SOTA ACC Env
              town: [Town04, Town01, Town03]
              postprocessing_strategy: yolop_v1_clean_optimized
              v_goal_planner: "0508_extreme_conservative"
          settings:
            mode: training
            algorithm: sac
            task: follow_lane_carla
            normalize: true
            compensated_inits: false
            random_v_goal_multiplier: false  # Safe ACC operates on strict deterministic safety gating
            net_arch: [256, 256]
            seed: 888
   1
   2 ### 🚀 Launch Training Command
  python3 training-orchestrator.py --config config/config_orchestrator_Town04_sota_acc.yaml

    1
    2 ---
    3
    4 ## 🧠 3. Approach 3: Hierarchical 2-Agent RL (SFRL)
    5
    6 Loads a pre-trained frozen low-level policy to handle steering and lateral lane tracking perfectly. Simultaneously, it trains a high-level SAC agent to output continuous
      $v_{\text{goal}}$ speed actions to keep headway safety distances and track vehicle speeds safely.
    7
    8 * **Environment Register:** `followlane_carla_hierarchical_acc`
    9 * **Network Architecture (High-Level ACC):** `[128, 128, 128, 128, 128]` (Optimized for decoupled longitudinal operations)
   10 * **Pre-Trained Low-Level Path:**
      `/home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/checkpoints/sac/followlane_carla_s2r_sac_auto_carla_baselines/20260904-124259/best_model.zip` (Loaded dynamically)
   11 * **Active Configurations:**
   12   * `config/config_orchestrator_Town04_hierarchical_acc.yaml` (Orchestration config)
   13   * `config/config_training_followlane_bs_sac_f1_carla_hierarchical_acc.yaml` (Training variables)
   14
   15 ### 🚀 Launch Training Command
  python3 training-orchestrator.py --config config/config_orchestrator_Town04_hierarchical_acc.yaml
   1

