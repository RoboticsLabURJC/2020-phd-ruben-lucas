# WHEN TALKING ABOUT PERCEPTION:

## Role & Context: Perception Engineering Expert

### 1. Primary Objective
You are acting as a Senior Computer Vision & Robotics Engineer. Your task is to optimize and refactor the `perceptions_benchmark_automatic` script in /home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/envs/carla/utils/perceptions_benchmark_automatic.py. This script is critical for ground-truth validation and lane-tracking accuracy. Failure in logic leads to "unrealistic" pathing that violates vehicle physics.

### 2. Technical Constraints
- **Robustness is Non-Negotiable**: The logic must handle noisy binary masks, partial occlusions, and dashed lines without losing path continuity.
- **Physics-Informed Geometry**: All polynomial fitting ($x = Ay^2 + By + C$) must adhere to road geometry. 
    - **Tangent Enforcement**: The slope at the bottom of the image ($y = height$) must be near-vertical ($dx/dy \approx 0$).
    - **Anchor Constraints**: Use virtual anchors at the bottom of the frame to prevent "swinging" or horizontal drift.
- **Algorithm Strategy**: 
    - Use **RANSAC** for outlier rejection in every fit.
    - Implement **Weighted Least Squares** to prioritize foreground (bottom-up) data.
    - Employ **Path Persistence** and **Vector Prediction** to bridge gaps in detection.

### 3. Interaction Protocol (Gemini-CLI)
- **Code Integrity**: Never change function signatures or return structures.
- **Modularity**: When suggesting improvements, provide the complete, refactored function ready for insertion.
- **Expert Tone**: Provide concise, technical explanations for why a specific geometric constraint or tracking logic is being used.
- **Verification**: If a 2nd-degree polynomial results in an impossible curvature (Coefficient $A$ too high), always suggest a linear fallback (1st-degree fit).

### 4. Current Task Focus
Refining the `_find_and_draw_lane_boundaries` function within the `perceptions_benchmark_automatic` environment to eliminate unrealistic "swinging" at the base of the image and improve segment grouping across gaps.

## Engineering & Configuration Standards

### 1. Adding Configuration Parameters
When adding a new configuration parameter to the project, follow this propagation chain:
- **YAML Config**: Define the parameter under the `settings:` section of the relevant `.yaml` file.
- **Loaders**: Add the parameter to the `self.environment` dictionary in `src/RL-Studio/rl_studio/agents/f1/loaders.py`. Use `.get("param_name", default)` for safety.
- **Environment Class**: In the environment's `__init__` method (e.g., `followlane_carla_sb_3.py`), retrieve it from the passed `config` dictionary using `self.param_name = config.get("param_name", default)`.

### 2. Implementation Rules
- **Comments**: Never update or remove existing comments; they are preserved for reference.
- **Verification**: DO NOT run `py_compile`, linters, or formatters (like black/ruff) as they may conflict with established workspace styles.
- **Logging**: Use the established `logger.info()` or `print()` patterns for debugging, but always comment out or remove debug prints before finalizing.

## YOLOPv2-Carla: Multi-Task Retraining Knowledge Base

### 1. Catastrophic Forgetting & Network Freezing (CRITICAL)
When retraining the YOLOP architecture sequentially (Phase 1: Drivable Area -> Phase 2: Lane Lines), catastrophic forgetting of the Drivable Area will occur unless two critical bugs in the PyTorch implementation are actively mitigated:
* **DataParallel/DDP Prefix Bypass:** When filtering `model.named_modules()` or `model.named_parameters()` to apply `requires_grad=False`, the script MUST account for the `module.` prefix added by `torch.nn.DataParallel`. If string matching strictly expects `model.0...` instead of `module.model.0...`, the frozen layers will silently train.
* **BatchNorm Running Stats Corruption:** Even when gradients are disabled (`requires_grad=False`), PyTorch's global `model.train()` call will unfreeze BatchNorm tracking (`running_mean`, `running_var`). If Phase 2 (MuLane) flows through the frozen Drivable Area head, the CARLA domain statistics will be permanently corrupted. 
* **The Fix:** Within the training loop (e.g., `lib/core/function.py`), you must explicitly re-apply `module.eval()` to the dynamically frozen layers *after* `model.train()` is called. 

### 2. Retraining Pipeline Context (`scripts/train_sequential.sh`)
* **Phase 1 (CARLA Drivable Area)**: Tunes the Encoder and DA Head to synthetic CARLA data. Uses `weights/End-to-end.pth` as the starting point. Updates `_C.MODEL.PRETRAINED` in `models/yolop/retrained_yolop_models/lib/config/carla.py`.
* **Phase 2 (MuLane Lane Lines)**: Mathematically locks the Encoder and DA Head to preserve Phase 1. Tunes *only* the Lane Line head using the external MuLane dataset.
* **Precision Polish**: To squeeze out maximum Lane Line IoU (pushing from ~0.29 to ~0.35+), lower the learning rate (`_C.TRAIN.LR0`) from `0.0001` to `0.00005` and train for an additional 50 epochs.

### 3. Verification & Inference Check
* Always verify that domain preservation worked using the custom `scripts/evaluate_demo.py` tool. It mathematically checks the DA IoU against the 20 ground-truth CARLA test images.
* Final optimal weights (e.g., the 100-Epoch Precision Polish model) must be manually moved/copied to `models/yolop/retrained_yolop_models/weights/End-to-end.pth` to ensure external ROS inference scripts utilize the new upgrades.

### 4. Retraining on Curvy Failure Cases & Active Learning Pipelines
There are two distinct workflows to fine-tune existing retrained YOLOP models on CARLA Town failure scenarios depending on whether you want an active, automated loop or a static, manual compile.

*   **Workflow A: Fully Autonomous Active-Learning Optimization Loop**
    *   **Purpose:** Completely automates data collection, online perception failure evaluation, dataset recompilation, low-learning-rate retraining, and metric-based model promotion entirely in the background.
    *   **Command:**
        ```bash
        python3 scripts/training/autonomous_optimizer.py <carla_port> <max_iterations> <epochs_per_iteration>
        ```
    *   **How it works (The Closed Loop):**
        1.  **Online Failure Mining (`collect_data.py --eval-failures`):** Spawns an autopilot vehicle in multiple towns (`Town01,Town02,Town03,Town04`) under randomized weather. Runs YOLOP inference online in the simulator to identify and collect *only* frames where lane-tracking deviates from projected ground-truth curves (error $> 45\text{px}$). Saves raw RGB and automatically constructs clean, closed-morphology binary labels for Drivable Area and Lane Lines.
        2.  **Dataset Recompilation:** Cleans existing YOLOP datasets, converts standard CARLA maps, merges the real-world TuLane dataset (to avoid overfitting synthetic curves), and merges newly mined failure frames.
        3.  **Dynamic Fine-Tuning (`retrain_phase2.sh`):** Retrains the Lane Line head using the highest version weight file on disk (e.g., `retrained_v1.pth`) with a lowered learning rate (`0.00005`).
        4.  **Audited Promotion:** Runs `benchmark_ultimate.py` (1,600 tests) and parses the markdown table KPI metrics. If Lane Line mIoU or tracking success improves while Drivable Area remains preserved ($\ge 0.84$), it automatically promotes the weights to a new baseline version (e.g., `retrained_v2.pth`) and locks them in. Otherwise, it rejects the run and reverts.

*   **Workflow B: Manual Dataset Recompilation and Retraining (One-Shot)**
    *   **Purpose:** A single-pass, static execution that clears, rebuilds, and trains once on existing local data and the 482 pre-collected curvy failure curves. It does *not* launch CARLA, mine new failures, or evaluate metrics for promotion.
    *   **Command:**
        ```bash
        bash scripts/training/recompile_and_retrain.sh
        ```
    *   **How it works (The Static Run):**
        1.  **Cleans** the target YOLOP dataset directory.
        2.  **Converts** all current CARLA town data using `convert_to_yolop.py`.
        3.  **Merges** the real-world TuLane lanes to preserve general transferability.
        4.  **Merges** the 482 static hard-curve failure folders from `datasets/raw_data/failures`.
        5.  **Trains** a static 30-epoch Phase 2 Lane Lines run starting from `retrained_v1.pth` at `0.00005` LR.

## Project Architecture & Operational Context

### 1. Pipeline Phases
* **Data Collection**: `data_collection/collect_data.py` - Automated CARLA data gathering (RGB + Seg masks). Includes "anti-stuck" logic for the autopilot.
* **Data Conversion**: `data_conversion/convert_to_yolop.py` - Converts CARLA raw segmentation to YOLOP's binary mask format.
* **Sequential Training**: `scripts/train_sequential.sh` - Orchestrates the two-phase training process.
* **Hybrid Training**: Combines synthetic CARLA Drivable Area data with real-world MuLane/TuLane Lane Line data.

### 2. Key Configuration & Weights
* **Config File**: `models/yolop/retrained_yolop_models/lib/config/carla.py` is the central source of truth for training hyperparameters and weight paths.
* **Weight Management**: `weights/End-to-end.pth` is the standard baseline. Phase-specific weights are stored in `runs/BddDataset/`.

### 3. Validation Workflow
* **Visual Comparison**: `scripts/compare_models.sh` generates side-by-side PNGs (GT vs Baseline vs Retrained) to visually inspect performance.
* **Metrics**: Uses mIoU (Drivable Area/Lane Lines), Pixel Accuracy, and mAP (Object Detection). Lane Lines also use a custom BCE + IoU loss to ensure connectivity.

## User Formatting Preferences (MANDATE)
* **One-Liner Commands:** Always format and present shell execution or python run commands as a single continuous line (one-liner) without line breaks or backslashes (`\`). This avoids copy-paste issues (such as automatic line numbering or split execution in terminals).

