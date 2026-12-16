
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
* **Phase 1 (CARLA Drivable Area)**: Tunes the Encoder and DA Head to synthetic CARLA data. Uses `weights/End-to-end.pth` as the starting point.
* **Phase 2 (MuLane Lane Lines)**: Mathematically locks the Encoder and DA Head to preserve Phase 1. Tunes *only* the Lane Line head using the external MuLane dataset.
* **Precision Polish**: To squeeze out maximum Lane Line IoU (pushing from ~0.29 to ~0.35+), lower the learning rate (`_C.TRAIN.LR0`) from `0.0001` to `0.00005` and train for an additional 50 epochs.

### 3. Verification & Inference Check
* Always verify that domain preservation worked using the custom `scripts/evaluate_demo.py` tool. It mathematically checks the DA IoU against the 20 ground-truth CARLA test images.
* Final optimal weights (e.g., the 100-Epoch Precision Polish model) must be manually moved/copied to `training/YOLOP/weights/End-to-end.pth` to ensure external ROS inference scripts utilize the new upgrades.
