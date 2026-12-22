# YOLOP CARLA Fine-Tuning & Perception Benchmark (`perception_training`)

This module implements the vision-based perception fine-tuning and evaluation pipeline for CARLA lane-following control, combining synthetic CARLA data with real-world TuLane samples.

### Pipeline Overview
- **Training Data (4,000 CARLA frames + TuLane):** Synthetic frames captured in synchronous CARLA (`0.1s`, $1280\times720$, $\text{FOV}_h=110^\circ$) across **Town01, Town03, and Town04** (80%/20% train/val split, `random_state=42`) combined with real-world **TuLane** samples.
- **Two-Phase Sequential Fine-Tuning:** Tunes the **Encoder + Drivable Area** head first, then tunes only the **Lane-Line** head (`lr0 = 5e-5`, cosine decay, Adam, batch size 2), while keeping the **Detection head** and **BatchNorm running statistics** frozen in `eval()` mode to prevent catastrophic forgetting.
- **Zero-Overlap Test Evaluation:** Evaluated on **1,000 unseen CARLA frames** from **Town02, Town06, and Town10HD** (94.44% DA IoU, 31.28% LL IoU, 76.11% Global mIoU) and **2,000 real-world TuLane images** (38.92% LL IoU).
- **Deployment:** Final fine-tuned weights (`End-to-end.pth`) are exported to `src/RL-Studio/rl_studio/envs/carla/utils/yolop/weights/End-to-end.pth` (hosted on Hugging Face at `rlucasz93/cav_ad_benchmark`).

---

## 📂 Codebase Directory Structure

```text
yolopV2-Carla/
├── datasets/                             # All raw and processed dataset files
│   ├── CARLALANE_dataset/                # Real-world TuLane dataset
│   ├── raw_data/                         # Centralized CARLA standard and failures images
│   ├── failures_yolop_dataset/            # Failures-only curated training set
│   └── yolop_dataset/                     # Converted and compiled YOLOP training set
├── models/                               # Neural network architectures and checkpoints
│   ├── other_models/                     # PersFormer, MapTR, and SegFormer configurations and runs
│   └── yolop/                            # YOLOPv1 & YOLOPv2 implementations
│       ├── official_yolopv2_repo/         # Official YOLOPv2 codebase
│       └── retrained_yolop_models/        # Active retraining folder (runs, config, and weights)
├── scripts/                              # All orchestrators, pipelines, and utility files
│   ├── training/                         # Pipeline orchestrators, sequential training, and phase loops
│   ├── dataset_builder/                  # Image generation and conversion utilities
│   │   ├── collection/                   # CARLA raw image and failure data-miner
│   │   └── conversion/                   # YOLOP binary mask generators and dataset mergers
│   └── benchmarks/                       # Ultimate multi-dimensional validation suite
├── GEMINI.md                             # Perception Engineering Expert rules and guidelines
├── shortcuts.md                          # Quick shortcut keys and commands
└── requirements.txt                      # Dependencies list
```

---

## 🚀 Directory & Script Explanations

### 1. `datasets/`
*   `CARLALANE_dataset`: Real-world and TuLane datasets used for validating lane geometry transferability.
*   `raw_data`: Target folder for all CARLA data collection, including standard maps (Town01-04) and hard-curve `failures` mined online.
*   `failures_yolop_dataset`: A curated failures-only training set formatted for YOLOP binary masks.
*   `yolop_dataset`: The fully merged, active-learning, formatted dataset ready for YOLOP retraining.

### 2. `models/`
*   `models/other_models`: Stores PersFormer 3D Lane, MapTR, and SegFormer models, configs, and training log directories.
*   `models/yolop/official_yolopv2_repo`: Contains the unmodified, official YOLOPv2 repository and its weight files.
*   `models/yolop/retrained_yolop_models`: Our active YOLOPv1 training repository containing model states, the master configuration `lib/config/carla.py`, and run folders (e.g. `checkpoint.pth` representing the final active weights).

### 3. `scripts/`

#### 📂 `scripts/training/`
*   `autonomous_optimizer.py`: **The Autonomous Optimization Loop**. Executes a fully automated, active-learning iteration pipeline entirely locally. It automatically runs autopilot data-mining in CARLA, recompiles the dataset, trains the model, runs the validation benchmark, compares metrics, and safely promotes the weights if accuracy exceeds the previous baseline!
*   `recompile_and_retrain.sh`: Cleans `yolop_dataset`, runs standard CARLA conversion, merges the real-world TuLane dataset, merges the 482 failure curves, and launches Phase 2 retraining.
*   `retrain_phase2.sh`: Runs the actual YOLOP Phase 2 (Lane Lines Only) training loop with lower learning rate, resolving weights using absolute paths and enforcing safety checks.
*   `run_automated_retrain_flow.sh`: Waits for data collection process to finish, converts failure cases, and triggers Phase 2 Lane Lines retraining automatically.
*   `run_full_pipeline.sh`: Fully automates data collection, dataset conversion, and YOLOP training in one end-to-end flow.
*   `train_sequential.sh`: Implements the 2-phase sequential pipeline (Drivable Area -> Lane Lines) with DataParallel and BatchNorm evaluations preserved to avoid catastrophic forgetting.
*   `train_phase1_only.sh` & `train_phase2_only.sh`: Run isolated Phase 1 (Drivable Area) or Phase 2 (Lane Lines) training.
*   `train_hybrid_tulane.sh`: Combines synthetic CARLA data and TuLane real-world data at a balanced 1:1 ratio.
*   `train_ultimate_sequential.sh`: Fully automated master sequentials training run.
*   `train_yolop.sh`: Generic wrapper script to train YOLOP with custom flags.
*   `train_segformer.py`: Retrains the SegFormer B5 transformer on CARLA data.
*   `run_continuous_pipeline.sh` & `run_fast_pipeline.sh`: Continuous background active-learning pipeline drivers.

#### 📂 `scripts/dataset_builder/`
##### `collection/`
*   `collect_data.py`: Connects to CARLA, randomizes weather, spawns an autopilot vehicle, runs YOLOP online to track and extract hard curves where perception fails, and saves RGB + Seg raw frames and coordinate centers to the centralized `datasets/raw_data/` folder.

##### `conversion/`
*   `convert_to_yolop.py`: Reads raw CARLA RGB + Seg masks and outputs binary YOLOP masks (`da_seg_annotations` and `ll_seg_annotations`) with optional pseudo-labeling.
*   `balance_and_convert.py`: Balances real-world TuLane and CARLA datasets before conversion.
*   `create_balanced_tulane_carla_dataset.py`: Builds a balanced training split by select-copying 3000/3000 CARLA and TuLane images.
*   `merge_failures_to_dataset.py` & `prepare_failures_dataset.py`: Prepare and merge the curated 482 failure curves directly into the training YOLOP dataset.
*   `merge_external_dataset.py`: Merges raw external datasets (e.g. TuLane) into the current training dataset.
*   `merge_mulane.py`: Merges MuLane dataset lanes.
*   `create_improved_town02.py`: Creates a higher-quality subset of Town02 images for targeted validation.
*   `create_mixed_dataset.py` & `create_mixed_dataset_ll.py`: Create balanced cross-town mixed datasets for robust segmentation.
*   `prep_curvy_images.py`: Extracts and separates curvy frames based on curvature segmentation tags.
*   `refine_labels_with_original_yolop.py`: Uses the original pretrained model to refine and denoise lane labels.

#### 📂 `scripts/benchmarks/`
*   `benchmark_ultimate.py`: **The Ultimate Perception Validation Suite**. Runs 3,200 evaluations (1,600 baseline vs 1,600 retrained) on Town01, Town02, Town03, and Town04. It computes standard segment mIoU and routes outputs through your custom `RL-Studio` postprocessing to calculate centerline tracking errors, categorizing performance by Town, Curve Geometry, Left/Right turns, and tracking success. Generates a markdown report at `scripts/benchmark_results/ultimate_report.md`.
*   `benchmark_one_model.py`: **Baseline vs New Model Overlay \& Montage Generator**. Evaluates a baseline weight and a new weight file against a fixed benchmark dataset. Generates raw metric comparisons and saves side-by-side PNG overlays of (Ground Truth vs Baseline vs Retrained) under `scripts/benchmark_results/overlays/`, followed by an outstanding 5x3 visual vertical collage at `scripts/benchmark_results/benchmark_montage.jpg`.
*   `benchmark_comparison.py`: Formats and evaluates an arbitrary list of models side-by-side on precision/recall metrics.
*   `benchmark_latency.py`: Measures end-to-end processing latency (pre-processing, inference, and post-processing tracking) in milliseconds and frames-per-second (FPS) to ensure robotics control loop compliance.
*   `benchmark_production_folder.py`: Automatically runs audits across all weight checkpoints in your production directory to identify the absolute best model.
*   `benchmark_tulane.py` & `benchmark_tulane_v2.py`: Benchmark models specifically against real-world TuLane lane boundaries.
*   `visual_benchmark_collage.py`: Generates qualitative comparison collage images of multiple models side-by-side for edge-case diagnostics.
*   `evaluate_demo.py` & `evaluate_town.py`: Fast math validations that compute IoUs for standard CARLA test images.
*   `visualize_carla_da.py` & `compare_specific_images.py`: Visualization and overlay utilities for qualitative comparison.
*   `setup_benchmark_env.sh`: Installs benchmark dependencies in the virtual environment.

---

## 🧠 Training Methodology (Sequential Two-Phase Fine-Tuning)

To adapt YOLOP to CARLA's visual domain without catastrophic forgetting of its pretrained representations, fine-tuning is performed **sequentially in two phases** rather than simultaneously:

1. **Data Collection & Zero-Leakage Split**:
   * **Fine-tuning towns (`Town01, Town03, Town04`)**: Collected in CARLA synchronous mode ($\Delta t = 0.1\text{ s}$) at $1280 \times 720$ resolution ($\text{FOV}_h = 110^\circ$, pose $x=0.3\text{ m}, y=0.0\text{ m}, z=2.5\text{ m}, \text{pitch}=-1.0^\circ$) under randomized dry-asphalt lighting (sun azimuth $[0^\circ, 360^\circ]$, elevation $\{8^\circ, 15^\circ, 25^\circ, 35^\circ, 50^\circ, 75^\circ\}$, cloudiness $[0, 100]\%$, fog $\{0, 5, 15\}$). `convert_to_yolop.py` splits CARLA frames 80%/20% (`random_state=42`) into `train`/`val` and merges real-world TuLane samples.
   * **Held-out evaluation towns (`Town02, Town06, Town10HD`)**: Strictly excluded from all training/collection scripts to guarantee zero town or frame overlap.
2. **Preprocessing & Augmentation**:
   * $1280 \times 720$ RGB images are aspect-ratio resized and letterbox-padded (`auto=True`, gray border `114`) to $640 \times 384$ with ImageNet normalization, plus random perspective ($\pm 10^\circ$ rotation, $0.1$ translation, $0.25$ scale), HSV jitter, and horizontal flip ($p = 0.5$).
3. **Sequential Phase Freezing (`tools/train.py` & `lib/core/function.py`)**:
   * **Phase 1 (`--drivable-only`)**: Tunes the **Encoder (`0–16`)** and **Drivable Area Head (`25–33`)** on CARLA data while freezing the **Detection Head (`17–24`)** and **Lane-Line Head (`34–42`)**.
   * **Phase 2 (`--lane-only`)**: Tunes **only the Lane-Line Head (`34–42`)** on hybrid CARLA + TuLane data using Adam ($\text{LR}_0 = 5 \times 10^{-5}$, cosine decay, 3 warmup epochs, batch size 2), while locking the Encoder, Detection Head, and Drivable Area Head with `requires_grad=False` and explicitly re-applying `module.eval()` after `model.train()` (handling both `model.*` and `module.model.*` DataParallel/DDP prefixes) so BatchNorm running statistics are preserved.

---

## 🚀 Running the Retraining Workflows

### **1. Run Fully Autonomous Active-Learning Optimization Loop (`autonomous_optimizer.py`)**
If you want the system to optimize itself completely autonomously—running CARLA data-mining, recompiling datasets, training, validating, comparing results against the baseline, and only keeping/promoting improvements **all in the background with ZERO Gemini token cost**—simply execute:
```bash
python3 scripts/training/autonomous_optimizer.py <carla_port> <max_iterations> <epochs_per_iteration>
```
*   **Example (3 Iterations, 15 Epochs each on CARLA port 2000):**
    ```bash
    python3 scripts/training/autonomous_optimizer.py 2000 3 15
    ```
*   **Monitoring Progress:** You can monitor the entire execution in real-time by tailing the autonomous log file:
    ```bash
    tail -f logs/autonomous_optimizer.log
    ```

### **2. YOLOP Retraining on Curvy Failure Cases (Manual / Offline)**
To automatically rebuild the active learning dataset (CARLA standard towns + TuLane real-world lanes + 482 curvy failure frames) and relaunch a 30-epoch Lane Lines retraining pipeline with safe absolute weights and low learning rates, execute:
```bash
bash scripts/training/recompile_and_retrain.sh
```
*Note: This is an **offline** workflow. It does not launch CARLA or mine new images. It compiles pre-mined failures and standard data on disk, trains, and automatically promotes any improvements.*

### **3. YOLOP Dual-Head Precision Polish Sequence (Manual / Offline)**
To completely polish **BOTH Drivable Area and Lane Lines heads** sequentially (pushing both heads to peak mIoU while avoiding catastrophic forgetting via targeted unfreezing), execute:
```bash
bash scripts/training/polish_both_heads.sh
```
*Note: This is also an **offline** workflow. It trains the DA head first for 15 epochs (increasing road segmentation loss gain to 1.2), automatically saves the intermediate checkpoint, and then trains the LL head for 30 epochs on top of it. It auto-promotes the finished weights to your `weights/` baseline and evaluates.*

### **🔄 Checking CARLA & Optimizer Stage**
To check if the CARLA simulator (port 2000) is free to use while the optimizer is running, run this diagnostic script:
```bash
if pgrep -f "collect_data.py" > /dev/null; then echo -e "\n🔴 STATUS: CARLA is OCCUPIED! Do NOT launch other scripts on port 2000.\nCurrently in Step 1/4 (Active Failure Mining).\n"; else echo -e "\n🟢 STATUS: CARLA is FREE! Safe to use port 2000.\nCurrently in Step 2, 3, or 4 (Training/Benchmarking).\n"; fi && tail -n 8 logs/autonomous_optimizer.log
```

---

## 📊 Running the Benchmarking \& Evaluation Suite

### **1. Run the Ultimate Multi-Dimensional Validation Suite (`benchmark_ultimate.py`)**
This script evaluates the baseline against the retrained checkpoint over **1,600 images**, processes them through the `RL-Studio` postprocessing tracking agents, calculates average centerline tracking pixel errors, and splits statistics by town and left/right curves:
```bash
python3 scripts/benchmarks/benchmark_ultimate.py
```
*   **Result Output:** Saved as a clean, formatted Markdown table report at `scripts/benchmark_results/ultimate_report.md`.
*   **Comparing Custom Model Weights:** You can specify custom weight files using the `--baseline` and `--new_model` arguments:
    ```bash
    python3 scripts/benchmarks/benchmark_ultimate.py --baseline <path_to_baseline_weights.pth> --new_model <path_to_new_weights.pth>
    ```

### **2. Audit all checkpoints in a Production Weights Folder (`benchmark_production_folder.py`)**
To quickly benchmark and rank all `.pth` model weights inside a production folder (and its subdirectories) on a high-signal 100-image subset, run:
```bash
python3 scripts/benchmarks/benchmark_production_folder.py <path_to_weights_dir>
```
*   **Example:**
    ```bash
    python3 scripts/benchmarks/benchmark_production_folder.py /home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/envs/carla/utils/yolop/weights
    ```

### **3. Batch Deep Evaluation on All Models**
To run the deep `benchmark_ultimate.py` validation (including centerline tracking success and physics-informed error rates) sequentially on all models in a folder, run:
```bash
find <path_to_weights_dir> -name "*.pth" ! -name "End-to-end.pth" -exec python3 scripts/benchmarks/benchmark_ultimate.py --baseline <path_to_baseline_weights.pth> --new_model {} \;
```

### **4. Generate Visual Comparison Montage Overlays (`benchmark_one_model.py`)**
To visually inspect side-by-side performance (Ground Truth vs Baseline vs New Weights) on random validation frames and generate a high-signal comparative collage, run:
```bash
python3 scripts/benchmarks/benchmark_one_model.py <path_to_baseline_weights.pth> <path_to_new_weights.pth>
```
*   **Overlay Frame Images:** Written to `scripts/benchmark_results/overlays/`.
*   **5-Frame High-Resolution Vertical Montage:** Saved as `scripts/benchmark_results/benchmark_montage.jpg`. This is ideal for quick, qualitative audits of shadows and sharp curve edge-cases.

---

## 🚀 Deploying SegFormer to RL-Studio

Once the re-training of the **Master SegFormer B5** is complete, follow these steps to promote the model to the production training environment in `RL-Studio`:

1.  **Locate the re-trained weights**:
    The final model (weights + config + processor) is stored in:
    `models/other_models/SegFormer_CARLA_v2/final_master_b5`

2.  **Move to production folder**:
    Copy the entire contents of that folder to the `RL-Studio` utility directory:
    ```bash
    mkdir -p /home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/envs/carla/utils/segformer/weights/
    cp -r models/other_models/SegFormer_CARLA_v2/final_master_b5 /home/ruben/Desktop/unibotics/src/RL-Studio/rl_studio/envs/carla/utils/segformer/weights/
    ```

3.  **Inference Specification**:
    The model uses 3 semantic classes for panoptic-like perception:
    - **Class 0**: Background/Sidewalks.
    - **Class 1**: Drivable Area (Road).
    - **Class 2**: Lane Lines (Priority).

This model is intended to replace the YOLOP-based perception head for improved stability in shadows and complex lane geometries.
