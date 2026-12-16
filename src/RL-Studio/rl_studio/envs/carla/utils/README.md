# CARLA Perceptions Benchmark Tool

This directory contains `perceptions_benchmark_automatic.py`, a robust offline evaluation script for benchmarking lane detection models (e.g., YOLOP, SegFormer) and geometric lane processing pipelines.

## Ground Truth Evaluation Mode (`labels.json`)

The script can mathematically evaluate predicted lane centers against CARLA simulator ground truth lane centers.

### How it Works
1. **Ground Truth Labels**: Ground truth lane center points are represented in 2D image coordinates (pixels).
2. **Comparison Metric**: For every predicted center point, the script performs vertical matching to find the closest ground truth point (`y_diff < 15` pixels). The horizontal distance is calculated as the error:
   $$\text{Error} = |x_{\text{predicted}} - x_{\text{ground\_truth}}|$$
3. **Accuracy Classification**:
   - **Good (Success)**: Average error across matched points is **under 45 pixels** (`avg_error < 45`).
   - **Bad (Failure)**: Average error is **45 pixels or more** (or if no lane centers are detected).
4. **Output Segmentation**:
   - Succeeding frames are saved in the `good/` and `good_raw/` directories.
   - Failing frames are saved in the `bad/` and `bad_raw/` directories to facilitate targeted training/fine-tuning.

### Usage

Provide the path to `labels.json` using the `--labels-json` argument:

```bash
python perceptions_benchmark_automatic.py --source /path/to/raw/images --save-dir /path/to/results/ --labels-json /path/to/labels.json --detection-modes yolop_v1_clean_optimized yolop_v2_clean_optimized
```

If `--labels-json` is omitted, the script will automatically search for a file named `labels.json` inside the source directory.
