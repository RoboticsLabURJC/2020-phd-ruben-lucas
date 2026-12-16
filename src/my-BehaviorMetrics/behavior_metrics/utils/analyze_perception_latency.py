#!/usr/bin/env python3
"""Compute perception pipeline latency timings and percentiles from a JSON metrics log."""

import argparse
import json

import numpy as np


def print_latency_from_json(json_path):
    """Compute Table 3 latency breakdown (Mean, Median, P95, P99) from JSON log."""
    with open(json_path, "r") as f:
        records = json.load(f)
    if not records:
        print(f"No latency records found in {json_path}.")
        return
    # Skip first 5 warmup frames if enough frames exist
    data = records[5:] if len(records) > 20 else records
    fields = [
        ("Multi-Task YOLOP Inference", "yolop_inference_ms"),
        ("Lane Marking Post-Processing (LinesPost)", "lines_post_ms"),
        ("Drivable Area Post-Processing (DrivablePost)", "drivable_post_ms"),
        ("Centerlane & Boundary Coordinate Extraction", "centerlane_extraction_ms"),
        ("SAC Policy Inference", "sac_inference_ms"),
        ("ROS Communication & State Normalization", "ros_and_norm_ms"),
        ("Total Perception-Action Latency", "total_latency_ms"),
    ]
    print(f"## Table 3 / Section 3.5: Latency Percentiles (N={len(data)} frames from {json_path})")
    print("| Pipeline Component | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for label, key in fields:
        arr = np.array([r[key] for r in data if key in r], dtype=float)
        if len(arr) == 0:
            continue
        print(
            f"| {label} | {np.mean(arr):.2f} | {np.median(arr):.2f} | "
            f"{np.percentile(arr, 95):.2f} | {np.percentile(arr, 99):.2f} |"
        )
    print()

    breakdown_fields = [
        ("Pre-wait Overhead", "pre_wait_overhead_ms"),
        ("Wait CARLA Tick / Queue", "wait_carla_tick_ms"),
        ("Image Decode & Copy", "img_decode_ms"),
        ("Sync Telemetry Read", "sync_telemetry_ms"),
        ("torch.cuda.empty_cache()", "cuda_empty_cache_ms"),
        ("GT & ROS Pub", "gt_and_ros_pub_ms"),
        ("State Normalization", "state_norm_ms"),
        ("CARLA apply_control()", "apply_control_ms"),
    ]
    if any(k in data[0] for _, k in breakdown_fields):
        print(f"## ROS & Normalization Breakdown (N={len(data)} frames)")
        print("| Sub-Component | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) |")
        print("| :--- | :---: | :---: | :---: | :---: |")
        for label, key in breakdown_fields:
            arr = np.array([r[key] for r in data if key in r], dtype=float)
            if len(arr) == 0:
                continue
            print(
                f"| {label} | {np.mean(arr):.2f} | {np.median(arr):.2f} | "
                f"{np.percentile(arr, 95):.2f} | {np.percentile(arr, 99):.2f} |"
            )
        print()


def print_latency_from_tensorboard(tb_dir):
    """Compute latency percentiles from TensorBoard event files if available."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("TensorBoard package not available in this Python environment.")
        return

    acc = EventAccumulator(tb_dir)
    acc.Reload()
    tags = acc.Tags().get("scalars", [])
    print(f"## Table 3 / Section 3.5: Latency Percentiles (from {tb_dir})")
    if not tags:
        print("No scalar tags found in TensorBoard directory.")
        return

    timing_tags = [t for t in ["sensor", "perception", "action", "display"] if t in tags]
    if not timing_tags:
        print(f"Found scalar tags {tags}, but none of sensor/perception/action/display.")
        return

    series = {t: np.array([e.value for e in acc.Scalars(t)], dtype=float) for t in timing_tags}
    lengths = {t: len(v) for t, v in series.items()}
    print(f"Scalar counts: {lengths}")
    if all(t in series for t in ["sensor", "perception", "action"]):
        min_len = min(len(series["sensor"]), len(series["perception"]), len(series["action"]))
        total_ms = (
            series["sensor"][:min_len] + series["perception"][:min_len] + series["action"][:min_len]
        ) * 1000.0
        print("| Metric | N | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: |")
        print(
            f"| Total Perception-Action Latency | {min_len} | {np.mean(total_ms):.2f} | "
            f"{np.median(total_ms):.2f} | {np.percentile(total_ms, 95):.2f} | "
            f"{np.percentile(total_ms, 99):.2f} |"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Calculate perception pipeline timings and percentiles from a JSON metrics log."
    )
    parser.add_argument(
        "json_path",
        nargs="?",
        help="Path to the JSON latency log (e.g., from brain_carla_sac_benchmark_yolop_stacked.py).",
    )
    parser.add_argument(
        "--tensorboard-dir",
        default=None,
        help="Optional TensorBoard log directory for latency percentiles.",
    )
    args = parser.parse_args()

    if not args.json_path and not args.tensorboard_dir:
        parser.error("Provide a latency JSON path (or --tensorboard-dir).")

    if args.json_path:
        print_latency_from_json(args.json_path)
    if args.tensorboard_dir:
        print_latency_from_tensorboard(args.tensorboard_dir)


if __name__ == "__main__":
    main()
