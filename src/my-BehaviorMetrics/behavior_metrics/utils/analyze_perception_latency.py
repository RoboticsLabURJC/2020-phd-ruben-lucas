#!/usr/bin/env python3
"""Compute perception pipeline latency timings and percentiles from JSON metrics log(s)."""

import argparse
import glob
import json
import os

import numpy as np


def load_records(paths, recursive=False):
    """Load and concatenate records from one or more JSON files or directories."""
    json_files = []
    for path in paths:
        if os.path.isdir(path):
            pattern = os.path.join(path, "**", "*.json") if recursive else os.path.join(path, "*.json")
            found = sorted(glob.glob(pattern, recursive=recursive))
            if not found:
                print(f"Warning: No .json files found in {path}")
            json_files.extend(found)
        elif os.path.isfile(path):
            json_files.append(path)
        else:
            print(f"Warning: Path not found: {path}")

    all_data = []
    valid_files = []
    for jf in json_files:
        try:
            with open(jf, "r") as f:
                records = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"Warning: Skipping {jf} ({e})")
            continue

        if not isinstance(records, list) or not records:
            print(f"Warning: No latency records found in {jf}.")
            continue

        # Skip first 5 warmup frames per run if enough frames exist
        data = records[5:] if len(records) > 20 else records
        all_data.extend(data)
        valid_files.append(jf)

    return all_data, valid_files


def print_table(title, fields, data):
    """Print a Markdown latency table for the given fields."""
    print(title)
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


def print_latency_from_jsons(paths, recursive=False):
    """Compute Table 3 latency breakdown (Mean, Median, P95, P99) from JSON log(s)."""
    data, valid_files = load_records(paths, recursive=recursive)
    if not data:
        print("No valid latency records found.")
        return

    fields = [
        ("Multi-Task YOLOP Inference", "yolop_inference_ms"),
        ("Lane Marking Post-Processing (LinesPost)", "lines_post_ms"),
        ("Drivable Area Post-Processing (DrivablePost)", "drivable_post_ms"),
        ("Centerlane & Boundary Coordinate Extraction", "centerlane_extraction_ms"),
        ("SAC Policy Inference", "sac_inference_ms"),
        ("ROS Communication & State Normalization", "ros_and_norm_ms"),
        ("Total Perception-Action Latency", "total_latency_ms"),
    ]
    source_desc = valid_files[0] if len(valid_files) == 1 else f"{len(valid_files)} JSON files"
    print_table(
        f"## Table 3 / Section 3.5: Latency Percentiles (N={len(data)} frames from {source_desc})",
        fields,
        data,
    )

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
    if any(k in r for r in data for _, k in breakdown_fields):
        print_table(
            f"## ROS & Normalization Breakdown (N={len(data)} frames)",
            breakdown_fields,
            data,
        )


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
        description="Calculate perception pipeline timings and percentiles from JSON metrics log(s)."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Path(s) to JSON latency log(s) or directories containing JSON logs.",
    )
    parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Recursively search for .json files inside provided directories.",
    )
    parser.add_argument(
        "--tensorboard-dir",
        default=None,
        help="Optional TensorBoard log directory for latency percentiles.",
    )
    args = parser.parse_args()

    if not args.paths and not args.tensorboard_dir:
        parser.error("Provide at least one JSON file/directory path (or --tensorboard-dir).")

    if args.paths:
        print_latency_from_jsons(args.paths, recursive=args.recursive)
    if args.tensorboard_dir:
        print_latency_from_tensorboard(args.tensorboard_dir)


if __name__ == "__main__":
    main()