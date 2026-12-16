#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import argparse
import re
from datetime import datetime
import numpy as np

def clean_map_name(map_name):
    if '/' in map_name:
        map_name = map_name.split('/')[-1]
    if map_name.endswith('_Opt'):
        map_name = map_name[:-4]
    return map_name

def load_experiment_jsons(root_path, start_timestamp=None):
    results = []
    for dirpath, _, filenames in os.walk(root_path):
        for fname in filenames:
            # Match experiment JSON file (excluding experiment_elapsed_times)
            if fname.endswith('.json') and not fname.startswith('experiment_elapsed_times'):
                full_path = os.path.join(dirpath, fname)
                try:
                    folder_name = os.path.basename(dirpath)
                    
                    # If start_timestamp is specified, check modification time of folder
                    if experiments_starting_time > 0:
                        if os.stat(dirpath).st_mtime < experiments_starting_time:
                            continue
                            
                    with open(full_path, 'r') as f:
                        data = json.load(f)
                    if 'carla_map' in data:
                        data['source_file'] = full_path
                        results.append(data)
                except Exception:
                    pass
    return results

def main():
    global experiments_starting_time
    parser = argparse.ArgumentParser(description="Generate tabular objective metrics summary across CARLA towns grouped by model.")
    parser.add_argument("--path", required=False, help="Path to scan for experiment folders", default='./')
    parser.add_argument("--output", required=False, help="Markdown file to save the summary table", default='metrics_summary.md')
    parser.add_argument("--start-time", required=False, help="Only include experiments started after YYYYMMDD-HHMMSS (default: all)", default=None)
    parser.add_argument("--include-invasions", action="store_true", help="Include lane invasions as an infraction in success rate calculation")
    args = parser.parse_args()

    experiments_starting_time = 0.0
    if args.start_time:
        try:
            dt = datetime.strptime(args.start_time, "%Y%m%d-%H%M%S")
            experiments_starting_time = dt.timestamp()
            print(f"Filtering experiments started after: {args.start_time}")
        except ValueError:
            print(f"Error: Invalid start-time format '{args.start_time}'. Use YYYYMMDD-HHMMSS.")
            sys.exit(1)

    print(f"Scanning directory '{args.path}' for experiment metrics...")
    experiments = load_experiment_jsons(args.path, experiments_starting_time)
    if not experiments:
        print("No valid experiment metric JSON files found.")
        sys.exit(0)

    print(f"Found {len(experiments)} experiment result files.")

    # Group results by model, and then by clean map name
    grouped_data = {} # format: {model_name: {town_name: [list of run dicts]}}
    for data in experiments:
        # Determine model name
        model = data.get('experiment_model')
        if isinstance(model, list):
            model = model[0] if len(model) > 0 else ''
        if not model or not str(model).strip():
            model = data.get('brain_file', 'default')
        model_name = str(model).strip()

        raw_map = data.get('carla_map', 'Unknown')
        town = clean_map_name(raw_map)

        if model_name not in grouped_data:
            grouped_data[model_name] = {}
        if town not in grouped_data[model_name]:
            grouped_data[model_name][town] = []
        grouped_data[model_name][town].append(data)

    sorted_models = sorted(grouped_data.keys())

    output_parts = [
        "# Behavior Metrics Offline Summary Report\n",
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total processed runs: {len(experiments)}\n"
    ]

    for model_name in sorted_models:
        model_towns = grouped_data[model_name]
        sorted_towns = sorted(model_towns.keys())
        
        # Build metric results for this model
        town_metrics = {}
        for town in sorted_towns:
            town_exps = model_towns[town]
            total_runs = len(town_exps)
            
            success_count = 0
            collisions_list = []
            lane_invasions_list = []
            avg_speed_list = []
            max_speed_list = []
            dev_mean_list = []
            all_dev_points = []
            steer_sudden_list = []
            completed_dist_list = []

            for exp in town_exps:
                cause = exp.get('termination cause', 'N/A')
                collisions = exp.get('collisions', 0)
                lane_invasions = exp.get('lane_invasions', 0)
                
                # Success check (collisions == 0 and optionally lane_invasions == 0 based on include-invasions flag)
                is_success = False
                invasion_ok = (lane_invasions == 0) if args.include_invasions else True
                
                if cause == 'success' and collisions == 0 and invasion_ok:
                    is_success = True
                elif cause == 'time out' and collisions == 0 and invasion_ok:
                    is_success = True
                elif cause == 'N/A' and collisions == 0 and invasion_ok:
                    is_success = True
                    
                if is_success:
                    success_count += 1

                collisions_list.append(collisions)
                lane_invasions_list.append(lane_invasions)
                
                # Average/Max Speed
                if 'average_speed' in exp:
                    if collisions == 0:
                        avg_speed_list.append(exp['average_speed'])
                if 'max_speed' in exp:
                    max_speed_list.append(exp['max_speed'])
                
                # Deviation Mean
                dev_mean = exp.get('position_deviation_mean')
                if dev_mean is not None:
                    if collisions == 0:
                        dev_mean_list.append(dev_mean)

                # Deviation Points for Percentiles
                devs = exp.get('position_deviations', [])
                if devs:
                    if collisions == 0:
                        all_dev_points.extend(devs)

                # Steer Suddenness
                steer_sudden = exp.get('suddenness_distance_steer_per_km')
                if steer_sudden is not None:
                    if collisions == 0:
                        steer_sudden_list.append(steer_sudden)
                    
                completed_dist = exp.get('completed_distance')
                if completed_dist is not None:
                    if collisions == 0:
                        completed_dist_list.append(completed_dist)

            # Compute average metrics safely
            success_pct = (success_count / total_runs) * 100.0 if total_runs > 0 else 0.0
            avg_collisions = np.nanmean(collisions_list) if collisions_list else 0.0
            avg_lane_invasions = np.nanmean(lane_invasions_list) if lane_invasions_list else 0.0
            avg_speed = np.nanmean(avg_speed_list) if avg_speed_list else 0.0
            avg_max_speed = np.nanmean(max_speed_list) if max_speed_list else 0.0
            avg_dev_mean = np.nanmean(dev_mean_list) if dev_mean_list else 0.0
            
            p95 = np.percentile(all_dev_points, 95) if all_dev_points else 0.0
            p99 = np.percentile(all_dev_points, 99) if all_dev_points else 0.0
            
            avg_steer_sudden = np.nanmean(steer_sudden_list) if steer_sudden_list else 0.0
            avg_completed_dist = np.nanmean(completed_dist_list) if completed_dist_list else 0.0

            town_metrics[town] = {
                'Successful runs': f"{success_pct:.1f}% ({success_count}/{total_runs})",
                'Collisions': f"{avg_collisions:.3f}",
                'Lane invasions': f"{avg_lane_invasions:.3f}",
                'Average speed (km/h)': f"{avg_speed:.2f}",
                'Max speed (km/h)': f"{avg_max_speed:.2f}",
                'Dev mean (m)': f"{avg_dev_mean:.3f}",
                'Dev P95 (m)': f"{p95:.3f}",
                'Dev P99 (m)': f"{p99:.3f}",
                'Steer suddenness': f"{avg_steer_sudden:.3f}",
                'Completed distance (m)': f"{avg_completed_dist:.2f}"
            }

        # Generate Markdown Table for this model
        headers = ["Metric"] + sorted_towns
        header_row = "| " + " | ".join(headers) + " |"
        separator_row = "| " + " | ".join(["---"] * len(headers)) + " |"

        metrics_to_show = [
            'Successful runs',
            'Collisions',
            'Lane invasions',
            'Average speed (km/h)',
            'Max speed (km/h)',
            'Dev mean (m)',
            'Dev P95 (m)',
            'Dev P99 (m)',
            'Steer suddenness',
            'Completed distance (m)'
        ]

        rows = []
        for m in metrics_to_show:
            cols = [m]
            for town in sorted_towns:
                cols.append(town_metrics[town][m])
            rows.append("| " + " | ".join(cols) + " |")

        table_md = "\n".join([header_row, separator_row] + rows)
        
        # Build model section
        model_header = f"## Model: {model_name}"
        output_parts.append(f"{model_header}\n\n{table_md}\n")

    final_report_md = "\n".join(output_parts)

    # Print results to stdout
    print("\n" + "="*50 + "\n   OBJECTIVE PERFORMANCE SUMMARY BY MODEL\n" + "="*50)
    print(final_report_md)
    print("="*50 + "\n")

    # Save to Markdown file
    try:
        with open(args.output, 'w') as f:
            f.write(final_report_md)
        print(f"Summary saved successfully to: {args.output}")
    except Exception as e:
        print(f"Error saving summary file: {e}")

if __name__ == '__main__':
    main()
