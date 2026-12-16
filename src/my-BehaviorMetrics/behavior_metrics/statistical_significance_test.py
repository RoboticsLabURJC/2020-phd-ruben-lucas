#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import argparse
import numpy as np
from scipy import stats
from datetime import datetime

def clean_map_name(map_name):
    if '/' in map_name:
        map_name = map_name.split('/')[-1]
    if map_name.endswith('_Opt'):
        map_name = map_name[:-4]
    return map_name

def load_experiment_jsons(root_path):
    results = []
    for dirpath, _, filenames in os.walk(root_path):
        for fname in filenames:
            if fname.endswith('.json') and not fname.startswith('experiment_elapsed_times'):
                full_path = os.path.join(dirpath, fname)
                try:
                    with open(full_path, 'r') as f:
                        data = json.load(f)
                    if 'carla_map' in data:
                        data['source_file'] = full_path
                        results.append(data)
                except Exception:
                    pass
    return results

def run_kruskal_test(groups):
    """Run Kruskal-Wallis H-test on a dictionary of {group_name: [values]}"""
    # Filter out empty groups and groups with fewer than 2 elements
    valid_groups = {name: vals for name, vals in groups.items() if len(vals) >= 2}
    
    if len(valid_groups) < 2:
        return None, None, f"Insufficient data (need at least 2 groups with >= 2 runs). Got: {[(k, len(v)) for k, v in groups.items()]}"
    
    # Check if there is zero variance across all combined samples
    all_vals = []
    for vals in valid_groups.values():
        all_vals.extend(vals)
    if np.var(all_vals) == 0:
        return 0.0, 1.0, "All samples are identical (zero variance)."
        
    try:
        args = list(valid_groups.values())
        h_stat, p_val = stats.kruskal(*args)
        return h_stat, p_val, None
    except Exception as e:
        return None, None, f"Error running test: {e}"

def format_p_value(p_val):
    if p_val is None:
        return "N/A"
    if p_val < 0.001:
        return "p < 0.001 (Highly Significant ***)"
    elif p_val < 0.01:
        return f"p = {p_val:.4f} (Significant **)"
    elif p_val < 0.05:
        return f"p = {p_val:.4f} (Significant *)"
    else:
        return f"p = {p_val:.4f} (Not Significant, p >= 0.05)"

def main():
    parser = argparse.ArgumentParser(description="Kruskal-Wallis nonparametric test for Behavior Metrics data.")
    parser.add_argument("--path", required=False, help="Path to scan for experiment folders", default='./')
    args = parser.parse_args()

    print(f"Scanning directory '{args.path}' for results...")
    experiments = load_experiment_jsons(args.path)
    if not experiments:
        print("No valid experiment metric JSON files found.")
        sys.exit(1)

    print(f"Found {len(experiments)} experiment results.\n")

    # Group data: {town: {metric: {model: [values]}}}
    # Metrics to test: 'position_deviation_mean' (excluding collisions), 'lane_invasions' (all runs)
    towns_data = {}
    
    for exp in experiments:
        raw_map = exp.get('carla_map', 'Unknown')
        town = clean_map_name(raw_map)
        
        # Determine model
        model = exp.get('experiment_model')
        if isinstance(model, list):
            model = model[0] if len(model) > 0 else ''
        if not model or not str(model).strip():
            model = exp.get('brain_file', 'default')
        model_name = str(model).strip()
        
        collisions = exp.get('collisions', 0)
        dev_mean = exp.get('position_deviation_mean')
        lane_invasions = exp.get('lane_invasions', 0)
        
        if town not in towns_data:
            towns_data[town] = {
                'deviation': {},
                'invasions': {}
            }
            
        # 1. Lateral Deviation (only for successful/non-collided runs)
        if dev_mean is not None and collisions == 0:
            if model_name not in towns_data[town]['deviation']:
                towns_data[town]['deviation'][model_name] = []
            towns_data[town]['deviation'][model_name].append(dev_mean)
            
        # 2. Lane Invasions (all runs)
        if lane_invasions is not None:
            if model_name not in towns_data[town]['invasions']:
                towns_data[town]['invasions'][model_name] = []
            towns_data[town]['invasions'][model_name].append(lane_invasions)

    sorted_towns = sorted(towns_data.keys())
    
    report_lines = [
        "# Nonparametric Statistical Significance Report (Kruskal-Wallis H-test)\n",
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "This report assesses whether the performance differences between the models are statistically significant.",
        "The Kruskal-Wallis test does not assume a normal distribution of the datasets.\n"
    ]

    for town in sorted_towns:
        town_header = f"## Town / Map: {town}"
        report_lines.append(town_header)
        report_lines.append("-" * len(town_header))
        
        # --- TEST 1: Lateral Deviation ---
        dev_groups = towns_data[town]['deviation']
        h_dev, p_dev, err_dev = run_kruskal_test(dev_groups)
        
        report_lines.append("\n### 1. Lateral Deviation (Mean Absolute Error, non-collided runs)")
        report_lines.append("Comparing lateral deviation distributions across models:")
        for m, vals in sorted(dev_groups.items()):
            report_lines.append(f"  * **{m}**: {len(vals)} runs (mean: {np.mean(vals):.4f}m, std: {np.std(vals):.4f}m)")
            
        if err_dev:
            report_lines.append(f"  * *Test Skipped:* {err_dev}")
        else:
            report_lines.append(f"  * **H-statistic:** {h_dev:.4f}")
            report_lines.append(f"  * **p-value:** {format_p_value(p_dev)}")
            
        # --- TEST 2: Lane Invasions ---
        inv_groups = towns_data[town]['invasions']
        h_inv, p_inv, err_inv = run_kruskal_test(inv_groups)
        
        report_lines.append("\n### 2. Lane Invasions (All runs)")
        report_lines.append("Comparing lane invasion distributions across models:")
        for m, vals in sorted(inv_groups.items()):
            report_lines.append(f"  * **{m}**: {len(vals)} runs (mean: {np.mean(vals):.3f}, std: {np.std(vals):.3f})")
            
        if err_inv:
            report_lines.append(f"  * *Test Skipped:* {err_inv}")
        else:
            report_lines.append(f"  * **H-statistic:** {h_inv:.4f}")
            report_lines.append(f"  * **p-value:** {format_p_value(p_inv)}")
            
        report_lines.append("\n" + "="*50 + "\n")

    final_report = "\n".join(report_lines)
    print(final_report)
    
    # Save report
    output_fname = "statistical_significance_report.md"
    try:
        with open(output_fname, 'w') as f:
            f.write(final_report)
        print(f"Report successfully saved to: {output_fname}")
    except Exception as e:
        print(f"Error saving report file: {e}")

if __name__ == '__main__':
    main()
