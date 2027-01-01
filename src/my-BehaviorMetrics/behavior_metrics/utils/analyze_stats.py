#!/usr/bin/env python3
"""Read-only statistical analysis script for BehaviorMetrics paper tables.

Computes:
1. Route Completion (Success Rate) and Strict (Violation-Free) Success Rate, plus
   both All-Episode (survivor-bias-free) and Completed-Only (collision-free)
   Mean ± SD across runs for:
   - Table 4 (algorithms_benchmark)
   - Table 5 (ablation_study)
   - Table 6 (perception_comparison)
2. Kruskal-Wallis H tests across (DDPG, PPO, SAC, TD3) on all-episode
   Mean Lateral Deviation and Lane Invasions (pooled and per-town) with
   epsilon-squared effect size, plus pairwise Mann-Whitney U post-hoc tests
   (SAC vs. DDPG/PPO/TD3) with Holm-Bonferroni adjusted p-values.
"""

import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict
from datetime import datetime

import numpy as np
from scipy import stats


DEFAULT_BASE_DIR = "/home/ruben/Desktop/old/BM_Logs/comparisons"
DEFAULT_OUTPUT_DIR = "./recomputed_stats"

TOWN_LABELS = {
    "Town02_Opt": "Town02",
    "Town06": "Town06",
    "Town10HD": "Town10HD",
}
TOWN_ORDER = ["Town02_Opt", "Town06", "Town10HD"]
ALGO_ORDER = ["DDPG", "PPO", "SAC", "TD3"]
VALID_CAUSES = {"success", "time out", "N/A"}

ABLATION_SETUP_ORDER = [
    ("Full (Baseline)", None),
    ("Setup 1 (Abl. A)", "brain_carla_sb_sac_fixed_position.py"),
    ("Setup 2 (Abl. B)", "brain_carla_sb_sac_3.py"),
    ("Setup 3 (Abl. C)", "brain_carla_sb_sac_01.py"),
    ("Setup 4 (Abl. D)", "brain_carla_sb_sac_no_01.py"),
    ("Setup 5 (Abl. E)", "brain_carla_sb_sac_4.py"),
]

SPEED_BINS = [
    ("[20-30)", 20.0, 30.0, False),
    ("[30-40)", 30.0, 40.0, False),
    ("[40-50)", 40.0, 50.0, False),
    ("[50-70]", 50.0, 70.0, True),
]


def load_run_jsons(root_dir):
    """Load all per-run JSON files under root_dir, skipping summary folders."""
    paths = sorted(glob.glob(os.path.join(root_dir, "*", "*.json")))
    runs = []
    for path in paths:
        if "experiments_metrics" in path:
            continue
        with open(path, "r") as f:
            data = json.load(f)
        data["_run_dir"] = os.path.dirname(path)
        data["_folder_name"] = os.path.basename(os.path.dirname(path))
        runs.append(data)
    return runs


ORIENTATION_ORDER = ["Clockwise", "Anticlockwise"]


def extract_town(run):
    """Return canonical town key from carla_map."""
    return run["carla_map"].split("/")[-1]


def extract_orientation(run):
    """Return canonical orientation label from the run JSON 'clockwise' field."""
    cw = run.get("clockwise")
    if cw is True:
        return "Clockwise"
    if cw is False:
        return "Anticlockwise"
    return "Unknown"


def filter_runs_by_orientation(runs, orientation):
    """Filter runs to a single orientation when requested."""
    if orientation == "clockwise":
        return [r for r in runs if extract_orientation(r) == "Clockwise"]
    if orientation == "anticlockwise":
        return [r for r in runs if extract_orientation(r) == "Anticlockwise"]
    return runs


def _orientation_suffix(orientation):
    """Return title suffix for filtered orientation modes."""
    if orientation == "clockwise":
        return " [Clockwise only]"
    if orientation == "anticlockwise":
        return " [Anticlockwise only]"
    return ""


def _ordered_orientations(discovered):
    """Order orientations with Clockwise, Anticlockwise, then any others."""
    return [o for o in ORIENTATION_ORDER if o in discovered] + sorted(
        o for o in discovered if o not in ORIENTATION_ORDER
    )


def extract_algo(run):
    """Map brain_file to algorithm family (DDPG, PPO, SAC, TD3)."""
    brain = run["brain_file"].lower()
    for algo in ALGO_ORDER:
        if f"_{algo.lower()}" in brain:
            return algo
    return run["brain_file"]


def compute_run_metrics(run, include_percentiles=False, include_max_speed=False):
    """Extract scalar metrics and completion/strict-safety flags from a run JSON."""
    cause = run.get("termination cause", "N/A")
    collisions = float(run["collisions"])
    lane_invasions = float(run["lane_invasions"])
    valid_cause = cause in VALID_CAUSES
    is_completed = valid_cause and (collisions == 0.0)
    is_strict = is_completed and (lane_invasions == 0.0)

    metrics = {
        "collisions": collisions,
        "lane_invasions": lane_invasions,
        "avg_speed": float(run["average_speed"]),
        "mean_dev": float(run["position_deviation_mean"]),
        "is_completed": is_completed,
        "is_strict": is_strict,
    }
    if include_max_speed:
        metrics["max_speed"] = float(run["max_speed"])
    if include_percentiles:
        devs = run.get("position_deviations", [])
        if len(devs) > 0:
            metrics["p95_dev"] = float(np.percentile(devs, 95))
            metrics["p99_dev"] = float(np.percentile(devs, 99))
        else:
            metrics["p95_dev"] = float("nan")
            metrics["p99_dev"] = float("nan")
    return metrics


def fmt_mean_sd(values, decimals=2):
    """Format values as 'mean ± sd' using sample SD (ddof=1)."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return "N/A"
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return f"{mean:.{decimals}f} ± {sd:.{decimals}f}"


def fmt_rate(count, total):
    """Format rate as 'XX.X% (k/N)'."""
    pct = (count / total) * 100.0 if total > 0 else 0.0
    return f"{pct:.1f}% ({count}/{total})"


def fmt_p(p):
    """Format p-value cleanly for tables."""
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.6f}"


def holm_bonferroni(p_values):
    """Apply Holm-Bonferroni step-down correction to a list of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    prev_adj = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        adj = min(1.0, max(prev_adj, p_val * factor))
        adjusted[orig_idx] = adj
        prev_adj = adj
    return adjusted


def bootstrap_diff_ci(x, y, n_boot=2000, seed=42):
    """Compute 95% bootstrap CI for mean(x) - mean(y)."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    x_arr = x_arr[~np.isnan(x_arr)]
    y_arr = y_arr[~np.isnan(y_arr)]
    if len(x_arr) == 0 or len(y_arr) == 0:
        return float("nan"), float("nan"), float("nan")
    diff_obs = float(np.mean(x_arr) - np.mean(y_arr))
    rng = np.random.default_rng(seed)
    idx_x = rng.integers(0, len(x_arr), size=(n_boot, len(x_arr)))
    idx_y = rng.integers(0, len(y_arr), size=(n_boot, len(y_arr)))
    diffs = np.mean(x_arr[idx_x], axis=1) - np.mean(y_arr[idx_y], axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diff_obs, float(lo), float(hi)


def _fmt_latex_cell(all_vals, comp_vals, is_100_pct, decimals=2):
    """Format a LaTeX table cell as 'mean$\\pm$sd' or '\\stk{all}{[comp]}'."""
    all_str = fmt_mean_sd(all_vals, decimals).replace(" ± ", "$\\pm$")
    if is_100_pct:
        return all_str
    comp_str = fmt_mean_sd(comp_vals, decimals).replace(" ± ", "$\\pm$")
    return f"\\stk{{{all_str}}}{{[{comp_str}]}}"


def _fmt_latex_rate(count, total, pct_decimals=1):
    """Format a LaTeX rate cell as '\\stk{XX.X\\%}{(k/N)}'."""
    pct = (count / total) * 100.0 if total > 0 else 0.0
    if pct_decimals == 0 and count == total:
        return f"\\stk{{100\\%}}{{({count}/{total})}}"
    return f"\\stk{{{pct:.{pct_decimals}f}\\%}}{{({count}/{total})}}"


def safe_mannwhitneyu(x, y):
    """Run two-sided Mann-Whitney U, handling identical constant arrays."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if np.all(x_arr == x_arr[0]) and np.all(y_arr == y_arr[0]) and x_arr[0] == y_arr[0]:
        u_stat = float(len(x_arr) * len(y_arr)) / 2.0
        return u_stat, 1.0
    res = stats.mannwhitneyu(x_arr, y_arr, alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def safe_kruskal(groups):
    """Run Kruskal-Wallis H test, handling all-identical constant groups."""
    flat = np.concatenate([np.asarray(g, dtype=float) for g in groups])
    if np.all(flat == flat[0]):
        return 0.0, 1.0
    h_stat, p_val = stats.kruskal(*groups)
    return float(h_stat), float(p_val)


def print_table_4(runs, dynamic_algos=False, orientation="none"):
    """Print Table 4 (algorithms_benchmark) rates and All-Ep vs Completed-Only Mean ± SD."""
    runs = filter_runs_by_orientation(runs, orientation)
    split_orientation = orientation in ("all", "both")
    grouped = defaultdict(list)
    discovered_algos = set()
    discovered_towns = set()
    discovered_orientations = set()
    for run in runs:
        town = extract_town(run)
        algo = extract_algo(run)
        orient = extract_orientation(run)
        discovered_towns.add(town)
        discovered_algos.add(algo)
        discovered_orientations.add(orient)
        key = (town, orient, algo) if split_orientation else (town, algo)
        grouped[key].append(
            compute_run_metrics(run, include_percentiles=True, include_max_speed=True)
        )

    algo_list = sorted(discovered_algos) if dynamic_algos else ALGO_ORDER
    town_list = (
        [t for t in TOWN_ORDER if t in discovered_towns]
        + sorted(t for t in discovered_towns if t not in TOWN_ORDER)
        if dynamic_algos
        else TOWN_ORDER
    )
    orient_list = _ordered_orientations(discovered_orientations) if split_orientation else [None]

    print(f"## Table 4: Algorithms Benchmark (All-Episode vs. Completed-Only Mean ± SD){_orientation_suffix(orientation)}")
    orient_hdr = " Orientation |" if split_orientation else ""
    orient_sep = " :---: |" if split_orientation else ""
    print(
        f"| Town |{orient_hdr} Algorithm | N | Success Rate | Strict Success Rate | Collisions | Lane Invasions "
        "| Avg Speed (All) | Avg Speed (Comp) | Max Speed (All) | Max Speed (Comp) "
        "| Mean Dev (All) | Mean Dev (Comp) | P95 Dev (All) | P95 Dev (Comp) | P99 Dev (All) | P99 Dev (Comp) |"
    )
    print(f"| :--- |{orient_sep} :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for town in town_list:
        town_label = TOWN_LABELS.get(town, town)
        for orient in orient_list:
            for algo in algo_list:
                key = (town, orient, algo) if split_orientation else (town, algo)
                rows = grouped[key]
                if (dynamic_algos or split_orientation) and not rows:
                    continue
                comp_rows = [r for r in rows if r["is_completed"]]
                n = len(rows)
                sr = fmt_rate(len(comp_rows), n)
                ssr = fmt_rate(sum(1 for r in rows if r["is_strict"]), n)
                cols = fmt_mean_sd([r["collisions"] for r in rows], 2)
                li = fmt_mean_sd([r["lane_invasions"] for r in rows], 2)
                spd_all = fmt_mean_sd([r["avg_speed"] for r in rows], 2)
                spd_comp = fmt_mean_sd([r["avg_speed"] for r in comp_rows], 2)
                mspd_all = fmt_mean_sd([r["max_speed"] for r in rows], 2)
                mspd_comp = fmt_mean_sd([r["max_speed"] for r in comp_rows], 2)
                mdev_all = fmt_mean_sd([r["mean_dev"] for r in rows], 3)
                mdev_comp = fmt_mean_sd([r["mean_dev"] for r in comp_rows], 3)
                p95_all = fmt_mean_sd([r["p95_dev"] for r in rows], 3)
                p95_comp = fmt_mean_sd([r["p95_dev"] for r in comp_rows], 3)
                p99_all = fmt_mean_sd([r["p99_dev"] for r in rows], 3)
                p99_comp = fmt_mean_sd([r["p99_dev"] for r in comp_rows], 3)
                orient_cell = f" {orient} |" if split_orientation else ""
                print(
                    f"| {town_label} |{orient_cell} {algo} | {n} | {sr} | {ssr} | {cols} | {li} "
                    f"| {spd_all} | {spd_comp} | {mspd_all} | {mspd_comp} | {mdev_all} | {mdev_comp} "
                    f"| {p95_all} | {p95_comp} | {p99_all} | {p99_comp} |"
                )
    print()


def print_table_5(runs, orientation="none"):
    """Print Table 5 (ablation_study) rates and All-Ep vs Completed-Only Mean ± SD."""
    runs = filter_runs_by_orientation(runs, orientation)
    split_orientation = orientation in ("all", "both")
    grouped = defaultdict(list)
    setups = set()
    discovered_orientations = set()
    for run in runs:
        town = extract_town(run)
        setup = run["brain_file"]
        orient = extract_orientation(run)
        setups.add(setup)
        discovered_orientations.add(orient)
        key = (town, orient, setup) if split_orientation else (town, setup)
        grouped[key].append(compute_run_metrics(run, include_max_speed=True))

    setup_order = sorted(setups)
    orient_list = _ordered_orientations(discovered_orientations) if split_orientation else [None]
    print(f"## Table 5: Ablation Study (All-Episode vs. Completed-Only Mean ± SD){_orientation_suffix(orientation)}")
    orient_hdr = " Orientation |" if split_orientation else ""
    orient_sep = " :---: |" if split_orientation else ""
    print(
        f"| Town |{orient_hdr} Setup (`brain_file`) | N | Success Rate | Strict Success Rate | Collisions | Lane Invasions "
        "| Avg Speed (All) | Avg Speed (Comp) | Max Speed (All) | Max Speed (Comp) | Mean Dev (All) | Mean Dev (Comp) |"
    )
    print(f"| :--- |{orient_sep} :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for town in TOWN_ORDER:
        for orient in orient_list:
            for setup in setup_order:
                key = (town, orient, setup) if split_orientation else (town, setup)
                rows = grouped[key]
                if split_orientation and not rows:
                    continue
                comp_rows = [r for r in rows if r["is_completed"]]
                n = len(rows)
                sr = fmt_rate(len(comp_rows), n)
                ssr = fmt_rate(sum(1 for r in rows if r["is_strict"]), n)
                cols = fmt_mean_sd([r["collisions"] for r in rows], 2)
                li = fmt_mean_sd([r["lane_invasions"] for r in rows], 2)
                spd_all = fmt_mean_sd([r["avg_speed"] for r in rows], 2)
                spd_comp = fmt_mean_sd([r["avg_speed"] for r in comp_rows], 2)
                mspd_all = fmt_mean_sd([r["max_speed"] for r in rows], 2)
                mspd_comp = fmt_mean_sd([r["max_speed"] for r in comp_rows], 2)
                mdev_all = fmt_mean_sd([r["mean_dev"] for r in rows], 3)
                mdev_comp = fmt_mean_sd([r["mean_dev"] for r in comp_rows], 3)
                orient_cell = f" {orient} |" if split_orientation else ""
                print(
                    f"| {TOWN_LABELS[town]} |{orient_cell} {setup} | {n} | {sr} | {ssr} | {cols} | {li} "
                    f"| {spd_all} | {spd_comp} | {mspd_all} | {mspd_comp} | {mdev_all} | {mdev_comp} |"
                )
    print()


def print_table_6(runs, orientation="none"):
    """Print Table 6 (perception_comparison) rates and All-Ep vs Completed-Only Mean ± SD."""
    runs = filter_runs_by_orientation(runs, orientation)
    split_orientation = orientation in ("all", "both")
    grouped = defaultdict(list)
    policies = set()
    discovered_orientations = set()
    for run in runs:
        town = extract_town(run)
        policy = run.get("experiment_model", "unknown")
        orient = extract_orientation(run)
        policies.add(policy)
        discovered_orientations.add(orient)
        key = (town, orient, policy) if split_orientation else (town, policy)
        grouped[key].append(compute_run_metrics(run, include_max_speed=True))

    policy_order = sorted(policies)
    orient_list = _ordered_orientations(discovered_orientations) if split_orientation else [None]
    print(f"## Table 6: Perception Comparison (All-Episode vs. Completed-Only Mean ± SD){_orientation_suffix(orientation)}")
    orient_hdr = " Orientation |" if split_orientation else ""
    orient_sep = " :---: |" if split_orientation else ""
    print(
        f"| Town |{orient_hdr} Policy | N | Success Rate | Strict Success Rate | Collisions | Lane Invasions "
        "| Avg Speed (All) | Avg Speed (Comp) | Max Speed (All) | Max Speed (Comp) "
        "| Mean Dev (All) | Mean Dev (Comp) |"
    )
    print(f"| :--- |{orient_sep} :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for town in TOWN_ORDER:
        for orient in orient_list:
            for policy in policy_order:
                key = (town, orient, policy) if split_orientation else (town, policy)
                rows = grouped[key]
                if split_orientation and not rows:
                    continue
                comp_rows = [r for r in rows if r["is_completed"]]
                n = len(rows)
                sr = fmt_rate(len(comp_rows), n)
                ssr = fmt_rate(sum(1 for r in rows if r["is_strict"]), n)
                cols = fmt_mean_sd([r["collisions"] for r in rows], 2)
                li = fmt_mean_sd([r["lane_invasions"] for r in rows], 2)
                aspd_all = fmt_mean_sd([r["avg_speed"] for r in rows], 2)
                aspd_comp = fmt_mean_sd([r["avg_speed"] for r in comp_rows], 2)
                mspd_all = fmt_mean_sd([r["max_speed"] for r in rows], 2)
                mspd_comp = fmt_mean_sd([r["max_speed"] for r in comp_rows], 2)
                mdev_all = fmt_mean_sd([r["mean_dev"] for r in rows], 3)
                mdev_comp = fmt_mean_sd([r["mean_dev"] for r in comp_rows], 3)
                orient_cell = f" {orient} |" if split_orientation else ""
                print(
                    f"| {TOWN_LABELS[town]} |{orient_cell} {policy} | {n} | {sr} | {ssr} | {cols} | {li} "
                    f"| {aspd_all} | {aspd_comp} | {mspd_all} | {mspd_comp} | {mdev_all} | {mdev_comp} |"
                )
    print()


def print_kruskal_and_posthoc(runs, orientation="none"):
    """Run Kruskal-Wallis and SAC vs. {DDPG, PPO, TD3} Holm-Bonferroni post-hoc tests."""
    runs = filter_runs_by_orientation(runs, orientation)
    split_orientation = orientation in ("all", "both")
    by_town_algo = defaultdict(lambda: defaultdict(list))
    by_town_orient_algo = defaultdict(lambda: defaultdict(list))
    pooled_algo = defaultdict(list)
    discovered_orientations = set()

    for run in runs:
        town = extract_town(run)
        algo = extract_algo(run)
        orient = extract_orientation(run)
        discovered_orientations.add(orient)
        m = compute_run_metrics(run)
        by_town_algo[town][algo].append(m)
        by_town_orient_algo[(town, orient)][algo].append(m)
        pooled_algo[algo].append(m)

    if split_orientation:
        orient_list = _ordered_orientations(discovered_orientations)
        scopes = [("Pooled", pooled_algo)] + [
            (f"{TOWN_LABELS[t]} ({o})", by_town_orient_algo[(t, o)])
            for t in TOWN_ORDER
            for o in orient_list
            if by_town_orient_algo[(t, o)]
        ]
    else:
        scopes = [("Pooled", pooled_algo)] + [(TOWN_LABELS[t], by_town_algo[t]) for t in TOWN_ORDER]
    metrics = [("Mean Lateral Deviation", "mean_dev"), ("Lane Invasions", "lane_invasions")]

    print(f"## Section 4.1: Kruskal-Wallis H Tests (All-Episode, DDPG/PPO/SAC/TD3){_orientation_suffix(orientation)}")
    print("| Metric | Scope | N | df | H-statistic | p-value | Epsilon-squared ($\\varepsilon^2$) |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for metric_label, metric_key in metrics:
        for scope_label, algo_dict in scopes:
            groups = [[r[metric_key] for r in algo_dict[a]] for a in ALGO_ORDER]
            n_total = sum(len(g) for g in groups)
            h_stat, p_val = safe_kruskal(groups)
            eps2 = h_stat / ((n_total ** 2 - 1) / (n_total + 1))
            print(f"| {metric_label} | {scope_label} | {n_total} | 3 | {h_stat:.4f} | {fmt_p(p_val)} | {eps2:.4f} |")
    print()

    comparators = ["DDPG", "PPO", "TD3"]
    print("## Section 4.1: Pairwise Mann-Whitney U Post-Hoc Tests (All-Episode, SAC vs. Others, Holm-Bonferroni)")
    print("| Metric | Scope | Comparison | N_SAC | N_Other | U-statistic | Raw p-value | Holm-Bonferroni p-value |")
    print("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for metric_label, metric_key in metrics:
        for scope_label, algo_dict in scopes:
            sac_vals = [r[metric_key] for r in algo_dict["SAC"]]
            raw_results = []
            for comp in comparators:
                comp_vals = [r[metric_key] for r in algo_dict[comp]]
                u_stat, p_raw = safe_mannwhitneyu(sac_vals, comp_vals)
                raw_results.append((comp, len(sac_vals), len(comp_vals), u_stat, p_raw))
            adj_ps = holm_bonferroni([r[4] for r in raw_results])
            for (comp, n_sac, n_comp, u_stat, p_raw), p_adj in zip(raw_results, adj_ps):
                print(
                    f"| {metric_label} | {scope_label} | SAC vs. {comp} | {n_sac} | {n_comp} "
                    f"| {u_stat:.1f} | {fmt_p(p_raw)} | {fmt_p(p_adj)} |"
                )
    print()


def _extract_folder_brain(run):
    """Extract brain filename from folder name, falling back to JSON brain_file."""
    match = re.search(r"(brain_carla_sb_[a-z0-9_]+\.py)", run.get("_folder_name", ""))
    return match.group(1) if match else run["brain_file"]


def print_model_level_posthoc(runs, orientation="none", n_boot=2000, seed=42):
    """Run model-level (N=12 models/algo per town; 36 pooled) pairwise Mann-Whitney U + 95% bootstrap CIs."""
    runs = filter_runs_by_orientation(runs, orientation)
    drl_runs = [r for r in runs if extract_algo(r) in ALGO_ORDER]

    pooled_cells = defaultdict(list)
    by_town_cells = defaultdict(lambda: defaultdict(list))
    for algo in ALGO_ORDER:
        for town in TOWN_ORDER:
            sub = sorted(
                [r for r in drl_runs if extract_algo(r) == algo and extract_town(r) == town],
                key=lambda x: (_extract_folder_brain(x), x["_folder_name"]),
            )
            for i in range(0, len(sub), 2):
                cell = [compute_run_metrics(r) for r in sub[i : i + 2]]
                pooled_cells[algo].append(cell)
                by_town_cells[town][algo].append(cell)

    specs = [
        ("Strict Success (%)", "is_strict", 100.0, 1, "Pooled", pooled_cells, ["DDPG", "PPO", "TD3"]),
        ("Lane Invasions (/ep)", "lane_invasions", 1.0, 2, "Pooled", pooled_cells, ["DDPG", "PPO", "TD3"]),
        ("Mean Deviation (cm)", "mean_dev", 100.0, 1, "Pooled", pooled_cells, ["DDPG", "TD3", "PPO"]),
        ("Mean Deviation (cm)", "mean_dev", 100.0, 1, "Town02", by_town_cells["Town02_Opt"], ["DDPG", "TD3", "PPO"]),
    ]

    print(
        f"## Section 4.1: Model-Level Pairwise Comparisons (SAC vs. Baselines, "
        f"Mann-Whitney U + Holm-Bonferroni, 95% Bootstrap CI, n_boot={n_boot}, seed={seed}){_orientation_suffix(orientation)}"
    )
    print("| Metric | Scope | Comparison | N_SAC | N_Base | Mean Diff (SAC - Base) | 95% Bootstrap CI | Raw p-value | p_Holm |")
    print("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for metric_label, key, scale, dec, scope_label, cell_dict, comps in specs:
        vals = {
            algo: [float(np.mean([float(m[key]) * scale for m in cell])) for cell in cell_dict[algo]]
            for algo in ALGO_ORDER
        }
        raw_results = []
        for comp in comps:
            diff, lo, hi = bootstrap_diff_ci(vals["SAC"], vals[comp], n_boot=n_boot, seed=seed)
            u_stat, p_raw = safe_mannwhitneyu(vals["SAC"], vals[comp])
            raw_results.append((comp, len(vals["SAC"]), len(vals[comp]), diff, lo, hi, p_raw))
        adj_ps = holm_bonferroni([r[6] for r in raw_results])
        suffix = "%" if key == "is_strict" else ""
        for (comp, n_sac, n_base, diff, lo, hi, p_raw), p_adj in zip(raw_results, adj_ps):
            print(
                f"| {metric_label} | {scope_label} | SAC vs. {comp} | {n_sac} | {n_base} "
                f"| {diff:+.{dec}f}{suffix} | [{lo:+.{dec}f}{suffix}, {hi:+.{dec}f}{suffix}] "
                f"| {fmt_p(p_raw)} | {fmt_p(p_adj)} |"
            )
    print()


def main():
    parser = argparse.ArgumentParser(description="Analyze BehaviorMetrics paper statistics.")
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR, help="Path to BM_Logs/comparisons")
    parser.add_argument(
        "--variability-subdir",
        default="2025_11_18_variability_study/final/executions",
        help="Relative path to Table 4 executions",
    )
    parser.add_argument(
        "--ablation-subdir",
        default="2025_11_26_ablation_tuned",
        help="Relative path to Table 5 executions",
    )
    parser.add_argument(
        "--perception-subdir",
        default="2026_gt_yolop_like_vs_yolop_with_yolop_vgoal",
        help="Relative path to Table 6 executions",
    )
    parser.add_argument(
        "--folder",
        default=None,
        help="Run single-folder summary analysis on this directory (skips full paper tables and Kruskal-Wallis tests).",
    )
    parser.add_argument(
        "--orientation",
        nargs="?",
        const="all",
        choices=["none", "all", "both", "clockwise", "anticlockwise"],
        default="none",
        help=(
            "Orientation mode: 'none' (default, pooled per town), "
            "'all'/'both' (or bare --orientation: per town and Clockwise/Anticlockwise), "
            "'clockwise' (Clockwise runs only, per town), or "
            "'anticlockwise' (Anticlockwise runs only, per town)."
        ),
    )
    parser.add_argument(
        "--model-level-table",
        action="store_true",
        help="Print only the model-level SAC pairwise significance table (with 95% bootstrap CIs) for --variability-subdir (or --folder).",
    )
    args = parser.parse_args()

    if args.model_level_table:
        target_dir = args.folder if args.folder else os.path.join(args.base_dir, args.variability_subdir)
        var_runs = load_run_jsons(target_dir)
        print_model_level_posthoc(var_runs, orientation=args.orientation)
        return

    if args.folder:
        folder_runs = load_run_jsons(args.folder)
        print_table_4(folder_runs, dynamic_algos=True, orientation=args.orientation)
        return

    var_runs = load_run_jsons(os.path.join(args.base_dir, args.variability_subdir))
    ablation_runs = load_run_jsons(os.path.join(args.base_dir, args.ablation_subdir))
    perception_runs = load_run_jsons(os.path.join(args.base_dir, args.perception_subdir))

    print_table_4(var_runs, orientation=args.orientation)
    print_table_5(ablation_runs, orientation=args.orientation)
    print_table_6(perception_runs, orientation=args.orientation)
    print_kruskal_and_posthoc(var_runs, orientation=args.orientation)
    print_model_level_posthoc(var_runs, orientation=args.orientation)


if __name__ == "__main__":
    main()
