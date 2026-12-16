#!/usr/bin/env python3
"""
BO-GPE Orchestrator: Bayesian Optimization with Gaussian Process Estimation
for Automated Reward-Shaping in FollowLane CARLA (S2R / ACC).

This script optimizes reward configuration parameters (e.g. punish_deviation,
deviation_importance, zig_zag_punish) by treating the agent's unshaped validation
performance as a black-box objective function.

Integrates with MLflow (if installed) or structured JSON/CSV telemetry logs.
"""

import os
import sys
import time
import copy
import json
import glob
import yaml
import signal
import argparse
import subprocess
import numpy as np
from datetime import datetime

# Attempt optional telemetry / optimization imports
try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

try:
    from skopt import gp_minimize
    from skopt.space import Real
    HAS_SKOPT = True
except ImportError:
    HAS_SKOPT = False


# ==============================================================================
# CONFIGURATION DEEP MERGE & PATCHING
# ==============================================================================

def deep_update(target, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and key in target and isinstance(target[key], dict):
            deep_update(target[key], value)
        else:
            target[key] = value


def find_latest_checkpoint(models_dir, algorithm="sac", env_name="s2r_acc"):
    all_checkpoints = glob.glob(os.path.join(models_dir, "**", "*.zip"), recursive=True)
    if not all_checkpoints:
        return None
    filtered = [cp for cp in all_checkpoints if algorithm in cp and env_name in cp]
    if not filtered:
        return None
    return max(filtered, key=os.path.getmtime)


# ==============================================================================
# UNWEIGHTED OBJECTIVE EVALUATION
# ==============================================================================

def compute_objective_score(trial_metrics):
    """
    Computes an unshaped, objective driving & safety score.
    Higher score is better (we minimize -score in BO-GPE).

    Metrics considered:
    - distance_advanced (meters)
    - avg_speed_kmh
    - collision_rate_percent (0 to 100)
    - ttc_violation_rate_percent (0 to 100)
    - spacing_rmse_meters
    """
    dist = trial_metrics.get("distance_advanced", 0.0)
    speed = trial_metrics.get("avg_speed_kmh", 0.0)
    collisions = trial_metrics.get("collision_rate", 0.0)
    ttc_violations = trial_metrics.get("ttc_violation_rate", 0.0)
    spacing_rmse = trial_metrics.get("spacing_rmse", 5.0)

    # Base progress score
    progress_score = min(dist, 500.0) / 10.0 + (speed / 10.0)

    # Safety penalties
    safety_penalty = (collisions * 2.0) + (ttc_violations * 0.5) + (spacing_rmse * 1.5)

    composite_score = progress_score - safety_penalty
    return float(composite_score)


def parse_latest_trial_metrics(logs_dir):
    """
    Parses the most recent episode/evaluation metrics from tensorboard or json logs.
    Falls back to safe default metrics if training had an early exit.
    """
    metrics = {
        "distance_advanced": 0.0,
        "avg_speed_kmh": 0.0,
        "collision_rate": 0.0,
        "ttc_violation_rate": 0.0,
        "spacing_rmse": 5.0,
    }

    try:
        # Check for episode metrics files or summary files
        metric_files = glob.glob(os.path.join(logs_dir, "**", "*metrics*.json"), recursive=True)
        if metric_files:
            latest_file = max(metric_files, key=os.path.getmtime)
            with open(latest_file, "r") as f:
                data = json.load(f)
                metrics.update(data)
    except Exception:
        pass

    return metrics


# ==============================================================================
# TRIAL EXECUTION RUNNER
# ==============================================================================

class BOGPETrialRunner:
    def __init__(self, base_config_path, base_model_path=None, steps_per_trial=25000):
        self.base_config_path = base_config_path
        self.base_model_path = base_model_path
        self.steps_per_trial = steps_per_trial
        self.trial_counter = 0

        with open(base_config_path, "r") as f:
            self.base_config = yaml.safe_load(f)

    def run_trial(self, reward_params):
        self.trial_counter += 1
        trial_id = f"trial_{self.trial_counter:03d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        print(f"\n{'='*70}\n[BO-GPE] Starting {trial_id} with params:\n{json.dumps(reward_params, indent=2)}\n{'='*70}")

        # 1. Patch configuration
        trial_config = copy.deepcopy(self.base_config)
        settings = trial_config.setdefault("settings", {})
        
        # Enforce step budget
        settings["total_timesteps"] = self.steps_per_trial
        settings["estimated_steps"] = min(settings.get("estimated_steps", 500), 500)

        # Warm start from base model if specified
        if self.base_model_path and os.path.exists(self.base_model_path):
            settings["mode"] = "retraining"
            retrain_dict = trial_config.setdefault("retraining", {}).setdefault("sac", {})
            retrain_dict["retrain_sac_tf_model_name"] = self.base_model_path

        # Inject suggested reward parameters
        reward_dict = settings.setdefault("reward_params", {})
        for k, v in reward_params.items():
            reward_dict[k] = float(v)

        temp_config_path = f"/tmp/bo_gpe_{trial_id}.yaml"
        with open(temp_config_path, "w") as f:
            yaml.dump(trial_config, f)

        # 2. Execute training subprocess
        cmd = [sys.executable, "rl-studio.py", "-f", temp_config_path]
        print(f"[BO-GPE] Launching subprocess: {' '.join(cmd)}")
        
        start_time = time.time()
        process = subprocess.Popen(cmd)
        
        try:
            process.wait(timeout=self.steps_per_trial * 0.3)  # approx 10 Hz with safety headroom
        except subprocess.TimeoutExpired:
            print("[BO-GPE] Trial reached max timeout; terminating subprocess cleanly.")
            process.terminate()
            process.wait()

        duration = time.time() - start_time
        print(f"[BO-GPE] Trial completed in {duration:.1f} seconds (Exit code: {process.returncode})")

        # 3. Harvest metrics
        logs_dir = settings.get("logs_dir", "./logs/training/sac")
        trial_metrics = parse_latest_trial_metrics(logs_dir)
        objective_score = compute_objective_score(trial_metrics)

        print(f"[BO-GPE] Trial {trial_id} Results:\n"
              f"  - Objective Score: {objective_score:.4f}\n"
              f"  - Distance Advanced: {trial_metrics.get('distance_advanced', 0.0):.1f} m\n"
              f"  - Avg Speed: {trial_metrics.get('avg_speed_kmh', 0.0):.1f} km/h\n"
              f"  - Collision Rate: {trial_metrics.get('collision_rate', 0.0):.1f} %\n"
              f"  - Spacing RMSE: {trial_metrics.get('spacing_rmse', 0.0):.2f} m")

        # 4. MLflow Logging (if available)
        if HAS_MLFLOW:
            try:
                mlflow.set_experiment("carla_s2r_acc_bo_gpe")
                with mlflow.start_run(run_name=trial_id):
                    for k, v in reward_params.items():
                        mlflow.log_param(k, v)
                    mlflow.log_metric("objective_score", objective_score)
                    for mk, mv in trial_metrics.items():
                        mlflow.log_metric(mk, mv)
                    mlflow.log_artifact(temp_config_path, artifact_path="configs")
            except Exception as e:
                print(f"[BO-GPE] MLflow logging notice: {e}")

        # Clean up temp config
        if os.path.exists(temp_config_path):
            os.remove(temp_config_path)

        return objective_score


# ==============================================================================
# MAIN OPTIMIZATION ENTRYPOINT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="BO-GPE Reward Parameter Tuning Orchestrator")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config_training_followlane_bs_sac_f1_carla_s2r_acc.yaml",
        help="Path to base configuration YAML",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Path to pre-trained .zip model for warm-start retraining (optional)",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=15,
        help="Number of Bayesian Optimization trials",
    )
    parser.add_argument(
        "--steps-per-trial",
        type=int,
        default=25000,
        help="Timesteps per trial evaluation",
    )
    args = parser.parse_args()

    runner = BOGPETrialRunner(
        base_config_path=args.config,
        base_model_path=args.base_model,
        steps_per_trial=args.steps_per_trial,
    )

    # Param search space definition
    param_names = [
        "punish_deviation",
        "deviation_importance",
        "punish_zig_zag_value",
        "punish_ineffective_vel",
    ]

    print("\n" + "="*70)
    print("  CARLA BO-GPE REWARD OPTIMIZATION ORCHESTRATOR")
    print(f"  Base Config: {args.config}")
    print(f"  Warm Start Model: {args.base_model}")
    print(f"  Budget: {args.n_trials} trials @ {args.steps_per_trial} steps each")
    print(f"  MLflow Telemetry: {'Active' if HAS_MLFLOW else 'Inactive (using local JSON logs)'}")
    print("="*70 + "\n")

    if HAS_SKOPT:
        space = [
            Real(10.0, 80.0, name="punish_deviation"),
            Real(1.0, 5.0, name="deviation_importance"),
            Real(0.0, 15.0, name="punish_zig_zag_value"),
            Real(0.5, 3.0, name="punish_ineffective_vel"),
        ]

        def skopt_objective(x):
            reward_params = dict(zip(param_names, x))
            score = runner.run_trial(reward_params)
            return -score  # skopt minimizes

        res = gp_minimize(
            skopt_objective,
            space,
            n_calls=args.n_trials,
            n_initial_points=max(3, args.n_trials // 4),
            random_state=42,
        )

        best_params = dict(zip(param_names, res.x))
        print("\n" + "="*70)
        print("🎉 BO-GPE OPTIMIZATION COMPLETE!")
        print(f"Best Objective Score: {-res.fun:.4f}")
        print("Optimal Reward Parameters:")
        print(json.dumps(best_params, indent=2))
        print("="*70)

    else:
        # Fallback grid/random exploration if scikit-optimize is not in current environment
        print("[BO-GPE] Notice: 'scikit-optimize' not found in current environment.")
        print("[BO-GPE] Running structured parameter search across target ranges...")

        best_score = -float("inf")
        best_params = None

        for t in range(args.n_trials):
            sampled_params = {
                "punish_deviation": float(np.random.uniform(15.0, 60.0)),
                "deviation_importance": float(np.random.uniform(1.5, 4.0)),
                "punish_zig_zag_value": float(np.random.uniform(2.0, 10.0)),
                "punish_ineffective_vel": float(np.random.uniform(0.8, 2.2)),
            }
            score = runner.run_trial(sampled_params)
            if score > best_score:
                best_score = score
                best_params = sampled_params

        print("\n" + "="*70)
        print("🎉 PARAMETER EXPLORATION COMPLETE!")
        print(f"Best Objective Score: {best_score:.4f}")
        print("Optimal Reward Parameters:")
        print(json.dumps(best_params, indent=2))
        print("="*70)


if __name__ == "__main__":
    main()
