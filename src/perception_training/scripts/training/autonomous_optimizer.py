import os
import sys
import glob
import subprocess
import time
import json
import shutil
import pandas as pd

# Define paths
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
log_file_path = os.path.join(project_root, "logs/autonomous_optimizer.log")

def log_msg(msg):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{timestamp}] {msg}"
    print(formatted)
    with open(log_file_path, "a") as f:
        f.write(formatted + "\n")

def run_cmd(cmd, cwd=project_root):
    log_msg(f"Executing: {cmd}")
    process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd)
    output_lines = []
    for line in iter(process.stdout.readline, ''):
        stripped = line.strip()
        if stripped:
            output_lines.append(stripped)
            # Log ALL output lines in real-time for full transparency and visibility
            log_msg(f"  > {stripped}")
    process.stdout.close()
    return_code = process.wait()
    return return_code, output_lines

def stop_carla_server(port=2000):
    log_msg(f">>> Stopping CARLA server on port {port} to free up GPU memory for training...")
    # Kill the launch_carla_loop script
    subprocess.run(f"pkill -f 'launch_carla_loop.sh {port}'", shell=True)
    # Kill the actual CARLA shipping process
    subprocess.run(f"pkill -f 'CarlaUE4.*--world-port={port}'", shell=True)
    time.sleep(5) # Let processes terminate completely

def start_carla_server(port=2000):
    log_msg(f">>> Starting CARLA server on port {port} in background for active mining...")
    subprocess.Popen(f"nohup bash ~/launch_carla_loop.sh {port} > /dev/null 2>&1 &", shell=True)
    log_msg(">>> Waiting 25 seconds for CARLA to load...")
    time.sleep(25)

def get_current_metrics(target_row="New Retrained"):
    report_path = os.path.join(project_root, "scripts/benchmark_results/ultimate_report.md")
    if not os.path.exists(report_path):
        return None
        
    try:
        # Read the report and extract the KPI metrics
        with open(report_path, "r") as f:
            content = f.read()
            
        # Parse the Markdown table for YOLOP metrics
        lines = content.split("\n")
        metrics = {}
        for line in lines:
            if target_row in line or (target_row == "New Retrained" and "checkpoint.pth" in line):
                parts = [p.strip() for p in line.split("|") if p.strip()]
                if len(parts) >= 6:
                    metrics['da_iou'] = float(parts[1])
                    metrics['ll_iou'] = float(parts[2])
                    metrics['success_rate'] = float(parts[3].replace("%", ""))
                    metrics['poor_lines'] = float(parts[5].replace("%", ""))
                    return metrics
    except Exception as e:
        log_msg(f"Error parsing metrics report for {target_row}: {e}")
    return None

def autonomous_optimization_loop(carla_port=2000, max_iterations=3, epochs_per_iter=15):
    log_msg("=================================================================")
    log_msg(" Starting Autonomous Active Learning & Optimization Loop         ")
    log_msg(f" CARLA Port: {carla_port} | Max Iterations: {max_iterations} | Epochs: {epochs_per_iter}")
    log_msg("=================================================================")
    
    # Dynamic versioning: Find the current highest retrained_v*.pth version on disk
    weights_dir = os.path.join(project_root, "models/yolop/retrained_yolop_models/weights")
    v_files = glob.glob(os.path.join(weights_dir, "retrained_v*.pth"))
    max_v = 1
    for vf in v_files:
        basename = os.path.basename(vf)
        try:
            # Extract number between 'retrained_v' and '.pth'
            v_num = int(basename.replace("retrained_v", "").replace(".pth", ""))
            if v_num > max_v:
                max_v = v_num
        except ValueError:
            pass
            
    current_version = max_v
    baseline_filename = f"retrained_v{current_version}.pth"
    baseline_weights = os.path.join(weights_dir, baseline_filename)
    checkpoint_weights = os.path.join(project_root, "models/yolop/retrained_yolop_models/runs/BddDataset/checkpoint.pth")
    
    log_msg(f"Active Baseline Model: {baseline_filename}")
    
    # Clean and initialize active learning output directory at the start of optimization run
    active_raw_dir = os.path.join(project_root, "datasets/active_raw_data")
    shutil.rmtree(active_raw_dir, ignore_errors=True)
    os.makedirs(os.path.join(active_raw_dir, "failures"), exist_ok=True)
    
    # 0. Initial baseline evaluation
    log_msg(">>> Running initial benchmark to set baseline metrics...")
    run_cmd(f"python3 scripts/benchmarks/benchmark_ultimate.py --baseline {baseline_weights}")
    best_metrics = get_current_metrics(target_row="Baseline")
    if best_metrics:
        log_msg(f"Initial Baseline Metrics: LL mIoU={best_metrics['ll_iou']:.4f} | Center Success={best_metrics['success_rate']:.2f}% | DA mIoU={best_metrics['da_iou']:.4f}")
    else:
        log_msg("Warning: Could not extract initial baseline metrics. Using fallbacks.")
        best_metrics = {'da_iou': 0.85, 'll_iou': 0.28, 'success_rate': 50.0, 'poor_lines': 13.0}

    for iteration in range(1, max_iterations + 1):
        log_msg(f"\n=================================================================")
        log_msg(f" ITERATION {iteration}/{max_iterations}")
        log_msg("=================================================================")
        
        # Ensure CARLA server is running for active data collection
        start_carla_server(carla_port)
        
        # 1. Active Learning Data Collection (mine failures where vehicle deviates from GT centers)
        log_msg(">>> Step 1/4: Spawning Autopilot in CARLA to mine new failure curves...")
        collect_cmd = f"python3 scripts/dataset_builder/collection/collect_data.py --port {carla_port} --frames 1000 --out_dir datasets/active_raw_data --eval-failures --weights {baseline_weights} --towns Town01,Town02,Town04,Town06"
        code, _ = run_cmd(collect_cmd)
        if code != 0:
            log_msg("Warning: Data collection returned non-zero code. Moving to conversion anyway...")
            
        # 2. Recompile Dataset
        log_msg(">>> Step 2/4: Recompiling dataset (Standard CARLA + TuLane + newly mined failures)...")
        # Clean current YOLOP dataset
        for folder in ["images", "da_seg_annotations", "ll_seg_annotations", "det_annotations"]:
            shutil.rmtree(os.path.join(project_root, f"datasets/yolop_dataset/{folder}"), ignore_errors=True)
            for split in ["train", "val"]:
                os.makedirs(os.path.join(project_root, f"datasets/yolop_dataset/{folder}/{split}"), exist_ok=True)
                
        # Convert raw standard data from read-only pristine raw_data
        run_cmd("python3 -u scripts/dataset_builder/conversion/convert_to_yolop.py --input_dir datasets/raw_data --output_dir datasets/yolop_dataset --towns Town01,Town02,Town04,Town06 --include_ll")
        # Merge TuLane
        run_cmd("python3 scripts/dataset_builder/conversion/merge_external_dataset.py --external_path CARLALANE_dataset/CARLANE/TuLane --yolop datasets/yolop_dataset --exclude_real")
        # Merge original curated failures
        run_cmd("python3 scripts/dataset_builder/conversion/merge_failures_to_dataset.py --src_dir datasets/raw_data/failures --dest_dir datasets/yolop_dataset")
        # Merge newly mined failures
        run_cmd("python3 scripts/dataset_builder/conversion/merge_failures_to_dataset.py --src_dir datasets/active_raw_data/failures --dest_dir datasets/yolop_dataset")
        
        # Stop CARLA to release GPU memory during heavy training phase
        stop_carla_server(carla_port)
        
        # 3. Retrain YOLOP Phase 2
        log_msg(f">>> Step 3/4: Retraining YOLOP Lane Lines Head for {epochs_per_iter} epochs...")
        retrain_cmd = f"bash scripts/training/retrain_phase2.sh --weights {baseline_weights} --dataset_dir datasets/yolop_dataset --epochs {epochs_per_iter} --lr 0.00005"
        run_cmd(retrain_cmd)
        
        # 4. Evaluate and Audit Model Upgrades
        log_msg(">>> Step 4/4: Evaluating retrained model against baseline...")
        run_cmd(f"python3 scripts/benchmarks/benchmark_ultimate.py --baseline {baseline_weights}")
        new_metrics = get_current_metrics(target_row="New Retrained")
        
        if new_metrics:
            log_msg(f"Iteration {iteration} Evaluation:")
            log_msg(f"  - DA mIoU: {new_metrics['da_iou']:.4f} (Previous: {best_metrics['da_iou']:.4f})")
            log_msg(f"  - LL mIoU: {new_metrics['ll_iou']:.4f} (Previous: {best_metrics['ll_iou']:.4f})")
            log_msg(f"  - Center Tracker Success: {new_metrics['success_rate']:.2f}% (Previous: {best_metrics['success_rate']:.2f}%)")
            
            # Decision Tree for model promotion
            # We promote if Drivable Area remains intact (>= 0.84), Lane Line IoU does not degrade significantly (>= 98% of best),
            # and Center Tracker Success rate or Lane Line mIoU shows a genuine improvement.
            da_preserved = (new_metrics['da_iou'] >= 0.84)
            ll_not_degraded = (new_metrics['ll_iou'] >= best_metrics['ll_iou'] * 0.98)
            tracker_improved = (new_metrics['success_rate'] > best_metrics['success_rate'])
            ll_improved = (new_metrics['ll_iou'] > best_metrics['ll_iou'])
            
            if da_preserved and ll_not_degraded and (ll_improved or tracker_improved):
                next_version = current_version + 1
                new_baseline_filename = f"retrained_v{next_version}.pth"
                new_baseline_weights = os.path.join(weights_dir, new_baseline_filename)
                
                log_msg(f"🟢 SUCCESS: Retrained model outperformed current baseline! Promoting to: {new_baseline_filename}...")
                shutil.copy(checkpoint_weights, new_baseline_weights)
                
                # Also overwrite standard inference baseline for external/ROS scripts
                end_to_end_path = os.path.join(weights_dir, "End-to-end.pth")
                shutil.copy(checkpoint_weights, end_to_end_path)
                
                # Push upgrades directly to RL-Studio environment if it exists
                rl_studio_weights = os.path.join(project_root, "../RL-Studio/rl_studio/envs/carla/utils/yolop/weights/End-to-end.pth")
                if os.path.exists(os.path.dirname(rl_studio_weights)):
                    log_msg(">>> Pushing upgraded weights directly to RL-Studio environment...")
                    shutil.copy(checkpoint_weights, rl_studio_weights)
                
                # Update baseline variables for next iterations
                baseline_weights = new_baseline_weights
                current_version = next_version
                best_metrics = new_metrics
                log_msg(f"New Active Baseline Locked In: {new_baseline_filename} (LL mIoU={best_metrics['ll_iou']:.4f} | Center Success={best_metrics['success_rate']:.2f}%)")
            else:
                log_msg("🔴 REJECTED: Model did not exceed baseline benchmarks. Reverting to previous weights...")
        else:
            log_msg("Error: Failed to obtain metrics for this iteration.")
            
    # Final cleanup: stop CARLA completely so we do not leave any orphan processes running on port
    stop_carla_server(carla_port)
    
    log_msg("\n=================================================================")
    log_msg(" Autonomous Active Learning & Optimization Cycle Complete!       ")
    log_msg(f" Final Optimal Baseline: LL mIoU={best_metrics['ll_iou']:.4f} | Center Success={best_metrics['success_rate']:.2f}%")
    log_msg("=================================================================")

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 15
    autonomous_optimization_loop(carla_port=port, max_iterations=iters, epochs_per_iter=epochs)
