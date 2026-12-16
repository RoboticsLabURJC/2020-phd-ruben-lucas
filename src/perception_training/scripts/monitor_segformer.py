import os
import glob
import time
import argparse
from tensorboard.backend.event_processing import event_accumulator

def monitor_run(steps_per_epoch=3808):
    # Dynamically find the absolute latest active run directory under training/*/runs/
    run_dirs = sorted(glob.glob("training/*/runs/*"), key=os.path.getmtime)
    if not run_dirs:
        print("No training runs found in training/*/runs/*")
        return
    
    latest_run = run_dirs[-1]
    event_files = sorted(glob.glob(os.path.join(latest_run, "events.out.tfevents.*")))
    if not event_files:
        print(f"No event files found in {latest_run}")
        return

    ea = event_accumulator.EventAccumulator(event_files[-1])
    ea.Reload()
    
    print("=" * 60)
    print(f"MONITORING RUN: {os.path.basename(latest_run)}")
    print(f"Last modified:  {time.ctime(os.path.getmtime(event_files[-1]))}")
    print("=" * 60)
    
    tags = ea.Tags().get('scalars', [])
    for tag in ['train/loss', 'train/learning_rate', 'eval/loss', 'eval/da_iou', 'eval/ll_iou']:
        if tag in tags:
            events = ea.Scalars(tag)
            if events:
                evt = events[-1]
                epoch = evt.step / steps_per_epoch
                print(f"  {tag:<22s}: {evt.value:<10.6f} [Step: {evt.step:<6d} | Epoch: {epoch:.2f}]")
    print("=" * 60)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compact token-efficient SegFormer training monitor.")
    parser.add_argument("--steps", type=int, default=3808, help="Steps per epoch for calculating progress.")
    args = parser.parse_args()
    monitor_run(steps_per_epoch=args.steps)
