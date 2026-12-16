#!/usr/bin/env python3
"""
Self-Contained TensorBoard Compressor & Stage 1-3 Extractor for Interactive LLM Evaluation
No external prompt/config files required.

Usage:
  1. Overview (Stages 1 + 2 + Spec):
     python tensorboard_llm_evaluator.py --logdir /path/to/run_dir

  2. Overview without Spec (for follow-up turns in the same chat):
     python tensorboard_llm_evaluator.py --logdir /path/to/run_dir --no-spec

  3. Zoom-in on a specific step window (Stage 3):
     python tensorboard_llm_evaluator.py --logdir /path/to/run_dir --zoom 11750 15500
"""
import argparse
import os
import numpy as np
import tensorflow as tf
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


EVALUATOR_SPEC = """<EVALUATOR_SPEC>
Role: Autonomous Driving DRL Diagnostic Agent (SAC in CARLA, RL-Studio).
Assumptions: Perception is near-perfect; diagnose policy learning, reward-term balance, speed tracking (v vs v_goal), town/road switches, and simulator health.
Workflow:
1. Triage Stage 1 & 2 tables. Flag dead/constant tags and simulator FPS drops.
2. Output the exact 5-section Standardized Report below (concise, citing exact step numbers & metrics).
3. If a step window shows a crash spike, v_goal mismatch, or Q-collapse, end with ONE exact command: `python tensorboard_llm_evaluator.py --logdir <RUN_DIR> --zoom <START_STEP> <END_STEP>`. Once zoom data is provided, update sections 3–5.

Required Output Format:
### 1. Training & Simulator Health
- Convergence / Q-stability (`q1_mean`, `q_disagreement`, `actor/critic_loss`, `ent_coef`)
- Telemetry & FPS anomalies (`CONSTANT_TAGS`, `time/fps` leaks)
### 2. What It Learned vs. What It Has Not Learned
- **Learned:** (behaviors that improved across EARLY -> LATE)
- **Not Learned / Regressed:** (persistent failures or regressions)
### 3. Behavioral & Reward Audit
- Speed tracking (`speed_vs_vgoal`, `avg_v_goal_diff_kmh`)
- Lateral control (`avg_error_straights` vs `avg_error_curves`, `steer_jerk`, `failed_curves`)
- Reward balance (`d_reward` vs `v_eff_reward` vs `zig_zag_punish`)
### 4. Scenario & Town Breakdown
- Summary by town, road/junction, and termination reason (from zoom/event summaries if present, or inferred from map-reload windows)
### 5. Top 2 Actionable Fixes (Ranked)
- Concrete reward-weight, `v_goal`, or hyperparameter adjustments with expected effect.
</EVALUATOR_SPEC>"""


def load_all_metrics(target_path: str):
    """Load standard scalars, TF2 0-D scalar tensors, and episode/event_summary text logs."""
    if os.path.isfile(target_path):
        target_path = os.path.dirname(target_path)

    scalars = {}
    texts = []  # List of (global_step, wall_time, tag, text_str)

    for dirpath, _, filenames in os.walk(target_path):
        if not any("tfevents" in f for f in filenames):
            continue

        rel_prefix = os.path.relpath(dirpath, target_path)
        prefix = "" if rel_prefix == "." else f"{rel_prefix}/"

        ea = EventAccumulator(dirpath, size_guidance={"scalars": 0, "tensors": 0})
        ea.Reload()
        tags_dict = ea.Tags()

        # 1. Standard scalars (PyTorch SummaryWriter / TF1)
        for tag in tags_dict.get("scalars", []):
            events = ea.Scalars(tag)
            if events:
                scalars[f"{prefix}{tag}"] = (
                    np.array([e.step for e in events], dtype=np.int64),
                    np.array([e.value for e in events], dtype=np.float64),
                    np.array([e.wall_time for e in events], dtype=np.float64),
                )

        # 2. TF2 summary.scalar & summary.text (stored inside 'tensors' in .v2 files)
        for tag in tags_dict.get("tensors", []):
            events = ea.Tensors(tag)
            steps, vals, wall = [], [], []
            for e in events:
                arr = tf.make_ndarray(e.tensor_proto)
                if arr.ndim == 0 and np.issubdtype(arr.dtype, np.number):
                    steps.append(e.step)
                    vals.append(float(arr))
                    wall.append(e.wall_time)
                elif arr.dtype.kind in ("S", "U", "O") and "event_summary" in tag:
                    raw = arr.item() if arr.ndim == 0 else arr.flat[0]
                    txt = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
                    texts.append((int(e.step), float(e.wall_time), f"{prefix}{tag}", txt))
            if steps:
                scalars[f"{prefix}{tag}"] = (
                    np.array(steps, dtype=np.int64),
                    np.array(vals, dtype=np.float64),
                    np.array(wall, dtype=np.float64),
                )
    return scalars, texts


def align_step_axes(data: dict) -> dict:
    """Align episode-indexed tags onto the global training step axis via wall_time interpolation."""
    ref_tag = max(data.keys(), key=lambda t: data[t][0][-1])
    ref_steps, _, ref_wall = data[ref_tag]
    global_max = ref_steps[-1]

    aligned = {}
    for tag, (steps, vals, wall) in data.items():
        if len(steps) > 1 and steps[-1] < 0.15 * global_max and len(ref_wall) > 1:
            mapped_steps = np.interp(wall, ref_wall, ref_steps).astype(np.int64)
            aligned[tag] = (mapped_steps, vals, wall)
        else:
            aligned[tag] = (steps, vals, wall)
    return aligned


def filter_dead_tags(data: dict, tol: float = 1e-8):
    """Separate active time-series tags from constant/unpopulated tags."""
    active, dead = {}, []
    for tag, (steps, vals, wall) in sorted(data.items()):
        if len(vals) < 2 or np.ptp(vals) <= tol:
            dead.append(f"{tag}={vals[-1]:.2g}")
        else:
            active[tag] = (steps, vals, wall)
    return active, dead


def bucket_series(steps, vals, bin_edges):
    out = []
    for i in range(len(bin_edges) - 1):
        mask = (steps >= bin_edges[i]) & (steps < bin_edges[i + 1])
        out.append(f"{vals[mask].mean():.2f}" if np.any(mask) else "-")
    return out


def compute_stage2_audit(data: dict, active_start: int, max_step: int) -> str:
    """Compute high-level behavioral ratios across EARLY / MID / LATE training phases."""
    phases = np.linspace(active_start, max_step + 1, 4, dtype=np.int64)
    phase_names = ["EARLY", "MID", "LATE"]

    def phase_mean(tag_suffix, p_idx):
        matches = [t for t in data if t.endswith(tag_suffix)]
        if not matches:
            return None
        s, v, _ = data[matches[0]]
        mask = (s >= phases[p_idx]) & (s < phases[p_idx + 1])
        return float(v[mask].mean()) if np.any(mask) else None

    lines = ["phase,step_range,speed_vs_vgoal,dist_m,ep_steps,crash_rate,steer_jerk,q_mean,q_disagree"]
    for i, name in enumerate(phase_names):
        v = phase_mean("episode/avg_speed_kmh", i)
        vg = phase_mean("episode/avg_v_goal_kmh", i)
        ratio = f"{(v / vg):.2f}" if (v is not None and vg and vg > 0.1) else "-"
        dist = phase_mean("episode/distance_advanced_meters", i)
        steps = phase_mean("episode/steps", i)
        crash = phase_mean("episode/is_crashed", i)
        jerk = phase_mean("episode/avg_steering_jerk", i)
        q1 = phase_mean("critic/q1_mean", i)
        qd = phase_mean("critic/q_disagreement_mean", i)

        lines.append(
            f"{name},{phases[i]}..{phases[i+1]},{ratio},"
            f"{f'{dist:.1f}' if dist is not None else '-'},"
            f"{f'{steps:.0f}' if steps is not None else '-'},"
            f"{f'{crash*100:.0f}%' if crash is not None else '-'},"
            f"{f'{jerk:.3f}' if jerk is not None else '-'},"
            f"{f'{q1:.2f}' if q1 is not None else '-'},"
            f"{f'{qd:.2f}' if qd is not None else '-'}"
        )
    return "\n".join(lines)


def print_zoom_window(data: dict, texts: list, start_step: int, end_step: int):
    """Stage 3: Print episode-by-episode metrics and crash text summaries inside [start_step, end_step]."""
    print(f"=== STAGE 3 ZOOM-IN ({start_step}..{end_step}) ===")
    ep_tags = [t for t in sorted(data.keys()) if "episode/" in t or "diag/" in t]
    if ep_tags:
        ref_s, _, _ = data[ep_tags[0]]
        idx = np.where((ref_s >= start_step) & (ref_s <= end_step))[0]
        header = ["global_step"] + [t.split("/")[-1] for t in ep_tags]
        print(",".join(header))
        for i in idx[:25]:
            row = [str(ref_s[i])]
            for t in ep_tags:
                s, v, _ = data[t]
                val = v[i] if i < len(v) else np.nan
                row.append(f"{val:.2f}" if not np.isnan(val) else "-")
            print(",".join(row))

    window_texts = [txt for (st, _, _, txt) in texts if start_step <= st <= end_step]
    if window_texts:
        print("\nEVENT_SUMMARIES:")
        for line in window_texts[:25]:
            print(f"- {line}")
    else:
        print("\nEVENT_SUMMARIES: (none logged in this window)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", required=True, help="Path to TensorBoard run folder or tfevents file")
    parser.add_argument("--bins", type=int, default=12, help="Number of time buckets for Stage 1")
    parser.add_argument("--zoom", nargs=2, type=int, metavar=("START_STEP", "END_STEP"), help="Stage 3 zoom window")
    parser.add_argument("--no-spec", action="store_true", help="Omit <EVALUATOR_SPEC> header to save tokens")
    args = parser.parse_args()

    raw_scalars, texts = load_all_metrics(args.logdir)
    if not raw_scalars:
        print(f"No scalar metrics found under: {args.logdir}")
        return

    aligned_data = align_step_axes(raw_scalars)

    if args.zoom:
        print_zoom_window(aligned_data, texts, args.zoom[0], args.zoom[1])
        return

    data, dead_tags = filter_dead_tags(aligned_data)
    if not data:
        print("All tags are constant:", ", ".join(dead_tags))
        return

    min_step = min(s[0] for s, _, _ in data.values())
    max_step = max(s[-1] for s, _, _ in data.values())
    total_hours = max((w[-1] - w[0]) / 3600.0 for _, _, w in data.values())

    entropy_tags = [t for t in data if "entropy" in t.lower() or "ent_coef" in t.lower()]
    active_start = min_step
    if entropy_tags:
        es, ev, _ = data[entropy_tags[0]]
        peak = np.max(ev[: max(1, len(ev) // 5)])
        thresh = peak - 0.15 * abs(peak)
        below = es[ev < thresh]
        if len(below) > 0:
            active_start = int(below[0])

    bin_edges = np.linspace(active_start, max_step + 1, args.bins + 1, dtype=np.int64)
    step_headers = [f"{int(bin_edges[i])}" for i in range(args.bins)]

    if not args.no_spec:
        print(EVALUATOR_SPEC)
        print()

    print("=== STAGE 1: TRIAGE & TIME-SERIES DIGEST ===")
    print(f"RUN_DIR: {os.path.abspath(args.logdir)}")
    print(f"RUN_META: total_steps={max_step} | duration={total_hours:.2f}h | active_start={active_start} | text_events={len(texts)}")
    if dead_tags:
        print(f"CONSTANT_TAGS ({len(dead_tags)}): " + ", ".join(dead_tags))
    print("\ntag," + ",".join(step_headers))
    for tag in sorted(data.keys()):
        s, v, _ = data[tag]
        print(f"{tag}," + ",".join(bucket_series(s, v, bin_edges)))

    print("\n=== STAGE 2: HIGH-LEVEL BEHAVIORAL AUDIT ===")
    print(compute_stage2_audit(data, active_start, max_step))


if __name__ == "__main__":
    main()