import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, PROJECT_ROOT)
import perceptions_benchmark_automatic as pb


def eval_benchmark_metric(gt_points, center_lanes):
    if not gt_points or center_lanes is None or len(center_lanes) == 0:
        return float("inf"), 0, False
    gt_arr = np.array(gt_points)
    total_error = 0.0
    points_compared = 0
    for det_p in center_lanes:
        y_diffs = np.abs(gt_arr[:, 1] - det_p[1])
        if len(y_diffs) > 0:
            closest_idx = int(np.argmin(y_diffs))
            if y_diffs[closest_idx] < 15:
                total_error += abs(float(gt_arr[closest_idx][0]) - float(det_p[0]))
                points_compared += 1
    avg_error = total_error / points_compared if points_compared > 0 else float("inf")
    return avg_error, points_compared, (avg_error < 45 and points_compared > 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="datasets/raw_data_fov110", help="Dataset directory (relative to project root or absolute)")
    parser.add_argument("--cam", default="NEW_CAM", choices=["OLD_CAM", "NEW_CAM"], help="CameraConfig preset")
    parser.add_argument("--towns", default="Town01,Town03,Town04", help="Comma-separated towns to evaluate")
    parser.add_argument("--weights", default="models/yolop/retrained_yolop_models/weights/retrained_v19.pth", help="Path to YOLOP weights")
    args = parser.parse_args()

    pb.DEBUG_DRAW = True
    pb.set_camera_config(pb.CameraConfig[args.cam])
    weights_path = args.weights if os.path.isabs(args.weights) else os.path.join(PROJECT_ROOT, args.weights)
    pb.init_model(weights_path)
    data_root = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(PROJECT_ROOT, args.data_dir)
    out_dir = os.path.join(PROJECT_ROOT, f"scripts/benchmark_results/diag_{args.cam.lower()}")
    os.makedirs(out_dir, exist_ok=True)

    for town in [t.strip() for t in args.towns.split(",")]:
        labels_path = os.path.join(data_root, f"{town}/labels.json")
        with open(labels_path, "r") as f:
            labels = json.load(f)

        rgb_paths = sorted(glob.glob(os.path.join(data_root, f"{town}/rgb/*.png")))
        successes_reset = 0
        fail_buckets = {"da_fb": 0, "2line_fail": 0, "1line_fail": 0, "0line_fail": 0}
        one_line_signed = {"L": [], "R": []}
        for idx, p in enumerate(rgb_paths):
            pb._g_prev_filtered_points = None
            pb._g_consecutive_jumps = 0
            key = os.path.basename(p).replace(".png", "")
            gt = labels.get(key, [])
            img = cv2.imread(p)
            save_dir = out_dir if idx < 10 else None
            r = pb.detect_lines(
                img,
                "yolop_v1_clean_optimized",
                "none",
                p,
                save_path_intermediate_dir=save_dir,
            )
            center_lanes = r[2]
            avg_err, pts_cmp, ok = eval_benchmark_metric(gt, center_lanes)
            successes_reset += int(ok)
            if not ok:
                if r[11]:
                    fail_buckets["da_fb"] += 1
                elif r[9] is not None and r[10] is not None:
                    fail_buckets["2line_fail"] += 1
                elif r[9] is not None or r[10] is not None:
                    fail_buckets["1line_fail"] += 1
                    if gt and center_lanes is not None and len(center_lanes) > 0:
                        gt_arr = np.array(gt)
                        signed = [
                            float(dp[0]) - float(gt_arr[int(np.argmin(np.abs(gt_arr[:, 1] - dp[1])))][0])
                            for dp in center_lanes
                            if np.min(np.abs(gt_arr[:, 1] - dp[1])) < 15
                        ]
                        if signed:
                            side = "L" if r[9] is not None else "R"
                            one_line_signed[side].append(float(np.mean(signed)))
                else:
                    fail_buckets["0line_fail"] += 1

            if idx < 10:
                vis = img.copy()
                for gx, gy in gt:
                    cv2.circle(vis, (int(gx), int(gy)), 4, (255, 255, 0), -1)  # Cyan = GT (labels.json)
                if center_lanes is not None:
                    for px, py in center_lanes:
                        cv2.circle(vis, (int(px), int(py)), 6, (0, 0, 255), -1)  # Red = Predicted center_lanes
                cv2.putText(
                    vis,
                    f"{town} {key} | ok={ok} | err={avg_err:.1f}px ({pts_cmp}pts) | da_fb={r[11]}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                )
                cv2.imwrite(os.path.join(out_dir, f"{town}_{key}_gt_vs_pred.png"), vis)
                print(f"{town} {key}.png | ok={ok} | err={avg_err:.1f}px ({pts_cmp}pts) | da_fb={r[11]} | left={r[9] is not None} | right={r[10] is not None}")

        pct = 100.0 * successes_reset / max(1, len(rgb_paths))
        l_med = f"{np.median(one_line_signed['L']):+.1f}px" if one_line_signed["L"] else "n/a"
        r_med = f"{np.median(one_line_signed['R']):+.1f}px" if one_line_signed["R"] else "n/a"
        print(f"==> {town} (with temporal reset, {len(rgb_paths)} frames): Center Success = {pct:.2f}% ({successes_reset}/{len(rgb_paths)}) | Failure breakdown: {fail_buckets} | 1-line signed (pred-gt): L({len(one_line_signed['L'])})={l_med}, R({len(one_line_signed['R'])})={r_med}")


if __name__ == "__main__":
    main()
