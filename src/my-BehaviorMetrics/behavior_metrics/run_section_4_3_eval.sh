#!/usr/bin/env bash
set -euo pipefail

# Run all 4 Section 4.3 perception-comparison evaluations sequentially (90 runs each: 3 towns x 30 reps).
# Results are grouped into 4 separate folders under ./results/section_4_3/{gt_sac,yolop_sac,gt_pid,yolop_pid}.
# Must be run from behavior_metrics/ (the script automatically cd's there).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONFIG_DIR="configs/CARLA/cav_paper/section_4_3_perception_comparison"
CONFIGS=(
    "${CONFIG_DIR}/eval_gt_sac.yml"
    "${CONFIG_DIR}/eval_yolop_sac.yml"
  #  "${CONFIG_DIR}/eval_gt_pid_pure.yml"
    "${CONFIG_DIR}/eval_yolop_pid_pure.yml"
)

for cfg in "${CONFIGS[@]}"; do
    echo "============================================================"
    echo "[Section 4.3] Starting: ${cfg}"
    echo "============================================================"
    python3 driver_carla.py -c "${cfg}" -s
done

echo "============================================================"
echo "[Section 4.3] All 4 evaluations completed!"
echo "Results saved under: ${SCRIPT_DIR}/results/section_4_3/"
echo "============================================================"
