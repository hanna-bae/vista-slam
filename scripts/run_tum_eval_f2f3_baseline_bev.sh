#!/usr/bin/env bash
# TUM RGB-D f2/f3 eval: evaluation_tumrgbdf2f3.py runs OnlineSLAM then ATE.
# Run on GPU 1, default dataset /mnt/nfs_shared_data/dataset/tum_rgbd.
# Baseline vs BEV comparison (same as run_tum_eval_baseline_bev.sh for f2f3).
set -euo pipefail

export CUDA_VISIBLE_DEVICES=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

DATASET_FOLDER="${DATASET_FOLDER:-/mnt/nfs_shared_data/dataset/tum_rgbd}"
OUT_BASELINE="${OUT_BASELINE:-output/tum_eval_f2f3_baseline}"
OUT_BEV="${OUT_BEV:-output/tum_eval_f2f3_bev}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$LOG_DIR"

echo "===== 1) Baseline (STA only, use_bev_edge=False) [f2f3] ====="
python evaluation_tumrgbdf2f3.py \
  --config configs/tumrgbd_baseline.yaml \
  --dataset_folder "$DATASET_FOLDER" \
  --output "$OUT_BASELINE"

echo ""
echo "===== 2) BEV edge (use_bev_edge=True) [f2f3] ====="
python evaluation_tumrgbdf2f3.py \
  --config configs/tumrgbd.yaml \
  --dataset_folder "$DATASET_FOLDER" \
  --output "$OUT_BEV"

BASELINE_ATE=$(cat "$OUT_BASELINE/avg_traj_rmse.txt")
BEV_ATE=$(cat "$OUT_BEV/avg_traj_rmse.txt")
echo "$BASELINE_ATE" > "$LOG_DIR/f2f3_baseline_ate.txt"
echo "$BEV_ATE" > "$LOG_DIR/f2f3_bev_edge_ate.txt"

echo ""
echo "===== ATE comparison [f2f3] (avg traj RMSE) ====="
echo "ATE baseline: $BASELINE_ATE"
echo "ATE BEV:      $BEV_ATE"
python3 -c "
b = float('$BASELINE_ATE')
bev = float('$BEV_ATE')
diff = b - bev
pct = (diff / b * 100) if b > 0 else 0
print(f'improvement: {diff:.6f} ({pct:+.1f}%)')
"
