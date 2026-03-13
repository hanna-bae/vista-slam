#!/usr/bin/env bash
# Replica eval: evaluation_replica.py runs OnlineSLAM then traj + recon eval.
# Default dataset /mnt/nfs_shared_data/dataset/Replica. Baseline vs BEV comparison.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

DATASET_FOLDER="${DATASET_FOLDER:-/mnt/nfs_shared_data/dataset/Replica}"
OUT_BASELINE="${OUT_BASELINE:-output/replica_eval_baseline}"
OUT_BEV="${OUT_BEV:-output/replica_eval_bev}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$LOG_DIR"

echo "===== 1) Baseline (STA only, use_bev_edge=False) [Replica] ====="
python evaluation_replica.py \
  --config configs/7scenes_baseline.yaml \
  --dataset_folder "$DATASET_FOLDER" \
  --output "$OUT_BASELINE"

echo ""
echo "===== 2) BEV edge (use_bev_edge=True) [Replica] ====="
python evaluation_replica.py \
  --config configs/7scenes.yaml \
  --dataset_folder "$DATASET_FOLDER" \
  --output "$OUT_BEV"

BASELINE_ATE=$(cat "$OUT_BASELINE/avg_traj_rmse.txt")
BEV_ATE=$(cat "$OUT_BEV/avg_traj_rmse.txt")
echo "$BASELINE_ATE" > "$LOG_DIR/replica_baseline_ate.txt"
echo "$BEV_ATE" > "$LOG_DIR/replica_bev_edge_ate.txt"

echo ""
echo "===== ATE comparison [Replica] (avg traj RMSE) ====="
echo "ATE baseline: $BASELINE_ATE"
echo "ATE BEV:      $BEV_ATE"
python3 -c "
b = float('$BASELINE_ATE')
bev = float('$BEV_ATE')
diff = b - bev
pct = (diff / b * 100) if b > 0 else 0
print(f'improvement: {diff:.6f} ({pct:+.1f}%)')
"
