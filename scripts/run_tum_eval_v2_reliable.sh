#!/usr/bin/env bash
# TUM RGB-D evaluation with v2 BEV verifier only (BEV modulates STA edge weight, no BEV edges).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

DATASET_FOLDER="${DATASET_FOLDER:-/mnt/nfs_shared_data/dataset/tum}"
OUT_V2="${OUT_V2:-output/tum_eval_v2_reliable}"

echo "===== TUM RGB-D with v2 BEV verifier (reliable) ====="
python evaluation_tumrgbd.py \
  --config configs/tumrgbd_v2_verifier.yaml \
  --dataset_folder "$DATASET_FOLDER" \
  --output "$OUT_V2"

echo ""
echo "===== Done. Results under $OUT_V2 ====="
if [ -f "$OUT_V2/avg_traj_rmse.txt" ]; then
  echo "Avg traj RMSE: $(cat "$OUT_V2/avg_traj_rmse.txt")"
fi
