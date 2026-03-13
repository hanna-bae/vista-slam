#!/usr/bin/env bash
# v2: BEV as pose consistency verifier only (no new edges, weight modulation). Single run, no baseline.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

DATASET_FOLDER="${DATASET_FOLDER:-/mnt/nfs_shared_data/dataset/tum}"
OUT="${OUT:-output/tum_eval_v2_reliable}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$LOG_DIR"

echo "===== v2 BEV verifier (reliable) [TUM] ====="
python evaluation_tumrgbd.py \
  --config configs/tumrgbd.yaml \
  --dataset_folder "$DATASET_FOLDER" \
  --output "$OUT"

ATE=$(cat "$OUT/avg_traj_rmse.txt")
echo "$ATE" > "$LOG_DIR/tum_eval_v2_reliable_ate.txt"
echo "ATE (v2 reliable): $ATE"
