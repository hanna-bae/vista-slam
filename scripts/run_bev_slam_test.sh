#!/usr/bin/env bash
set -euo pipefail

python run_slam.py \
  --dataset tum \
  --sequence fr1_360 \
  --enable_bev_pose \
  --bev_edge \
  --log_bev_debug \
  --device cuda
