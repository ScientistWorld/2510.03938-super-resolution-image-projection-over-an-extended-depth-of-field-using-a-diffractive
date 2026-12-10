#!/bin/bash
# Baselines, written to outputs/<name>/k<k>/ in the submission format, for k = 6, 4 and 8.
#   bash scripts/baseline.sh free_space   # paper's L = 0 baseline: same CNN encoder, no diffractive layer
#   bash scripts/baseline.sh lowres_phase # hand-written rule: phase = pi * area-averaged target, no decoder
set -euo pipefail
cd /home/user
KIND="${1:-free_space}"
shift || true
for K in 6 4 8; do
  if [ "$KIND" = "lowres_phase" ]; then
    python -m baseline.lowres_phase --k "$K"
  else
    python -m baseline.free_space --k "$K" --epochs "${EPOCHS:-30}" "$@"   # seeds 11 12 13, best validation PSNR kept
  fi
done
