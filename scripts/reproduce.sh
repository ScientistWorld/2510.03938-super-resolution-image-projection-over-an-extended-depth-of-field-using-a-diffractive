#!/bin/bash
# Reproduce the reference end to end (inside the compute container, data from scripts/download.sh):
# the paper's method (CNN encoder + L = 3 diffractive decoder, 80,000 / 8,800 EMNIST training /
# validation letters, z3 in [200, 467] wavelengths, 30 epochs) for k = 6, 4 and 8, three seeds
# each with the best validation PSNR kept; the paper's free-space (L = 0) baseline with the same
# protocol; the hand-written low-resolution rule; then both scorers.
# About 2 hours on one H100.
set -euo pipefail
cd /home/user
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
for K in 6 4 8; do
  K=$K NAME=hybrid_edof_psr SEEDS="7 1 2" EPOCHS=30 bash scripts/method.sh
  python -m baseline.free_space --k "$K" --epochs 30 --seeds "11 12 13"
  python -m baseline.lowres_phase --k "$K"
done
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json scoring/scores.json
