#!/bin/bash
# Reproduce the reference end to end (inside the compute container, data from scripts/download.sh):
# the paper's method (CNN encoder + L = 3 diffractive decoder, 80,000 / 8,800 EMNIST training /
# validation letters, z3 in [200, 467] wavelengths) for k = 6, 4 and 8, the paper's free-space
# (L = 0) baseline and the hand-written low-resolution rule, then both scorers.
# About 45 minutes on one H100.
set -euo pipefail
cd /home/user
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
for K in 6 4 8; do
  K=$K NAME=hybrid_edof_psr SEED=7 EPOCHS=30 bash scripts/method.sh
  python -m baseline.free_space --k "$K" --epochs 30 --seed 11
  python -m baseline.lowres_phase --k "$K"
done
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json scoring/scores.json
