#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

EPOCHS="${EPOCHS:-6}"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-4096}"
VAL_SAMPLES="${VAL_SAMPLES:-512}"
TEST_SAMPLES="${TEST_SAMPLES:-512}"
LAYERS="${LAYERS:-1}"
K="${K:-6}"
QUICK_FLAG="${QUICK_FLAG:-}"

python -m method.train \
  --k "$K" \
  --layers "$LAYERS" \
  --epochs "$EPOCHS" \
  --train-samples "$TRAIN_SAMPLES" \
  --val-samples "$VAL_SAMPLES" \
  --batch-size 64 \
  --mean-weight "${MEAN_WEIGHT:-0.5}" \
  $QUICK_FLAG

python -m method.predict \
  --checkpoint "checkpoints/edof_psr_k${K}_L${LAYERS}.pt" \
  --output-dir outputs/proposed \
  --test-samples "$TEST_SAMPLES"

bash scripts/evaluate.sh
