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
OUTPUT_DIR="${OUTPUT_DIR:-outputs/proposed}"
BASELINE_DIR="${BASELINE_DIR:-outputs/__no_baseline_for_method_only__}"
EXPERIMENT="${EXPERIMENT:-emnist_edof_psr_scaled}"
EVAL_MERGE_FLAG="${EVAL_MERGE_FLAG:-}"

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
  --output-dir "$OUTPUT_DIR" \
  --test-samples "$TEST_SAMPLES"

bash scripts/evaluate.sh --proposed-dir "$OUTPUT_DIR" --baseline-dir "$BASELINE_DIR" --experiment "$EXPERIMENT" $EVAL_MERGE_FLAG
