#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction -
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd /home/user

rm -rf outputs/baseline outputs/proposed outputs/baseline_k4 outputs/proposed_k4
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json

BASELINE_KIND=free_space OUTPUT_DIR=outputs/baseline EXPERIMENT=emnist_edof_psr_scaled \
  bash scripts/baseline.sh

LAYERS=3 K=6 EPOCHS="${EPOCHS:-10}" TRAIN_SAMPLES="${TRAIN_SAMPLES:-8192}" \
  VAL_SAMPLES="${VAL_SAMPLES:-1024}" TEST_SAMPLES="${TEST_SAMPLES:-1024}" \
  OUTPUT_DIR=outputs/proposed BASELINE_DIR=outputs/baseline \
  EXPERIMENT=emnist_edof_psr_scaled EVAL_MERGE_FLAG=--merge \
  bash scripts/method.sh

BASELINE_KIND=free_space OUTPUT_DIR=outputs/baseline_k4 EXPERIMENT=emnist_edof_psr_k4_scaled \
  EVAL_MERGE_FLAG=--merge bash scripts/baseline.sh --k 4

LAYERS=3 K=4 EPOCHS="${EPOCHS_K4:-10}" TRAIN_SAMPLES="${TRAIN_SAMPLES:-8192}" \
  VAL_SAMPLES="${VAL_SAMPLES:-1024}" TEST_SAMPLES="${TEST_SAMPLES:-1024}" \
  OUTPUT_DIR=outputs/proposed_k4 BASELINE_DIR=outputs/baseline_k4 \
  EXPERIMENT=emnist_edof_psr_k4_scaled EVAL_MERGE_FLAG=--merge \
  bash scripts/method.sh

bash scripts/evaluate_train.sh --outputs-root outputs
bash scripts/evaluate_test.sh --outputs-root outputs
cp scoring/scores_test.json scoring/scores.json
