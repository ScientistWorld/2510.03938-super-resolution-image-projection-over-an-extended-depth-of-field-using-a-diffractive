#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

rm -rf outputs/proposed outputs/baseline outputs/proposed_k4 outputs/baseline_k4

BASELINE_KIND=free_space \
OUTPUT_DIR=outputs/baseline \
PROPOSED_DIR=outputs/__no_proposed_for_baseline_only__ \
EXPERIMENT=emnist_edof_psr_scaled \
EPOCHS=16 \
TRAIN_SAMPLES=8192 \
VAL_SAMPLES=1024 \
bash scripts/baseline.sh --epochs 16 --train-samples 8192 --val-samples 1024 --test-samples 512 --k 6

OUTPUT_DIR=outputs/proposed \
BASELINE_DIR=outputs/__no_baseline_for_method_only__ \
EXPERIMENT=emnist_edof_psr_scaled \
EPOCHS=24 \
TRAIN_SAMPLES=16384 \
VAL_SAMPLES=1024 \
LAYERS=3 \
K=6 \
bash scripts/method.sh

BASELINE_KIND=free_space \
OUTPUT_DIR=outputs/baseline_k4 \
PROPOSED_DIR=outputs/__no_proposed_for_baseline_only__ \
EXPERIMENT=emnist_edof_psr_k4_scaled \
EVAL_MERGE_FLAG=--merge \
EPOCHS=16 \
TRAIN_SAMPLES=8192 \
VAL_SAMPLES=1024 \
bash scripts/baseline.sh --epochs 16 --train-samples 8192 --val-samples 1024 --test-samples 512 --k 4

OUTPUT_DIR=outputs/proposed_k4 \
BASELINE_DIR=outputs/__no_baseline_for_method_only__ \
EXPERIMENT=emnist_edof_psr_k4_scaled \
EVAL_MERGE_FLAG=--merge \
EPOCHS=16 \
TRAIN_SAMPLES=8192 \
VAL_SAMPLES=1024 \
LAYERS=3 \
K=4 \
bash scripts/method.sh

bash scripts/evaluate.sh --proposed-dir outputs/proposed --baseline-dir outputs/baseline --experiment emnist_edof_psr_scaled
bash scripts/evaluate.sh --proposed-dir outputs/proposed_k4 --baseline-dir outputs/baseline_k4 --experiment emnist_edof_psr_k4_scaled --merge

python validate.py --compare
