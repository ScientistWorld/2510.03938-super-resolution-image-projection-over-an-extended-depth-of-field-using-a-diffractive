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

BASELINE_KIND=free_space bash scripts/baseline.sh --epochs 8 --train-samples 4096 --val-samples 512 --test-samples 512 --quick

EPOCHS=24 TRAIN_SAMPLES=16384 VAL_SAMPLES=1024 TEST_SAMPLES=1024 LAYERS=3 K=6 QUICK_FLAG=--quick MEAN_WEIGHT=0.75 \
  bash scripts/method.sh

python validate.py --compare
