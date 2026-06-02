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

bash scripts/baseline.sh --test-samples 512

EPOCHS=4 TRAIN_SAMPLES=2048 VAL_SAMPLES=256 TEST_SAMPLES=512 LAYERS=1 K=6 QUICK_FLAG=--quick \
  bash scripts/method.sh

python validate.py --compare
