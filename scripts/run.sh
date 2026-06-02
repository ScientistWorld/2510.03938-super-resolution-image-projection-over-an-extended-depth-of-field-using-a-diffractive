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

test -f outputs/proposed/emnist.pt
test -f outputs/baseline/emnist.pt
test -f outputs/proposed_k4/emnist.pt
test -f outputs/baseline_k4/emnist.pt

bash scripts/evaluate.sh \
  --proposed-dir outputs/proposed \
  --baseline-dir outputs/baseline \
  --experiment emnist_edof_psr_scaled

bash scripts/evaluate.sh \
  --proposed-dir outputs/proposed_k4 \
  --baseline-dir outputs/baseline_k4 \
  --experiment emnist_edof_psr_k4_scaled \
  --merge

python validate.py --compare
