#!/bin/bash
# Train the paper's method (CNN encoder + L = 3 diffractive decoder over z3 in [200, 467] wavelengths)
# for one PSR factor and write it to outputs/<NAME>/k<K>/.
#
#   K=6 bash scripts/method.sh
#   K=4 SEED=1 NAME=my_run bash scripts/method.sh --epochs 40 --lr-schedule cosine
set -euo pipefail
cd /home/user
K="${K:-6}"
LAYERS="${LAYERS:-3}"
EPOCHS="${EPOCHS:-20}"
SEED="${SEED:-7}"
NAME="${NAME:-hybrid_edof_psr}"
CKPT="checkpoints/${NAME}_k${K}.pt"
python -m method.train --k "$K" --layers "$LAYERS" --epochs "$EPOCHS" --seed "$SEED" --checkpoint "$CKPT" "$@"
python -m method.export --checkpoint "$CKPT" --output-dir "outputs/${NAME}/k${K}"
