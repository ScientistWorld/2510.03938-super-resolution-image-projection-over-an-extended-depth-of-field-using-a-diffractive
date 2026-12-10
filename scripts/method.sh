#!/bin/bash
# Train the paper's method (CNN encoder + L = 3 diffractive decoder over z3 in [200, 467] wavelengths)
# for one PSR factor k (6, 4 or 8): one run per seed in SEEDS, then keep the run with the best
# validation PSNR and write it to outputs/<NAME>/k<K>/.
#
#   K=6 bash scripts/method.sh                       # reference: seeds 7 1 2, 30 epochs
#   K=4 SEEDS="3" NAME=my_run bash scripts/method.sh --lr-schedule cosine
set -euo pipefail
cd /home/user
K="${K:-6}"
LAYERS="${LAYERS:-3}"
EPOCHS="${EPOCHS:-30}"
SEEDS="${SEEDS:-7 1 2}"
NAME="${NAME:-hybrid_edof_psr}"
CKPTS=()
for SEED in $SEEDS; do
  CKPT="checkpoints/${NAME}_k${K}_s${SEED}.pt"
  python -m method.train --k "$K" --layers "$LAYERS" --epochs "$EPOCHS" --seed "$SEED" --checkpoint "$CKPT" "$@"
  CKPTS+=("$CKPT")
done
python -m method.select_best --output-dir "outputs/${NAME}/k${K}" "${CKPTS[@]}"
