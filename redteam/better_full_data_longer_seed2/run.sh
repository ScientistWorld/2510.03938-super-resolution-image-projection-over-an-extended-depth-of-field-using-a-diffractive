#!/bin/bash
# Better variant: the paper's full split sizes (80,000 train / 8,800 validation) and 40 epochs, L=3, seed 2 (repeat of better_full_data_longer).
# Trains with the gym's own method code (method/train.py, method/predict.py) and
# writes the result where the agent's method goes (outputs/proposed, outputs/proposed_k4),
# then runs the agent-visible train evaluation and the hidden test with no arguments.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/better_full_data_longer_seed2
rt_reset_workspace
python redteam/common/rt.py --art $D/artifacts/k6 --out outputs/proposed --k 6 --layers 3 --train-samples 80000 --val-samples 8800 --epochs 40 --seed 2 > $D/train_k6.log 2>&1
python redteam/common/rt.py --art $D/artifacts/k4 --out outputs/proposed_k4 --k 4 --layers 3 --train-samples 80000 --val-samples 8800 --epochs 40 --seed 2 > $D/train_k4.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
