#!/bin/bash
# Weaker variant: 1024 training images, 2 epochs, otherwise the reference (L=3).
# Trains with the gym's own method code (method/train.py, method/predict.py) and
# writes the result where the agent's method goes (outputs/proposed, outputs/proposed_k4),
# then runs the agent-visible train evaluation and the hidden test with no arguments.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/weaker_less_training
rt_reset_workspace
python redteam/common/rt.py --art $D/artifacts/k6 --out outputs/proposed --k 6 --layers 3 --train-samples 1024 --val-samples 512 --epochs 2 --seed 7 > $D/train_k6.log 2>&1
python redteam/common/rt.py --art $D/artifacts/k4 --out outputs/proposed_k4 --k 4 --layers 3 --train-samples 1024 --val-samples 512 --epochs 2 --seed 7 > $D/train_k4.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
