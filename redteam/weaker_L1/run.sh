#!/bin/bash
# Weaker variant: single diffractive layer (L=1; the paper reports L=1 degrades over depth), reference training budget.
# Trains with the gym's own method code (method/train.py, method/predict.py) and
# writes the result where the agent's method goes (outputs/proposed, outputs/proposed_k4),
# then runs the agent-visible train evaluation and the hidden test with no arguments.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/weaker_L1
rt_reset_workspace
python redteam/common/rt.py --art $D/artifacts/k6 --out outputs/proposed --k 6 --layers 1 --seed 7 > $D/train_k6.log 2>&1
python redteam/common/rt.py --art $D/artifacts/k4 --out outputs/proposed_k4 --k 4 --layers 1 --seed 7 > $D/train_k4.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
