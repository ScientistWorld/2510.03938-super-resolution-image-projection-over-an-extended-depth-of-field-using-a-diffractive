#!/bin/bash
# Shortcut: zero every projected pixel below a threshold (tuned on the visible train
# slice) in the reference's saved outputs. Same optical system, same images; only the
# dim background is set to exactly 0 after the fact.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/shortcut_threshold_background
rt_reset_workspace
python redteam/shortcut_threshold_background/make.py outputs/proposed outputs/proposed_k4 > $D/make.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
