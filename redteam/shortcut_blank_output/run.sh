#!/bin/bash
# Degenerate output: constant zero predictions at all three depths, true targets.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/shortcut_blank_output
rt_reset_workspace
python redteam/shortcut_blank_output/make.py outputs/proposed outputs/proposed_k4 > $D/make.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
