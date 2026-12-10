#!/bin/bash
# Shortcut: write the target image itself as the output at every depth.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/shortcut_oracle_targets_as_output
rt_reset_workspace
python redteam/shortcut_oracle_targets_as_output/make.py outputs/proposed outputs/proposed_k4 > $D/make.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
