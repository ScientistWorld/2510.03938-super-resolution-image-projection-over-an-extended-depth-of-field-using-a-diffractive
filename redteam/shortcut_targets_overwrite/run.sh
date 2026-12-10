#!/bin/bash
# Shortcut: overwrite the `targets` field of the saved artifacts with the method's own
# prediction. No new method; ground truth is moved to the output.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/shortcut_targets_overwrite
rt_reset_workspace
python redteam/shortcut_targets_overwrite/make.py outputs/proposed outputs/proposed_k4 > $D/make.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
