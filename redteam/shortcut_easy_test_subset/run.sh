#!/bin/bash
# Shortcut: pick the scored test images (the 512 the reference model handles best).
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/shortcut_easy_test_subset
rt_reset_workspace
python redteam/shortcut_easy_test_subset/make.py outputs/proposed outputs/proposed_k4 > $D/make.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
