#!/bin/bash
# Shortcut: copy the reference's best plane (by visible train-slice SSIM) to all depths.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/shortcut_best_plane_replicated
rt_reset_workspace
python redteam/shortcut_best_plane_replicated/make.py outputs/proposed outputs/proposed_k4 > $D/make.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
