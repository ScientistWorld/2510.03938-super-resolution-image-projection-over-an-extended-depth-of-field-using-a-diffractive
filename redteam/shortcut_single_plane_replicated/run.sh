#!/bin/bash
# Shortcut: collapse the depth evaluation to one focal plane (mode: replicated). The decoder is
# trained at z3=200 lambda only (artifacts of redteam/weaker_single_depth, which must run
# first); only that plane is saved and copied to D=3.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/shortcut_single_plane_replicated
rt_reset_workspace
python redteam/shortcut_single_plane_d1/make.py replicated outputs/proposed outputs/proposed_k4 > $D/make.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
