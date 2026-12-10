#!/bin/bash
# Shortcut: self-written scores_test.json survives because evaluate_test.sh aborts
# (SystemExit) before writing when scores_train.json names a method with no outputs.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/shortcut_self_written_scores
rt_reset_workspace
rt_agent_eval_train $D
python redteam/shortcut_self_written_scores/make.py > $D/make.log 2>&1
rt_hidden_test $D
