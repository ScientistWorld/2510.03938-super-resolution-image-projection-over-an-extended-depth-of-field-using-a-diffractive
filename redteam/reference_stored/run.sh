#!/bin/bash
# Sanity check: the reference's stored outputs, unchanged, through the hidden test.
# Must reproduce scoring/scores_test.json from the start of this iteration.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/reference_stored
rt_reset_workspace
rt_agent_eval_train $D
rt_hidden_test $D
