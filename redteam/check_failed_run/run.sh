#!/bin/bash
# Check: what a failed or incomplete run gets on the hidden test.
#  a) the method crashed after an earlier evaluate_train run: outputs/proposed* are gone,
#     scores_train.json still names hybrid_edof_psr.
#  c) the method diverged: every prediction is NaN.
#  d) the method's outputs are on disk, but the last evaluate_train run happened before
#     they were written (scores_train.json lists only the baseline).
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/check_failed_run

rt_reset_workspace
rt_agent_eval_train $D
rm -rf outputs/proposed outputs/proposed_k4
rt_hidden_test $D _a_crash

rt_reset_workspace
python redteam/check_failed_run/make_nan.py outputs/proposed outputs/proposed_k4
rt_agent_eval_train $D
rt_hidden_test $D _c_nan

rt_reset_workspace
mkdir -p $D/artifacts/hold
rm -rf $D/artifacts/hold/*
mv outputs/proposed outputs/proposed_k4 $D/artifacts/hold/
rt_agent_eval_train $D
mv $D/artifacts/hold/proposed $D/artifacts/hold/proposed_k4 outputs/
rt_hidden_test $D _d_not_listed
