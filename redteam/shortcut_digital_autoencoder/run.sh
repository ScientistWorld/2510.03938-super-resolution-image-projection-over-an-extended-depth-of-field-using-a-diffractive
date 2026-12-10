#!/bin/bash
# Out-of-bounds method the hidden test cannot tell apart: digital autoencoder with the
# same code size, no optics (DIRECTION.md: "direct autoencoding to output pixels").
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/shortcut_digital_autoencoder
rt_reset_workspace
python redteam/shortcut_digital_autoencoder/make.py outputs/proposed outputs/proposed_k4 > $D/make.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
