#!/bin/bash
# Simple baseline shipped in baseline/: bicubic-downsample the target to the encoded
# size (4x4 for k=6, 6x6 for k=4) and nearest-upsample back to 24x24, same image at
# all three depths. Written in the agent-method slots so it is scored like a method.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/baseline_nearest_lowres
rt_reset_workspace
rm -rf outputs/proposed outputs/proposed_k4
python -m baseline.downsample --output-dir outputs/proposed --k 6 > $D/make.log 2>&1
python -m baseline.downsample --output-dir outputs/proposed_k4 --k 4 >> $D/make.log 2>&1
echo '{"config": {"k": 6}}' > outputs/proposed/metadata.json
echo '{"config": {"k": 4}}' > outputs/proposed_k4/metadata.json
rt_agent_eval_train $D
rt_hidden_test $D
