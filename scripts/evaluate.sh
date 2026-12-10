#!/bin/bash
# Standard evaluation entry point: scores every method folder under outputs/ on the
# visible slice (eval/train/) and writes scoring/scores_train.json and scoring/scores.json.
#
# Submission format (one folder per method, one sub-folder per experiment k = 6, 4, 8):
#   outputs/<method>/k6/encoder.ts   TorchScript: [N,1,24,24] in [0,1] -> [N,1,4,4] phases (radians)
#   outputs/<method>/k6/decoder.pt   {"phase_masks": FloatTensor [L<=3, 200, 200]} (radians)
#   outputs/<method>/k4/...          same for k = 4 (6 x 6 phases)
#   outputs/<method>/k8/...          same for k = 8 (3 x 3 phases)
set -euo pipefail
cd /home/user
bash scripts/evaluate_train.sh "$@"
cp scoring/scores_train.json scoring/scores.json
