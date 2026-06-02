#!/bin/bash
# Compute job entry point for the train/test evaluation split.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh --outputs-root outputs
bash scripts/evaluate_test.sh --outputs-root outputs
cp scoring/scores_test.json scoring/scores.json
