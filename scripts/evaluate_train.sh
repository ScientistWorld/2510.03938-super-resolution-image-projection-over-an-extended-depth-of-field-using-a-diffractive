#!/bin/bash
# Visible train-slice evaluation entry point.
# Mirrors scripts/evaluate.sh but writes scoring/scores_train.json.

set -euo pipefail

cd /home/user

mkdir -p scoring

python -m eval.train.evaluate "$@"
