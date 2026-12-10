#!/bin/bash
# Visible train-slice scorer: scores every method folder under outputs/ and writes
# scoring/scores_train.json (the file is removed first, so a stale file never survives).
set -euo pipefail
cd /home/user
mkdir -p scoring
rm -f scoring/scores_train.json
python -m eval.train.evaluate "$@"
