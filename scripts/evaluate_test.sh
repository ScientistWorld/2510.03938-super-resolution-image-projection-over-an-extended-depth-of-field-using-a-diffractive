#!/bin/bash
# Held-out test-slice evaluation entry point.
# Mirrors scripts/evaluate.sh but writes scoring/scores_test.json.

set -euo pipefail

cd /home/user

mkdir -p scoring

python -m eval.test.evaluate "$@"
