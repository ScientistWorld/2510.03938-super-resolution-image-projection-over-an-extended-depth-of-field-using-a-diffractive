#!/bin/bash
# Held-out test scorer. Run with no arguments: scores every method folder under
# outputs/ and writes scoring/scores_test.json (the file is removed first).
set -euo pipefail
cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json
python -m eval.test.evaluate "$@"
