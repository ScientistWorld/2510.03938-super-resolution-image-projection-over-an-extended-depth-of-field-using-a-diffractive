#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd /home/user

BASELINE_KIND="${BASELINE_KIND:-free_space}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/baseline}"
PROPOSED_DIR="${PROPOSED_DIR:-outputs/__no_proposed_for_baseline_only__}"
EXPERIMENT="${EXPERIMENT:-emnist_edof_psr_scaled}"
EVAL_MERGE_FLAG="${EVAL_MERGE_FLAG:-}"

if [ "$BASELINE_KIND" = "nearest" ]; then
  python -m baseline.downsample --output-dir "$OUTPUT_DIR" "$@"
else
  python -m baseline.free_space --output-dir "$OUTPUT_DIR" "$@"
fi
bash scripts/evaluate.sh --proposed-dir "$PROPOSED_DIR" --baseline-dir "$OUTPUT_DIR" --experiment "$EXPERIMENT" $EVAL_MERGE_FLAG
