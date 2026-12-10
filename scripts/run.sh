#!/bin/bash
# Compute job entry point: reproduce the reference end to end.
# Trains the hybrid projector (L = 3, seeds 7 1 2, best by validation PSNR), the matched
# free-space encoder (L = 0, seeds 11 12 13) and the hand-written low-res phase rule at
# k = 6, 4 and 8, then runs both scorers and refreshes scoring/scores*.json.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/reproduce.sh
