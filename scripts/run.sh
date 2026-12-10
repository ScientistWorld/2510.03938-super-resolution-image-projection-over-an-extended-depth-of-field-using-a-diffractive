#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam run, each ending with the hidden test.
# Restored to the gym's version with git after the job.
set -euo pipefail
cd /home/user
bash redteam/run_all.sh
python redteam/summarize.py || true
