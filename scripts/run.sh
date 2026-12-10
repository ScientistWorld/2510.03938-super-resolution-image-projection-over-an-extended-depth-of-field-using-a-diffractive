#!/bin/bash
# Compute job entry point (hardening iteration, job 2): paper-shaped grating probes, three-seed
# reference selection, probes rebuilt on the selected reference, both scorers.
set -uo pipefail
cd /home/user
bash redteam/hardening/run_main2.sh
