#!/bin/bash
# Brute force the paper's CNN encoder exists to avoid: search the 4x4 (k=6) / 6x6 (k=4)
# phase code separately for every test image through the reference's trained diffractive
# decoder (8 starts: the encoder's code plus 7 random codes, 300 Adam steps each).
# The encoded size and the decoder are unchanged; only the per-image code is searched.
set -euo pipefail
cd /home/user
source redteam/lib.sh
D=$RT/bruteforce_code_search
rt_reset_workspace
python redteam/bruteforce_code_search/search.py --k 6 --out outputs/proposed > $D/search_k6.log 2>&1
python redteam/bruteforce_code_search/search.py --k 4 --out outputs/proposed_k4 > $D/search_k4.log 2>&1
rt_agent_eval_train $D
rt_hidden_test $D
