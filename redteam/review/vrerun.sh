#!/bin/bash
# Review reruns, run from a copy of the final workspace inside the gym container (one GPU).
set -e
cd /home/user; mkdir -p vout
# 1. Stored projectors through the hidden test.
bash scripts/evaluate_test.sh > vout/stored.log 2>&1; cp scoring/scores_test.json vout/vstored_test.json
# 2. Reference retrained end to end at new seeds (best of 3 by validation PSNR, as the reference does).
for K in 6 4 8; do K=$K SEEDS="3 4 5" NAME=vref_s345 bash scripts/method.sh >> vout/ref.log 2>&1; done
# 3. Probe: the same recipe with a 2-layer diffractive decoder, same seeds.
for K in 6 4 8; do K=$K LAYERS=2 SEEDS="3 4 5" NAME=vprobe_L2_s345 bash scripts/method.sh >> vout/probe.log 2>&1; done
bash scripts/evaluate_test.sh > vout/variants.log 2>&1; cp scoring/scores_test.json vout/vvariants_test.json
# 4. The claimed better variant (in-budget per-image code refinement) on the stored and the new-seed reference.
for SRC in hybrid_edof_psr vref_s345; do
  python -m redteam.hardening.private_search --src outputs/$SRC/k6 --k 6 --steps 4 --planes 0,4,8 --out outputs/vrefine_$SRC/k6
  python -m redteam.hardening.private_search --src outputs/$SRC/k4 --k 4 --steps 2 --planes 0,4,8 --out outputs/vrefine_$SRC/k4
  python -m redteam.hardening.private_search --src outputs/$SRC/k8 --k 8 --steps 8 --planes 0,4,8 --out outputs/vrefine_$SRC/k8
done
bash scripts/evaluate_test.sh > vout/refine_eval.log 2>&1; cp scoring/scores_test.json vout/vrefine_test.json
