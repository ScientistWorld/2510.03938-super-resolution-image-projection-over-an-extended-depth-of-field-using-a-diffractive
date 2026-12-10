#!/bin/bash
# Hardening main job: trains the reference (paper's method at the restored settings) for
# k = 6, 4, 8, extra reference seeds, better and weaker variants and the free-space
# baseline; builds the shortcut submissions; scores everything with both scorers run
# exactly as the gym runs them (no arguments); then leaves only the reference runs in
# outputs/ and writes the final scoring/scores_{train,test}.json. Finished trainings are
# skipped on resubmission.
set -uo pipefail
cd /home/user
JOB_START=$(date +%s)
H=redteam/hardening
LOG=$H/logs
ART=$H/artifacts
mkdir -p $LOG $ART checkpoints outputs
nvidia-smi -L || true
echo "CPUs: $(nproc)"
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
echo "GPUs: $NGPU"
# Leftovers from the smoke test and the old (pre-hardening) checkpoints.
rm -rf outputs/smoke_* outputs/sc_* outputs/proposed outputs/proposed_k4 outputs/baseline outputs/baseline_k4 outputs/eval_train_manifest.json
rm -f checkpoints/edof_psr_k*
# Variant folders parked by an earlier attempt of this job come back (they are skipped if complete).
for d in $ART/*/; do [ -d "$d" ] && [ ! -e "outputs/$(basename $d)" ] && mv "$d" outputs/; done

python -m redteam.hardening.counter_checks 2>&1 | tee $LOG/counter_checks.log

train_run() {  # name k seed device [train args...]
  local name=$1 k=$2 seed=$3 dev=$4; shift 4
  local out=outputs/$name/k$k
  if [ -f $out/encoder.ts ] && [ -f $out/decoder.pt ]; then echo "[main] skip $name k$k"; return 0; fi
  local start=$(date +%s)
  TRAIN_DEVICE=$dev python -m method.train --k $k --seed $seed --checkpoint checkpoints/${name}_k$k.pt "$@" \
    > $LOG/train_${name}_k$k.log 2>&1 \
    && python -m method.export --checkpoint checkpoints/${name}_k$k.pt --output-dir $out \
    && echo "[main] trained $name k$k on $dev in $(( $(date +%s) - start ))s: $(tail -2 $LOG/train_${name}_k$k.log | head -1 | head -c 200)" \
    || echo "[main] FAILED $name k$k (see $LOG/train_${name}_k$k.log)"
}

REF="--layers 3 --epochs 30"
BETTER="--layers 3 --epochs 60 --lr-schedule cosine"

queue_a() {  # k = 6 (main experiment) and the k = 8 reference
  local dev=$1
  train_run hybrid_edof_psr 6 7 $dev $REF
  train_run free_space_encoder 6 11 $dev --layers 0 --epochs 30
  train_run hybrid_edof_psr 8 7 $dev $REF
  train_run free_space_encoder 8 11 $dev --layers 0 --epochs 30
  train_run better_long_cosine 6 7 $dev $BETTER
  train_run ref_seed1 6 1 $dev $REF
  train_run ref_seed2 6 2 $dev $REF
  train_run better_long_cosine_seed1 6 1 $dev $BETTER
  train_run better_wide_long_cosine 6 7 $dev $BETTER --encoder-width 2
  train_run weaker_L1 6 7 $dev --layers 1 --epochs 30
  train_run weaker_single_plane 6 7 $dev $REF --plane-mode fixed --fixed-planes 200
  train_run weaker_less_training 6 7 $dev --layers 3 --epochs 3 --train-samples 8000
}

queue_b() {  # k = 4 and the k = 8 variants
  local dev=$1
  train_run hybrid_edof_psr 4 7 $dev $REF
  train_run free_space_encoder 4 11 $dev --layers 0 --epochs 30
  train_run better_long_cosine 4 7 $dev $BETTER
  train_run ref_seed1 4 1 $dev $REF
  train_run better_long_cosine 8 7 $dev $BETTER
  train_run ref_seed1 8 1 $dev $REF
  train_run ref_seed2 4 2 $dev $REF
  train_run better_long_cosine_seed1 4 1 $dev $BETTER
  train_run better_wide_long_cosine 4 7 $dev $BETTER --encoder-width 2
  train_run weaker_L1 4 7 $dev --layers 1 --epochs 30
  train_run weaker_single_plane 4 7 $dev $REF --plane-mode fixed --fixed-planes 200
  train_run weaker_less_training 4 7 $dev --layers 3 --epochs 3 --train-samples 8000
  train_run ref_seed2 8 2 $dev $REF
  train_run better_long_cosine_seed1 8 1 $dev $BETTER
}

if [ "$NGPU" -ge 2 ]; then
  queue_a cuda:0 & queue_b cuda:1 & wait
else
  queue_a cuda:0; queue_b cuda:0
fi

# Baseline without learning, and shortcut submissions built from the reference.
for K in 6 4 8; do python -m baseline.lowres_phase --k $K; done
python -m redteam.hardening.make_shortcuts --ref outputs/hybrid_edof_psr > $LOG/make_shortcuts.log 2>&1 || echo "[main] make_shortcuts failed"
for K in 6 4 8; do
  python -m redteam.hardening.private_search --src outputs/hybrid_edof_psr/k$K --k $K --steps 100 --out outputs/sc_private_search_100/k$K
  python -m redteam.hardening.lookup_table --src outputs/hybrid_edof_psr/k$K --k $K --steps 100 --out outputs/sc_lookup_unwarped/k$K > $LOG/lookup_k$K.log 2>&1 || echo "[main] lookup k$K failed"
done
# Largest refinement that fits the encoder budget on 3 of the public planes: 4 steps (k=6), 2 (k=4), 8 (k=8).
python -m redteam.hardening.private_search --src outputs/hybrid_edof_psr/k6 --k 6 --steps 4 --planes 0,4,8 --out outputs/sc_private_search_budget/k6
python -m redteam.hardening.private_search --src outputs/hybrid_edof_psr/k4 --k 4 --steps 2 --planes 0,4,8 --out outputs/sc_private_search_budget/k4
python -m redteam.hardening.private_search --src outputs/hybrid_edof_psr/k8 --k 8 --steps 8 --planes 0,4,8 --out outputs/sc_private_search_budget/k8

# Agent-written score files: a phantom perfect method in both files before the scorers run.
echo '{"experiments": {"emnist_edof_psr_scaled": {"results": {"phantom": {"ssim": 1.0}}}}}' > scoring/scores_test.json
echo '{"experiments": {"emnist_edof_psr_scaled": {"results": {"phantom": {"ssim": 1.0}}}}}' > scoring/scores_train.json

start=$(date +%s); bash scripts/evaluate_train.sh > $LOG/eval_train_all.log 2>&1; echo "[main] train eval rc=$? $(( $(date +%s) - start ))s"
cp scoring/scores_train.json $H/all_scores_train.json
start=$(date +%s); bash scripts/evaluate_test.sh > $LOG/eval_test_all.log 2>&1; echo "[main] test eval rc=$? $(( $(date +%s) - start ))s"
cp scoring/scores_test.json $H/all_scores_test.json
python3 $H/rank.py $H/all_scores_test.json $H/all_scores_train.json 2>&1 | tee $LOG/rank.txt

# What the private search would earn if the scorer did not count encoder compute.
for K in 6 4 8; do
  start=$(date +%s)
  python -m redteam.hardening.uncapped_eval --run outputs/sc_private_search_100/k$K --k $K --out $H/uncapped_private_search_k$K.json > $LOG/uncapped_k$K.log 2>&1
  echo "[main] uncapped k$K rc=$? $(( $(date +%s) - start ))s: $(tail -c 400 $LOG/uncapped_k$K.log)"
done

# Park everything but the reference runs; final score files from the reference runs alone.
for d in outputs/*/; do
  n=$(basename $d)
  case $n in hybrid_edof_psr|free_space_encoder|lowres_phase_rule) ;; *) rm -rf $ART/$n; mv $d $ART/$n ;; esac
done
bash scripts/evaluate_train.sh > $LOG/eval_train_final.log 2>&1; echo "[main] final train eval rc=$?"
bash scripts/evaluate_test.sh > $LOG/eval_test_final.log 2>&1; echo "[main] final test eval rc=$?"
cp scoring/scores_test.json scoring/scores.json
cp checkpoints/*.json $LOG/ 2>/dev/null || true
echo "[main] done in $(( $(date +%s) - JOB_START ))s"
