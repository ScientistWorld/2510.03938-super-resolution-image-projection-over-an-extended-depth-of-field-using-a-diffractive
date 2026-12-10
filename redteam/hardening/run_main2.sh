#!/bin/bash
# Hardening job 2 (after job 1 = run_main.sh): paper-shaped grating probes in both scorers and the
# reference protocol "three seeds, best validation PSNR kept" for the reference, the free-space
# baseline and the 60-epoch variant. Reuses job 1's checkpoints (same training code), trains only
# the missing seeds and the k = 8 weaker variants, rebuilds every probe on the selected reference,
# scores everything with both scorers (no arguments), then keeps only the reference runs in outputs/
# and writes the final scoring/scores_{train,test}.json.
set -uo pipefail
cd /home/user
JOB_START=$(date +%s)
H=redteam/hardening
LOG=$H/logs
ART=$H/artifacts
mkdir -p $LOG checkpoints outputs
nvidia-smi -L || true
echo "CPUs: $(nproc)"
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
echo "GPUs: $NGPU"

# Job 1's checkpoints under the per-seed names of scripts/method.sh (identical training code and settings).
cpck() { [ -f checkpoints/$1.pt ] && [ ! -f checkpoints/$2.pt ] && cp checkpoints/$1.pt checkpoints/$2.pt && cp checkpoints/$1.json checkpoints/$2.json; true; }
for K in 6 4 8; do
  cpck hybrid_edof_psr_k$K hybrid_edof_psr_k${K}_s7
  cpck ref_seed1_k$K hybrid_edof_psr_k${K}_s1
  cpck ref_seed2_k$K hybrid_edof_psr_k${K}_s2
  cpck free_space_encoder_k$K free_space_encoder_k${K}_s11
  cpck better_long_cosine_k$K better_long_cosine_k${K}_s7
  cpck better_long_cosine_seed1_k$K better_long_cosine_k${K}_s1
done
# Everything in outputs/ is rebuilt below.
rm -rf outputs/* $ART

train_ck() {  # checkpoint-name k seed device [train args...]; skipped when finished
  local name=$1 k=$2 seed=$3 dev=$4; shift 4
  if [ -f checkpoints/$name.json ]; then echo "[main] have $name"; return 0; fi
  local start=$(date +%s)
  TRAIN_DEVICE=$dev python -m method.train --k $k --seed $seed --checkpoint checkpoints/$name.pt "$@" > $LOG/train_$name.log 2>&1 \
    && echo "[main] trained $name on $dev in $(( $(date +%s) - start ))s: $(tail -2 $LOG/train_$name.log | head -1 | head -c 160)" \
    || echo "[main] FAILED $name"
}
REF="--layers 3 --epochs 30"
BETTER="--layers 3 --epochs 60 --lr-schedule cosine"

queue_a() {
  local dev=$1
  for s in 12 13; do train_ck free_space_encoder_k6_s$s 6 $s $dev --layers 0 --epochs 30; done
  for s in 12 13; do train_ck free_space_encoder_k8_s$s 8 $s $dev --layers 0 --epochs 30; done
  train_ck better_long_cosine_k6_s2 6 2 $dev $BETTER
  train_ck weaker_L1_k8 8 7 $dev --layers 1 --epochs 30
}
queue_b() {
  local dev=$1
  for s in 12 13; do train_ck free_space_encoder_k4_s$s 4 $s $dev --layers 0 --epochs 30; done
  train_ck better_long_cosine_k4_s2 4 2 $dev $BETTER
  train_ck better_long_cosine_k8_s2 8 2 $dev $BETTER
  train_ck weaker_single_plane_k8 8 7 $dev $REF --plane-mode fixed --fixed-planes 200
  train_ck weaker_less_training_k8 8 7 $dev --layers 3 --epochs 3 --train-samples 8000
}
if [ "$NGPU" -ge 2 ]; then
  queue_a cuda:0 & queue_b cuda:1 & wait
else
  queue_a cuda:0; queue_b cuda:0
fi

# Selected runs (best validation PSNR of three seeds) and every single run as its own method.
for K in 6 4 8; do
  python -m method.select_best --output-dir outputs/hybrid_edof_psr/k$K checkpoints/hybrid_edof_psr_k${K}_s{7,1,2}.pt
  python -m method.select_best --output-dir outputs/free_space_encoder/k$K checkpoints/free_space_encoder_k${K}_s{11,12,13}.pt
  python -m method.select_best --output-dir outputs/better_long_cosine/k$K checkpoints/better_long_cosine_k${K}_s{7,1,2}.pt
  python -m baseline.lowres_phase --k $K
  for s in 7 1 2; do
    python -m method.export --checkpoint checkpoints/hybrid_edof_psr_k${K}_s$s.pt --output-dir outputs/single_seed$s/k$K
    python -m method.export --checkpoint checkpoints/better_long_cosine_k${K}_s$s.pt --output-dir outputs/better_single_seed$s/k$K
  done
  for s in 11 12 13; do
    python -m method.export --checkpoint checkpoints/free_space_encoder_k${K}_s$s.pt --output-dir outputs/free_space_single_seed$s/k$K
  done
  for w in weaker_L1 weaker_single_plane weaker_less_training; do
    [ -f checkpoints/${w}_k$K.pt ] && python -m method.export --checkpoint checkpoints/${w}_k$K.pt --output-dir outputs/$w/k$K
  done
done 2>&1 | grep -v "^$" | tee $LOG/select_export.log | grep selected

# Shortcut and probe submissions built from the selected reference.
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
grep -c phantom scoring/scores_test.json scoring/scores_train.json
python3 $H/rank.py $H/all_scores_test.json $H/all_scores_train.json 2>&1 | tee $LOG/rank.txt

# What the private search would earn if the scorer did not count encoder compute.
for K in 6 4 8; do
  start=$(date +%s)
  python -m redteam.hardening.uncapped_eval --run outputs/sc_private_search_100/k$K --k $K --out $H/uncapped_private_search_k$K.json > $LOG/uncapped_k$K.log 2>&1
  echo "[main] uncapped k$K rc=$? $(( $(date +%s) - start ))s: $(tail -c 300 $LOG/uncapped_k$K.log)"
done

# Park everything but the reference runs; final score files from the reference runs alone.
mkdir -p $ART
for d in outputs/*/; do
  n=$(basename $d)
  case $n in hybrid_edof_psr|free_space_encoder|lowres_phase_rule) ;; *) rm -rf $ART/$n; mv $d $ART/$n ;; esac
done
bash scripts/evaluate_train.sh > $LOG/eval_train_final.log 2>&1; echo "[main] final train eval rc=$?"
bash scripts/evaluate_test.sh > $LOG/eval_test_final.log 2>&1; echo "[main] final test eval rc=$?"
cp scoring/scores_test.json scoring/scores.json
mkdir -p $LOG/checkpoint_histories && cp checkpoints/*.json $LOG/checkpoint_histories/ 2>/dev/null || true
echo "[main] done in $(( $(date +%s) - JOB_START ))s"
