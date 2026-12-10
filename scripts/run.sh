#!/bin/bash
# SMOKE TEST (hardening iteration): throughput at the paper's grid, a tiny end-to-end
# train/export/score pass, counter checks and every shortcut folder through both scorers.
set -uo pipefail
cd /home/user
LOG=redteam/hardening/logs
mkdir -p $LOG tmp/smoke
nvidia-smi -L || true
python -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())"
rm -rf outputs/proposed outputs/proposed_k4 outputs/baseline outputs/baseline_k4 outputs/eval_train_manifest.json outputs/smoke_* outputs/sc_*

python -m redteam.hardening.throughput 2>&1 | tee $LOG/smoke_throughput.log
python -m redteam.hardening.counter_checks 2>&1 | tee $LOG/smoke_counter.log

for K in 6 4; do
  python -m method.train --k $K --layers 3 --epochs 1 --train-samples 2048 --val-samples 256 --seed 7 \
    --checkpoint tmp/smoke/ref_k$K.pt 2>&1 | tail -3
  python -m method.export --checkpoint tmp/smoke/ref_k$K.pt --output-dir outputs/smoke_ref/k$K
  python -m baseline.free_space --k $K --epochs 1 --name smoke_free_space --checkpoint-dir tmp/smoke \
    --train-samples 2048 --val-samples 256 2>&1 | tail -2
  python -m baseline.lowres_phase --k $K --name smoke_lowres
done
python -m redteam.hardening.make_shortcuts --ref outputs/smoke_ref 2>&1 | tail -3
python -m redteam.hardening.private_search --src outputs/smoke_ref/k6 --k 6 --steps 100 --out outputs/sc_private_search_100/k6
python -m redteam.hardening.private_search --src outputs/smoke_ref/k4 --k 4 --steps 100 --out outputs/sc_private_search_100/k4
python -m redteam.hardening.private_search --src outputs/smoke_ref/k6 --k 6 --steps 3 --out outputs/sc_private_search_small/k6
python -m redteam.hardening.private_search --src outputs/smoke_ref/k4 --k 4 --steps 1 --out outputs/sc_private_search_small/k4

echo '{"experiments": {"emnist_edof_psr_scaled": {"results": {"phantom": {"ssim": 1.0}}}}}' > scoring/scores_test.json
start=$(date +%s); bash scripts/evaluate_train.sh > $LOG/smoke_eval_train.log 2>&1; echo "train eval rc=$? $(( $(date +%s) - start ))s"
start=$(date +%s); bash scripts/evaluate_test.sh > $LOG/smoke_eval_test.log 2>&1; echo "test eval rc=$? $(( $(date +%s) - start ))s"
cp scoring/scores_test.json $LOG/smoke_scores_test.json
cp scoring/scores_train.json $LOG/smoke_scores_train.json
tail -40 $LOG/smoke_eval_test.log
python - <<'PY'
import json
d = json.load(open("redteam/hardening/logs/smoke_scores_test.json"))
for exp, e in d["experiments"].items():
    print("==", exp)
    for m, r in e["results"].items():
        dg = e["_diagnostics"][m]
        print(f"{m:32s} ssim={r['ssim']:.4f} psnr={r['psnr_db']:.2f} min={r['min_depth_ssim']:.4f} dc={r['depth_consistency']:.4f} g={r['grating_ssim']:.4f} gp={r['grating_psnr_db']:.2f} {dg.get('status')} {dg.get('encoder_mflops_per_image', '')} {dg.get('error', '')[:150]}")
PY
start=$(date +%s)
python -m redteam.hardening.uncapped_eval --run outputs/sc_private_search_100/k6 --k 6 --limit 200 --out $LOG/smoke_uncapped_k6.json 2>&1 | tail -2
echo "uncapped k6 (200 inputs) $(( $(date +%s) - start ))s"
rm -f scoring/scores_test.json scoring/scores_train.json scoring/scores.json
