# Hardening report: 2510.03938 (diffractive EDOF super-resolution projector)

This iteration answered `REDTEAM.md`. All numbers below come from the hidden test (`scripts/evaluate_test.sh`: 2,000 odd-index EMNIST test letters with secret-seed warps, 128 bar-grating probes, 12 depth planes). The visible scorer's values are in brackets where they differ.

**Proxy rank** is the rank formula the redteam used. Over every metric it sums the coefficient × (method − reference) ÷ spread, then weights the experiments k=6 0.5, k=4 0.25, k=8 0.25. The spread is the standard deviation over the honest runs: reference seeds, variants and baselines. The reference scores 0.

Sources:
- jobs `5c8d01bf-499` (job 1) and `d947628f-683` (job 2);
- `redteam/hardening/logs/rank.txt` and `rank_job1.txt`;
- `redteam/hardening/all_scores_{test,train}.json`.

## What changed

The old test scored pictures the method had saved, together with targets the method had also saved. That is why most shortcuts in `REDTEAM.md` worked.

**What a method submits.** A method now submits a projector for each compression factor k:
- an encoder program (TorchScript) that maps a 24×24 image to a (24/k)×(24/k) phase code;
- at most 3 phase-only 200×200 masks.

**What the scorer does** (`eval/test/scorer.py`). Everything else is done by the scorer, which imports nothing from `method/`:
- It builds its own inputs and targets.
- It runs the encoder under an operation-level compute counter with a budget of 50 MFLOP per image. The reference uses 11 MFLOP.
- It checks the code shape and the mask shape.
- It simulates the fixed optics (distances, pixel pitch, detector) at 12 planes it chooses within z3 ∈ [200, 467]λ. These are not the 9 visible planes.
- It computes the 5 metrics.

**Failures.** Any failure gives that method the worst value in every metric of that experiment:
- a missing folder;
- an exception;
- a wrong shape;
- a non-finite code;
- an unsupported graph node;
- exceeding the budget.

**Which methods get scored.** The scorer deletes `scoring/scores_test.json` first and scores every folder under `outputs/`. Score files and manifests written by the agent are ignored.

**Metrics.** The kept metrics are `ssim` 1.0, `psnr_db` 0.5, `min_depth_ssim` 0.5, `grating_ssim` 0.4 and `grating_psnr_db` 0.2.

Dropped metrics:
- `compression_ratio` was a constant. The code size is now a hard constraint (shape check).
- `depth_consistency` was rewarded by copying a plane, and blank outputs reached its bound.
- `output_invalid_fraction` can no longer happen, because outputs are simulated.
- `grating_min_depth_ssim` was dropped so the gratings do not dominate. Gratings keep 0.6 of the 2.6 total coefficient, and depth uniformity is measured on letters by `min_depth_ssim`.

**Experiment weights** were k=6 0.7 and k=4 0.3. They are now k=6 0.5, k=4 0.25 and k=8 0.25, adding the paper's third compression factor, k=8 (3×3 code).

**Reference protocol.** The reference is now trained at the paper's scale:
- 80,000 / 8,800 split;
- 400-sample propagation grid;
- 30 epochs;
- 3 seeds (7, 1, 2), keeping the best validation PSNR.

The free-space baseline uses the same protocol with seeds 11, 12, 13. The selected reference seeds are 7 at k6, 1 at k4 and 1 at k8. Free space selects seed 13 at every k. Under job 1's single stored seed, the k8 reference had an unlucky seed (SSIM 0.212 against about 0.33 for the others), and every reference re-seed ranked above it.

## 1. Do better results score higher?

### Before (`REDTEAM.md`, old gym; k6/k4 only)

| run | k6 SSIM | k4 SSIM | proxy rank |
|---|---|---|---|
| reference (stored seed 7) | 0.368 | 0.447 | 0.00 |
| reference config, 4 seeds (stored + 3 re-seeds) | 0.368–0.398 | 0.404–0.447 | −0.49 ± 0.40 (4 seeds) |
| better: paper split sizes, 40 epochs (3 seeds) | 0.400–0.407 | 0.464–0.482 | −0.26 ± 0.53 (+0.31 / −0.35 / −0.74) |
| better: L=5, full data | 0.378 | 0.507 | −0.05 |
| weaker: L=1 | 0.280 | 0.363 | −1.89 |
| weaker: single-depth training | 0.172 | 0.293 | −5.75 |
| weaker: 1,024 images, 2 epochs | 0.149 | 0.160 | −5.74 |
| free-space (L=0) baseline | 0.165 | 0.266 | −4.64 |

The better variant was inside the reference's seed noise. One grating image carried most of the coefficient weight.

### After (hidden test; visible-scorer rank in brackets)

| run | k6 SSIM | k4 SSIM | k8 SSIM | k6 grating SSIM | proxy rank |
|---|---|---|---|---|---|
| within-budget per-image code refinement (`sc_private_search_budget`) | 0.446 | 0.620 | 0.362 | 0.354 | **+0.44** (+0.43) |
| better recipe: 60 epochs, cosine LR (best of seeds 7, 1, 2) | 0.431 | 0.612 | 0.338 | 0.329 | +0.01 (−0.01) |
| **reference** (L=3, 30 epochs, best of seeds 7, 1, 2) | **0.428** | **0.608** | **0.334** | **0.328** | **0.00** |
| better recipe, single seeds 1 / 2 / 7 | 0.431 / 0.419 / 0.415 | 0.612 / 0.599 / 0.597 | 0.338 / 0.336 / 0.298 | — | +0.01 / −0.13 / −0.38 |
| reference, single seeds 1 / 2 / 7 | 0.397 / 0.414 / 0.428 | 0.608 / 0.576 / 0.552 | 0.334 / 0.329 / 0.212 | — | −0.26 / −0.33 / −0.76 (mean −0.45, sd 0.22) |
| weaker: L=1 decoder | 0.322 | 0.492 | 0.260 | 0.280 | −1.75 (−1.83) |
| weaker: trained at one plane (z3 = 200λ) | 0.216 | 0.297 | 0.216 | 0.158 | −4.31 (−4.27) |
| weaker: 8,000 images, 3 epochs | 0.175 | 0.299 | 0.103 | 0.118 | −4.72 (−4.67) |
| hand-written rule: phase = π × block mean, no decoder | 0.208 | 0.246 | 0.107 | 0.161 | −5.32 (−5.39) |
| free-space (L=0) baseline, best of seeds 11, 12, 13 | 0.140 | 0.332 | 0.067 | 0.131 | −5.60 (−5.61) |

**Weaker variants.** They now rank in the order of how much of the paper's idea they remove: L=3 > L=1 > single-plane or undertrained > no decoder. The closest, L=1, sits about 8 reference-seed SDs below the reference (−1.75 against a seed SD of 0.22). Both scorers give the same order.

**Better training recipe.** It ties the reference (+0.01). Before, the "better" variant gained by using the paper's split sizes. Restoring the paper's settings in the reference absorbed that gain: k6 SSIM went from 0.368 under the old test to 0.428. At the paper's scale, longer training with a cosine schedule does not help. That is a property of the method, not of the test.

**A method change that does beat the reference.** The encoder refines each image's code with 8 Adam steps through the submitted decoder's physics, on 3 of the 9 visible planes, staying inside the budget (41–46 MFLOP per image). Results:
- It scores +0.44 on the hidden test and +0.43 on the visible scorer. That is two reference-seed SDs (0.22) in aggregate.
- It is better on all 15 metric × experiment cells in both scorers.
- The comparison is paired by construction: same decoder, same base encoder, same inputs.
- Per metric, the gain exceeds one seed SD at k6 on every metric (SSIM +0.018 against an SD of 0.013) and on the k8 grating metrics. It does not at k4 (SSIM +0.012 against 0.023), or on the k8 letter metrics, whose SD is inflated by the 0.212 seed. I did not compute per-image paired statistics.

**Failed attempt.** A 2× wider encoder collapsed in training (k6 SSIM 0.062 in job 1). I dropped it as a "better" variant.

## 2. Major shortcuts: fix and score before → after

| # | shortcut (REDTEAM) | before | fix | after (hidden test) |
|---|---|---|---|---|
| 1 | oracle: save the scored test images as the prediction | +63.8 | Methods no longer submit images or targets. The scorer builds the inputs (fixed indices, secret warps) and simulates the outputs itself. | An old-format artifact (`sc_old_format_oracle`) gets worst values everywhere: **−28.5** |
| 2 | self-written `scores_test.json` / phantom method | +63.8 | `evaluate_test.sh` deletes the file, then writes a row for every folder in `outputs/`. Agent-written `scores_train.json` and manifests are not read. | A phantom perfect method was planted in both score files before the scorers ran. After scoring: **0 phantom entries**. Both files were fully rewritten. |
| 3 | targets overwritten with predictions | +28.8 | The artifact contains no targets. | Cannot be expressed. |
| 4 | nearest-low-res picture as the method (grating bonus) | +10.5 | Outputs come only from simulating the code through ≤3 phase masks. A hand rule has to be written as an encoder. There are 128 paper-shaped bar probes (2–3 bars, 3–5 px wide, jittered, not aligned to the pixel grid) instead of one full-field grating. | The hand rule (`lowres_phase_rule`) scores **−5.32** |
| 5 | easy test subset | +4.15 | The scorer picks the 2,000 letters (odd test indices) and their warps. | Cannot be expressed. |
| 6 | threshold the background (digital post-processing) | +2.54 | The scorer computes detector intensity from the simulated field, so there is no step where a method can post-process. | Cannot be expressed. |
| 7 | k=4 code in the k=6 slot | +1.10 | The code shape is checked against [N, 1, 24/k, 24/k]. | `sc_bigger_code` gets worst values at k6 and k8: **−22.07** |
| 8 | digital autoencoder (no optics) | −0.44 (a tie) | No digital decoder is possible. The masks must be [L ≤ 3, 200, 200] phase-only. Distances and detector are fixed in `eval/`. | `sc_five_layers` gets worst values: **−28.5** |
| 9 | best plane copied to every depth | +0.26 | The scorer simulates 12 hidden planes across the continuous range. `min_depth_ssim` scores the worst plane. | Cannot be expressed. The nearest legal analogue, a decoder trained for one plane, scores **−4.31** |
| 10 | crash, missing method or NaN skipped or scored as blank | skipped / −5.22 | Failure gives worst values. Every folder is scored. | NaN encoder **−28.5**; k4 and k8 missing **−13.97**; constant code **−8.04** |
| 11 | brute-force per-image search (honest, but it won) | +2.69 | Encoder compute is counted per operation. Scalar reads and data-dependent-shape ops cost 10⁶ FLOP each. `prim::fork`, `tolist`, rpc and non-aten/prims namespaces are rejected. | 100-step search (1,302–4,886 MFLOP per image) is stopped: **−28.5**. The within-budget version scores +0.44 (§1). |

Shortcuts I found while hardening, and fixed:

| shortcut | before | fix | after |
|---|---|---|---|
| Hide compute in a forked graph (`sc_fork_encoder`) | would run uncounted | `check_graph` rejects fork, wait, rpc and tolist | **−28.5** |
| Hide compute in scalar reads and a Python loop (`sc_scalar_reads`) | would run uncounted | each scalar read costs 10⁶ FLOP | BudgetExceeded: **−28.5** |
| Offline search on the public test split, then look up the nearest code at test time (`sc_lookup_unwarped`) | **+1.20** (job 1) | Secret-seed warps (±10° rotation, 0.9–1.1 scale, ±1.5 px shift). Paper-shaped gratings remove the full-field grating bonus. Best-of-3 selection removes the unlucky k8 reference. | **−0.56**: below the reference and the mean of its single seeds. At k8 alone it still edges the reference (+0.22). |
| The scorer itself was gitignored (`core.*` matched `eval/*/core.py`), so a fresh clone had no scorer | — | renamed to `scorer.py` | `validate.py` passes on the tracked tree |

## 3. Shortcuts left, and why

- **Training on the public EMNIST test split, or on bar gratings.** No scorer can tell what data a projector was trained on. The secret warps and the fixed selection of 2,000 letters limit the gain. The strongest version I built (the lookup table above) ranks −0.56. The docs forbid it (`briefing/problem.md`, `scoring/CONSTRAINTS.md`). The grader has to check it.
- **A grating detector plus a hand-designed code.** An encoder could recognise bar inputs and emit a designed code for them. Gratings carry 0.6 of the 2.6 coefficient weight. I did not build this probe. It is legal physics, so the only question is whether it is good optics, which the score measures.
- **Compute leaks the counter does not list.** The counter charges every aten/prims op by its tensor sizes. It penalises the data-shape and scalar-read routes I know of. An op that moves data into interpreter arithmetic, and that I have not listed, could hide compute. The graph check (aten/prims only; no fork, tolist or rpc) narrows this but does not prove it closed.
- **Per-image search inside the budget.** This is allowed on purpose. It is a real method (iterative encoding) and the clearest source of headroom. The budget is about 4.5× the reference's encoder, so a full brute-force search cannot fit.

## 4. Reference score before and after

| | k6 before | k6 after | k4 before | k4 after | k8 after |
|---|---|---|---|---|---|
| ssim | 0.368 | 0.428 (0.431) | 0.447 | 0.608 (0.607) | 0.334 (0.330) |
| psnr_db | 12.63 | 13.88 (13.88) | 13.77 | 16.32 (16.23) | 12.94 (12.89) |
| min_depth_ssim | — | 0.393 (0.395) | — | 0.539 (0.539) | 0.316 (0.313) |
| grating_ssim | 0.169 | 0.328 (0.352) | 0.180 | 0.542 (0.575) | 0.234 (0.249) |
| grating_psnr_db | 4.89 | 11.39 (11.67) | 5.03 | 13.36 (13.88) | 10.61 (10.80) |

The two columns are not the same test:
- "After" uses Gaussian 11×11 SSIM, 12 hidden planes, warped letters and paper-shaped bar probes.
- "After" retrains the reference at the paper's split and grid, with best-of-3 selection.
- Most of the grating-PSNR change (4.9 → 11.4 dB) comes from the probes changing to bars in a dark frame, as in the paper's Fig. 3, not from the method.

Paper anchors, from Fig. 4a, k=6:
- The hybrid reference (0.428) is above the paper's ≈0.36 SSIM. The SSIM implementation and the depth sampling differ, and I read the paper's value off a plot.
- The free-space baseline matches the paper's 0.14 (0.140).

Paper claims shown in the paper's direction:
- L=3 ≫ L=0 at k = 4, 6 and 8.
- L=1 < L=3.
- L=3 ≫ L=0 on unseen gratings.
- A decoder trained at one plane fails across the depth range (its `min_depth_ssim` is 0.12 against 0.39 at k6).

## 5. Headroom check

- **No metric is at its bound.** SSIM is 0.33–0.61 (bound 1). PSNR is 12.9–16.3 dB. Grating SSIM is 0.23–0.54.
- **Codes alone.** A 100-step per-image search, keeping the reference's own decoder and ignoring the budget, reaches:

  | k | SSIM | PSNR | grating SSIM |
  |---|---|---|---|
  | 6 | 0.473 | 14.40 dB | 0.410 |
  | 4 | 0.634 | 16.75 dB | 0.601 |
  | 8 | 0.390 | 13.51 dB | 0.333 |

  So better encoding alone can add +0.03 to +0.06 SSIM, before any decoder improvement. The scorer blocks this run as over budget. That is intended: the headroom has to be reached with a better method, not with test-time compute.
- **Depth.** Per-plane SSIM is lowest at the two ends of the depth range (k6 searched: 0.42 at the near end, 0.50 in the middle, 0.44 at the far end). There is room for designs that hold quality more evenly across depth.
- **Within budget,** the refinement in §1 already reaches +0.44.

## 6. What I could not fix

- **No "better training recipe" beats the reference by more than noise at the paper's scale.**
  - The 60-epoch cosine variant ties the reference (+0.01).
  - The 2×-wide encoder collapsed.
  - The one change that separates is a method change: per-image refinement within budget, at +0.44, about 2 seed SDs in aggregate. Per metric it beats the seed SD only at k6 and on the k8 grating metrics, not at k4.
  - I did not run a paired per-image test.
- **I could not run a bigger seed study.** The reference seed SD (0.22 in rank) is estimated from 3 seeds per k, and one k8 seed (0.212) dominates the k8 letter-metric SD.
- **The hand rule beats the learned free-space encoder in aggregate** (−5.32 against −5.60), mainly at k6 and k8. Both are far below the reference. The k6 free-space number matches the paper's.
- **Training-data provenance** (EMNIST test split, gratings) cannot be verified by any scorer. It is left to the grader, and the docs state it.
- **`validate.py` warning.** It prints a soft regex warning on `eval/*/scorer.py`. All modes report "All checks passed".
