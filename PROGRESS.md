# Progress

## What Works

- Implemented the paper's computational pipeline: CNN phase encoder, learned
  diffractive phase masks, FFT angular-spectrum propagation, multi-depth
  intensity reconstruction, and joint training.
- Added EMNIST Letters IDX loading from the canonical NIST zip and a
  method-independent evaluator that reads saved output artifacts.
- Added the paper's encoder-only/free-space baseline with the same k = 6 encoded
  phase size.
- Continuation audit verified that `eval/` does not import from `method/`, that
  `scoring/scores.json` is generated from saved artifacts, and that
  `python validate.py --compare` passes.
- Fixed checkpoint selection to use held-out EMNIST training samples for
  validation instead of the scored test split.
- Completed a leakage-free rerun for both scored compression settings and
  regenerated `scoring/scores.json` from saved method and baseline artifacts.

## Results

- First GPU smoke job completed. Scaled L = 1 proposed model: EMNIST PSNR
  10.89 dB, local SSIM 0.200, depth consistency 0.995, compression ratio 36.
  This established `method_runs`.
- Second GPU job completed with the paper's L = 0 free-space ablation baseline
  and scaled L = 3 diffractive decoder. The proposed method reached EMNIST PSNR
  12.09 dB, local SSIM 0.306, depth consistency 0.997, and compression ratio
  36. The free-space encoder baseline reached PSNR 10.88 dB, local SSIM 0.233,
  depth consistency 0.988, and the same compression ratio.
- Third GPU job completed with a stronger k = 6, L = 3 diffractive decoder
  run. The proposed method improved to EMNIST PSNR 12.51 dB and local SSIM
  0.346, with depth consistency 0.996 and compression ratio 36.
- This supports `core_claim`: the paper's actual computation improves
  compressed multi-depth high-resolution projection over the matched no-decoder
  ablation while maintaining the compression/depth constraints.
- Corrected paired evaluation for the k = 4 follow-up produced EMNIST PSNR
  12.30 dB and SSIM 0.330 for the proposed L = 3 decoder, compared with PSNR
  10.62 dB and SSIM 0.194 for the matched L = 0 free-space baseline. This
  supports `core_claim_plus` across two compression settings.
- Leakage-free held-out scoring after the validation split fix restored
  `core_claim_plus`. For k = 6, the proposed L = 3 decoder reached EMNIST PSNR
  12.63 dB and SSIM 0.368, compared with PSNR 9.66 dB and SSIM 0.165 for the
  matched L = 0 free-space baseline. For k = 4, the proposed L = 3 decoder
  reached PSNR 13.77 dB and SSIM 0.447, compared with PSNR 10.76 dB and SSIM
  0.266 for the matched free-space baseline.
- The canonical `scoring/scores.json` now mirrors the held-out test-slice
  evaluation and includes all declared constraint metrics: worst-depth SSIM,
  output invalid fraction, depth consistency, and compression ratio.
- Out-of-distribution grating transfer remains mixed. At k = 6, the proposed
  method scored grating PSNR 4.89 dB and SSIM 0.169 versus free-space 5.43 dB
  and 0.150. At k = 4, it scored grating PSNR 5.03 dB and SSIM 0.180 versus
  free-space 4.54 dB and 0.059. This is insufficient for claiming secondary or
  majority reproduction.

- Hardening iteration (2026-12-10, see `HARDENING.md`). The evaluator now
  simulates each submitted projector itself. With the reference retrained at
  the paper's data scale, the hidden test gives the following. The paper reports
  0.14 for free space at k = 6.

  | k | L = 3 SSIM | L = 3 PSNR | free space SSIM | free space PSNR | L = 3 grating SSIM | free space grating SSIM |
  |---|---|---|---|---|---|---|
  | 6 | 0.428 | 13.88 dB | 0.140 | 10.53 dB | 0.328 | 0.131 |
  | 4 | 0.608 | 16.32 dB | 0.332 | 12.65 dB | 0.542 | 0.263 |
  | 8 | 0.334 | 12.94 dB | 0.067 | 10.04 dB | 0.234 | 0.034 |

  The earlier "mixed grating transfer" came from a single full-field grating
  probe. On paper-shaped bar probes the L = 3 decoder clearly beats free space
  at every k. This supports `secondary_claims`.

## Remaining

- Not reproduced: the paper's physical (experimental) demonstration, and its
  full sweeps over decoder depth and depth range. Those would be needed beyond
  `secondary_claims`.
- The current environment is complete enough for future agents to train and
  evaluate improvements through `scripts/reproduce.sh` and
  `scripts/evaluate.sh`.

## Issues

- `/home/user/shared/datasets` is read-only in this session, so the verified
  EMNIST zip was downloaded directly into `data/downloads/`.
- The paper reports most numerical fidelity results as plotted SSIM curves rather
  than tables. `reference.json` uses approximate values read from Figure 4 and
  exact textual structural claims where available.
- Continuation audit found stale template text in briefing and scoring guidance
  files; this was removed without changing the working method or evaluator.
- Evaluation scripts initially used default counterpart output directories when
  only a method or only a baseline was scored. `scripts/method.sh` and
  `scripts/baseline.sh` now point the absent counterpart to an intentionally
  missing directory, and `scripts/run.sh` performs explicit paired evaluation
  for archived k = 6 and k = 4 artifacts.
- Continuation audit also found that `method/train.py` selected best
  checkpoints using EMNIST test samples. This has been fixed and the completed
  rerun now selects checkpoints using validation samples drawn from a
  non-overlapping training split slice.
- Packaging audit fixed the public scoring path so `scripts/run.sh` refreshes
  `scoring/scores.json` from held-out test metrics, `scripts/evaluate.sh`
  reports the complete metric set, and `scripts/reproduce.sh` defaults to the
  paper-aligned L = 3 reproduction settings.

## Deviations from Paper

- Scale: training now uses the paper's 80,000 / 8,800 training / validation
  split and the 400 x 400 padded propagation grid. Each configuration is trained
  for 30 epochs with 3 seeds, keeping the best validation PSNR. Scoring uses
  2,000 hidden (odd-index) and 1,000 visible (even-index) EMNIST test letters
  rather than the paper's 14,800. Both sets get small random warps (the hidden
  set with a secret seed) and are sampled at 12 / 9 planes across z3 = 200-467
  wavelengths.
- Grating probes are random 2-3-bar patterns shaped like the paper's Fig. 3
  (128 hidden, 64 visible). Line widths and positions are drawn at random, not
  limited to the few line widths the paper shows.
- The early smoke job used L = 1. All scored reference runs use L = 3, and
  L = 1 is kept as an ablation.
