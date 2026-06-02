# Progress

## What Works

- Implemented the paper's computational pipeline: CNN phase encoder, learned
  diffractive phase masks, FFT angular-spectrum propagation, multi-depth
  intensity reconstruction, and joint training.
- Added EMNIST Letters IDX loading from the canonical NIST zip and a
  method-independent evaluator that reads saved output artifacts.
- Added the paper's encoder-only/free-space baseline with the same k = 6 encoded
  phase size.

## Results

- First GPU smoke job completed. Scaled L = 1 proposed model: EMNIST PSNR
  10.89 dB, SSIM 0.457, depth consistency 0.995, compression ratio 36. The
  initial nearest-neighbor baseline: PSNR 9.50 dB, SSIM 0.460.
- This supports `method_runs` and shows the optical training path is functional,
  but it is not enough for `core_claim` because the proposed method did not
  clearly beat the baseline on SSIM/generalization.

## Remaining

- Run the first compute job and inspect `scoring/scores.json`.
- The current next job trains the L = 0 free-space baseline and an L = 3
  proposed model with more samples and epochs.

## Issues

- `/home/user/shared/datasets` is read-only in this session, so the verified
  EMNIST zip was downloaded directly into `data/downloads/`.
- The paper reports most numerical fidelity results as plotted SSIM curves rather
  than tables. `reference.json` uses approximate values read from Figure 4 and
  exact textual structural claims where available.

## Deviations from Paper

- Scale: the submitted smoke job uses fewer EMNIST samples, fewer epochs, and a
  smaller padded optical grid than the paper's full 80,000/8,800/14,800 split and
  400 x 400 padded propagation grid. The algorithmic steps are unchanged.
- Decoder depth: the first job uses L = 1 for fast validation. The paper reports
  both L = 1 and L = 3 numerical/experimental systems; L = 3 remains the next
  expansion target.
