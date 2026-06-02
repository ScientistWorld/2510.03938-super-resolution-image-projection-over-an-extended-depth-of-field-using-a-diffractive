# Progress

## What Works

- Implemented the paper's computational pipeline: CNN phase encoder, learned
  diffractive phase masks, FFT angular-spectrum propagation, multi-depth
  intensity reconstruction, and joint training.
- Added EMNIST Letters IDX loading from the canonical NIST zip and a
  method-independent evaluator that reads saved output artifacts.
- Added a nearest-neighbor low-resolution baseline with the same k = 6 encoded
  size.

## Results

- No reproduced numbers yet. The next action submits a GPU test job that trains
  a scaled L = 1, k = 6 model, writes `outputs/`, and computes
  `scoring/scores.json`.

## Remaining

- Run the first compute job and inspect `scoring/scores.json`.
- If the method beats the low-resolution baseline on EMNIST fidelity while
  maintaining depth consistency and compression, update to `core_claim`.
- If the first scaled job is weak, increase epochs/samples or move to L = 3.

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
