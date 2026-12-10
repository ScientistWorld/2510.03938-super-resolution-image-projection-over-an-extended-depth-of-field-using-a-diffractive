# Evaluation Targets

Each target below is measured in all three experiments (`emnist_edof_psr_scaled`
at k = 6, `emnist_edof_psr_k4_scaled` at k = 4, `emnist_edof_psr_k8_scaled` at
k = 8) on the held-out test.

## Primary: letter fidelity over the depth range
Projected EMNIST letters compared with the targets, averaged over letters and
12 output planes spread over z3 = 200-467 wavelengths.
- **Metrics**: `ssim` (primary), `psnr_db` (higher is better)

## Constraint: quality at every depth
The extended depth of field must hold at its worst plane, not only on average.
- **Metric**: `min_depth_ssim` (higher is better)

Hard constraints (a violation scores the run as failed, worst value in every
metric): the code size (24/k) x (24/k), at most 3 phase-only layers of the
fixed hardware, and at most 50 MFLOP of encoder compute per image.

## Secondary: external generalization (super-resolved gratings)
Unseen bar gratings (2-3 horizontal or vertical bars, line widths of 8-13.3
wavelengths, as in the paper's Fig. 3), finer than the modulator's pixels
(16, 24 and 32 samples = 10.7, 16 and 21.3 wavelengths for k = 4, 6, 8).
- **Metrics**: `grating_ssim`, `grating_psnr_db` (higher is better)

## Comparisons
- `free_space_encoder`: the matched system without optical layers (L = 0);
  the reference must beat it on every primary metric.
- `lowres_phase_rule`: a hand-written, untrained encoding with free space;
  the reference must outrank it.
