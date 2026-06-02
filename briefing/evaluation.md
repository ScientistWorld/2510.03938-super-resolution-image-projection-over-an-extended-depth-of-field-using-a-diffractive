# Evaluation
# Evaluation

The evaluator reads saved reconstruction artifacts from `outputs/<run>/` and
does not import or run code from `method/`. Each run must provide:

- `emnist.pt`: a dictionary with `predictions` shaped as
  `N x D x 1 x 24 x 24` and `targets` shaped as `N x 1 x 24 x 24`.
- `gratings.pt`: the same format for held-out grating patterns.

Metrics are computed over all samples and depth planes:

- `ssim`: structural similarity proxy for EMNIST reconstructions.
- `psnr_db`: peak signal-to-noise ratio for EMNIST reconstructions.
- `depth_consistency`: one minus average variance across depth planes.
- `compression_ratio`: ratio between 24 x 24 target pixels and the encoded
  phase-pixel count.
- `grating_ssim` and `grating_psnr_db`: external generalization metrics.

The central comparison is between the compressed projection system with learned
passive diffractive layers and an encoder-only free-space projection baseline
using the same 4 x 4 encoded phase size.
How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
