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
  pixel count.
- `grating_ssim` and `grating_psnr_db`: external generalization metrics.

## Baselines and Targets

The central comparison is a compressed multi-depth reconstruction system versus
a matched compressed baseline using the same 4 x 4 encoded input size. A
successful method should improve `ssim` and `psnr_db` without reducing
`compression_ratio` or collapsing the depth evaluation to a single plane.

## Evaluation Protocol

Run `scripts/evaluate.sh` after a method has written artifacts under
`outputs/proposed` and, optionally, a baseline has written artifacts under
`outputs/baseline`. The script writes `scoring/scores.json` using the same
experiment and metric keys as `scoring/reference.json`.

Training jobs should reserve validation samples from the EMNIST training split.
The EMNIST test split is used only for saved scoring artifacts.
