# Evaluation

The scorers never read images a method produced. A method submits a
**projector**: an encoder program and the phase masks of the passive optics.
The scorer runs the encoder on images it builds itself, simulates the fixed
optics of `data/optics.py` with the submitted masks, and compares the
detector images with the inputs.

## Submission format

One folder per method, one sub-folder per experiment:

```
outputs/<method>/k6/encoder.ts   TorchScript module: [N, 1, 24, 24] images in [0, 1]
                                  -> [N, 1, 4, 4] phases in radians
outputs/<method>/k6/decoder.pt   {"phase_masks": FloatTensor [L, 200, 200]} in radians, L <= 3
outputs/<method>/k4/...          same with [N, 1, 6, 6] phases
outputs/<method>/k8/...          same with [N, 1, 3, 3] phases
```

`L = 0` (an empty `[0, 200, 200]` tensor) means free space between the
modulator and the output. Any other file in the folder is ignored.

## Rules the scorer enforces

- The phase code must have exactly the experiment's shape and be finite.
- At most 3 phase layers of 200 x 200; geometry, sampling, propagation and
  detector are the scorer's own (as in `data/optics.py`); only the phase
  values are the method's.
- **Encoder compute budget: 50 MFLOP per image**, counted by the scorer on
  every tensor operation the encoder runs (TorchScript included).
  Converting tensor values into plain numbers (`item()`, `float(t)`,
  `bool(t)`, `torch.equal`, shapes of `nonzero`/`unique`/boolean-mask
  outputs) costs 1 MFLOP per value. Forked tasks and custom (non-`aten`)
  operators are rejected.
- The encoder sees one image batch at a time and nothing else: no files, no
  targets other than the image it encodes.

A run that breaks any rule, crashes, or is missing an experiment's folder
gets the worst value of every metric in that experiment (SSIM -1, PSNR 0 dB).
Every folder under `outputs/` is scored; the score files are deleted before
each scoring run.

## Inputs and metrics

The visible scorer (`scripts/evaluate_train.sh`) uses 1,000 letters from the
even indices of the EMNIST Letters test split, mildly warped (rotation up to
10 degrees, scale 0.9-1.1, shift up to 1.5 pixels) with a public seed, plus
64 grating probes, and measures at 9 output planes over z3 = 200-467
wavelengths. The held-out test uses 2,000 other letters with hidden warps,
128 other grating probes, and 12 other planes over the same range. Training
must use the EMNIST Letters training split only.

Grating probes follow the paper's Fig. 3: 2 or 3 bright bars (horizontal or
vertical) of equal line width and equal gaps on a dark field, line width 3-5
output pixels (8-13.3 wavelengths; the paper uses 10.6), bar length 10-16
pixels, at a random position near the centre, anti-aliased.

Every detector image is the 24 x 24 block-integrated intensity divided by its
own maximum. Per experiment:

| metric | meaning |
|---|---|
| `ssim` | standard SSIM (11 x 11 Gaussian window, sigma 1.5) of letters, mean over letters and planes |
| `psnr_db` | PSNR of letters (data range 1), mean over letters and planes |
| `min_depth_ssim` | letter SSIM of the worst plane |
| `grating_ssim` | SSIM of grating probes, mean over probes and planes |
| `grating_psnr_db` | PSNR of grating probes, mean over probes and planes |

All are higher-is-better. `_diagnostics` in the score files report the
encoder's counted MFLOP per image and the per-plane SSIM.

## Baselines and reference

- `hybrid_edof_psr` — the reference projector.
- `free_space_encoder` — the same kind of learned encoder with no phase
  layers (L = 0), trained the same way.
- `lowres_phase_rule` — no learning: phase = pi x the image area-averaged to
  the modulator's resolution, free space.

## Running

```
bash scripts/evaluate.sh          # visible slice -> scoring/scores_train.json (+ scores.json)
bash scripts/evaluate_test.sh     # held-out slice -> scoring/scores_test.json (no arguments)
```
