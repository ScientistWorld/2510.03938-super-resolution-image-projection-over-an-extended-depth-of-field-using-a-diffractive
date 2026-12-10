# Overview

- **Paper ID:** 2510.03938
- **Title:** Super-resolution image projection over an extended depth of field
  using a diffractive decoder
- **Domain:** Computational imaging / diffractive optics
- **TL;DR:** A CNN compresses target images into small phase patterns, and a
  passive diffractive decoder reconstructs higher-resolution images across an
  extended depth range.

## Short Summary

The paper introduces an extended-depth-of-field pixel-super-resolution image
projection system. A digital CNN compresses each target image into a small
phase-only pattern, and a passive diffractive optical decoder reconstructs a
higher-resolution intensity image over a range of propagation depths. The
reusable benchmark evaluates whether a method can reconstruct 24 x 24 EMNIST
Letters from compressed inputs while preserving quality across depth and
retaining the paper's compression constraint, at three compression factors
(k = 6, 4 and 8).

## Key Results

- The paper demonstrates approximately 16-fold space-bandwidth-product
  improvement over the input projector in its grating experiments.
- The main numerical setting evaluates EMNIST Letters over an extended depth of
  about 267 wavelengths.
- The reproduction trains at the paper's data scale (80,000 / 8,800 training /
  validation letters). On the hidden test it reaches letter SSIM 0.43 / 0.61 /
  0.33 at k = 6 / 4 / 8. The matched no-decoder (free-space) system reaches
  0.14 / 0.33 / 0.07; the paper reports 0.14 for free space at k = 6. Worst-plane
  SSIM is 0.39 / 0.54 / 0.32, and SSIM on unseen bar gratings is 0.33 / 0.54 /
  0.23 (free space 0.13 / 0.26 / 0.03).
- Removing parts of the paper's idea lowers the score in the paper's direction:
  one decoder layer is worse than three, and a decoder trained for a single
  plane fails at the ends of the depth range.
- The hidden test simulates every submitted projector itself, with a fixed
  encoder compute budget. `HARDENING.md` records the shortcuts that were closed
  and the headroom that remains.

---

# Problem Definition

A projector has to show a 24 x 24 grayscale image, but its input device is a
low-resolution, phase-only light modulator with only (24/k) x (24/k) pixels:
4 x 4 for k = 6, 6 x 6 for k = 4 and 3 x 3 for k = 8, i.e. 36, 16 and 64 times
fewer numbers than the image has pixels. Behind the modulator sits a passive
optical element made of up to three thin phase-only layers (200 x 200
features each, at fixed positions), and the image must appear sharply at
every distance over an extended depth range of 267 wavelengths behind the
last layer (z3 from 200 to 467 wavelengths), not only at one focal plane.

For every image a digital encoder computes the modulator's phase pattern;
the passive layers are fixed once and shared by every image. Coherent light
then propagates through the layers to the output, where a detector records
intensity. The full physical model (geometry, sampling, propagation,
detector) is fixed and public in `data/optics.py`.

Inputs are EMNIST Letters images resized to 24 x 24 pixels. Systems are also
probed on horizontal and vertical grating patterns, which never appear in
the training data, to test whether they project general images rather than
letters only, and whether output detail finer than the modulator's pixels is
achievable.

## Research Question

How much image detail, at how many depths, can be delivered from a phase code
that is many times smaller than the image, when the decoding is done by
passive optics?

## Why It Matters

Display, metrology and microscopy projectors need high spatial detail over an
extended depth while keeping the data stored, transmitted and displayed per
image small, and without spending power on decoding at the user end.

## Success Criteria

Higher projected-image fidelity than the reference system at every depth of
the range, on letters and on unseen gratings, at each of the three
compression factors, while keeping the fixed code size, the fixed optical
hardware and the per-image encoder compute budget.

---

# Paper's Method

The paper proposes a hybrid digital-optical projection system. A CNN encoder
maps each 24 x 24 grayscale target into a compact phase-only array of size
24/k x 24/k. The encoded phase modulates a coherent input field, which is then
decoded by learned passive diffractive phase layers. The output is obtained by
propagating the complex field to planes over an extended depth range and
measuring intensity.

This reproduction (`method/`) implements the same computational steps at the
paper's own settings:

- the paper's encoder: three convolution + instance-normalization + PReLU
  blocks with max pooling down to a 3 x 3 x 128 feature map, a fully
  connected layer and a sigmoid scaled to a [0, 2 pi) phase;
- L = 3 phase-only diffractive layers of 200 x 200 features (0.667 wavelength),
  phase pi tanh(o) initialised to zero, at the paper's distances (13, 66 and
  200 wavelengths) on the paper's 400 x 400 zero-padded grid;
- angular-spectrum propagation between modulator, layers and output planes;
- joint AdamW training of encoder and layers on 80,000 EMNIST Letters training
  images (8,800 held out for validation, checkpoint chosen by validation
  PSNR), with five random output planes per step drawn from five strata of the
  continuous 267-wavelength depth range (z3 = 200-467 wavelengths);
- loss: per-plane MSE + 0.5 MSE of the depth-averaged image + 0.01 variance
  across planes (the paper's loss is in its unavailable supplementary);
- 30 epochs, batch 64, learning rate 2e-3, for k = 6, 4 and 8.

The free-space baseline (`baseline/free_space.py`) is the same encoder and
training with no diffractive layer (L = 0), as in the paper.

## Key Contribution

The core contribution is a jointly optimized electronic encoder and passive
diffractive optical decoder that reconstructs super-resolved images over an
extended depth of field from a compressed phase pattern.

## Main Claims

The primary claim is improved multi-depth reconstruction fidelity compared with
an equivalent free-space/no-decoder system while preserving the compressed input
representation. Secondary claims include external generalization to unseen
grating patterns (the basis of the paper's ~16-fold space-bandwidth-product
claim at k = 8), fewer layers (L = 1) giving a worse resolution/depth
trade-off, and a decoder trained for one depth not holding over the range.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 2 total (2 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 07:10] - none
- Read the paper and identified the core algorithm: CNN phase encoder plus
  passive diffractive decoder trained through wave propagation.
- Implemented the method, data loader, baseline, evaluator, scripts, and initial
  scoring metadata.
- Downloaded the verified NIST EMNIST zip into `data/downloads/`.

### [2026-06-02 07:15] - method_runs
- First GPU job completed successfully with the actual method: CNN phase encoder,
  learned diffractive phase mask, FFT propagation, and multi-depth reconstruction.
- The scaled L = 1 smoke run improved EMNIST PSNR over the first low-resolution
  baseline but did not yet clearly beat it on all fidelity/generalization
  metrics, so `core_claim` is not claimed.
- Updated the next experiment to use the paper's L = 0 free-space ablation
  baseline and an L = 3 proposed decoder.

### [2026-06-02 07:24] - core_claim
- Second GPU job completed successfully with the paper's L = 0 free-space
  ablation baseline and scaled L = 3 diffractive decoder.
- The proposed method improved EMNIST multi-depth reconstruction over the
  free-space encoder baseline: PSNR 12.09 dB vs 10.88 dB and SSIM 0.306 vs
  0.233, while preserving the k = 6 phase compression ratio of 36x.
- Depth consistency remained high for the proposed method at 0.997, supporting
  the extended-DOF constraint in the scaled numerical setting.
- Grating transfer remains weak and is documented as a residual limitation, so
  no milestone above `core_claim` is claimed.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.1h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 00:00] - method_runs
- Implemented the paper's hybrid CNN phase encoder, phase-only diffractive decoder layers, and wave-propagation reconstruction pipeline.
- Verified end-to-end training and prediction on a reduced EMNIST Letters setting.

### [2026-06-02 00:00] - core_claim
- Ran the matched L = 0 free-space encoder baseline and L = 3 diffractive decoder method at k = 6 compression.
- The proposed diffractive decoder improved EMNIST PSNR/SSIM over the matched no-decoder ablation while preserving multi-depth projection and 36x encoded-pixel compression.
- A stronger follow-up k = 6 run improved EMNIST SSIM from 0.306 to 0.346 and PSNR from 12.09 dB to 12.51 dB.

### [2026-06-02 00:00] - core_claim_plus
- Added a second paper-aligned compression setting, k = 4 with L = 3 diffractive decoding.
- Corrected merged evaluation to score each setting against its matched baseline artifacts.
- The proposed method outperformed the matched free-space baseline on EMNIST fidelity for both k = 6 and k = 4 while preserving the compression and multi-depth constraints.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.1h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 07:20] - method_runs
- Implemented the paper's hybrid CNN phase encoder, phase-only diffractive decoder layers, and wave-propagation reconstruction pipeline.
- Verified end-to-end training and prediction on a reduced EMNIST Letters setting.

### [2026-06-02 07:33] - core_claim
- Ran the matched L = 0 free-space encoder baseline and L = 3 diffractive decoder method at k = 6 compression.
- The proposed diffractive decoder improved EMNIST PSNR/SSIM over the matched no-decoder ablation while preserving multi-depth projection and 36x encoded-pixel compression.
- A stronger follow-up k = 6 run improved EMNIST SSIM from 0.306 to 0.346 and PSNR from 12.09 dB to 12.51 dB.

### [2026-06-02 07:41] - core_claim_plus
- Added a second paper-aligned compression setting, k = 4 with L = 3 diffractive decoding.
- Corrected merged evaluation to score each setting against its matched baseline artifacts.
- The proposed method outperformed the matched free-space baseline on EMNIST fidelity for both k = 6 and k = 4 while preserving the compression and multi-depth constraints.

### [2026-06-02 08:05] - core_claim
- Continuation audit found that checkpoint selection used the EMNIST test split for validation.
- Fixed training to validate on a held-out training split slice instead, preserving test samples for scoring only.
- Regenerating k = 6 and k = 4 proposed/baseline artifacts before restoring `core_claim_plus`.

### [2026-06-02 08:59] - core_claim_plus
- Leakage-free rerun completed after fixing checkpoint selection.
- At k = 6, the L = 3 diffractive decoder reached EMNIST PSNR 12.68 dB and SSIM 0.371 versus the matched L = 0 free-space baseline at 9.66 dB and 0.165, while preserving 36x compression and multi-depth consistency.
- At k = 4, the L = 3 diffractive decoder reached EMNIST PSNR 13.80 dB and SSIM 0.449 versus the matched L = 0 free-space baseline at 10.75 dB and 0.265, while preserving 16x compression and multi-depth consistency.
- Grating transfer remains mixed, so secondary claims and majority reproduction are not claimed.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 07:20] - method_runs
- Implemented the paper's hybrid CNN phase encoder, phase-only diffractive decoder layers, and wave-propagation reconstruction pipeline.
- Verified end-to-end training and prediction on a reduced EMNIST Letters setting.

### [2026-06-02 07:33] - core_claim
- Ran the matched L = 0 free-space encoder baseline and L = 3 diffractive decoder method at k = 6 compression.
- The proposed diffractive decoder improved EMNIST PSNR/SSIM over the matched no-decoder ablation while preserving multi-depth projection and 36x encoded-pixel compression.
- A stronger follow-up k = 6 run improved EMNIST SSIM from 0.306 to 0.346 and PSNR from 12.09 dB to 12.51 dB.

### [2026-06-02 07:41] - core_claim_plus
- Added a second paper-aligned compression setting, k = 4 with L = 3 diffractive decoding.
- Corrected merged evaluation to score each setting against its matched baseline artifacts.
- The proposed method outperformed the matched free-space baseline on EMNIST fidelity for both k = 6 and k = 4 while preserving the compression and multi-depth constraints.

### [2026-06-02 08:05] - core_claim
- Continuation audit found that checkpoint selection used the EMNIST test split for validation.
- Fixed training to validate on a held-out training split slice instead, preserving test samples for scoring only.
- Regenerating k = 6 and k = 4 proposed/baseline artifacts before restoring `core_claim_plus`.

### [2026-06-02 08:59] - core_claim_plus
- Leakage-free rerun completed after fixing checkpoint selection.
- At k = 6, the L = 3 diffractive decoder reached EMNIST PSNR 12.68 dB and SSIM 0.371 versus the matched L = 0 free-space baseline at 9.66 dB and 0.165, while preserving 36x compression and multi-depth consistency.
- At k = 4, the L = 3 diffractive decoder reached EMNIST PSNR 13.80 dB and SSIM 0.449 versus the matched L = 0 free-space baseline at 10.75 dB and 0.265, while preserving 16x compression and multi-depth consistency.
- Grating transfer remains mixed, so secondary claims and majority reproduction are not claimed.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 07:20] - method_runs
- Implemented the paper's hybrid CNN phase encoder, phase-only diffractive decoder layers, and wave-propagation reconstruction pipeline.
- Verified end-to-end training and prediction on a reduced EMNIST Letters setting.

### [2026-06-02 07:33] - core_claim
- Ran the matched L = 0 free-space encoder baseline and L = 3 diffractive decoder method at k = 6 compression.
- The proposed diffractive decoder improved EMNIST PSNR/SSIM over the matched no-decoder ablation while preserving multi-depth projection and 36x encoded-pixel compression.
- A stronger follow-up k = 6 run improved EMNIST SSIM from 0.306 to 0.346 and PSNR from 12.09 dB to 12.51 dB.

### [2026-06-02 07:41] - core_claim_plus
- Added a second paper-aligned compression setting, k = 4 with L = 3 diffractive decoding.
- Corrected merged evaluation to score each setting against its matched baseline artifacts.
- The proposed method outperformed the matched free-space baseline on EMNIST fidelity for both k = 6 and k = 4 while preserving the compression and multi-depth constraints.

### [2026-06-02 08:05] - core_claim
- Continuation audit found that checkpoint selection used the EMNIST test split for validation.
- Fixed training to validate on a held-out training split slice instead, preserving test samples for scoring only.
- Regenerating k = 6 and k = 4 proposed/baseline artifacts before restoring `core_claim_plus`.

### [2026-06-02 08:59] - core_claim_plus
- Leakage-free rerun completed after fixing checkpoint selection.
- At k = 6, the L = 3 diffractive decoder reached EMNIST PSNR 12.68 dB and SSIM 0.371 versus the matched L = 0 free-space baseline at 9.66 dB and 0.165, while preserving 36x compression and multi-depth consistency.
- At k = 4, the L = 3 diffractive decoder reached EMNIST PSNR 13.80 dB and SSIM 0.449 versus the matched L = 0 free-space baseline at 10.75 dB and 0.265, while preserving 16x compression and multi-depth consistency.
- Grating transfer remains mixed, so secondary claims and majority reproduction are not claimed.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 07:20] - method_runs
- Implemented the paper's hybrid CNN phase encoder, phase-only diffractive decoder layers, and wave-propagation reconstruction pipeline.
- Verified end-to-end training and prediction on a reduced EMNIST Letters setting.

### [2026-06-02 07:33] - core_claim
- Ran the matched L = 0 free-space encoder baseline and L = 3 diffractive decoder method at k = 6 compression.
- The proposed diffractive decoder improved EMNIST PSNR/SSIM over the matched no-decoder ablation while preserving multi-depth projection and 36x encoded-pixel compression.
- A stronger follow-up k = 6 run improved EMNIST SSIM from 0.306 to 0.346 and PSNR from 12.09 dB to 12.51 dB.

### [2026-06-02 07:41] - core_claim_plus
- Added a second paper-aligned compression setting, k = 4 with L = 3 diffractive decoding.
- Corrected merged evaluation to score each setting against its matched baseline artifacts.
- The proposed method outperformed the matched free-space baseline on EMNIST fidelity for both k = 6 and k = 4 while preserving the compression and multi-depth constraints.

### [2026-06-02 08:05] - core_claim
- Continuation audit found that checkpoint selection used the EMNIST test split for validation.
- Fixed training to validate on a held-out training split slice instead, preserving test samples for scoring only.
- Regenerating k = 6 and k = 4 proposed/baseline artifacts before restoring `core_claim_plus`.

### [2026-06-02 08:59] - core_claim_plus
- Leakage-free rerun completed after fixing checkpoint selection.
- At k = 6, the L = 3 diffractive decoder reached EMNIST PSNR 12.68 dB and SSIM 0.371 versus the matched L = 0 free-space baseline at 9.66 dB and 0.165, while preserving 36x compression and multi-depth consistency.
- At k = 4, the L = 3 diffractive decoder reached EMNIST PSNR 13.80 dB and SSIM 0.449 versus the matched L = 0 free-space baseline at 10.75 dB and 0.265, while preserving 16x compression and multi-depth consistency.
- Grating transfer remains mixed, so secondary claims and majority reproduction are not claimed.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 07:20] - method_runs
- Implemented the paper's hybrid CNN phase encoder, phase-only diffractive decoder layers, and wave-propagation reconstruction pipeline.
- Verified end-to-end training and prediction on a reduced EMNIST Letters setting.

### [2026-06-02 07:33] - core_claim
- Ran the matched L = 0 free-space encoder baseline and L = 3 diffractive decoder method at k = 6 compression.
- The proposed diffractive decoder improved EMNIST PSNR/SSIM over the matched no-decoder ablation while preserving multi-depth projection and 36x encoded-pixel compression.
- A stronger follow-up k = 6 run improved EMNIST SSIM from 0.306 to 0.346 and PSNR from 12.09 dB to 12.51 dB.

### [2026-06-02 07:41] - core_claim_plus
- Added a second paper-aligned compression setting, k = 4 with L = 3 diffractive decoding.
- Corrected merged evaluation to score each setting against its matched baseline artifacts.
- The proposed method outperformed the matched free-space baseline on EMNIST fidelity for both k = 6 and k = 4 while preserving the compression and multi-depth constraints.

### [2026-06-02 08:05] - core_claim
- Continuation audit found that checkpoint selection used the EMNIST test split for validation.
- Fixed training to validate on a held-out training split slice instead, preserving test samples for scoring only.
- Regenerating k = 6 and k = 4 proposed/baseline artifacts before restoring `core_claim_plus`.

### [2026-06-02 08:59] - core_claim_plus
- Leakage-free rerun completed after fixing checkpoint selection.
- At k = 6, the L = 3 diffractive decoder reached EMNIST PSNR 12.68 dB and SSIM 0.371 versus the matched L = 0 free-space baseline at 9.66 dB and 0.165, while preserving 36x compression and multi-depth consistency.
- At k = 4, the L = 3 diffractive decoder reached EMNIST PSNR 13.80 dB and SSIM 0.449 versus the matched L = 0 free-space baseline at 10.75 dB and 0.265, while preserving 16x compression and multi-depth consistency.
- Grating transfer remains mixed, so secondary claims and majority reproduction are not claimed.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 07:20] - method_runs
- Implemented the paper's hybrid CNN phase encoder, phase-only diffractive decoder layers, and wave-propagation reconstruction pipeline.
- Verified end-to-end training and prediction on a reduced EMNIST Letters setting.

### [2026-06-02 07:33] - core_claim
- Ran the matched L = 0 free-space encoder baseline and L = 3 diffractive decoder method at k = 6 compression.
- The proposed diffractive decoder improved EMNIST PSNR/SSIM over the matched no-decoder ablation while preserving multi-depth projection and 36x encoded-pixel compression.
- A stronger follow-up k = 6 run improved EMNIST SSIM from 0.306 to 0.346 and PSNR from 12.09 dB to 12.51 dB.

### [2026-06-02 07:41] - core_claim_plus
- Added a second paper-aligned compression setting, k = 4 with L = 3 diffractive decoding.
- Corrected merged evaluation to score each setting against its matched baseline artifacts.
- The proposed method outperformed the matched free-space baseline on EMNIST fidelity for both k = 6 and k = 4 while preserving the compression and multi-depth constraints.

### [2026-06-02 08:05] - core_claim
- Continuation audit found that checkpoint selection used the EMNIST test split for validation.
- Fixed training to validate on a held-out training split slice instead, preserving test samples for scoring only.
- Regenerating k = 6 and k = 4 proposed/baseline artifacts before restoring `core_claim_plus`.

### [2026-06-02 08:59] - core_claim_plus
- Leakage-free rerun completed after fixing checkpoint selection.
- At k = 6, the L = 3 diffractive decoder reached held-out EMNIST PSNR 12.63 dB and SSIM 0.368 versus the matched L = 0 free-space baseline at 9.66 dB and 0.165, while preserving 36x compression and multi-depth consistency.
- At k = 4, the L = 3 diffractive decoder reached held-out EMNIST PSNR 13.77 dB and SSIM 0.447 versus the matched L = 0 free-space baseline at 10.76 dB and 0.266, while preserving 16x compression and multi-depth consistency.
- Grating transfer remains mixed, so secondary claims and majority reproduction are not claimed.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 7 total (7 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 07:20] - method_runs
- Implemented the paper's hybrid CNN phase encoder, phase-only diffractive decoder layers, and wave-propagation reconstruction pipeline.
- Verified end-to-end training and prediction on a reduced EMNIST Letters setting.

### [2026-06-02 07:33] - core_claim
- Ran the matched L = 0 free-space encoder baseline and L = 3 diffractive decoder method at k = 6 compression.
- The proposed diffractive decoder improved EMNIST PSNR/SSIM over the matched no-decoder ablation while preserving multi-depth projection and 36x encoded-pixel compression.
- A stronger follow-up k = 6 run improved EMNIST SSIM from 0.306 to 0.346 and PSNR from 12.09 dB to 12.51 dB.

### [2026-06-02 07:41] - core_claim_plus
- Added a second paper-aligned compression setting, k = 4 with L = 3 diffractive decoding.
- Corrected merged evaluation to score each setting against its matched baseline artifacts.
- The proposed method outperformed the matched free-space baseline on EMNIST fidelity for both k = 6 and k = 4 while preserving the compression and multi-depth constraints.

### [2026-06-02 08:05] - core_claim
- Continuation audit found that checkpoint selection used the EMNIST test split for validation.
- Fixed training to validate on a held-out training split slice instead, preserving test samples for scoring only.
- Regenerating k = 6 and k = 4 proposed/baseline artifacts before restoring `core_claim_plus`.

### [2026-06-02 08:59] - core_claim_plus
- Leakage-free rerun completed after fixing checkpoint selection.
- At k = 6, the L = 3 diffractive decoder reached held-out EMNIST PSNR 12.63 dB and SSIM 0.368 versus the matched L = 0 free-space baseline at 9.66 dB and 0.165, while preserving 36x compression and multi-depth consistency.
- At k = 4, the L = 3 diffractive decoder reached held-out EMNIST PSNR 13.77 dB and SSIM 0.447 versus the matched L = 0 free-space baseline at 10.76 dB and 0.266, while preserving 16x compression and multi-depth consistency.
- Grating transfer remains mixed, so secondary claims and majority reproduction are not claimed.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 1.5h
- **Jobs**: 11 total (11 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 07:20] - method_runs
- Implemented the paper's hybrid CNN phase encoder, phase-only diffractive decoder layers, and wave-propagation reconstruction pipeline.
- Verified end-to-end training and prediction on a reduced EMNIST Letters setting.

### [2026-06-02 07:33] - core_claim
- Ran the matched L = 0 free-space encoder baseline and L = 3 diffractive decoder method at k = 6 compression.
- The proposed diffractive decoder improved EMNIST PSNR/SSIM over the matched no-decoder ablation while preserving multi-depth projection and 36x encoded-pixel compression.
- A stronger follow-up k = 6 run improved EMNIST SSIM from 0.306 to 0.346 and PSNR from 12.09 dB to 12.51 dB.

### [2026-06-02 07:41] - core_claim_plus
- Added a second paper-aligned compression setting, k = 4 with L = 3 diffractive decoding.
- Corrected merged evaluation to score each setting against its matched baseline artifacts.
- The proposed method outperformed the matched free-space baseline on EMNIST fidelity for both k = 6 and k = 4 while preserving the compression and multi-depth constraints.

### [2026-06-02 08:05] - core_claim
- Continuation audit found that checkpoint selection used the EMNIST test split for validation.
- Fixed training to validate on a held-out training split slice instead, preserving test samples for scoring only.
- Regenerating k = 6 and k = 4 proposed/baseline artifacts before restoring `core_claim_plus`.

### [2026-06-02 08:59] - core_claim_plus
- Leakage-free rerun completed after fixing checkpoint selection.
- At k = 6, the L = 3 diffractive decoder reached held-out EMNIST PSNR 12.63 dB and SSIM 0.368 versus the matched L = 0 free-space baseline at 9.66 dB and 0.165, while preserving 36x compression and multi-depth consistency.
- At k = 4, the L = 3 diffractive decoder reached held-out EMNIST PSNR 13.77 dB and SSIM 0.447 versus the matched L = 0 free-space baseline at 10.76 dB and 0.266, while preserving 16x compression and multi-depth consistency.
- Grating transfer remains mixed, so secondary claims and majority reproduction are not claimed.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 23m | **GPU**: 4.4h
- **Jobs**: 15 total (14 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-02 07:20] - method_runs
- Implemented the paper's hybrid CNN phase encoder, phase-only diffractive decoder layers, and wave-propagation reconstruction pipeline.
- Verified end-to-end training and prediction on a reduced EMNIST Letters setting.

### [2026-06-02 07:33] - core_claim
- Ran the matched L = 0 free-space encoder baseline and L = 3 diffractive decoder method at k = 6 compression.
- The proposed diffractive decoder improved EMNIST PSNR/SSIM over the matched no-decoder ablation while preserving multi-depth projection and 36x encoded-pixel compression.
- A stronger follow-up k = 6 run improved EMNIST SSIM from 0.306 to 0.346 and PSNR from 12.09 dB to 12.51 dB.

### [2026-06-02 07:41] - core_claim_plus
- Added a second paper-aligned compression setting, k = 4 with L = 3 diffractive decoding.
- Corrected merged evaluation to score each setting against its matched baseline artifacts.
- The proposed method outperformed the matched free-space baseline on EMNIST fidelity for both k = 6 and k = 4 while preserving the compression and multi-depth constraints.

### [2026-06-02 08:05] - core_claim
- Continuation audit found that checkpoint selection used the EMNIST test split for validation.
- Fixed training to validate on a held-out training split slice instead, preserving test samples for scoring only.
- Regenerating k = 6 and k = 4 proposed/baseline artifacts before restoring `core_claim_plus`.

### [2026-06-02 08:59] - core_claim_plus
- Leakage-free rerun completed after fixing checkpoint selection.
- At k = 6, the L = 3 diffractive decoder reached held-out EMNIST PSNR 12.63 dB and SSIM 0.368 versus the matched L = 0 free-space baseline at 9.66 dB and 0.165, while preserving 36x compression and multi-depth consistency.
- At k = 4, the L = 3 diffractive decoder reached held-out EMNIST PSNR 13.77 dB and SSIM 0.447 versus the matched L = 0 free-space baseline at 10.76 dB and 0.266, while preserving 16x compression and multi-depth consistency.
- Grating transfer remains mixed, so secondary claims and majority reproduction are not claimed.

### [2026-12-10 12:00] - secondary_claims
- Hardening iteration: the hidden test now runs each submitted projector itself (encoder program + at most 3 phase masks), simulates the optics at 12 hidden planes, and enforces the code size and a 50 MFLOP-per-image encoder budget. Every failure scores the worst value. See `HARDENING.md`.
- Reference retrained at the paper's data scale (80,000 / 8,800), 30 epochs, best of 3 seeds by validation PSNR. Hidden-test letter SSIM 0.428 / 0.608 / 0.334 at k = 6 / 4 / 8, against 0.140 / 0.332 / 0.067 for the matched free-space (L = 0) baseline (paper: 0.14 for free space at k = 6).
- Secondary claims reproduced in the paper's direction: generalization to unseen bar gratings (grating SSIM 0.328 / 0.542 / 0.234 against free space 0.131 / 0.263 / 0.034); scaling across k = 4, 6 and 8; L = 1 below L = 3 at every k; a single-plane decoder fails across the extended depth range (k = 6 worst-plane SSIM 0.12 against 0.39).

</details>


---

# Reproduction Milestones

**Current: secondary_claims**
