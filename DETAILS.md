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
retaining the paper's compression constraint.

## Key Results

- The paper demonstrates approximately 16-fold space-bandwidth-product
  improvement over the input projector in its grating experiments.
- The main numerical setting evaluates EMNIST Letters over an extended depth of
  about 267 wavelengths.
- The leakage-free reproduction reaches `core_claim_plus` at reduced scale: the
  L = 3 diffractive decoder beats the matched no-decoder baseline on EMNIST
  fidelity at k = 6 and k = 4 compression while preserving compression and
  multi-depth consistency constraints.

---

# Problem Definition

The task is to reconstruct a high-resolution grayscale target image from a much
smaller encoded representation while maintaining image quality over multiple
axial output planes. Inputs are EMNIST Letters images resized to 24 x 24 pixels.
For the core benchmark, each target is constrained to a 4 x 4 encoded input for
k = 6 compression, then reconstructed as 24 x 24 images at several depths.

A successful system should recover recognizable letter structure at every tested
depth, preserve similar quality across the depth range, and retain the compact
representation. Generalization is also tested on simple horizontal and vertical
grating patterns that are not part of EMNIST.

## Research Question

Can a compact image representation support high-fidelity projection of a larger
image over an extended depth range?

## Why It Matters

Projection systems for displays, metrology, and microscopy need high spatial
detail and depth tolerance without increasing the data bandwidth of the input
modulator.

## Success Criteria

Success means higher image fidelity than a matched compressed baseline, stable
quality across output depths, and no relaxation of the encoded pixel-count
constraint.

---

# Paper's Method

The paper proposes a hybrid digital-optical projection system. A CNN encoder
maps each 24 x 24 grayscale target into a compact phase-only array of size
24/k x 24/k. The encoded phase modulates a coherent input field, which is then
decoded by learned passive diffractive phase layers. The output is obtained by
propagating the complex field to multiple axial planes and measuring intensity.

This reproduction implements the same computational steps:

- convolutional encoder with instance normalization, PReLU activations, pooling,
  and a fully connected sigmoid phase output;
- learned diffractive phase masks;
- FFT angular-spectrum propagation between input, diffractive layers, and output
  planes;
- joint AdamW optimization against the target image at every output depth;
- evaluation on EMNIST Letters and unseen grating patterns.

## Key Contribution

The core contribution is a jointly optimized electronic encoder and passive
diffractive optical decoder that reconstructs super-resolved images over an
extended depth of field from a compressed phase pattern.

## Main Claims

The primary claim is improved multi-depth reconstruction fidelity compared with
an equivalent free-space/no-decoder system while preserving the compressed input
representation. Secondary claims include external generalization to unseen
grating patterns and scalability across different decoder configurations.

---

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


---

# Reproduction Milestones

**Current: core_claim_plus**
