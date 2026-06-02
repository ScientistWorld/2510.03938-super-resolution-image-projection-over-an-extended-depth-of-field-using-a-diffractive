# Overview
# Overview

This paper introduces an extended-depth-of-field pixel-super-resolution image
projection system. A digital CNN compresses each target image into a small
phase-only pattern, and a passive diffractive optical decoder reconstructs a
higher-resolution intensity image over a range of propagation depths.

The reusable benchmark evaluates whether a method can reconstruct 24 x 24 EMNIST
Letters from compressed phase inputs while preserving quality across depth and
retaining the paper's compression constraint.
- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->

---

# Problem Definition
# Problem Definition

The task is to project a high-resolution grayscale target image from a much
smaller phase-only representation while maintaining image quality over multiple
axial output planes. Inputs are EMNIST Letters images resized to 24 x 24 pixels.
For the core benchmark, each target must be represented by a 4 x 4 phase pattern
for k = 6 compression, then reconstructed as 24 x 24 intensity images at several
depths.

A successful system should recover recognizable letter structure at every tested
depth, preserve similar quality across the depth range, and retain the compact
phase representation. Generalization is also tested on simple horizontal and
vertical grating patterns that are not part of EMNIST.
What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->

---

# Paper's Method
# Method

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

The first submitted experiment uses k = 6 and L = 1 on a reduced optical grid
and sample count to smoke-test the end-to-end method. The code supports larger
grids and additional layers for later runs.
How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->

---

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


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
