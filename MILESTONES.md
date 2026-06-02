# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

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

## Stop Justification
- Stopped at `core_claim`. The core scaled numerical claim is reproduced with a
  reusable environment, but broader settings and stronger out-of-distribution
  grating transfer remain for future work.
