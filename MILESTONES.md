# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped. First compute validation job is being submitted.
