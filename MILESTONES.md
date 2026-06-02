# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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
