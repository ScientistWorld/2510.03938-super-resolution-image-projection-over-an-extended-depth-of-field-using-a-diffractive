# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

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
