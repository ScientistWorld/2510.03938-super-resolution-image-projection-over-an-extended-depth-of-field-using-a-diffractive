# Evaluation Targets

## Primary: emnist_edof_psr_scaled
Tests whether compressed image projection preserves target image structure over
multiple output depths.
- **Metrics**: `ssim` and `psnr_db` (higher is better)

## Constraint: emnist_edof_psr_scaled
Tests whether image quality is maintained across the evaluated depth range while
retaining the low-resolution encoded representation.
- **Metrics**: `depth_consistency` and `compression_ratio` (higher is better)

## Generalization: emnist_edof_psr_scaled
Tests whether the learned projection system transfers to simple non-letter
patterns outside the training distribution.
- **Metrics**: `grating_ssim` and `grating_psnr_db` (higher is better)
