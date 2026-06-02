# Evaluation Design Notes

## Checks performed
- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, and both split wrapper scripts side by side.
- Confirmed the split evaluators read saved method artifacts from `outputs/*/emnist.pt` and `outputs/*/gratings.pt`; they do not regenerate the paper method inline.
- Confirmed `scripts/evaluate_train.sh` calls `eval.train.evaluate` and writes `scoring/scores_train.json`; `scripts/evaluate_test.sh` calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Confirmed no hardcoded `METHOD_NAME` default exists in the split wrapper scripts or split evaluators.
- Confirmed no forbidden paper-agreement metric names are present in `scoring/reference.json`.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split wrapper scripts.

## Changes made
- Added `min_depth_ssim` and `grating_min_depth_ssim` to both train and test evaluators. These measure the worst evaluated depth rather than only an average across depths, making it harder to game the score by optimizing one focal plane.
- Added `output_invalid_fraction` to both train and test evaluators. This penalizes non-finite or out-of-range raw prediction values before the normal clamped fidelity metrics are computed.
- Sanitized prediction tensors with `torch.nan_to_num(...).clamp(0, 1)` for fidelity metrics so invalid numeric outputs are scored deterministically instead of silently propagating NaNs.
- Changed split evaluator `compression_ratio` scoring to derive from the fixed experiment (`36.0` for k=6, `16.0` for k=4) rather than trusting method metadata for extra compression credit.
- Updated `scoring/reference.json` to include descriptions on every metric entry and to register the new anti-shortcut metrics with nonzero coefficients.
- Reduced the relative weight of `depth_consistency` and `compression_ratio` because both can be weakly informative if used alone; reconstruction fidelity, worst-depth fidelity, OOD grating fidelity, and validity now carry more of the discriminating signal.

## Runtime concerns for the next iteration
- I did not run the Python evaluators or compute scores in this design-only pass. The runner should verify that the existing saved tensors have the expected `[sample, depth, height, width]` prediction shape and `[sample, height, width]` target shape for the new worst-depth SSIM calculation.
- The split is still an even/odd slice over the saved prediction tensors. This is calibrated and lightweight, but if tensor ordering is class-clustered or otherwise structured, the runner should inspect train/test score gaps for accidental difficulty imbalance.
- `output_invalid_fraction` should normally be zero for valid methods. If it saturates at zero for all serious methods, it still serves as a guardrail against invalid-output shortcuts rather than as a high-variance ranking metric.
- `compression_ratio` is now a fixed constraint marker for the experiment setting, not a method-discriminating metric. Future improvements to the artifact interface could expose actual encoded representation size, which would make compression scoring harder to game.
