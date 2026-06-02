# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim_plus`. The claimed
milestone is justified: the implemented method runs end-to-end, produces saved
artifacts, and improves the held-out EMNIST reconstruction metrics over the
matched compressed baseline for both k = 6 and k = 4 settings.

`python validate.py --compare` passed before and after the final edits. The
evaluation code reads saved artifacts, `eval/` and `data/` do not import from
`method/`, train/test score files have matching method keys, and the test split
is lightweight.

## Issues Found

- Minor: Some method-agnostic guidance files used implementation-flavored
  language such as free-space/no-decoder baselines and specific internal
  component names.
- Minor: `reference.json` did not explain that several reference values are
  approximate scaled-benchmark targets because the paper reports much of the
  quantitative fidelity evidence as plots and qualitative panels.
- Minor: `compression_ratio` was tracked but had zero scoring coefficient,
  which left a weak incentive against improving fidelity by increasing the
  encoded input size.
- Cosmetic: Generated `__pycache__` folders were present under source
  directories.

## Fixes Applied

- Rephrased `briefing/problem.md`, `briefing/evaluation.md`, and
  `scoring/EXPERIMENTS.md` to describe the task, metrics, and comparisons
  without leaking the paper's internal method.
- Rephrased `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and
  `scoring/DIRECTION.md` to keep the allowed research scope high-level and
  method-safe.
- Added notes to `scoring/reference.json` documenting the scaled/approximate
  nature of the reference values.
- Set `compression_ratio` to a nonzero positive coefficient and made
  `output_invalid_fraction` a tracked validity metric with zero ranking
  coefficient, avoiding relative-score instability around an expected value of
  zero.
- Removed generated `__pycache__` directories.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the existing method, baseline, artifacts, and split evaluators. From-scratch
agents can understand the compressed multi-depth reconstruction task from the
method-agnostic files, use the data loader, and produce compatible saved
artifacts for `scripts/evaluate.sh`.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled EMNIST benchmark with mixed grating generalization, so
  secondary claims are not reproduced.
