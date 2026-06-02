# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim_plus`, and that
milestone is justified. The implementation is a scaled version of the paper's
actual computation, the saved artifacts show the reconstructed method beating a
matched compressed baseline on held-out EMNIST at both k = 6 and k = 4, and the
scores include compression and multi-depth constraint metrics.

`python validate.py --compare` passes. The method-agnostic evaluation and data
code do not import from `method/`; the evaluator reads saved artifacts rather
than regenerating method outputs; train/test score files have matching method
keys and comparable metric ranges; and the verified EMNIST download URL returns
HTTP 200 with the expected zip file.

## Issues Found

- Minor: Generated CUDA cache files, job logs, and trajectory logs were tracked
  in git even though they are machine-specific artifacts.
- Minor: Top-level `eval/metrics.py` only handled fixed proposed/baseline
  output directories, while future gym users may produce arbitrary run
  directories under `outputs/`.
- Minor: The login-node Python environment does not have `torch`, so
  `scripts/evaluate.sh` cannot be executed directly outside the configured
  container. The container setup script installs `torch`, and the current scores
  were produced by completed jobs.

## Fixes Applied

- Added `.nv/` to `.gitignore` and removed `.nv/`, `jobs/`, and `trajectory/`
  generated files from version control.
- Updated `eval/metrics.py` to discover arbitrary output directories under
  `outputs/`, infer experiment names from metadata/path names, and allow an
  explicit `--method-name` for single-run evaluation, while preserving the
  existing proposed/baseline interface.
- Re-ran `python validate.py --compare` and syntax-checked the edited Python
  files with `ast.parse`.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use
the existing method, baselines, artifacts, and split evaluators. From-scratch
agents can use the method-agnostic problem/evaluation documents, data loader,
and artifact format without seeing the paper's implementation.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled EMNIST benchmark with mixed grating generalization, so
  secondary claims are not reproduced.
