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
