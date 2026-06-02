# Problem Definition

The task is to reconstruct a high-resolution grayscale target image from a much
smaller encoded representation while maintaining image quality over multiple
axial output planes. Inputs are EMNIST Letters images resized to 24 x 24 pixels.
For the core benchmark, each target is constrained to a 4 x 4 encoded input for
k = 6 compression, then reconstructed as 24 x 24 intensity images at several
depths.

A successful system should recover recognizable letter structure at every tested
depth, preserve similar quality across the depth range, and retain the compact
representation. Generalization is also tested on simple horizontal and vertical
grating patterns that are not part of EMNIST.

## Research Question

Can a compact image representation support high-fidelity projection of a larger
image over an extended depth range?

## Why It Matters

Projection systems for displays, metrology, and microscopy need high spatial
detail and depth tolerance without increasing the data bandwidth of the input
modulator.

## Success Criteria

Success means higher image fidelity than a matched compressed free-space
baseline, stable quality across output depths, and no relaxation of the encoded
pixel-count constraint.
