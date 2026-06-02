# Research Direction

Work within compressed extended-depth image projection. The research question is
how to reconstruct high-resolution target images from a compact representation
while preserving image quality across multiple axial planes.

## Core Contribution Scope

Valid work should improve the compressed representation, propagation-aware
decoder, multi-depth training objective, optical sampling strategy, or related
regularization. The method may change training schedules, optical grid
resolution, depth sampling, diffractive layer count, encoder capacity, or
optimization details as long as it remains a compressed multi-depth projection
system.

## Out Of Bounds

Do not replace the task with ordinary image super-resolution, direct
autoencoding to output pixels, classification, or a single-depth reconstruction
problem. Do not bypass the compact-input requirement by passing the full target
image or a richer latent representation to the evaluator.
