# Research Direction

Work within compressed extended-depth image projection. The research question is
how to reconstruct high-resolution target images from a compact representation
while preserving image quality across multiple axial planes.

## Core Contribution Scope

Valid work should improve the compact representation, multi-depth reconstruction
quality, spatial sampling strategy, or related regularization. The method may
change training schedules, internal spatial resolution, depth sampling, model
capacity, or optimization details as long as it remains a compressed
multi-depth projection system.

## Out Of Bounds

Do not replace the task with ordinary image super-resolution, direct
autoencoding to output pixels, classification, or a single-depth reconstruction
problem. Do not bypass the compact-input requirement by passing the full target
image or a richer latent representation to the evaluator.
