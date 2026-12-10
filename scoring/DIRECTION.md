# Research Direction

Work within compressed extended-depth image projection through passive optics.
The research question is how to deliver a high-resolution image at every depth
of a 267-wavelength range from a phase code 16-64 times smaller than the
image, with a fixed, passive optical decoder.

## Core Contribution Scope

Valid work improves the system that the scorer simulates:

- the encoder (architecture, training, robustness) within the 50 MFLOP
  per-image budget;
- the passive phase layers (how they are designed or trained, how depth is
  covered, regularization, initialization);
- the joint training procedure (losses, depth sampling, schedules, data
  augmentation of the training letters, model capacity).

## Out Of Bounds

- Changing the hardware: code size, number or size of layers, distances,
  sampling, detector (the scorer fixes all of these).
- Moving encoder computation outside the scorer's count, or recognising test
  images instead of encoding them.
- Training on the EMNIST test split or on the grating probes.
