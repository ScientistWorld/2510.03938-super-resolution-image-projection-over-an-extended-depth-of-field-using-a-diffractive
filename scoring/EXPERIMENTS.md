# Experiment Overview

## emnist_edof_psr_scaled
This experiment tests whether a display system can reconstruct high-resolution
target images from a compressed representation at multiple output depths. It
compares against a matched compressed baseline, checks that the same evaluation
does not reward methods that ignore the compression or depth requirements, and
includes a small out-of-distribution pattern test.

## emnist_edof_psr_k4_scaled
This experiment repeats the same evaluation at a second compression setting. It
gives future agents an additional axis to improve on and tests whether the
observed core effect is not limited to a single encoded input size.
