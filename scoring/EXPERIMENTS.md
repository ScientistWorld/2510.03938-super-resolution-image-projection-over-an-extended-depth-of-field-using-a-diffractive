# Experiment Overview

## emnist_edof_psr_scaled
This experiment tests the paper's central claim in a compact numerical setting:
whether a display system can reconstruct high-resolution target images from a
compressed representation at multiple output depths. It compares against a
compressed no-decoder condition, checks that the same evaluation does not reward
methods that ignore the compression or depth requirements, and includes a small
out-of-distribution pattern test.

## emnist_edof_psr_k4_scaled
This experiment repeats the same evaluation at a second compression setting from
the paper. It gives future agents an additional axis to improve on and tests
whether the observed core effect is not limited to a single encoded input size.
