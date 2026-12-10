# Overview

- **Paper ID:** 2510.03938
- **Title:** Super-resolution image projection over an extended depth of field
  using a diffractive decoder
- **Domain:** Computational imaging / diffractive optics
- **TL;DR:** A CNN compresses target images into small phase patterns, and a
  passive diffractive decoder reconstructs higher-resolution images across an
  extended depth range.

## Short Summary

The paper introduces an extended-depth-of-field pixel-super-resolution image
projection system. A digital CNN compresses each target image into a small
phase-only pattern, and a passive diffractive optical decoder reconstructs a
higher-resolution intensity image over a range of propagation depths. The
reusable benchmark evaluates whether a method can reconstruct 24 x 24 EMNIST
Letters from compressed inputs while preserving quality across depth and
retaining the paper's compression constraint, at three compression factors
(k = 6, 4 and 8).

## Key Results

- The paper demonstrates approximately 16-fold space-bandwidth-product
  improvement over the input projector in its grating experiments.
- The main numerical setting evaluates EMNIST Letters over an extended depth of
  about 267 wavelengths.
- The reproduction trains at the paper's data scale (80,000 / 8,800 training /
  validation letters). On the hidden test it reaches letter SSIM 0.43 / 0.61 /
  0.33 at k = 6 / 4 / 8. The matched no-decoder (free-space) system reaches
  0.14 / 0.33 / 0.07; the paper reports 0.14 for free space at k = 6. Worst-plane
  SSIM is 0.39 / 0.54 / 0.32, and SSIM on unseen bar gratings is 0.33 / 0.54 /
  0.23 (free space 0.13 / 0.26 / 0.03).
- Removing parts of the paper's idea lowers the score in the paper's direction:
  one decoder layer is worse than three, and a decoder trained for a single
  plane fails at the ends of the depth range.
- The hidden test simulates every submitted projector itself, with a fixed
  encoder compute budget. `HARDENING.md` records the shortcuts that were closed
  and the headroom that remains.
