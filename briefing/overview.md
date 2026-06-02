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
retaining the paper's compression constraint.

## Key Results

- The paper demonstrates approximately 16-fold space-bandwidth-product
  improvement over the input projector in its grating experiments.
- The main numerical setting evaluates EMNIST Letters over an extended depth of
  about 267 wavelengths.
- The leakage-free reproduction reaches `core_claim_plus` at reduced scale: the
  L = 3 diffractive decoder beats the matched no-decoder baseline on EMNIST
  fidelity at k = 6 and k = 4 compression while preserving compression and
  multi-depth consistency constraints.
