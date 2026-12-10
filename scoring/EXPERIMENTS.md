# Experiment Overview

All three experiments ask the same question at a different compression
factor: from a phase code many times smaller than the image, how well can a
fixed passive optical element project the image at every depth of a
267-wavelength range? Each is scored on held-out handwritten letters and on
grating probes that never appear in training; the code size, the optical
hardware and the per-image encoder compute are fixed by the scorer, and the
scorer computes the projected images itself from the submitted encoder and
phase masks.

## emnist_edof_psr_scaled (k = 6, weight 0.5)
The paper's main setting: a 4 x 4 code per 24 x 24 image (36-fold fewer
numbers). It establishes whether a method delivers letter fidelity across the
whole depth range (average and worst plane) and transfers to unseen periodic
patterns, compared with a matched system that has no optical decoding layers
and with a hand-written low-resolution rule.

## emnist_edof_psr_k4_scaled (k = 4, weight 0.25)
The mildest compression: a 6 x 6 code (16-fold). It checks that the effect is
not tied to one code size and gives room to improve where more information
reaches the optics.

## emnist_edof_psr_k8_scaled (k = 8, weight 0.25)
The strongest compression: a 3 x 3 code (64-fold), where the paper claims
gratings far finer than the modulator's pixels (a ~16-fold space-bandwidth
gain). It establishes how much detail survives when the code is smallest.
