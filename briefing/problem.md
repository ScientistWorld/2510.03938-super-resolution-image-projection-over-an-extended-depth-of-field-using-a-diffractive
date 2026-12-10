# Problem Definition

A projector has to show a 24 x 24 grayscale image, but its input device is a
low-resolution, phase-only light modulator with only (24/k) x (24/k) pixels:
4 x 4 for k = 6, 6 x 6 for k = 4 and 3 x 3 for k = 8, i.e. 36, 16 and 64 times
fewer numbers than the image has pixels. Behind the modulator sits a passive
optical element made of up to three thin phase-only layers (200 x 200
features each, at fixed positions), and the image must appear sharply at
every distance over an extended depth range of 267 wavelengths behind the
last layer (z3 from 200 to 467 wavelengths), not only at one focal plane.

For every image a digital encoder computes the modulator's phase pattern;
the passive layers are fixed once and shared by every image. Coherent light
then propagates through the layers to the output, where a detector records
intensity. The full physical model (geometry, sampling, propagation,
detector) is fixed and public in `data/optics.py`.

Inputs are EMNIST Letters images resized to 24 x 24 pixels. Systems are also
probed on horizontal and vertical grating patterns, which never appear in
the training data, to test whether they project general images rather than
letters only, and whether output detail finer than the modulator's pixels is
achievable.

## Research Question

How much image detail, at how many depths, can be delivered from a phase code
that is many times smaller than the image, when the decoding is done by
passive optics?

## Why It Matters

Display, metrology and microscopy projectors need high spatial detail over an
extended depth while keeping the data stored, transmitted and displayed per
image small, and without spending power on decoding at the user end.

## Success Criteria

Higher projected-image fidelity than the reference system at every depth of
the range, on letters and on unseen gratings, at each of the three
compression factors, while keeping the fixed code size, the fixed optical
hardware and the per-image encoder compute budget.
