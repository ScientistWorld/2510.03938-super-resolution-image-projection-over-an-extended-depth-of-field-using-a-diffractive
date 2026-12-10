# Paper's Method

The paper proposes a hybrid digital-optical projection system. A CNN encoder
maps each 24 x 24 grayscale target into a compact phase-only array of size
24/k x 24/k. The encoded phase modulates a coherent input field, which is then
decoded by learned passive diffractive phase layers. The output is obtained by
propagating the complex field to planes over an extended depth range and
measuring intensity.

This reproduction (`method/`) implements the same computational steps at the
paper's own settings:

- the paper's encoder: three convolution + instance-normalization + PReLU
  blocks with max pooling down to a 3 x 3 x 128 feature map, a fully
  connected layer and a sigmoid scaled to a [0, 2 pi) phase;
- L = 3 phase-only diffractive layers of 200 x 200 features (0.667 wavelength),
  phase pi tanh(o) initialised to zero, at the paper's distances (13, 66 and
  200 wavelengths) on the paper's 400 x 400 zero-padded grid;
- angular-spectrum propagation between modulator, layers and output planes;
- joint AdamW training of encoder and layers on 80,000 EMNIST Letters training
  images (8,800 held out for validation, checkpoint chosen by validation
  PSNR), with five random output planes per step drawn from five strata of the
  continuous 267-wavelength depth range (z3 = 200-467 wavelengths);
- loss: per-plane MSE + 0.5 MSE of the depth-averaged image + 0.01 variance
  across planes (the paper's loss is in its unavailable supplementary);
- 30 epochs, batch 64, learning rate 2e-3, for k = 6, 4 and 8.

The free-space baseline (`baseline/free_space.py`) is the same encoder and
training with no diffractive layer (L = 0), as in the paper.

## Key Contribution

The core contribution is a jointly optimized electronic encoder and passive
diffractive optical decoder that reconstructs super-resolved images over an
extended depth of field from a compressed phase pattern.

## Main Claims

The primary claim is improved multi-depth reconstruction fidelity compared with
an equivalent free-space/no-decoder system while preserving the compressed input
representation. Secondary claims include external generalization to unseen
grating patterns (the basis of the paper's ~16-fold space-bandwidth-product
claim at k = 8), fewer layers (L = 1) giving a worse resolution/depth
trade-off, and a decoder trained for one depth not holding over the range.
