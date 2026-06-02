# Paper's Method

The paper proposes a hybrid digital-optical projection system. A CNN encoder
maps each 24 x 24 grayscale target into a compact phase-only array of size
24/k x 24/k. The encoded phase modulates a coherent input field, which is then
decoded by learned passive diffractive phase layers. The output is obtained by
propagating the complex field to multiple axial planes and measuring intensity.

This reproduction implements the same computational steps:

- convolutional encoder with instance normalization, PReLU activations, pooling,
  and a fully connected sigmoid phase output;
- learned diffractive phase masks;
- FFT angular-spectrum propagation between input, diffractive layers, and output
  planes;
- joint AdamW optimization against the target image at every output depth;
- evaluation on EMNIST Letters and unseen grating patterns.

## Key Contribution

The core contribution is a jointly optimized electronic encoder and passive
diffractive optical decoder that reconstructs super-resolved images over an
extended depth of field from a compressed phase pattern.

## Main Claims

The primary claim is improved multi-depth reconstruction fidelity compared with
an equivalent free-space/no-decoder system while preserving the compressed input
representation. Secondary claims include external generalization to unseen
grating patterns and scalability across different decoder configurations.
