# Paper's Method
# Method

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

The first submitted experiment uses k = 6 and L = 1 on a reduced optical grid
and sample count to smoke-test the end-to-end method. The code supports larger
grids and additional layers for later runs.
How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
