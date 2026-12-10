"""Hybrid digital-encoder / diffractive-decoder projector (paper 2510.03938).

The digital encoder is the paper's CNN (convolution + instance normalisation +
PReLU blocks with max pooling down to a 3 x 3 x 128 feature map, then a fully
connected layer with a sigmoid) that maps a 24 x 24 image to a
(24/k) x (24/k) phase pattern. The decoder is a stack of passive phase-only
diffractive layers; light is propagated with the angular-spectrum method of
`data/optics.py`, the benchmark's hardware specification.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from data import optics


class DigitalEncoder(nn.Module):
    def __init__(self, k: int, width: int = 1):
        super().__init__()
        if 24 % k:
            raise ValueError("k must divide 24")
        self.k = k
        self.side = 24 // k
        c1, c2, c3 = 32 * width, 64 * width, 128 * width
        self.net = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1),
            nn.InstanceNorm2d(c1),
            nn.PReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1),
            nn.InstanceNorm2d(c2),
            nn.PReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c3, 3, padding=1),
            nn.InstanceNorm2d(c3),
            nn.PReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Linear(3 * 3 * c3, self.side * self.side)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phase01 = torch.sigmoid(self.fc(self.net(x).flatten(1)))
        return phase01.reshape(x.shape[0], 1, self.side, self.side) * (2.0 * math.pi)


class HybridProjector(nn.Module):
    def __init__(self, k: int = 6, layers: int = 3, width: int = 1, pad: int = optics.PAD):
        super().__init__()
        if not 0 <= layers <= optics.MAX_LAYERS:
            raise ValueError(f"layers must be in [0, {optics.MAX_LAYERS}]")
        self.k = k
        self.layers = layers
        self.pad = pad
        self.encoder = DigitalEncoder(k, width)
        if layers:
            # Paper: phase coefficients initialised to zero; phase = pi * tanh(logit) spans (-pi, pi).
            self.layer_logits = nn.Parameter(torch.zeros(layers, optics.LAYER, optics.LAYER))
        else:
            self.register_parameter("layer_logits", None)
        self.register_buffer("h1", optics.transfer_function([optics.Z1], pad)[0], persistent=False)
        self.register_buffer("h2", optics.transfer_function([optics.Z2], pad)[0], persistent=False)

    def phase_masks(self) -> torch.Tensor:
        if self.layer_logits is None:
            return torch.zeros(0, optics.LAYER, optics.LAYER, device=self.h1.device)
        return math.pi * torch.tanh(self.layer_logits)

    def forward(self, x: torch.Tensor, zs) -> torch.Tensor:
        """x: [N, 1, 24, 24] targets; zs: output distances -> images [N, D, 24, 24]."""
        field = optics.input_field(self.encoder(x), self.k, self.pad)
        field = optics.propagate(field, self.h1)
        if self.layers:
            trans = optics.layer_transmission(self.phase_masks(), self.pad)
            for idx in range(self.layers):
                field = field * trans[idx]
                if idx != self.layers - 1:
                    field = optics.propagate(field, self.h2)
        h_out = optics.transfer_function(zs, self.pad, device=self.h1.device)
        return optics.detector_images(torch.fft.fft2(field), h_out, self.pad)


def sample_planes(count: int, generator: torch.Generator) -> list[float]:
    """Stratified random output distances covering [Z3_MIN, Z3_MAX] (one per stratum)."""
    width = (optics.Z3_MAX - optics.Z3_MIN) / count
    u = torch.rand(count, generator=generator, dtype=torch.float64)
    return [optics.Z3_MIN + (i + float(u[i])) * width for i in range(count)]
