from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def fft_propagate(field: torch.Tensor, distance_lam: float, dx_lam: float) -> torch.Tensor:
    """Angular-spectrum propagation with distances measured in wavelengths."""
    if abs(distance_lam) < 1e-9:
        return field
    n = field.shape[-1]
    freq = torch.fft.fftfreq(n, d=dx_lam, device=field.device)
    fy, fx = torch.meshgrid(freq, freq, indexing="ij")
    root = (1.0 - fx.square() - fy.square()).to(torch.complex64).sqrt()
    transfer = torch.exp(1j * 2.0 * math.pi * distance_lam * root)
    return torch.fft.ifft2(torch.fft.fft2(field) * transfer)


class DigitalEncoder(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        if 24 % k:
            raise ValueError("k must divide 24")
        self.k = k
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.InstanceNorm2d(32),
            nn.PReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.InstanceNorm2d(64),
            nn.PReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.InstanceNorm2d(128),
            nn.PReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Linear(3 * 3 * 128, (24 // k) * (24 // k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        phase01 = torch.sigmoid(self.fc(self.net(x).flatten(1)))
        return phase01.reshape(x.shape[0], 1, 24 // self.k, 24 // self.k) * (2.0 * math.pi)


class DiffractiveProjector(nn.Module):
    def __init__(
        self,
        k: int = 6,
        layers: int = 1,
        grid: int = 96,
        padded_grid: int = 128,
        dx_lam: float = 0.667,
        z1_lam: float = 13.0,
        z2_lam: float = 66.0,
        z3_lam: tuple[float, ...] = (200.0, 233.0, 267.0),
    ):
        super().__init__()
        self.k = k
        self.layers = layers
        self.grid = grid
        self.padded_grid = padded_grid
        self.dx_lam = dx_lam
        self.z1_lam = z1_lam
        self.z2_lam = z2_lam
        self.z3_lam = tuple(float(z) for z in z3_lam)
        self.encoder = DigitalEncoder(k)
        if layers:
            self.layer_logits = nn.Parameter(torch.zeros(layers, padded_grid, padded_grid))
        else:
            self.register_parameter("layer_logits", None)

    def encoded_phase(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def _input_field(self, phase: torch.Tensor) -> torch.Tensor:
        phase_up = F.interpolate(phase, size=(self.grid, self.grid), mode="nearest").squeeze(1)
        up = torch.exp(1j * phase_up.to(torch.complex64))
        pad = (self.padded_grid - self.grid) // 2
        return F.pad(up, (pad, self.padded_grid - self.grid - pad, pad, self.padded_grid - self.grid - pad))

    def _crop_intensity(self, field: torch.Tensor) -> torch.Tensor:
        intensity = field.abs().square()
        pad = (self.padded_grid - self.grid) // 2
        crop = intensity[:, pad : pad + self.grid, pad : pad + self.grid]
        image = F.avg_pool2d(crop[:, None], kernel_size=self.grid // 24).squeeze(1)
        image = image / (image.amax(dim=(-2, -1), keepdim=True) + 1e-6)
        return image[:, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        field = self._input_field(self.encoded_phase(x))
        field = fft_propagate(field, self.z1_lam, self.dx_lam)
        for idx in range(self.layers):
            phase = math.pi * torch.tanh(self.layer_logits[idx])
            field = field * torch.exp(1j * phase.to(torch.complex64))
            if idx != self.layers - 1:
                field = fft_propagate(field, self.z2_lam, self.dx_lam)
        outputs = []
        for z in self.z3_lam:
            outputs.append(self._crop_intensity(fft_propagate(field, z, self.dx_lam)))
        return torch.stack(outputs, dim=1)


def make_model(k: int, layers: int, quick: bool = False, z3_count: int | None = None) -> DiffractiveProjector:
    grid = 48 if quick else 96
    padded = 64 if quick else 128
    z3 = (200.0, 233.0, 267.0) if z3_count is None else (200.0, 267.0)[:z3_count]
    return DiffractiveProjector(k=k, layers=layers, grid=grid, padded_grid=padded, z3_lam=z3)
