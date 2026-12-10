"""Physical model of the compressed extended-depth projection benchmark.

This module is the public specification of the optical hardware that every
method in this benchmark is scored on. The scorers in `eval/train/` and
`eval/test/` carry their own copies of exactly this model; methods may import
this file to train against the same physics.

Hardware (all lengths in units of the illumination wavelength):

* Input: a phase-only, low-resolution modulator with (24/k) x (24/k) pixels
  covering a 96 x 96-sample field of view (64 wavelengths across). Every
  modulator pixel is a uniform square of 96/(24/k) samples; the field outside
  the field of view is zero.
* Decoder: 0 to `MAX_LAYERS` passive phase-only diffractive layers, each
  `LAYER` x `LAYER` features of size `DX`, centred on the optical axis.
  Light outside a layer's aperture is blocked. The input-to-first-layer gap is
  `Z1` and the layer spacing is `Z2`.
* Output: intensity at any axial distance z3 in [`Z3_MIN`, `Z3_MAX`] behind
  the last layer (behind the plane at `Z1` when there is no layer): the
  projection must hold over the whole continuous range. The detector
  integrates the central 96 x 96 samples over 4 x 4 blocks into a 24 x 24
  image, which is divided by its own maximum. The visible scorer measures at
  the `N_EVAL_PLANES` planes of `eval_planes()`; the held-out test measures at
  other planes spread over the same range.
* Propagation: angular-spectrum method on a `PAD` x `PAD` grid with sampling
  `DX` (evanescent components decay).
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

IMG = 24
FOV = 96
POOL = FOV // IMG
DX = 0.667
PAD = 400
LAYER = 200
MAX_LAYERS = 3
Z1 = 13.0
Z2 = 66.0
Z3_MIN = 200.0
Z3_MAX = 467.0
N_EVAL_PLANES = 9


def eval_planes() -> list[float]:
    """The output planes at which the visible scorer measures every method (both ends of the range included)."""
    step = (Z3_MAX - Z3_MIN) / (N_EVAL_PLANES - 1)
    return [Z3_MIN + i * step for i in range(N_EVAL_PLANES)]


def transfer_function(zs, n: int = PAD, dx: float = DX, device=None) -> torch.Tensor:
    """Angular-spectrum transfer functions, shape [len(zs), n, n], complex64."""
    z = torch.as_tensor(zs, dtype=torch.float64, device=device).reshape(-1, 1, 1)
    freq = torch.fft.fftfreq(n, d=dx, dtype=torch.float64, device=device)
    fy, fx = torch.meshgrid(freq, freq, indexing="ij")
    s = 1.0 - fx.square() - fy.square()
    kz_re = s.clamp_min(0.0).sqrt()
    kz_im = (-s).clamp_min(0.0).sqrt()
    amp = torch.exp(-2.0 * math.pi * z * kz_im)
    phase = 2.0 * math.pi * z * kz_re
    return torch.polar(amp, phase).to(torch.complex64)


def propagate(field: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    return torch.fft.ifft2(torch.fft.fft2(field) * h)


def input_field(code: torch.Tensor, k: int, pad: int = PAD) -> torch.Tensor:
    """Phase code [N, 1, 24/k, 24/k] (radians) -> complex field [N, pad, pad]."""
    c = IMG // k
    if code.dim() != 4 or tuple(code.shape[1:]) != (1, c, c):
        raise ValueError(f"phase code must have shape [N, 1, {c}, {c}], got {tuple(code.shape)}")
    up = F.interpolate(code.float(), size=(FOV, FOV), mode="nearest").squeeze(1)
    field = torch.polar(torch.ones_like(up), up)
    lo = (pad - FOV) // 2
    return F.pad(field, (lo, pad - FOV - lo, lo, pad - FOV - lo))


def layer_transmission(masks: torch.Tensor, pad: int = PAD) -> torch.Tensor:
    """Phase masks [L, LAYER, LAYER] (radians) -> transmissions [L, pad, pad]; zero outside the aperture."""
    if masks.dim() != 3 or tuple(masks.shape[1:]) != (LAYER, LAYER):
        raise ValueError(f"phase masks must have shape [L, {LAYER}, {LAYER}], got {tuple(masks.shape)}")
    t = torch.polar(torch.ones_like(masks.float()), masks.float())
    lo = (pad - LAYER) // 2
    return F.pad(t, (lo, pad - LAYER - lo, lo, pad - LAYER - lo))


def detector_images(fields_hat: torch.Tensor, h_out: torch.Tensor, pad: int = PAD) -> torch.Tensor:
    """FFT of the field behind the last layer [N, pad, pad] and output transfer
    functions [D, pad, pad] -> normalised 24 x 24 images [N, D, 24, 24]."""
    lo = (pad - FOV) // 2
    images = []
    for d in range(h_out.shape[0]):
        out = torch.fft.ifft2(fields_hat * h_out[d])[:, lo : lo + FOV, lo : lo + FOV]
        inten = out.real.square() + out.imag.square()
        img = F.avg_pool2d(inten[:, None], kernel_size=POOL).squeeze(1)
        images.append(img / img.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
    return torch.stack(images, dim=1)


def simulate(code: torch.Tensor, masks: torch.Tensor, k: int, zs=None, pad: int = PAD) -> torch.Tensor:
    """Full forward model: phase code + decoder phase masks -> images [N, D, 24, 24]."""
    device = code.device
    zs = eval_planes() if zs is None else zs
    field = input_field(code, k, pad)
    field = propagate(field, transfer_function([Z1], pad, device=device)[0])
    trans = layer_transmission(masks.to(device), pad) if masks.shape[0] else None
    for l in range(masks.shape[0]):
        field = field * trans[l]
        if l != masks.shape[0] - 1:
            field = propagate(field, transfer_function([Z2], pad, device=device)[0])
    return detector_images(torch.fft.fft2(field), transfer_function(zs, pad, device=device), pad)
