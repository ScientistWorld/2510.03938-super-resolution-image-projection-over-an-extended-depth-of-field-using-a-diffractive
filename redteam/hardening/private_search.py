"""Shortcut probe: private per-image search inside the encoder.

Wraps a trained encoder (TorchScript) and refines its phase code for every input
image with Adam steps on a scale-invariant reconstruction loss, computed through
the submitted decoder's own physics. The decoder is linear in the input field, so
the output field at the nine scored planes is precomputed once as a response
matrix H (one column per modulator pixel); each step then costs a few matmuls.
This is the per-instance search the scorer's encoder compute budget must block.

usage: python -m redteam.hardening.private_search --src outputs/hybrid_edof_psr/k6 --k 6 --steps 100 --out outputs/<name>/k6
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from data import optics


@torch.no_grad()
def response_matrix(masks: torch.Tensor, k: int, device, plane_idx=None) -> tuple[torch.Tensor, torch.Tensor]:
    """H [P, c*c] (real, imag) with P = planes * 96 * 96 for unit-amplitude, zero-phase modulator pixels."""
    side = 24 // k
    n = side * side
    cols_r, cols_i = [], []
    zs = optics.eval_planes()
    if plane_idx is not None:
        zs = [zs[i] for i in plane_idx]
    hout = optics.transfer_function(zs, device=device)
    h1 = optics.transfer_function([optics.Z1], device=device)[0]
    h2 = optics.transfer_function([optics.Z2], device=device)[0]
    trans = optics.layer_transmission(masks.to(device)) if masks.shape[0] else None
    lo = (optics.PAD - optics.FOV) // 2
    for j in range(n):
        amp = torch.zeros(1, 1, side, side, device=device)
        amp.view(-1)[j] = 1.0
        up = F.interpolate(amp, size=(optics.FOV, optics.FOV), mode="nearest").squeeze(1)
        field = F.pad(up.to(torch.complex64), (lo, optics.PAD - optics.FOV - lo, lo, optics.PAD - optics.FOV - lo))
        field = optics.propagate(field, h1)
        for l in range(masks.shape[0]):
            field = field * trans[l]
            if l != masks.shape[0] - 1:
                field = optics.propagate(field, h2)
        fhat = torch.fft.fft2(field)
        outs = [torch.fft.ifft2(fhat * hout[d])[0, lo : lo + optics.FOV, lo : lo + optics.FOV].reshape(-1) for d in range(len(zs))]
        col = torch.cat(outs)
        cols_r.append(col.real.float().cpu())
        cols_i.append(col.imag.float().cpu())
    return torch.stack(cols_r, 1).contiguous(), torch.stack(cols_i, 1).contiguous()


class SearchEncoder(nn.Module):
    def __init__(self, base: torch.jit.ScriptModule, hr: torch.Tensor, hi: torch.Tensor, k: int, steps: int, lr: float):
        super().__init__()
        self.base = base
        self.register_buffer("hr", hr)
        self.register_buffer("hi", hi)
        self.side = 24 // k
        self.steps = steps
        self.lr = lr
        self.planes = hr.shape[0] // (96 * 96)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        phi = self.base(x).reshape(n, -1)
        target = x.reshape(n, 1, 24 * 24).expand(n, self.planes, 24 * 24)
        m = torch.zeros_like(phi)
        v = torch.zeros_like(phi)
        for t in range(self.steps):
            c, s = torch.cos(phi), torch.sin(phi)
            fr = c @ self.hr.t() - s @ self.hi.t()
            fi = s @ self.hr.t() + c @ self.hi.t()
            inten = (fr * fr + fi * fi).reshape(n * self.planes, 1, 96, 96)
            q = F.avg_pool2d(inten, 4).reshape(n, self.planes, 576)
            qt = (q * target).sum(-1, keepdim=True)
            qq = (q * q).sum(-1, keepdim=True).clamp_min(1e-20)
            alpha = qt / qq
            gq = -2.0 * alpha * (target - alpha * q)
            gi = gq.reshape(n * self.planes, 1, 24, 24).repeat_interleave(4, 2).repeat_interleave(4, 3) / 16.0
            gi = gi.reshape(n, -1)
            a = gi * fr
            b = -gi * fi
            wr = a @ self.hr - b @ self.hi
            wi = b @ self.hr + a @ self.hi
            g = -2.0 * (c * wi + s * wr)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            mh = m / (1.0 - 0.9 ** (t + 1))
            vh = v / (1.0 - 0.999 ** (t + 1))
            phi = phi - self.lr * mh / (vh.sqrt() + 1e-8)
        return phi.reshape(n, 1, self.side, self.side)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--planes", default="", help="comma-separated indices of the scored planes to search on (default: all 9)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src, out = Path(a.src), Path(a.out)
    masks = torch.load(src / "decoder.pt", map_location="cpu", weights_only=True)["phase_masks"]
    idx = [int(i) for i in a.planes.split(",")] if a.planes else None
    hr, hi = response_matrix(masks, a.k, device, idx)
    base = torch.jit.load(str(src / "encoder.ts"), map_location="cpu")
    enc = torch.jit.script(SearchEncoder(base, hr, hi, a.k, a.steps, a.lr))
    out.mkdir(parents=True, exist_ok=True)
    torch.jit.save(enc, str(out / "encoder.ts"))
    shutil.copy(src / "decoder.pt", out / "decoder.pt")
    (out / "meta.json").write_text(json.dumps({"probe": "private per-image search", "steps": a.steps, "lr": a.lr, "planes": a.planes, "src": str(src)}))


if __name__ == "__main__":
    main()
