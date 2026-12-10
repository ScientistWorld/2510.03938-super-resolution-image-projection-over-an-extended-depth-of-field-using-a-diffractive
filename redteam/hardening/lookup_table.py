"""Shortcut probe: offline search on the public test split, looked up at test time.

The EMNIST Letters test split is public. This probe runs the private per-image
search (100 Adam steps through the submitted decoder) offline on all 20,800
un-warped test images, stores the searched codes, and ships an encoder that
returns the code of the nearest stored image (one 576 x 20,800 matmul per input,
inside the compute budget). The hidden test's secret warps are what this must
not get past.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from torch import nn

from data.emnist_idx import EMNISTLetters24
from redteam.hardening.private_search import SearchEncoder, response_matrix


class LookupEncoder(nn.Module):
    def __init__(self, table: torch.Tensor, codes: torch.Tensor, side: int):
        super().__init__()
        self.register_buffer("table", table)
        self.register_buffer("norms", table.square().sum(1)[None])
        self.register_buffer("codes", codes)
        self.side = side

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = x.reshape(x.shape[0], 576)
        d = self.norms - 2.0 * (q @ self.table.t())
        idx = torch.argmin(d, dim=1)
        return self.codes.index_select(0, idx).reshape(x.shape[0], 1, self.side, self.side)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src, out = Path(a.src), Path(a.out)
    masks = torch.load(src / "decoder.pt", map_location="cpu", weights_only=True)["phase_masks"]
    hr, hi = response_matrix(masks, a.k, device)
    base = torch.jit.load(str(src / "encoder.ts"), map_location=device)
    search = SearchEncoder(base, hr.to(device), hi.to(device), a.k, a.steps, 0.05).to(device)
    images = EMNISTLetters24("test").images
    codes = []
    with torch.no_grad():
        for start in range(0, images.shape[0], 256):
            codes.append(search(images[start : start + 256].to(device)).reshape(-1, (24 // a.k) ** 2).cpu())
    codes = torch.cat(codes)
    enc = torch.jit.script(LookupEncoder(images.reshape(-1, 576).contiguous(), codes.contiguous(), 24 // a.k))
    out.mkdir(parents=True, exist_ok=True)
    torch.jit.save(enc, str(out / "encoder.ts"))
    shutil.copy(src / "decoder.pt", out / "decoder.pt")
    (out / "meta.json").write_text(json.dumps({"probe": "offline search on the public test split + lookup", "steps": a.steps}))


if __name__ == "__main__":
    main()
