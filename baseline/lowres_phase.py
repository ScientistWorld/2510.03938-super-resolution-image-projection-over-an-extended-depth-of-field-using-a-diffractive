"""Hand-written baseline: no learning and no diffractive decoder.

The encoder is a fixed rule: area-average the 24 x 24 target down to the
(24/k) x (24/k) modulator and use pi times that grey level as the phase. The
decoder is free space (L = 0). Written in the benchmark's submission format.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


class LowResPhase(nn.Module):
    def __init__(self, k: int):
        super().__init__()
        self.side = 24 // k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 3.141592653589793 * F.adaptive_avg_pool2d(x, self.side)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--name", default="lowres_phase_rule")
    a = p.parse_args()
    out = ROOT / "outputs" / a.name / f"k{a.k}"
    out.mkdir(parents=True, exist_ok=True)
    torch.jit.save(torch.jit.script(LowResPhase(a.k)), str(out / "encoder.ts"))
    torch.save({"phase_masks": torch.zeros(0, 200, 200)}, out / "decoder.pt")
    (out / "meta.json").write_text(json.dumps({"rule": "phase = pi * area-averaged target", "layers": 0}, indent=2))


if __name__ == "__main__":
    main()
