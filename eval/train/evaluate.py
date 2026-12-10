"""Visible (train-slice) scorer.

Run with no arguments (`bash scripts/evaluate_train.sh`): every folder under
`outputs/` is a method and is scored in every experiment; a method that is
missing an experiment, crashes, breaks the submission format or exceeds the
encoder compute budget gets the worst value of every metric.

The scorer builds its own inputs in memory: EMNIST Letters test-split images
(even indices, sampled and mildly warped with a public seed; the hidden test
uses other images, its own warps and its own grating probes) and bar-grating
probes shaped like the paper's (2-3 bars, random line width, length, position and
orientation). The inputs are also the targets. Images are measured at N_PLANES output planes spread over the whole
depth range; the hidden test measures at other planes in the same range.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import struct
import zipfile
from pathlib import Path

import torch
from torch.nn import functional as F

from eval.train import scorer as core

ROOT = Path(__file__).resolve().parents[2]
SLICE = "train"
DEFAULT_OUTPUT = ROOT / "scoring" / "scores_train.json"
ZIP_PATH = ROOT / "data" / "downloads" / "emnist-gzip.zip"
MEMBER = "gzip/emnist-letters-test-images-idx3-ubyte.gz"
MEMBER_SHA256 = "50f0e93d75b99b463e9760b8345866f22587fa2c2fba472730a5ba09c693412d"
SEED = 20251006
PARITY = 0
N_IMAGES = 1000
N_GRATINGS = 64
N_PLANES = 9


def load_emnist_test() -> torch.Tensor:
    with zipfile.ZipFile(ZIP_PATH) as zf:
        raw = zf.read(MEMBER)
    if hashlib.sha256(raw).hexdigest() != MEMBER_SHA256:
        raise RuntimeError(f"{ZIP_PATH}:{MEMBER} does not match the published EMNIST file")
    data = gzip.decompress(raw)
    magic, count, rows, cols = struct.unpack(">IIII", data[:16])
    if magic != 2051:
        raise RuntimeError("unexpected IDX header")
    imgs = torch.frombuffer(bytearray(data[16:]), dtype=torch.uint8).reshape(count, rows, cols)
    return imgs.transpose(1, 2).flip(1).float() / 255.0


def warp_resize(imgs28: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    n = imgs28.shape[0]
    ang = (torch.rand(n, generator=gen, dtype=torch.float64) * 2 - 1) * math.radians(10.0)
    scale = 0.9 + 0.2 * torch.rand(n, generator=gen, dtype=torch.float64)
    shift = (torch.rand(n, 2, generator=gen, dtype=torch.float64) * 2 - 1) * (1.5 * 2.0 / 28.0)
    c, s = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([c, -s, shift[:, 0]], 1), torch.stack([s, c, shift[:, 1]], 1)], 1).float()
    grid = F.affine_grid(theta, [n, 1, 28, 28], align_corners=False)
    warped = F.grid_sample(imgs28[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return F.interpolate(warped, size=(24, 24), mode="bicubic", align_corners=False).clamp(0, 1)


def make_gratings(n: int, gen: torch.Generator) -> torch.Tensor:
    """Bar-grating probes in the form of the paper's Fig. 3: 2 or 3 bright bars of equal line
    width and equal gaps (50% duty) on a dark field, horizontal or vertical. Line width 3-5
    output pixels (8-13.3 wavelengths; the paper uses 10.6), bar length 10-16 pixels, the
    pattern placed at a random position near the centre; anti-aliased by 8 x 8 supersampling."""
    ss = 8
    u = (torch.arange(24 * ss, dtype=torch.float64) + 0.5) / ss

    def rnd(lo: float, hi: float) -> float:
        return lo + (hi - lo) * float(torch.rand(1, generator=gen, dtype=torch.float64))

    out = []
    for _ in range(n):
        bars = 2 if float(torch.rand(1, generator=gen)) < 0.5 else 3
        width = rnd(3.0, min(5.0, 18.0 / (2 * bars - 1)))
        extent = (2 * bars - 1) * width
        length = rnd(10.0, 16.0)
        a0 = 12.0 - extent / 2 + rnd(-2.0, 2.0)
        b0 = 12.0 - length / 2 + rnd(-2.0, 2.0)
        across = torch.zeros_like(u)
        for j in range(bars):
            s = a0 + 2 * j * width
            across = torch.maximum(across, ((u >= s) & (u < s + width)).double())
        along = ((u >= b0) & (u < b0 + length)).double()
        img = (across[:, None] * along[None, :]).reshape(24, ss, 24, ss).mean(dim=(1, 3))
        out.append(img if float(torch.rand(1, generator=gen)) < 0.5 else img.t())
    return torch.stack(out).float()[:, None].contiguous()


def build_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(SEED)
    imgs = load_emnist_test()
    candidates = torch.arange(PARITY, imgs.shape[0], 2)
    chosen = candidates[torch.randperm(candidates.numel(), generator=gen)[:N_IMAGES]]
    return warp_resize(imgs[chosen], gen).contiguous(), make_gratings(N_GRATINGS, gen)


def discover(outputs_root: Path) -> list[tuple[str, Path]]:
    found, seen = [], set()
    if not outputs_root.is_dir():
        return found
    for d in sorted(p for p in outputs_root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        name = core.sanitize(d.name)
        base, i = name, 2
        while name in seen:
            name, i = f"{base}_{i}", i + 1
        seen.add(name)
        found.append((name, d))
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-root", default=str(ROOT / "outputs"))
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = ap.parse_args()
    out_path = Path(args.output)
    if out_path.exists():
        out_path.unlink()
    core.counter_self_check()
    inputs, gratings = build_inputs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = {
        "slice": SLICE,
        "experiments": {},
        "_protocol": {
            "emnist_inputs": int(inputs.shape[0]),
            "grating_probes": int(gratings.shape[0]),
            "output_planes_z3": core.planes(N_PLANES),
            "encoder_budget_mflops_per_image": core.ENCODER_BUDGET_FLOPS / 1e6,
            "failed_run_values": core.WORST,
        },
    }
    methods = discover(Path(args.outputs_root))
    for exp, k in core.EXPERIMENTS.items():
        exp_payload = {"slice": SLICE, "results": {}, "_diagnostics": {}}
        for name, run_root in methods:
            try:
                metrics, diag = core.evaluate_run(run_root / f"k{k}", k, inputs, gratings, core.planes(N_PLANES), device)
            except Exception as exc:  # any failure scores as the worst value of every metric
                metrics = dict(core.WORST)
                diag = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:600]}
            exp_payload["results"][name] = metrics
            exp_payload["_diagnostics"][name] = diag
            print(f"[{SLICE}] {exp} {name}: {json.dumps(metrics)} {diag.get('status')}", flush=True)
        payload["experiments"][exp] = exp_payload
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
