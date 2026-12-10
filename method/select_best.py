"""Keep the best of several training runs (restarts with different seeds) by validation PSNR,
and write it in the benchmark's submission format.

The paper selects its configuration by the average validation PSNR; the same criterion picks
among restarts here, so the stored projector does not depend on one lucky or unlucky seed.

usage: python -m method.select_best --output-dir outputs/<name>/k6 checkpoints/a.pt checkpoints/b.pt ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from method.export import export


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("checkpoints", nargs="+")
    a = p.parse_args()
    scored = []
    for c in a.checkpoints:
        ck = torch.load(c, map_location="cpu", weights_only=False)
        scored.append((float(ck["val_psnr"]), c, ck["args"].get("seed")))
    best = max(scored)
    export(best[1], a.output_dir)
    meta_path = Path(a.output_dir) / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["selection"] = {"criterion": "best validation PSNR among restarts",
                         "candidates": [{"checkpoint": c, "seed": s, "val_psnr": v} for v, c, s in scored],
                         "chosen": best[1]}
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"selected {best[1]} (seed {best[2]}, val PSNR {best[0]:.3f}) -> {a.output_dir}")


if __name__ == "__main__":
    main()
