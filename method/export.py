"""Write a trained projector in the benchmark's submission format.

outputs/<method_name>/k<k>/
    encoder.ts   TorchScript module: [N, 1, 24, 24] images in [0, 1] -> [N, 1, 24/k, 24/k] phases (radians)
    decoder.pt   {"phase_masks": FloatTensor [L, 200, 200]} (radians, L <= 3)
    meta.json    free-form provenance (not read by the scorers)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from method.model import HybridProjector


def export(checkpoint: str, out_dir: str) -> None:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["args"]
    model = HybridProjector(k=cfg["k"], layers=cfg["layers"], width=cfg.get("encoder_width", 1), pad=cfg.get("pad", 400))
    model.load_state_dict(ckpt["model"])
    model.eval()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.jit.save(torch.jit.script(model.encoder), str(out / "encoder.ts"))
    with torch.no_grad():
        masks = model.phase_masks().detach().cpu().float().contiguous()
    torch.save({"phase_masks": masks}, out / "decoder.pt")
    (out / "meta.json").write_text(json.dumps({"checkpoint": str(checkpoint), "val_psnr": ckpt.get("val_psnr"),
                                               "epoch": ckpt.get("epoch"), "config": cfg}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    export(a.checkpoint, a.output_dir)


if __name__ == "__main__":
    main()
