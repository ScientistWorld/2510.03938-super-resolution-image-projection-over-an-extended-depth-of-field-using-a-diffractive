import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    target = target[:, None].expand_as(pred)
    mse = F.mse_loss(pred, target, reduction="none").flatten(1).mean(dim=1).clamp_min(1e-8)
    return float((10 * torch.log10(1.0 / mse)).mean().item())


def ssim_simple(pred: torch.Tensor, target: torch.Tensor) -> float:
    target = target[:, None].expand_as(pred)
    x = pred.flatten(2)
    y = target.flatten(2)
    mux, muy = x.mean(-1), y.mean(-1)
    vx = ((x - mux[..., None]) ** 2).mean(-1)
    vy = ((y - muy[..., None]) ** 2).mean(-1)
    cov = ((x - mux[..., None]) * (y - muy[..., None])).mean(-1)
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mux * muy + c1) * (2 * cov + c2)) / ((mux**2 + muy**2 + c1) * (vx + vy + c2))
    return float(score.mean().item())


def depth_consistency(pred: torch.Tensor) -> float:
    return float((1.0 - pred.var(dim=1).mean()).item())


def evaluate_run(path: Path) -> dict[str, float]:
    emnist = torch.load(path / "emnist.pt", map_location="cpu")
    gratings = torch.load(path / "gratings.pt", map_location="cpu")
    pred = emnist["predictions"].float().clamp(0, 1)
    target = emnist["targets"].float().clamp(0, 1)
    gpred = gratings["predictions"].float().clamp(0, 1)
    gtarget = gratings["targets"].float().clamp(0, 1)
    return {
        "psnr_db": psnr(pred, target),
        "ssim": ssim_simple(pred, target),
        "depth_consistency": depth_consistency(pred),
        "compression_ratio": 36.0,
        "grating_psnr_db": psnr(gpred, gtarget),
        "grating_ssim": ssim_simple(gpred, gtarget),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposed-dir", default=str(ROOT / "outputs" / "proposed"))
    parser.add_argument("--baseline-dir", default=str(ROOT / "outputs" / "baseline"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores.json"))
    args = parser.parse_args()
    results = {}
    if Path(args.proposed_dir, "emnist.pt").exists():
        results["hybrid_edof_psr"] = evaluate_run(Path(args.proposed_dir))
    if Path(args.baseline_dir, "emnist.pt").exists():
        results["nearest_low_resolution"] = evaluate_run(Path(args.baseline_dir))
    payload = {"experiments": {"emnist_edof_psr_scaled": {"results": results}}}
    Path(args.output).write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
