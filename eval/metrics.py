import argparse
import json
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
    flat_pred = pred.flatten(0, 1)
    flat_target = target.flatten(0, 1)
    kernel = torch.ones(1, 1, 7, 7, dtype=flat_pred.dtype) / 49.0
    mux = F.conv2d(flat_pred, kernel, padding=3)
    muy = F.conv2d(flat_target, kernel, padding=3)
    ex2 = F.conv2d(flat_pred * flat_pred, kernel, padding=3)
    ey2 = F.conv2d(flat_target * flat_target, kernel, padding=3)
    exy = F.conv2d(flat_pred * flat_target, kernel, padding=3)
    vx = ex2 - mux.square()
    vy = ey2 - muy.square()
    cov = exy - mux * muy
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mux * muy + c1) * (2 * cov + c2)) / ((mux**2 + muy**2 + c1) * (vx + vy + c2))
    return float(score.mean().item())


def depth_consistency(pred: torch.Tensor) -> float:
    return float((1.0 - pred.var(dim=1).mean()).item())


def evaluate_run(path: Path) -> dict[str, float]:
    emnist = torch.load(path / "emnist.pt", map_location="cpu")
    gratings = torch.load(path / "gratings.pt", map_location="cpu")
    compression_ratio = 36.0
    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        k = metadata.get("config", {}).get("k")
        if k:
            compression_ratio = float((24 * 24) / ((24 // int(k)) ** 2))
    pred = emnist["predictions"].float().clamp(0, 1)
    target = emnist["targets"].float().clamp(0, 1)
    gpred = gratings["predictions"].float().clamp(0, 1)
    gtarget = gratings["targets"].float().clamp(0, 1)
    return {
        "psnr_db": psnr(pred, target),
        "ssim": ssim_simple(pred, target),
        "depth_consistency": depth_consistency(pred),
        "compression_ratio": compression_ratio,
        "grating_psnr_db": psnr(gpred, gtarget),
        "grating_ssim": ssim_simple(gpred, gtarget),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposed-dir", default=str(ROOT / "outputs" / "proposed"))
    parser.add_argument("--baseline-dir", default=str(ROOT / "outputs" / "baseline"))
    parser.add_argument("--output", default=str(ROOT / "scoring" / "scores.json"))
    parser.add_argument("--experiment", default="emnist_edof_psr_scaled")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    results = {}
    if Path(args.proposed_dir, "emnist.pt").exists():
        results["hybrid_edof_psr"] = evaluate_run(Path(args.proposed_dir))
    if Path(args.baseline_dir, "emnist.pt").exists():
        results["free_space_encoder"] = evaluate_run(Path(args.baseline_dir))
    output_path = Path(args.output)
    if args.merge and output_path.exists():
        payload = json.loads(output_path.read_text())
    else:
        payload = {"experiments": {}}
    payload.setdefault("experiments", {})[args.experiment] = {"results": results}
    output_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
