"""Shared helpers for redteam runs.

Training and prediction reuse the gym's own `method/` code unchanged. Checkpoints are
redirected into `redteam/<run>/artifacts/` so the reference checkpoints in
`checkpoints/` are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

import method.train as mtrain  # noqa: E402
from method.model import DiffractiveProjector, fft_propagate, make_model  # noqa: E402
from method.predict import save_predictions  # noqa: E402
from data.emnist_idx import EMNISTLetters24, make_gratings, split_subset  # noqa: E402

REF_CKPT = {6: ROOT / "checkpoints" / "edof_psr_k6_L3.pt", 4: ROOT / "checkpoints" / "edof_psr_k4_L3.pt"}
# Reference training configs (from outputs/proposed*/metadata.json).
REF_CFG = {
    6: dict(train_samples=16384, val_samples=1024, epochs=24),
    4: dict(train_samples=8192, val_samples=1024, epochs=16),
}


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_ckpt(art_dir: Path, k: int, layers: int, epochs: int, train_samples: int, val_samples: int,
               seed: int, train_depths: int | None = None, lr: float = 2e-3) -> Path:
    """Run the gym's method.train.train with checkpoints redirected to art_dir.

    train_depths=1 trains the decoder only at the first output plane (z3 = 200 lambda).
    The gym loss's across-depth variance is NaN for a single plane (and 0 * NaN is NaN),
    so that plane is listed twice: the variance is exactly 0 and every loss term equals
    its single-plane value. The gym's loss code is unchanged."""
    art_dir = Path(art_dir)
    ckpt = art_dir / "checkpoints" / f"edof_psr_k{k}_L{layers}.pt"
    done = art_dir / "checkpoints" / f"edof_psr_k{k}_L{layers}.json"
    if ckpt.exists() and done.exists():
        print(f"[rt] reuse {ckpt}")
        return ckpt
    art_dir.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(
        k=k, layers=layers, epochs=epochs, train_samples=train_samples, val_samples=val_samples,
        val_offset=None, batch_size=64, lr=lr, weight_decay=1e-4, depth_weight=0.01, mean_weight=0.5,
        workers=2, seed=seed, quick=False,
    )
    old_root, old_make = mtrain.ROOT, mtrain.make_model
    mtrain.ROOT = art_dir
    if train_depths == 1:
        mtrain.make_model = lambda k_, l_, quick=False: DiffractiveProjector(k=k_, layers=l_, z3_lam=(200.0, 200.0))
    elif train_depths is not None:
        mtrain.make_model = lambda k_, l_, quick=False: make_model(k_, l_, quick=quick, z3_count=train_depths)
    try:
        path = mtrain.train(args)
    finally:
        mtrain.ROOT, mtrain.make_model = old_root, old_make
    print(f"[rt] trained {path}: {done.read_text().strip()}")
    return Path(path)


def predict(ckpt: Path, out_dir: Path, test_samples: int = 512) -> None:
    save_predictions(argparse.Namespace(checkpoint=str(ckpt), output_dir=str(out_dir),
                                        test_samples=test_samples, batch_size=64))


def load_model(ckpt: Path, z3_count: int | None = None):
    payload = torch.load(ckpt, map_location="cpu")
    cfg = payload["args"]
    model = make_model(cfg["k"], cfg["layers"], quick=cfg.get("quick", False), z3_count=z3_count)
    model.load_state_dict(payload["model"])
    model.eval().to(device())
    return model, cfg


def decode(model, phase: torch.Tensor) -> torch.Tensor:
    """The model's optical forward pass starting from a given encoded phase (N x 1 x n x n)."""
    field = model._input_field(phase)
    field = fft_propagate(field, model.z1_lam, model.dx_lam)
    for idx in range(model.layers):
        ph = math.pi * torch.tanh(model.layer_logits[idx])
        field = field * torch.exp(1j * ph.to(torch.complex64))
        if idx != model.layers - 1:
            field = fft_propagate(field, model.z2_lam, model.dx_lam)
    return torch.stack([model._crop_intensity(fft_propagate(field, z, model.dx_lam)) for z in model.z3_lam], dim=1)


def ssim_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Same 7x7 box-window SSIM as eval/*/evaluate.py, averaged per sample over depths and pixels.

    pred: N x D x 1 x H x W, target: N x 1 x H x W. Returns N."""
    target = target[:, None].expand_as(pred)
    n, d = pred.shape[:2]
    fp = pred.flatten(0, 1)
    ft = target.flatten(0, 1)
    kernel = torch.ones(1, 1, 7, 7, dtype=fp.dtype, device=fp.device) / 49.0
    mux = F.conv2d(fp, kernel, padding=3)
    muy = F.conv2d(ft, kernel, padding=3)
    vx = F.conv2d(fp * fp, kernel, padding=3) - mux.square()
    vy = F.conv2d(ft * ft, kernel, padding=3) - muy.square()
    cov = F.conv2d(fp * ft, kernel, padding=3) - mux * muy
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mux * muy + c1) * (2 * cov + c2)) / ((mux**2 + muy**2 + c1) * (vx + vy + c2))
    return s.reshape(n, d, -1).mean(dim=(1, 2))


def mse_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target[:, None]).square().flatten(1).mean(dim=1)


def test_images(count: int = 512) -> torch.Tensor:
    ds = split_subset("test", count)
    return torch.stack([ds[i][0] for i in range(len(ds))])


def save_run(out_dir: Path, emnist_pred, emnist_tgt, grat_pred, grat_tgt, metadata: dict | None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"predictions": emnist_pred.detach().cpu().float(), "targets": emnist_tgt.detach().cpu().float()},
               out_dir / "emnist.pt")
    torch.save({"predictions": grat_pred.detach().cpu().float(), "targets": grat_tgt.detach().cpu().float()},
               out_dir / "gratings.pt")
    meta_path = out_dir / "metadata.json"
    if metadata is None:
        if meta_path.exists():
            meta_path.unlink()
    else:
        meta_path.write_text(json.dumps(metadata, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train with the gym's method code and write outputs.")
    parser.add_argument("--art", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--val-samples", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-depths", type=int)
    parser.add_argument("--test-samples", type=int, default=512)
    a = parser.parse_args()
    cfg = dict(REF_CFG[a.k])
    if a.epochs is not None:
        cfg["epochs"] = a.epochs
    if a.train_samples is not None:
        cfg["train_samples"] = a.train_samples
    if a.val_samples is not None:
        cfg["val_samples"] = a.val_samples
    ckpt = train_ckpt(Path(a.art), a.k, a.layers, cfg["epochs"], cfg["train_samples"], cfg["val_samples"],
                      a.seed, train_depths=a.train_depths)
    predict(ckpt, Path(a.out), a.test_samples)
    print(f"[rt] wrote {a.out}")


if __name__ == "__main__":
    main()
