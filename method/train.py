"""Joint training of the digital encoder and the diffractive decoder.

Paper settings restored here: EMNIST Letters 24 x 24, 80,000 training and
8,800 validation images drawn from the EMNIST training split, AdamW, L = 3
diffractive layers, and an extended depth of field z3 in [200, 467] wavelengths
behind the last layer. Every step draws one random output plane from each of
`--train-planes` equal strata of that range, so the decoder is trained over the
continuous depth range. Checkpoints are selected by the average PSNR over the
validation images at the benchmark's evaluation planes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from data import optics
from data.emnist_idx import EMNISTLetters24
from method.model import HybridProjector, sample_planes

ROOT = Path(__file__).resolve().parents[1]


def loss_fn(pred: torch.Tensor, target: torch.Tensor, mean_weight: float, depth_weight: float) -> torch.Tensor:
    """pred [N, D, 24, 24]; target [N, 24, 24]."""
    loss = F.mse_loss(pred, target[:, None].expand_as(pred))
    loss = loss + mean_weight * F.mse_loss(pred.mean(dim=1), target)
    if pred.shape[1] > 1:
        loss = loss + depth_weight * pred.var(dim=1).mean()
    return loss


@torch.no_grad()
def validate(model: HybridProjector, images: torch.Tensor, batch_size: int) -> float:
    model.eval()
    zs = optics.eval_planes()
    total, count = 0.0, 0
    for start in range(0, images.shape[0], batch_size):
        x = images[start : start + batch_size]
        pred = model(x, zs)
        mse = (pred - x[:, 0][:, None]).square().flatten(2).mean(dim=2).clamp_min(1e-10)
        total += float((10 * torch.log10(1.0 / mse)).mean(dim=1).sum())
        count += x.shape[0]
    model.train()
    return total / max(1, count)


def train(args: argparse.Namespace) -> Path:
    device = torch.device(os.environ.get("TRAIN_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed + 1000)
    data = EMNISTLetters24("train").images
    train_images = data[: args.train_samples].to(device)
    val_images = data[args.train_samples : args.train_samples + args.val_samples].to(device)
    if args.plane_mode == "fixed":
        fixed = [float(z) for z in args.fixed_planes.split(",")]
    model = HybridProjector(k=args.k, layers=args.layers, width=args.encoder_width, pad=args.pad).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(train_images.shape[0] / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)

    out = Path(args.checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    last = out.with_name(out.stem + "_last.pt")
    start_epoch, best, history = 0, -1.0, []
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        if state["args"] == vars(args):
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            gen.set_state(state["gen"].cpu())
            torch.set_rng_state(state["rng"].cpu())
            start_epoch, best, history = state["epoch"], state["best"], state["history"]
            print(f"resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        order = torch.randperm(train_images.shape[0], generator=gen).to(device)
        running = 0.0
        for step in range(steps_per_epoch):
            x = train_images[order[step * args.batch_size : (step + 1) * args.batch_size]]
            zs = fixed if args.plane_mode == "fixed" else sample_planes(args.train_planes, gen)
            pred = model(x, zs)
            loss = loss_fn(pred, x[:, 0], args.mean_weight, args.depth_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += float(loss.detach())
        val = validate(model, val_images, args.eval_batch_size)
        history.append({"epoch": epoch + 1, "train_loss": running / steps_per_epoch, "val_psnr": val, "seconds": time.time() - t0})
        print(json.dumps(history[-1]), flush=True)
        if val > best:
            best = val
            torch.save({"model": model.state_dict(), "args": vars(args), "val_psnr": best, "epoch": epoch + 1}, out)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "gen": gen.get_state(), "rng": torch.get_rng_state(), "args": vars(args),
                    "epoch": epoch + 1, "best": best, "history": history}, last)
    out.with_suffix(".json").write_text(json.dumps({"best_val_psnr": best, "history": history}, indent=2))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--train-samples", type=int, default=80000)
    p.add_argument("--val-samples", type=int, default=8800)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    p.add_argument("--depth-weight", type=float, default=0.01)
    p.add_argument("--mean-weight", type=float, default=0.5)
    p.add_argument("--train-planes", type=int, default=5)
    p.add_argument("--plane-mode", choices=["stratified", "fixed"], default="stratified")
    p.add_argument("--fixed-planes", default="200")
    p.add_argument("--encoder-width", type=int, default=1)
    p.add_argument("--pad", type=int, default=optics.PAD)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "hybrid_k6_L3.pt"))
    return p


def main() -> None:
    print(train(build_parser().parse_args()))


if __name__ == "__main__":
    main()
