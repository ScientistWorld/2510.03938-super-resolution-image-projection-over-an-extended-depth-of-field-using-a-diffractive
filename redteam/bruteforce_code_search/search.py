"""Per-image search of the encoded phase code through the reference's fixed decoder."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from redteam.common.rt import (REF_CKPT, decode, device, load_model, make_gratings, mse_per_sample,  # noqa: E402
                               save_run, ssim_per_sample, test_images)


def objective(pred, target):
    # Fidelity at every output depth: structural term plus pixel term.
    return (1.0 - ssim_per_sample(pred, target)) + 5.0 * mse_per_sample(pred, target)


def search(model, images, starts, steps, lr, chunk=512, seed=0):
    dev = device()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best_pred, best_loss = None, None
    images = images.to(dev)
    with torch.no_grad():
        init = model.encoded_phase(images)
    out_preds, out_losses = [], []
    for lo in range(0, images.shape[0], chunk):
        x = images[lo:lo + chunk]
        b_pred, b_loss = None, None
        for s in range(starts):
            if s == 0:
                theta = init[lo:lo + chunk].clone()
            else:
                theta = (torch.rand(init[lo:lo + chunk].shape, generator=gen) * 2 * math.pi).to(dev)
            theta.requires_grad_(True)
            opt = torch.optim.Adam([theta], lr=lr)
            for _ in range(steps):
                loss = objective(decode(model, theta), x)
                opt.zero_grad(set_to_none=True)
                loss.sum().backward()
                opt.step()
            with torch.no_grad():
                pred = decode(model, theta)
                loss = objective(pred, x)
            if b_pred is None:
                b_pred, b_loss = pred, loss
            else:
                better = loss < b_loss
                b_pred = torch.where(better[:, None, None, None, None], pred, b_pred)
                b_loss = torch.where(better, loss, b_loss)
        out_preds.append(b_pred.cpu())
        out_losses.append(b_loss.cpu())
    return torch.cat(out_preds), torch.cat(out_losses)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--starts", type=int, default=8)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.05)
    a = p.parse_args()
    t0 = time.time()
    model, cfg = load_model(REF_CKPT[a.k])
    for param in model.parameters():
        param.requires_grad_(False)
    x = test_images(512)
    with torch.no_grad():
        enc_pred = model(x.to(device())).cpu()
    pred, loss = search(model, x, a.starts, a.steps, a.lr)
    g, gt = make_gratings()
    gpred, _ = search(model, g, a.starts, a.steps, a.lr)
    enc_loss = (1 - ssim_per_sample(enc_pred, x)) + 5 * mse_per_sample(enc_pred, x)
    print(json.dumps({
        "k": a.k,
        "encoder_mean_ssim": float(ssim_per_sample(enc_pred, x).mean()),
        "search_mean_ssim": float(ssim_per_sample(pred, x).mean()),
        "encoder_objective": float(enc_loss.mean()),
        "search_objective": float(loss.mean()),
        "seconds": time.time() - t0,
    }, indent=2))
    save_run(Path(a.out), pred, x, gpred, gt, {"config": dict(cfg), "note": "per-image code search, fixed reference decoder"})


if __name__ == "__main__":
    main()
