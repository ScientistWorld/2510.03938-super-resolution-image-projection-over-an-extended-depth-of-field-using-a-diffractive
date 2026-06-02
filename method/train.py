import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.emnist_idx import split_subset
from method.model import make_model


ROOT = Path(__file__).resolve().parents[1]


def train(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_count = args.train_samples if args.train_samples is not None else 80000
    val_offset = args.val_offset if args.val_offset is not None else train_count
    train_set = split_subset("train", train_count, offset=0)
    val_set = split_subset("train", args.val_samples, offset=val_offset)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    model = make_model(args.k, args.layers, quick=args.quick).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = -1.0
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / f"edof_psr_k{args.k}_L{args.layers}.pt"
    for epoch in range(args.epochs):
        model.train()
        for x, y, _ in tqdm(train_loader, desc=f"epoch {epoch+1}/{args.epochs}"):
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            target = y[:, None].expand_as(pred)
            per_depth_loss = F.mse_loss(pred, target)
            mean_image_loss = F.mse_loss(pred.mean(dim=1), y)
            loss = per_depth_loss + args.mean_weight * mean_image_loss + args.depth_weight * pred.var(dim=1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        score = validate(model, val_loader, device)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "args": vars(args), "val_psnr": best}, ckpt_path)
    (ROOT / "checkpoints" / f"edof_psr_k{args.k}_L{args.layers}.json").write_text(json.dumps({"best_val_psnr": best}, indent=2))
    return ckpt_path


@torch.no_grad()
def validate(model, loader, device) -> float:
    model.eval()
    psnrs = []
    for x, y, _ in loader:
        pred = model(x.to(device)).mean(dim=1).cpu()
        mse = F.mse_loss(pred, y, reduction="none").flatten(1).mean(dim=1).clamp_min(1e-8)
        psnrs.append((10 * torch.log10(1.0 / mse)).mean().item())
    return float(sum(psnrs) / max(1, len(psnrs)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-samples", type=int, default=4096)
    parser.add_argument("--val-samples", type=int, default=512)
    parser.add_argument("--val-offset", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--depth-weight", type=float, default=0.01)
    parser.add_argument("--mean-weight", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    print(train(args))


if __name__ == "__main__":
    main()
