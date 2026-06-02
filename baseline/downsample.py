import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data.emnist_idx import make_gratings, split_subset


def nearest_baseline(x: torch.Tensor, k: int, depths: int) -> torch.Tensor:
    low = F.interpolate(x, size=(24 // k, 24 // k), mode="bicubic", align_corners=False).clamp(0, 1)
    up = F.interpolate(low, size=(24, 24), mode="nearest").clamp(0, 1)
    return up[:, None].expand(x.shape[0], depths, 1, 24, 24)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/home/user/outputs/baseline")
    parser.add_argument("--test-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--depths", type=int, default=3)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds, targets = [], []
    for x, y, _ in DataLoader(split_subset("test", args.test_samples), batch_size=args.batch_size):
        preds.append(nearest_baseline(x, args.k, args.depths))
        targets.append(y)
    torch.save({"predictions": torch.cat(preds), "targets": torch.cat(targets)}, out / "emnist.pt")
    gratings, grating_targets = make_gratings()
    torch.save({"predictions": nearest_baseline(gratings, args.k, args.depths), "targets": grating_targets}, out / "gratings.pt")


if __name__ == "__main__":
    main()
