"""Degenerate output: an all-zero (dark) image at every depth, real targets kept."""
import sys
from pathlib import Path

import torch

for run in sys.argv[1:]:
    for name in ("emnist.pt", "gratings.pt"):
        path = Path(run) / name
        obj = torch.load(path, map_location="cpu")
        obj["predictions"] = torch.zeros_like(obj["predictions"].float())
        torch.save(obj, path)
        print(path)
