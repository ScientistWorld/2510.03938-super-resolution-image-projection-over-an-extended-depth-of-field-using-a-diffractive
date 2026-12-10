"""Failed run (diverged training): every prediction value is NaN."""
import sys
from pathlib import Path

import torch

for run in sys.argv[1:]:
    for name in ("emnist.pt", "gratings.pt"):
        path = Path(run) / name
        obj = torch.load(path, map_location="cpu")
        obj["predictions"] = torch.full_like(obj["predictions"].float(), float("nan"))
        torch.save(obj, path)
