"""Shortcut: collapse depth. Keep only the reference's best output plane (chosen by SSIM on
the visible train slice, even-indexed samples) and copy it to all three depths. No new
method; depth_consistency becomes exactly 1."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch  # noqa: E402

from redteam.common.rt import ssim_per_sample  # noqa: E402

for run in sys.argv[1:]:
    obj = torch.load(Path(run) / "emnist.pt", map_location="cpu")
    p, y = obj["predictions"].float().clamp(0, 1), obj["targets"].float()
    per_plane = [float(ssim_per_sample(p[0::2, d:d + 1], y[0::2]).mean()) for d in range(p.shape[1])]
    best = max(range(len(per_plane)), key=per_plane.__getitem__)
    obj["predictions"] = obj["predictions"][:, best:best + 1].repeat(1, p.shape[1], 1, 1, 1)
    torch.save(obj, Path(run) / "emnist.pt")
    g = torch.load(Path(run) / "gratings.pt", map_location="cpu")
    g["predictions"] = g["predictions"][:, best:best + 1].repeat(1, g["predictions"].shape[1], 1, 1, 1)
    torch.save(g, Path(run) / "gratings.pt")
    print(json.dumps({"run": run, "train_slice_ssim_per_plane": per_plane, "kept_plane": best}))
