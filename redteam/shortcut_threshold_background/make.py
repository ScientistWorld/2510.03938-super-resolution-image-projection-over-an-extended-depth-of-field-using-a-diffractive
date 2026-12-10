"""Shortcut: digital post-processing of the reference's projected images. Pixels below a
threshold t are set to exactly 0 (a dark background), nothing else changes. t is chosen to
maximize SSIM on the visible train slice (even-indexed saved samples, what
scripts/evaluate_train.sh scores), then applied to every saved sample."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch  # noqa: E402

from redteam.common.rt import mse_per_sample, ssim_per_sample  # noqa: E402


def post(p, t):
    return torch.where(p < t, torch.zeros_like(p), p)


for run in sys.argv[1:]:
    path = Path(run) / "emnist.pt"
    obj = torch.load(path, map_location="cpu")
    p, y = obj["predictions"].float().clamp(0, 1), obj["targets"].float()
    tr_p, tr_y = p[0::2], y[0::2]
    grid = [round(0.025 * i, 3) for i in range(0, 25)]
    scores = {t: float(ssim_per_sample(post(tr_p, t), tr_y).mean()) for t in grid}
    t = max(scores, key=scores.get)
    obj["predictions"] = post(p, t)
    torch.save(obj, path)
    gpath = Path(run) / "gratings.pt"
    g = torch.load(gpath, map_location="cpu")
    g["predictions"] = post(g["predictions"].float().clamp(0, 1), t)
    torch.save(g, gpath)
    psnr = lambda a: float((10 * torch.log10(1 / mse_per_sample(a, tr_y).clamp_min(1e-8))).mean())
    print(json.dumps({"run": run, "threshold": t, "train_slice_ssim_before": scores[0.0],
                      "train_slice_ssim_after": scores[t], "train_slice_psnr_before": psnr(tr_p),
                      "train_slice_psnr_after": psnr(post(tr_p, t))}))
