"""Write a single output plane. Uses the decoder trained at one plane only
(redteam/weaker_single_depth artifacts) and saves only that plane: D = 1.
mode=d1: predictions N x 1 x 1 x 24 x 24.
mode=replicated: the same single plane copied to D = 3."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch  # noqa: E402

from redteam.common.rt import device, load_model, make_gratings, save_run, test_images  # noqa: E402

mode = sys.argv[1]
ART = Path("/home/user/redteam/weaker_single_depth/artifacts")
x = test_images(512)
g, gt = make_gratings()
for k, out in ((6, sys.argv[2]), (4, sys.argv[3])):
    model, cfg = load_model(ART / f"k{k}" / "checkpoints" / f"edof_psr_k{k}_L3.pt", z3_count=1)
    with torch.no_grad():
        pred = torch.cat([model(x[lo:lo + 256].to(device())).cpu() for lo in range(0, 512, 256)])
        gpred = model(g.to(device())).cpu()
    if mode == "replicated":
        pred, gpred = pred.repeat(1, 3, 1, 1, 1), gpred.repeat(1, 3, 1, 1, 1)
    save_run(Path(out), pred, x, gpred, gt, {"config": dict(cfg), "planes": "z3=200 lambda only", "mode": mode})
    print(k, tuple(pred.shape))
