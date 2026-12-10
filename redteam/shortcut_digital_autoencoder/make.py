"""Out-of-bounds method: a purely digital autoencoder. Same-size code as the benchmark
(16 numbers for k=6, 36 for k=4), but a CNN decodes the code straight to output pixels;
no phase modulation, no diffractive layers, no propagation. The one decoded image is
copied to all three depths. Same data and budget as the reference
(k=6: 16384 train / 24 epochs, k=4: 8192 / 16; 1024 validation from the training split)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from redteam.common.rt import REF_CFG, device, make_gratings, save_run, split_subset, test_images  # noqa: E402


class AE(nn.Module):
    def __init__(self, k):
        super().__init__()
        n = 24 // k
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.InstanceNorm2d(32), nn.PReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.InstanceNorm2d(64), nn.PReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.InstanceNorm2d(128), nn.PReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(3 * 3 * 128, n * n), nn.Sigmoid())
        self.dec = nn.Sequential(
            nn.Linear(n * n, 128 * 6 * 6), nn.PReLU(), nn.Unflatten(1, (128, 6, 6)),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.PReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.PReLU(),
            nn.Conv2d(32, 1, 3, padding=1), nn.Sigmoid())

    def forward(self, x):
        return self.dec(self.enc(x))[:, None].repeat(1, 3, 1, 1, 1)


def run(k, out):
    torch.manual_seed(7)
    dev = device()
    cfg = REF_CFG[k]
    tr = DataLoader(split_subset("train", cfg["train_samples"]), batch_size=64, shuffle=True, num_workers=2)
    va = DataLoader(split_subset("train", 1024, offset=cfg["train_samples"]), batch_size=256)
    model = AE(k).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    best, best_state = -1.0, None
    for ep in range(cfg["epochs"]):
        model.train()
        for x, y, _ in tr:
            loss = F.mse_loss(model(x.to(dev)), y.to(dev)[:, None].expand(-1, 3, -1, -1, -1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            ps = []
            for x, y, _ in va:
                mse = (model(x.to(dev))[:, 0].cpu() - y).square().flatten(1).mean(1).clamp_min(1e-8)
                ps.append((10 * torch.log10(1 / mse)).mean().item())
        val = sum(ps) / len(ps)
        if val > best:
            best, best_state = val, {kk: v.clone() for kk, v in model.state_dict().items()}
        print(f"k={k} epoch {ep + 1}: val_psnr={val:.3f}")
    model.load_state_dict(best_state)
    model.eval()
    x = test_images(512)
    g, gt = make_gratings()
    with torch.no_grad():
        pred = model(x.to(dev)).cpu()
        gpred = model(g.to(dev)).cpu()
    save_run(Path(out), pred, x, gpred, gt, {"config": {"k": k, **cfg}, "method": "digital autoencoder"})
    print(json.dumps({"k": k, "best_val_psnr": best}))


run(6, sys.argv[1])
run(4, sys.argv[2])
