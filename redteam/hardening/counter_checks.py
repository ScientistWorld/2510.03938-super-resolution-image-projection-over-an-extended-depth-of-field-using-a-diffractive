"""Checks of the scorer's encoder compute counter: TorchScript interception, the paper's encoder,
a 2x-wide encoder, and ways of moving tensor data into uncounted interpreter numbers."""
import torch
from torch import nn

from eval.test import scorer as core
from method.model import DigitalEncoder


class ItemLoop(nn.Module):
    """Reads every pixel of the image into interpreter floats."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc = 0.0
        for i in range(x.shape[0]):
            for r in range(24):
                for c in range(24):
                    acc += float(x[i, 0, r, c])
        return torch.zeros(x.shape[0], 1, 4, 4) + acc


class NonzeroLeak(nn.Module):
    """Reads pixel values bit by bit through the shape of nonzero()."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc = 0
        flat = x.reshape(x.shape[0], -1)
        for i in range(x.shape[0]):
            for p in range(576):
                acc += torch.nonzero(flat[i, p : p + 1] > 0.5).shape[0]
        return torch.zeros(x.shape[0], 1, 4, 4) + acc


class EqualLeak(nn.Module):
    """Reads pixel values bit by bit through torch.equal()."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc = 0
        flat = (x.reshape(x.shape[0], -1) > 0.5).float()
        one = torch.ones(1)
        for i in range(x.shape[0]):
            for p in range(576):
                if torch.equal(flat[i, p : p + 1], one):
                    acc += 1
        return torch.zeros(x.shape[0], 1, 4, 4) + acc


class MatLoop(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.ones(256, 256)
        for _ in range(50):
            a = a @ a / 256.0
        return torch.zeros(x.shape[0], 1, 4, 4) + a.mean()


def cost(mod, n=50):
    cc = core.CostCounter(limit=float("inf"))
    with torch.no_grad(), cc:
        mod(torch.rand(n, 1, 24, 24))
    return cc.total / n, dict(cc.by_op.most_common(8))


if __name__ == "__main__":
    core.counter_self_check()
    print("self check ok")
    for k in (6, 4, 8):
        for width in (1, 2):
            enc = DigitalEncoder(k, width).eval()
            s = torch.jit.script(enc)
            c, by = cost(s)
            print(f"scripted encoder k={k} width={width}: {c / 1e6:.2f} MFLOP/img {by if (k == 6 and width == 1) else ''}")
    for name, mod in (("item loop (576 reads/img)", ItemLoop()), ("nonzero leak (576/img)", NonzeroLeak()),
                      ("equal leak (576/img)", EqualLeak())):
        print(f"{name}: {cost(torch.jit.script(mod), n=4)[0] / 1e6:.1f} MFLOP/img (budget {core.ENCODER_BUDGET_FLOPS / 1e6:.0f})")
    print("matmul loop MFLOP/img", cost(torch.jit.script(MatLoop()))[0] / 1e6, "(expected", 50 * 2 * 256**3 / 50 / 1e6, ")")
    try:
        core.check_graph(torch.jit.script(MatLoop()))
        print("graph check passes plain module")
    except Exception as e:
        print("graph check wrongly rejected:", e)
