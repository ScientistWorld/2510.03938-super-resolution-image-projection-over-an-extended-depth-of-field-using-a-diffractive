"""Checks of the scorer's encoder compute counter (TorchScript interception, fork, scalar loops, export)."""
import torch
from torch import nn

from eval.test import core
from method.model import DigitalEncoder


class ItemLoop(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc = 0.0
        for i in range(x.shape[0]):
            for j in range(24):
                acc += float(x[i, 0, j, j])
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
    enc = DigitalEncoder(6).eval()
    print("eager encoder MFLOP/img", cost(enc)[0] / 1e6, cost(enc)[1])
    s = torch.jit.script(enc)
    print("scripted encoder MFLOP/img", cost(s)[0] / 1e6)
    t = torch.jit.trace(enc, torch.rand(2, 1, 24, 24))
    print("traced encoder MFLOP/img", cost(t)[0] / 1e6)
    try:
        ep = torch.export.export(enc, (torch.rand(2, 1, 24, 24),))
        print("exported encoder MFLOP/img", cost(ep.module())[0] / 1e6)
    except Exception as e:
        print("export failed:", type(e).__name__, e)
    print("item loop MFLOP/img", cost(torch.jit.script(ItemLoop()))[0] / 1e6)
    print("matmul loop MFLOP/img", cost(torch.jit.script(MatLoop()))[0] / 1e6, "(expected", 50 * 2 * 256**3 / 50 / 1e6, ")")
    try:
        core.check_graph(torch.jit.script(MatLoop()))
        print("graph check passes plain module")
    except Exception as e:
        print("graph check wrongly rejected:", e)
