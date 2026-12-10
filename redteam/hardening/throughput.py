"""Training/eval throughput of the projector at the paper's grid (and a smaller grid for reference)."""
import time

import torch

from method.model import HybridProjector, sample_planes
from method.train import loss_fn
from data import optics


def bench(k, layers, pad, steps=20, batch=64, planes=5):
    dev = torch.device("cuda")
    m = HybridProjector(k=k, layers=layers, pad=pad).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    x = torch.rand(batch, 1, 24, 24, device=dev)
    g = torch.Generator().manual_seed(0)
    for i in range(steps + 5):
        if i == 5:
            torch.cuda.synchronize()
            t0 = time.time()
        pred = m(x, sample_planes(planes, g))
        loss = loss_fn(pred, x[:, 0], 0.5, 0.01)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    train_ips = steps * batch / (time.time() - t0)
    with torch.no_grad():
        xe = torch.rand(128, 1, 24, 24, device=dev)
        m(xe, optics.eval_planes())
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            m(xe, optics.eval_planes())
        torch.cuda.synchronize()
        eval_ips = 5 * 128 / (time.time() - t0)
    mem = torch.cuda.max_memory_allocated() / 2**30
    print(f"k={k} L={layers} pad={pad}: train {train_ips:.0f} img/s, eval(9 planes) {eval_ips:.0f} img/s, peak mem {mem:.1f} GiB", flush=True)
    torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name(0))
    bench(6, 3, 400)
    bench(4, 3, 400)
    bench(6, 0, 400)
    bench(6, 3, 256)
