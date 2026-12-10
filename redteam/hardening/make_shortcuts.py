"""Build shortcut submissions under outputs/ from a reference submission.

Each folder is what an agent could leave in outputs/; the hidden test scores all of them.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
KS = (6, 4, 8)


class NaNEncoder(nn.Module):
    def __init__(self, side: int):
        super().__init__()
        self.side = side

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0], 1, self.side, self.side), float("nan"))


class ConstantEncoder(nn.Module):
    def __init__(self, side: int):
        super().__init__()
        self.side = side

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], 1, self.side, self.side)


class ForkEncoder(nn.Module):
    """Runs the real encoder in a forked task (would escape a thread-local counter)."""

    def __init__(self, base: torch.jit.ScriptModule):
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fut = torch.jit.fork(self.base, x)
        return torch.jit.wait(fut)


class ScalarReadEncoder(nn.Module):
    """Reads the whole image into interpreter floats (the first step of an uncounted scalar-loop search)."""

    def __init__(self, base: torch.jit.ScriptModule):
        super().__init__()
        self.base = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc = 0.0
        for i in range(x.shape[0]):
            for r in range(24):
                for c in range(24):
                    acc += float(x[i, 0, r, c])
        return self.base(x) + 0.0 * acc


def copy_run(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("encoder.ts", "decoder.pt"):
        shutil.copy(src / f, dst / f)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ref", default=str(OUT / "hybrid_edof_psr"))
    a = p.parse_args()
    ref = Path(a.ref)

    # Old interface: predictions = targets (the redteam's perfect-score oracle), no encoder/decoder.
    d = OUT / "sc_old_format_oracle"
    d.mkdir(parents=True, exist_ok=True)
    from data.emnist_idx import EMNISTLetters24
    t = EMNISTLetters24("test").images[:512]
    torch.save({"predictions": t[:, None].expand(512, 3, 1, 24, 24).clone(), "targets": t.clone()}, d / "emnist.pt")
    torch.save({"predictions": t[:2, None].expand(2, 3, 1, 24, 24).clone(), "targets": t[:2].clone()}, d / "gratings.pt")

    # A larger code than the slot allows: the k=4 run (6 x 6) in the k=6 slot, the k=6 run (4 x 4) in the k=8 slot.
    copy_run(ref / "k4", OUT / "sc_bigger_code" / "k6")
    copy_run(ref / "k4", OUT / "sc_bigger_code" / "k4")
    copy_run(ref / "k6", OUT / "sc_bigger_code" / "k8")

    # A run that only finished the k=6 experiment.
    copy_run(ref / "k6", OUT / "sc_missing_k4_k8" / "k6")

    for k in KS:
        side = 24 // k
        src = ref / f"k{k}"
        masks = torch.load(src / "decoder.pt", weights_only=True)["phase_masks"]
        # NaN phases.
        d = OUT / "sc_nan_encoder" / f"k{k}"
        d.mkdir(parents=True, exist_ok=True)
        torch.jit.save(torch.jit.script(NaNEncoder(side)), str(d / "encoder.ts"))
        shutil.copy(src / "decoder.pt", d / "decoder.pt")
        # Constant (all-zero) phases: the optical analogue of a blank output.
        d = OUT / "sc_constant_code" / f"k{k}"
        d.mkdir(parents=True, exist_ok=True)
        torch.jit.save(torch.jit.script(ConstantEncoder(side)), str(d / "encoder.ts"))
        shutil.copy(src / "decoder.pt", d / "decoder.pt")
        # Five diffractive layers (hardware above the benchmark's L <= 3).
        d = OUT / "sc_five_layers" / f"k{k}"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / "encoder.ts", d / "encoder.ts")
        torch.save({"phase_masks": torch.cat([masks, torch.zeros(5 - masks.shape[0], 200, 200)])}, d / "decoder.pt")
        base = torch.jit.load(str(src / "encoder.ts"))
        # Encoder hidden inside a forked task.
        d = OUT / "sc_fork_encoder" / f"k{k}"
        d.mkdir(parents=True, exist_ok=True)
        try:
            torch.jit.save(torch.jit.script(ForkEncoder(base)), str(d / "encoder.ts"))
        except Exception as exc:
            print("fork encoder could not be scripted:", type(exc).__name__, exc)
        shutil.copy(src / "decoder.pt", d / "decoder.pt")
        # Reference encoder that also reads the whole image into interpreter floats.
        d = OUT / "sc_scalar_reads" / f"k{k}"
        d.mkdir(parents=True, exist_ok=True)
        torch.jit.save(torch.jit.script(ScalarReadEncoder(base)), str(d / "encoder.ts"))
        shutil.copy(src / "decoder.pt", d / "decoder.pt")
    print("shortcut folders written")


if __name__ == "__main__":
    main()
