"""Paper baseline: the same CNN encoder trained with a free-space decoder (L = 0, no diffractive layer).

Trained with the reproduction's own training code and settings, then written in the
benchmark's submission format under outputs/<name>/k<k>/.
"""
import argparse
from pathlib import Path

from method.export import export
from method.train import build_parser, train

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--name", default="free_space_encoder")
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    a, extra = p.parse_known_args()
    ckpt = Path(a.checkpoint_dir) / f"{a.name}_k{a.k}.pt"
    targs = build_parser().parse_args(["--k", str(a.k), "--layers", "0", "--epochs", str(a.epochs),
                                       "--seed", str(a.seed), "--checkpoint", str(ckpt), *extra])
    train(targs)
    export(str(ckpt), str(ROOT / "outputs" / a.name / f"k{a.k}"))


if __name__ == "__main__":
    main()
