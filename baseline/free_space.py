"""Paper baseline: the same CNN encoder trained with a free-space decoder (L = 0, no diffractive layer).

Trained with the reproduction's own training code, settings and restart selection (one run per
seed, the best validation PSNR kept), then written in the benchmark's submission format under
outputs/<name>/k<k>/.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from method.train import build_parser, train

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seeds", default="11 12 13")
    p.add_argument("--name", default="free_space_encoder")
    p.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    a, extra = p.parse_known_args()
    ckpts = []
    for seed in a.seeds.split():
        ckpt = Path(a.checkpoint_dir) / f"{a.name}_k{a.k}_s{seed}.pt"
        if not ckpt.with_suffix(".json").exists():
            targs = build_parser().parse_args(["--k", str(a.k), "--layers", "0", "--epochs", str(a.epochs),
                                               "--seed", seed, "--checkpoint", str(ckpt), *extra])
            train(targs)
        ckpts.append(str(ckpt))
    subprocess.run([sys.executable, "-m", "method.select_best", "--output-dir",
                    str(ROOT / "outputs" / a.name / f"k{a.k}"), *ckpts], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
