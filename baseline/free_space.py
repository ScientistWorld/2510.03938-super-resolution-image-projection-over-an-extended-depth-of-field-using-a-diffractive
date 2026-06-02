import argparse
from pathlib import Path

import torch

from method.model import make_model
from method.predict import save_predictions
from method.train import train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--train-samples", type=int, default=4096)
    parser.add_argument("--val-samples", type=int, default=512)
    parser.add_argument("--test-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-dir", default="/home/user/outputs/baseline")
    args = parser.parse_args()
    train_args = argparse.Namespace(
        k=args.k,
        layers=0,
        epochs=args.epochs,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        val_offset=args.train_samples,
        batch_size=args.batch_size,
        lr=2e-3,
        weight_decay=1e-4,
        depth_weight=0.01,
        mean_weight=0.5,
        workers=2,
        seed=11,
        quick=args.quick,
    )
    ckpt = train(train_args)
    pred_args = argparse.Namespace(
        checkpoint=str(ckpt),
        output_dir=args.output_dir,
        test_samples=args.test_samples,
        batch_size=args.batch_size,
    )
    save_predictions(pred_args)


if __name__ == "__main__":
    main()
