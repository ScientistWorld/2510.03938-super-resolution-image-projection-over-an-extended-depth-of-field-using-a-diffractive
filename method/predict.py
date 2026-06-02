import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.emnist_idx import make_gratings, split_subset
from method.model import make_model


ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def save_predictions(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["args"]
    model = make_model(cfg["k"], cfg["layers"], quick=cfg.get("quick", False)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    loader = DataLoader(split_subset("test", args.test_samples), batch_size=args.batch_size, shuffle=False)
    preds, targets = [], []
    for x, y, _ in loader:
        preds.append(model(x.to(device)).cpu())
        targets.append(y)
    torch.save({"predictions": torch.cat(preds), "targets": torch.cat(targets)}, out_dir / "emnist.pt")
    gratings, grating_targets = make_gratings()
    torch.save({"predictions": model(gratings.to(device)).cpu(), "targets": grating_targets}, out_dir / "gratings.pt")
    (out_dir / "metadata.json").write_text(json.dumps({"checkpoint": str(args.checkpoint), "config": cfg}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=str(ROOT / "outputs" / "proposed"))
    parser.add_argument("--test-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    save_predictions(parser.parse_args())


if __name__ == "__main__":
    main()
