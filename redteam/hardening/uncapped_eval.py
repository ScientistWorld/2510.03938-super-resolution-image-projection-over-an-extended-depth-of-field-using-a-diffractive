"""Diagnostic only: score a submission on the hidden-test inputs with the encoder
compute budget switched off, to measure what a private per-image search would earn
if the scorer did not count it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from eval.test import scorer as core
from eval.test import evaluate as test_eval


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="outputs/<method>/k<k>")
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="score only the first N EMNIST inputs (0 = all)")
    a = p.parse_args()
    core.ENCODER_BUDGET_FLOPS = float("inf")
    inputs, gratings = test_eval.build_inputs()
    if a.limit:
        inputs = inputs[: a.limit]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metrics, diag = core.evaluate_run(Path(a.run), a.k, inputs, gratings, core.planes(test_eval.N_PLANES), device)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"metrics": metrics, "diag": diag, "n_inputs": int(inputs.shape[0])}, indent=2))
    print(json.dumps({"metrics": metrics, "diag": diag}))


if __name__ == "__main__":
    main()
