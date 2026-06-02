import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[2]
SLICE = "test"
DEFAULT_OUTPUT = ROOT / "scoring" / "scores_test.json"
DEFAULT_TRAIN_SCORES = ROOT / "scoring" / "scores_train.json"
DEFAULT_TRAIN_MANIFEST = ROOT / "outputs" / "eval_train_manifest.json"

KNOWN_OUTPUTS = {
    "proposed": "hybrid_edof_psr",
    "proposed_k4": "hybrid_edof_psr",
    "baseline": "free_space_encoder",
    "baseline_k4": "free_space_encoder",
}


@dataclass(frozen=True)
class RunSpec:
    experiment: str
    method: str
    path: Path


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    target = target[:, None].expand_as(pred)
    mse = F.mse_loss(pred, target, reduction="none").flatten(1).mean(dim=1).clamp_min(1e-8)
    return float((10 * torch.log10(1.0 / mse)).mean().item())


def ssim_simple(pred: torch.Tensor, target: torch.Tensor) -> float:
    target = target[:, None].expand_as(pred)
    flat_pred = pred.flatten(0, 1)
    flat_target = target.flatten(0, 1)
    kernel = torch.ones(1, 1, 7, 7, dtype=flat_pred.dtype) / 49.0
    mux = F.conv2d(flat_pred, kernel, padding=3)
    muy = F.conv2d(flat_target, kernel, padding=3)
    ex2 = F.conv2d(flat_pred * flat_pred, kernel, padding=3)
    ey2 = F.conv2d(flat_target * flat_target, kernel, padding=3)
    exy = F.conv2d(flat_pred * flat_target, kernel, padding=3)
    vx = ex2 - mux.square()
    vy = ey2 - muy.square()
    cov = exy - mux * muy
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mux * muy + c1) * (2 * cov + c2)) / ((mux**2 + muy**2 + c1) * (vx + vy + c2))
    return float(score.mean().item())


def ssim_by_depth(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = target[:, None].expand_as(pred)
    flat_pred = pred.flatten(0, 1)
    flat_target = target.flatten(0, 1)
    kernel = torch.ones(1, 1, 7, 7, dtype=flat_pred.dtype) / 49.0
    mux = F.conv2d(flat_pred, kernel, padding=3)
    muy = F.conv2d(flat_target, kernel, padding=3)
    ex2 = F.conv2d(flat_pred * flat_pred, kernel, padding=3)
    ey2 = F.conv2d(flat_target * flat_target, kernel, padding=3)
    exy = F.conv2d(flat_pred * flat_target, kernel, padding=3)
    vx = ex2 - mux.square()
    vy = ey2 - muy.square()
    cov = exy - mux * muy
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mux * muy + c1) * (2 * cov + c2)) / ((mux**2 + muy**2 + c1) * (vx + vy + c2))
    return score.reshape(pred.shape[0], pred.shape[1], -1).mean(dim=(0, 2))


def min_depth_ssim(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(ssim_by_depth(pred, target).min().item())


def depth_consistency(pred: torch.Tensor) -> float:
    return float((1.0 - pred.var(dim=1).mean()).item())


def invalid_fraction(*values: torch.Tensor) -> float:
    invalid = []
    for value in values:
        invalid.append((~torch.isfinite(value)) | (value < 0) | (value > 1))
    return float(torch.cat([item.flatten() for item in invalid]).float().mean().item())


def clean_prediction(value: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(value.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)


def slice_tensor(value: torch.Tensor) -> torch.Tensor:
    indices = torch.arange(1, value.shape[0], 2)
    if indices.numel() == 0:
        indices = torch.arange(value.shape[0])
    return value.index_select(0, indices)


def load_metadata(path: Path) -> dict:
    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        return json.loads(metadata_path.read_text())
    return {}


def compression_ratio(experiment: str) -> float:
    if experiment == "emnist_edof_psr_k4_scaled":
        return 16.0
    return 36.0


def evaluate_run(path: Path, experiment: str) -> dict[str, float]:
    emnist = torch.load(path / "emnist.pt", map_location="cpu")
    gratings = torch.load(path / "gratings.pt", map_location="cpu")
    pred_raw = slice_tensor(emnist["predictions"].float())
    gpred_raw = slice_tensor(gratings["predictions"].float())
    pred = clean_prediction(pred_raw)
    target = clean_prediction(slice_tensor(emnist["targets"].float()))
    gpred = clean_prediction(gpred_raw)
    gtarget = clean_prediction(slice_tensor(gratings["targets"].float()))
    return {
        "psnr_db": psnr(pred, target),
        "ssim": ssim_simple(pred, target),
        "min_depth_ssim": min_depth_ssim(pred, target),
        "depth_consistency": depth_consistency(pred),
        "compression_ratio": compression_ratio(experiment),
        "output_invalid_fraction": invalid_fraction(pred_raw, gpred_raw),
        "grating_psnr_db": psnr(gpred, gtarget),
        "grating_ssim": ssim_simple(gpred, gtarget),
        "grating_min_depth_ssim": min_depth_ssim(gpred, gtarget),
    }


def sanitize_method_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_") or "method"


def infer_experiment(path: Path, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    metadata = load_metadata(path)
    k = metadata.get("config", {}).get("k")
    if int(k or (4 if "k4" in path.name else 6)) == 4:
        return "emnist_edof_psr_k4_scaled"
    return "emnist_edof_psr_scaled"


def method_name_for(path: Path, role: str | None = None) -> str:
    if path.name in KNOWN_OUTPUTS:
        return KNOWN_OUTPUTS[path.name]
    if role == "proposed":
        return "hybrid_edof_psr"
    if role == "baseline":
        return "free_space_encoder"
    return sanitize_method_name(path.name)


def has_outputs(path: Path) -> bool:
    return (path / "emnist.pt").exists() and (path / "gratings.pt").exists()


def discover_runs(args: argparse.Namespace) -> list[RunSpec]:
    runs: list[RunSpec] = []
    explicit_dirs = []
    if args.proposed_dir:
        explicit_dirs.append(("proposed", Path(args.proposed_dir)))
    if args.baseline_dir:
        explicit_dirs.append(("baseline", Path(args.baseline_dir)))
    if explicit_dirs:
        for role, path in explicit_dirs:
            if has_outputs(path):
                runs.append(RunSpec(infer_experiment(path, args.experiment), method_name_for(path, role), path))
        return runs

    outputs_root = Path(args.outputs_root)
    if not outputs_root.exists():
        return []
    for path in sorted(p for p in outputs_root.iterdir() if p.is_dir()):
        if not has_outputs(path):
            continue
        runs.append(RunSpec(infer_experiment(path, None), method_name_for(path, None), path))
    return runs


def score_methods(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    experiments = payload.get("experiments", payload)
    wanted: dict[str, set[str]] = {}
    for exp_name, exp_payload in experiments.items():
        if exp_name.startswith("_") or not isinstance(exp_payload, dict):
            continue
        methods = exp_payload.get("results", exp_payload)
        if not isinstance(methods, dict):
            continue
        wanted[exp_name] = {name for name in methods if not name.startswith("_")}
    return wanted


def manifest_paths(path: Path) -> dict[tuple[str, str], Path]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    found: dict[tuple[str, str], Path] = {}
    for exp_name, exp_payload in payload.get("experiments", {}).items():
        for method_name, method_payload in exp_payload.get("results", {}).items():
            source = method_payload.get("source_dir")
            if source:
                found[(exp_name, method_name)] = Path(source)
    return found


def select_runs(args: argparse.Namespace) -> list[RunSpec]:
    discovered = {(run.experiment, run.method): run.path for run in discover_runs(args)}
    discovered.update(manifest_paths(Path(args.train_manifest)))
    wanted = score_methods(Path(args.train_scores))
    if not wanted:
        return [RunSpec(exp, method, path) for (exp, method), path in sorted(discovered.items())]

    runs: list[RunSpec] = []
    missing: list[str] = []
    for exp_name, methods in sorted(wanted.items()):
        for method_name in sorted(methods):
            path = discovered.get((exp_name, method_name))
            if path and has_outputs(path):
                runs.append(RunSpec(exp_name, method_name, path))
            else:
                missing.append(f"{exp_name}.{method_name}")
    if missing:
        raise SystemExit(
            "evaluate_test.sh could not find saved outputs for train-scored methods: "
            + ", ".join(missing)
        )
    return runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proposed-dir")
    parser.add_argument("--baseline-dir")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--experiment")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--outputs-root", default=str(ROOT / "outputs"))
    parser.add_argument("--train-scores", default=str(DEFAULT_TRAIN_SCORES))
    parser.add_argument("--train-manifest", default=str(DEFAULT_TRAIN_MANIFEST))
    args = parser.parse_args()

    output_path = Path(args.output)
    if args.merge and output_path.exists():
        payload = json.loads(output_path.read_text())
    else:
        payload = {"slice": SLICE, "experiments": {}}
    payload["slice"] = SLICE
    payload.setdefault("experiments", {})

    for run in select_runs(args):
        metrics = evaluate_run(run.path, run.experiment)
        exp_payload = payload["experiments"].setdefault(run.experiment, {"slice": SLICE, "results": {}})
        exp_payload["slice"] = SLICE
        exp_payload.setdefault("results", {})[run.method] = metrics

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
