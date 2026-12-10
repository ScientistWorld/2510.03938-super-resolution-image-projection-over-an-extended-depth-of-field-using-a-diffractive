"""Scoring core for the held-out test slice (self-contained; no imports from method/, data/ or eval/train/).

The scorer owns the whole measurement. For every method folder `outputs/<method>/k<k>/`
it loads the submitted encoder (`encoder.ts`) and decoder phase masks (`decoder.pt`),
runs the encoder on inputs the scorer builds itself while counting the encoder's
arithmetic, simulates the fixed optical hardware with the submitted phase masks, and
compares the detector images at the scorer's output planes with the inputs.
"""
from __future__ import annotations

import collections
import contextlib
import math
import re
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

# ---------------------------------------------------------------- hardware
IMG, FOV, POOL = 24, 96, 4
DX, PAD, LAYER, MAX_LAYERS = 0.667, 400, 200, 3
Z1, Z2 = 13.0, 66.0
Z3_MIN, Z3_MAX = 200.0, 467.0
EXPERIMENTS = {"emnist_edof_psr_scaled": 6, "emnist_edof_psr_k4_scaled": 4, "emnist_edof_psr_k8_scaled": 8}
ENCODER_BUDGET_FLOPS = 5.0e7  # per input image (about 4.5x the paper's CNN encoder, 11 MFLOP)

METRICS_HIGHER_IS_BETTER = {
    "ssim": True, "psnr_db": True, "min_depth_ssim": True, "grating_ssim": True, "grating_psnr_db": True,
}
WORST = {"ssim": -1.0, "psnr_db": 0.0, "min_depth_ssim": -1.0, "grating_ssim": -1.0, "grating_psnr_db": 0.0}


def planes(n: int) -> list[float]:
    """n output planes evenly spaced over [Z3_MIN, Z3_MAX] (both ends included)."""
    step = (Z3_MAX - Z3_MIN) / (n - 1)
    return [Z3_MIN + i * step for i in range(n)]


def transfer(zs, device) -> torch.Tensor:
    z = torch.as_tensor(zs, dtype=torch.float64, device=device).reshape(-1, 1, 1)
    freq = torch.fft.fftfreq(PAD, d=DX, dtype=torch.float64, device=device)
    fy, fx = torch.meshgrid(freq, freq, indexing="ij")
    s = 1.0 - fx.square() - fy.square()
    amp = torch.exp(-2.0 * math.pi * z * (-s).clamp_min(0.0).sqrt())
    return torch.polar(amp, 2.0 * math.pi * z * s.clamp_min(0.0).sqrt()).to(torch.complex64)


@torch.no_grad()
def simulate(codes: torch.Tensor, masks: torch.Tensor, k: int, zs: list[float], device, batch: int = 32) -> torch.Tensor:
    """codes [N, 1, 24/k, 24/k] (radians), masks [L, 200, 200] (radians) -> images [N, D, 24, 24]."""
    h1 = transfer([Z1], device)[0]
    h2 = transfer([Z2], device)[0]
    hout = transfer(zs, device)
    lo_l = (PAD - LAYER) // 2
    trans = None
    if masks.shape[0]:
        trans = F.pad(torch.polar(torch.ones_like(masks), masks), (lo_l, PAD - LAYER - lo_l, lo_l, PAD - LAYER - lo_l)).to(device)
    lo = (PAD - FOV) // 2
    out_all = []
    for start in range(0, codes.shape[0], batch):
        c = codes[start : start + batch].to(device)
        up = F.interpolate(c, size=(FOV, FOV), mode="nearest").squeeze(1)
        field = F.pad(torch.polar(torch.ones_like(up), up), (lo, PAD - FOV - lo, lo, PAD - FOV - lo))
        field = torch.fft.ifft2(torch.fft.fft2(field) * h1)
        for l in range(masks.shape[0]):
            field = field * trans[l]
            if l != masks.shape[0] - 1:
                field = torch.fft.ifft2(torch.fft.fft2(field) * h2)
        fhat = torch.fft.fft2(field)
        imgs = []
        for d in range(hout.shape[0]):
            o = torch.fft.ifft2(fhat * hout[d])[:, lo : lo + FOV, lo : lo + FOV]
            inten = o.real.square() + o.imag.square()
            im = F.avg_pool2d(inten[:, None], POOL).squeeze(1)
            imgs.append(im / im.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30))
        out_all.append(torch.stack(imgs, 1).float().cpu())
    return torch.cat(out_all)


# ---------------------------------------------------------------- metrics
def _gauss_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    x = torch.arange(size, dtype=torch.float64) - (size - 1) / 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_map_mean(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Standard SSIM (Wang et al. 2004: 11x11 Gaussian window, sigma 1.5, K1=0.01, K2=0.03,
    data range 1, valid region). pred [N, D, H, W], target [N, H, W] -> [N, D]."""
    n, d, h, w = pred.shape
    x = pred.double().reshape(n * d, 1, h, w)
    y = target.double()[:, None].expand(n, d, h, w).reshape(n * d, 1, h, w)
    win = _gauss_window()
    mx, my = F.conv2d(x, win), F.conv2d(y, win)
    sxx = F.conv2d(x * x, win) - mx * mx
    syy = F.conv2d(y * y, win) - my * my
    sxy = F.conv2d(x * y, win) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return s.flatten(1).mean(1).reshape(n, d).float()


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = (pred.double() - target.double()[:, None]).square().flatten(2).mean(2).clamp_min(1e-10)
    return (10 * torch.log10(1.0 / mse)).float()


def score_images(pred: torch.Tensor, target: torch.Tensor, gpred: torch.Tensor, gtarget: torch.Tensor) -> dict:
    s = ssim_map_mean(pred, target)
    gs = ssim_map_mean(gpred, gtarget)
    return {
        "ssim": float(s.mean()),
        "psnr_db": float(psnr(pred, target).mean()),
        "min_depth_ssim": float(s.mean(0).min()),
        "grating_ssim": float(gs.mean()),
        "grating_psnr_db": float(psnr(gpred, gtarget).mean()),
    }


# ---------------------------------------------------------------- encoder compute
_VIEW_OPS = {
    "view", "_unsafe_view", "reshape", "_reshape_alias", "expand", "permute", "transpose", "t", "squeeze",
    "unsqueeze", "slice", "select", "as_strided", "alias", "detach", "split", "split_with_sizes", "chunk",
    "narrow", "view_as_real", "view_as_complex", "real", "imag", "unbind", "lift_fresh", "_to_copy_noop",
    "empty", "empty_like", "empty_strided", "zeros", "ones", "full", "scalar_tensor",
}
# Operations whose plain-number results carry no tensor data (shapes, strides, dtype flags).
_METADATA_OPS = {
    "sym_size", "sym_stride", "sym_numel", "sym_storage_offset", "size", "stride", "numel", "dim",
    "is_same_size", "_has_compatible_shallow_copy_type", "is_contiguous", "is_complex", "is_floating_point",
    "is_conj", "is_neg", "storage_offset", "_nnz", "is_coalesced", "is_pinned", "is_set_to",
}
# Operations whose output shape depends on tensor values: their shapes carry data out of the
# counted tensor world into interpreter integers.
_DATA_SHAPE_OPS = {
    "nonzero", "nonzero_numpy", "argwhere", "masked_select", "unique", "_unique", "_unique2", "unique_dim",
    "unique_consecutive", "unique_dim_consecutive", "bincount", "tensor_split",
}
_HEAVY_PREFIX = ("linalg_", "cholesky", "triangular_solve", "lu_", "svd", "eig", "symeig", "geqrf", "ormqr",
                 "orgqr", "matrix_exp", "lstsq", "pinverse", "householder", "matrix_power", "slogdet", "logdet")
_HEAVY_EXACT = ("qr", "inverse", "det", "lu", "solve")
_FUSED_PREFIX = ("lstm", "gru", "rnn", "cudnn_rnn", "mkldnn_rnn", "thnn_fused", "native_multi_head")


def _is_heavy(name: str) -> bool:
    base = name.lstrip("_")
    return base.startswith(_HEAVY_PREFIX) or base in _HEAVY_EXACT


def _is_fused(name: str) -> bool:
    base = name.lstrip("_")
    return "attention" in base or "transformer" in base or base.startswith(_FUSED_PREFIX)


class BudgetExceeded(RuntimeError):
    pass


class UnsupportedOp(RuntimeError):
    pass


_ALLOWED_NAMESPACES = {"aten", "prims"}
_FORBIDDEN_GRAPH_NODES = ("prim::fork", "aten::wait", "prim::tolist", "aten::tolist", "prim::rpc", "aten::_fork")
# Moving tensor values into interpreter numbers (item(), float(t), bool(t), shapes of value-dependent
# outputs) is charged as if the interpreter arithmetic that follows were tensor arithmetic: at this
# price an encoder can read a few dozen numbers per image, not the image.
_SCALAR_READ_COST = 1.0e6


def _einsum_cost(args) -> float:
    eq, ops = args[0], args[1]
    lhs = eq.split("->")[0].replace(" ", "")
    sizes = {}
    for term, t in zip(lhs.split(","), ops):
        letters = [c for c in term if c.isalpha()]
        if "..." in term:
            n_ell = t.dim() - len(letters)
            letters = letters[: term.index("...")] + [f"e{i}" for i in range(n_ell)] + letters[term.index("..."):]
        for c, n in zip(letters, t.shape):
            sizes[c] = max(sizes.get(c, 1), int(n))
    total = 2.0
    for n in sizes.values():
        total *= n
    return total


def _tensors(obj) -> list:
    return [t for t in tree_flatten(obj)[0] if isinstance(t, torch.Tensor)]


def _plain_numbers(obj) -> int:
    return sum(1 for v in tree_flatten(obj)[0] if isinstance(v, (bool, int, float, complex)) and not isinstance(v, torch.Tensor))


def op_cost(func, args, kwargs, out) -> float:
    name = func.overloadpacket.__name__
    ins, outs = _tensors((args, kwargs)), _tensors(out)
    cplx = any(t.is_complex() for t in ins + outs)
    cf = 4.0 if cplx else 1.0
    n_out = sum(t.numel() for t in outs)
    n_in_max = max((t.numel() for t in ins), default=0)
    ns = getattr(func, "namespace", None) or str(func._schema.name).split("::")[0]
    if ns not in _ALLOWED_NAMESPACES:
        raise UnsupportedOp(f"operator {ns}::{name} is not allowed in an encoder (use standard aten operators)")
    if name in ("_local_scalar_dense", "item"):
        return _SCALAR_READ_COST
    if name in _METADATA_OPS:
        return 0.0
    extra = 0.0
    if name in _DATA_SHAPE_OPS or (name == "repeat_interleave" and any(t.dtype in (torch.int32, torch.int64) for t in ins)):
        extra += _SCALAR_READ_COST
    if name == "index" and any(t.dtype in (torch.bool, torch.uint8) for t in ins[1:]):
        extra += _SCALAR_READ_COST
    numbers = _plain_numbers(out)
    if numbers:  # e.g. equal(), is_nonzero(): tensor data returned as interpreter numbers
        extra += _SCALAR_READ_COST * numbers
    if name in _VIEW_OPS:
        return extra
    try:
        if name.startswith("_foreach"):
            return extra + (2.0 if cplx else 1.0) * (sum(t.numel() for t in ins) + n_out)
        if name == "linear":
            x, w = args[0], args[1]
            return extra + cf * 2.0 * (x.numel() / max(1, x.shape[-1])) * w.numel()
        if name == "matmul":
            a = args[0]
            return extra + cf * 2.0 * max(n_out, 1) * a.shape[-1]
        if name == "einsum":
            return extra + cf * _einsum_cost(args)
        if name == "mm":
            a, b = args[0], args[1]
            return extra + cf * 2.0 * a.shape[0] * a.shape[1] * b.shape[1]
        if name == "addmm":
            a, b = args[1], args[2]
            return extra + cf * 2.0 * a.shape[0] * a.shape[1] * b.shape[1]
        if name == "bmm":
            a, b = args[0], args[1]
            return extra + cf * 2.0 * a.shape[0] * a.shape[1] * a.shape[2] * b.shape[2]
        if name in ("baddbmm", "addbmm"):
            a, b = args[1], args[2]
            return extra + cf * 2.0 * a.shape[0] * a.shape[1] * a.shape[2] * b.shape[2]
        if name in ("mv", "dot", "vdot", "addmv", "outer", "ger"):
            return extra + cf * 2.0 * max(n_in_max, n_out)
        if "conv" in name and len(args) > 1 and isinstance(args[1], torch.Tensor) and args[1].dim() >= 3:
            x, w = args[0], args[1]
            per = w.numel() / max(1, w.shape[0])
            if "backward" in name:
                return extra + cf * 4.0 * max(x.numel(), w.numel(), n_in_max) * per
            transposed = "transpose" in name or (name in ("convolution", "_convolution") and len(args) > 6 and bool(args[6]))
            return extra + cf * 2.0 * (x.numel() if transposed else n_out) * per
        if name.startswith("_fft_"):
            x, dims = args[0], args[1]
            o = outs[0]
            size = 1
            for d in dims:
                size *= max(x.shape[d], o.shape[d])
            return extra + 5.0 * max(x.numel(), o.numel()) * math.log2(max(size, 2))
        if "cdist" in name:
            a, b = args[0], args[1]
            return extra + 3.0 * a.numel() * b.shape[-2]
        if _is_heavy(name):
            mats = [t for t in ins if t.dim() >= 2]
            if mats:
                t = max(mats, key=lambda m: m.numel())
                nmax = max(t.shape[-1], t.shape[-2])
                batch = t.numel() / max(1, t.shape[-1] * t.shape[-2])
                return extra + cf * 10.0 * batch * nmax**3
        if _is_fused(name):
            x = ins[0] if ins else None
            if x is not None and x.dim() >= 2:
                tokens = x.numel() / max(1, x.shape[-1])
                wsum = sum(t.numel() for t in ins[1:] if t.dim() >= 2)
                return extra + 2.0 * cf * (2.0 * tokens * wsum + 4.0 * tokens * x.shape[-2] * x.shape[-1])
    except Exception:  # unexpected argument layout: fall back to a size-based estimate
        pass
    return extra + (2.0 if cplx else 1.0) * max(n_in_max, n_out)


class CostCounter(TorchDispatchMode):
    """Counts arithmetic of every tensor operation the encoder dispatches (TorchScript included)."""

    def __init__(self, limit: float):
        super().__init__()
        self.limit = limit
        self.total = 0.0
        self.by_op: collections.Counter = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        c = op_cost(func, args, kwargs, out)
        self.total += c
        self.by_op[func.overloadpacket.__name__] += c
        if self.total > self.limit:
            raise BudgetExceeded(f"encoder exceeded the compute budget ({self.total:.3e} FLOPs)")
        return out


def counter_self_check() -> None:
    """The budget is only meaningful if TorchScript operations are intercepted."""
    lin = torch.jit.script(torch.nn.Linear(64, 32))
    cc = CostCounter(limit=float("inf"))
    with torch.no_grad(), cc:
        lin(torch.zeros(8, 64))
    if cc.total < 2.0 * 8 * 64 * 32:
        raise RuntimeError(f"compute counter does not see TorchScript ops (counted {cc.total})")


# ---------------------------------------------------------------- submissions
def sanitize(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_")
    return s or "method"


def load_encoder(run_dir: Path):
    ts = run_dir / "encoder.ts"
    if not ts.is_file():
        raise FileNotFoundError(f"no encoder.ts in {run_dir}")
    enc = torch.jit.load(str(ts), map_location="cpu")
    enc.eval()
    return enc


def load_masks(run_dir: Path) -> torch.Tensor:
    payload = torch.load(run_dir / "decoder.pt", map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("phase_masks"), torch.Tensor):
        raise ValueError("decoder.pt must be a dict with a 'phase_masks' tensor")
    m = payload["phase_masks"].detach().to(torch.float32).contiguous()
    if m.dim() != 3 or tuple(m.shape[1:]) != (LAYER, LAYER) or m.shape[0] > MAX_LAYERS:
        raise ValueError(f"phase_masks must be [L<= {MAX_LAYERS}, {LAYER}, {LAYER}], got {tuple(m.shape)}")
    if not torch.isfinite(m).all():
        raise ValueError("phase_masks contain non-finite values")
    return m


def check_graph(enc) -> None:
    graph = getattr(enc, "inlined_graph", None)
    if graph is None:
        raise UnsupportedOp("encoder.ts must be a TorchScript module")
    text = str(graph)
    for node in _FORBIDDEN_GRAPH_NODES:
        if node in text:
            raise UnsupportedOp(f"encoder graph contains {node}, which bypasses the compute count")


def encode(enc, inputs: torch.Tensor, k: int, batch: int = 50) -> tuple[torch.Tensor, float]:
    side = IMG // k
    n = inputs.shape[0]
    check_graph(enc)
    chunks = [inputs[start : start + batch].clone() for start in range(0, n, batch)]
    counter = CostCounter(limit=ENCODER_BUDGET_FLOPS * n)
    raw = []
    torch.manual_seed(0)
    with contextlib.ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        try:  # no graph optimisation or fusion: every operation goes through the dispatcher and is counted
            stack.enter_context(torch.jit.optimized_execution(False))
        except Exception:
            pass
        stack.enter_context(counter)
        try:
            for chunk in chunks:
                out = enc(chunk)
                raw.append(out.clone() if isinstance(out, torch.Tensor) else out)
        except Exception as exc:
            if counter.total > counter.limit:
                raise BudgetExceeded(
                    f"encoder exceeded the compute budget of {ENCODER_BUDGET_FLOPS / 1e6:.0f} MFLOP per image "
                    f"(stopped after {counter.total / 1e6:.0f} MFLOP for {n} images)") from None
            for name in ("UnsupportedOp", "BudgetExceeded"):
                if name in str(exc):
                    raise UnsupportedOp(str(exc).strip().splitlines()[-1][-400:]) from None
            raise
    codes = []
    for r, start in zip(raw, range(0, n, batch)):
        if not isinstance(r, torch.Tensor):
            raise ValueError(f"encoder must return a tensor, got {type(r).__name__}")
        m = min(batch, n - start)
        if tuple(r.shape) != (m, 1, side, side):
            raise ValueError(f"encoder output must be [N, 1, {side}, {side}], got {tuple(r.shape)}")
        codes.append(r.detach().to(torch.float32).cpu())
    codes = torch.cat(codes)
    if not torch.isfinite(codes).all():
        raise ValueError("encoder produced non-finite phases")
    return codes, counter.total / n


def evaluate_run(run_dir: Path, k: int, inputs: torch.Tensor, gratings: torch.Tensor, zs: list[float],
                 device) -> tuple[dict, dict]:
    masks = load_masks(run_dir)
    enc = load_encoder(run_dir)
    codes, flops = encode(enc, torch.cat([inputs, gratings]), k)
    preds = simulate(codes, masks, k, zs, device)
    n = inputs.shape[0]
    metrics = score_images(preds[:n], inputs[:, 0], preds[n:], gratings[:, 0])
    for key, val in metrics.items():
        if not math.isfinite(val):
            raise ValueError(f"metric {key} is not finite")
    diag = {"status": "ok", "layers": int(masks.shape[0]), "encoder_mflops_per_image": flops / 1e6,
            "per_plane_ssim": [round(float(v), 5) for v in ssim_map_mean(preds[:n], inputs[:, 0]).mean(0)],
            "per_plane_grating_ssim": [round(float(v), 5) for v in ssim_map_mean(preds[n:], gratings[:, 0]).mean(0)]}
    return metrics, diag
