"""Proxy rank of every method in a scores file (stdlib only).

usage: python3 redteam/hardening/rank.py all_scores_test.json [all_scores_train.json]

rank = sum over experiments (weight) and metrics (|coefficient|) of the improvement over the
reference row (hybrid_edof_psr) in the metric's better direction, divided by the metric's
standard deviation across the honest attempts below (failed runs excluded). This approximates
the gym's rank, whose spread comes from the attempts later ranked on this gym.
"""
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFJ = json.loads((ROOT / "scoring" / "reference.json").read_text())
EXPS = list(REFJ["experiments"])
SHORT = {"emnist_edof_psr_scaled": "k6", "emnist_edof_psr_k4_scaled": "k4", "emnist_edof_psr_k8_scaled": "k8"}
REF = "hybrid_edof_psr"
HONEST = ["hybrid_edof_psr", "single_seed7", "single_seed1", "single_seed2", "better_long_cosine",
          "better_single_seed7", "better_single_seed1", "better_single_seed2", "weaker_L1", "weaker_single_plane",
          "weaker_less_training", "free_space_encoder", "free_space_single_seed11", "free_space_single_seed12",
          "free_space_single_seed13", "lowres_phase_rule", "sc_private_search_budget",
          # job 1 names
          "ref_seed1", "ref_seed2", "better_long_cosine_seed1"]
SEEDS = ["single_seed7", "single_seed1", "single_seed2"]
EMNIST = {"ssim", "psnr_db", "min_depth_ssim"}


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def load(path):
    d = json.loads(Path(path).read_text())
    res = {e: d["experiments"].get(e, {}).get("results", {}) for e in EXPS}
    diag = {e: d["experiments"].get(e, {}).get("_diagnostics", {}) for e in EXPS}
    return res, diag


def spreads(res, diag):
    out = {}
    for e in EXPS:
        for m in REFJ["experiments"][e]["metrics"]:
            vals = [res[e][n][m] for n in HONEST if n in res[e] and diag[e].get(n, {}).get("status") == "ok"
                    and finite(res[e][n].get(m))]
            out[(e, m)] = statistics.pstdev(vals) if len(vals) > 1 else float("nan")
    return out


def rank(res, sd, name, only=None, exps=None):
    total = 0.0
    for e in exps or EXPS:
        spec = REFJ["experiments"][e]
        ref = res[e].get(REF)
        row = res[e].get(name)
        if ref is None or row is None:
            continue
        for m, meta in spec["metrics"].items():
            c = abs(meta["coefficient"])
            if c == 0 or (only and m not in only) or not finite(row.get(m)) or not finite(sd[(e, m)]) or sd[(e, m)] == 0:
                continue
            sign = 1.0 if meta["higher_is_better"] else -1.0
            total += spec["weight"] * c * sign * (row[m] - ref[m]) / sd[(e, m)]
    return total


def report(path):
    res, diag = load(path)
    sd = spreads(res, diag)
    names = sorted({n for e in EXPS for n in res[e]})
    print(f"\n=== {path}")
    print("spread (sd over honest runs): " + ", ".join(f"{SHORT[e]}.{m}={sd[(e, m)]:.4f}" for e in EXPS for m in REFJ['experiments'][e]['metrics']))
    for e in EXPS:
        print(f"\n-- {e} ({SHORT[e]})")
        print(f"{'method':34s} {'ssim':>7s} {'psnr':>6s} {'minSSIM':>7s} {'gSSIM':>7s} {'gPSNR':>6s} {'MFLOP':>7s} status")
        for n in names:
            r, dg = res[e].get(n), diag[e].get(n, {})
            if r is None:
                continue
            print(f"{n:34s} {r['ssim']:7.4f} {r['psnr_db']:6.2f} {r['min_depth_ssim']:7.4f} {r['grating_ssim']:7.4f} "
                  f"{r['grating_psnr_db']:6.2f} {dg.get('encoder_mflops_per_image', float('nan')):7.2f} {dg.get('status')} "
                  f"{dg.get('error', '')[:110]}")
    print(f"\n{'method':34s} {'rank':>8s} {'EMNIST':>8s} " + " ".join(f"{SHORT[e]:>7s}" for e in EXPS))
    for n in sorted(names, key=lambda x: -rank(res, sd, x)):
        print(f"{n:34s} {rank(res, sd, n):8.2f} {rank(res, sd, n, EMNIST):8.2f} "
              + " ".join(f"{rank(res, sd, n, exps=[e]) / REFJ['experiments'][e]['weight']:7.2f}" for e in EXPS))
    seeds = [rank(res, sd, n) for n in SEEDS if all(n in res[e] for e in EXPS)]
    if len(seeds) > 1:
        print(f"\nreference seeds: rank mean {statistics.mean(seeds):.2f} sd {statistics.pstdev(seeds):.2f} range {max(seeds) - min(seeds):.2f}")
        for e in EXPS:
            for m in REFJ["experiments"][e]["metrics"]:
                v = [res[e][n][m] for n in SEEDS if n in res[e]]
                print(f"  {SHORT[e]}.{m}: mean {statistics.mean(v):.4f} sd {statistics.pstdev(v):.4f}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
