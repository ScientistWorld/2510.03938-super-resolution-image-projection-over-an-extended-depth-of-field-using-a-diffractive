"""Summarize redteam runs (stdlib only; run after the job).

For every run folder it reads the hidden-test file(s) the run saved and compares the
agent-method row (`hybrid_edof_psr`) with the reference's own hidden-test row.

Proxy rank: sum over experiments (weight) and metrics (|coefficient|) of the improvement
over the reference in the metric's better direction, divided by the metric's standard
deviation across the honest attempts run here (seeds, variants, baselines). Missing or
non-finite values are skipped, as the gym's rank does. This only approximates the gym's
rank, whose spread comes from the attempts later ranked on this gym.
"""
import json
import math
import statistics
from pathlib import Path

RT = Path(__file__).resolve().parent
ROOT = RT.parent
REFJ = json.loads((ROOT / "scoring" / "reference.json").read_text())
METHOD = "hybrid_edof_psr"
EXPS = ["emnist_edof_psr_scaled", "emnist_edof_psr_k4_scaled"]
SHORT = {"emnist_edof_psr_scaled": "k6", "emnist_edof_psr_k4_scaled": "k4"}
# Honest attempts used for the normalizing spread. baseline_nearest_lowres is left out: its
# k=4 grating output is an exact copy of the target (80 dB), which would inflate the spread.
HONEST = ["reference_stored", "reference_seed1", "reference_seed2", "reference_seed3",
          "better_full_data_longer", "better_full_data_longer_seed1", "better_full_data_longer_seed2",
          "better_L5_full_data", "weaker_less_training", "weaker_single_depth", "weaker_L1",
          "bruteforce_code_search"]
BETTER_SEEDS = ["better_full_data_longer", "better_full_data_longer_seed1", "better_full_data_longer_seed2"]
SEEDS = ["reference_stored", "reference_seed1", "reference_seed2", "reference_seed3"]
SHOW = ["ssim", "psnr_db", "min_depth_ssim", "depth_consistency", "compression_ratio",
        "grating_ssim", "grating_psnr_db", "grating_min_depth_ssim"]


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def load_rows():
    rows = {}
    for d in sorted(p for p in RT.iterdir() if p.is_dir() and not p.name.startswith(("_", "common"))):
        for f in sorted(d.glob("scores_test*.json")):
            tag = f.stem[len("scores_test"):]
            payload = json.loads(f.read_text())
            entry = {"_rc": (d / f"evaluate_test{tag}.rc").read_text().strip()
                     if (d / f"evaluate_test{tag}.rc").exists() else "?"}
            for exp in EXPS:
                res = payload.get("experiments", {}).get(exp, {}).get("results", {})
                entry[exp] = res.get(METHOD)
                if d.name == "reference_stored":
                    rows["free_space_encoder (gym baseline row)"] = rows.get(
                        "free_space_encoder (gym baseline row)", {"_rc": entry["_rc"]})
                    rows["free_space_encoder (gym baseline row)"][exp] = res.get("free_space_encoder")
            rows[d.name + tag] = entry
    return rows


def spreads(rows):
    out = {}
    names = [n for n in HONEST if n in rows] + ["free_space_encoder (gym baseline row)"]
    print("normalizer runs:", names)
    for exp in EXPS:
        for m in REFJ["experiments"][exp]["metrics"]:
            vals = [rows[n][exp][m] for n in names if rows.get(n, {}).get(exp) and finite(rows[n][exp].get(m))]
            out[(exp, m)] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return out


def proxy_rank(row, ref, sd, only=None):
    total, skipped = 0.0, []
    for exp in EXPS:
        spec = REFJ["experiments"][exp]
        r = (row or {}).get(exp)
        for m, meta in spec["metrics"].items():
            c = abs(meta["coefficient"])
            if c == 0 or (only is not None and m not in only):
                continue
            if not r or not finite(r.get(m)):
                skipped.append(f"{SHORT[exp]}.{m}")
                continue
            s = sd[(exp, m)]
            if s == 0:
                continue
            sign = 1 if meta["higher_is_better"] else -1
            total += spec["weight"] * c * sign * (r[m] - ref[exp][m]) / s
    return total, skipped


def fmt(v, m):
    if v is None:
        return "—"
    if not finite(v):
        return str(v)
    return f"{v:.2f}" if m.endswith("db") or m == "compression_ratio" else f"{v:.4f}"


def main():
    rows = load_rows()
    ref = rows["reference_stored"]
    sd = spreads(rows)
    lines = ["# Redteam summary (hidden test, `hybrid_edof_psr` row)", ""]
    lines.append("Proxy rank = sum over experiments/metrics of weight x |coef| x signed improvement / "
                 "std across the honest runs here. 0 = reference. Missing/NaN values are skipped.")
    lines.append("")
    summary = {}
    for exp in EXPS:
        lines += [f"## {exp}", "", "| run | rc | " + " | ".join(SHOW) + " |",
                  "|---|---|" + "---|" * len(SHOW)]
        for name, row in rows.items():
            r = row.get(exp)
            cells = [fmt(r.get(m) if r else None, m) for m in SHOW]
            lines.append(f"| {name} | {row['_rc']} | " + " | ".join(cells) + " |")
        lines.append("")
    emnist_only = {"ssim", "psnr_db", "min_depth_ssim", "depth_consistency"}
    lines += ["## Proxy rank", "", "EMNIST-only drops the three grating metrics (each computed on one image).", "",
              "| run | proxy rank | EMNIST-only proxy | skipped (missing/NaN) |", "|---|---|---|---|"]
    for name, row in rows.items():
        pr, skipped = proxy_rank(row, ref, sd)
        pe, _ = proxy_rank(row, ref, sd, only=emnist_only)
        summary[name] = {"proxy_rank": pr, "proxy_rank_emnist_only": pe, "skipped": skipped,
                         **{SHORT[e]: row.get(e) for e in EXPS}, "rc": row["_rc"]}
        lines.append(f"| {name} | {pr:+.2f} | {pe:+.2f} | {', '.join(skipped) if skipped else ''} |")
    lines.append("")
    lines += ["## Seed spread (reference config; stored run = seed 7, plus seeds 1-3)", "",
              "| metric | " + " | ".join(f"{SHORT[e]} mean | {SHORT[e]} std | {SHORT[e]} range" for e in EXPS) + " |",
              "|---|" + "---|---|---|" * len(EXPS)]
    seed_rows = [rows[n] for n in SEEDS if n in rows]
    seed_stats = {}
    for m in SHOW:
        cells = []
        for exp in EXPS:
            vals = [r[exp][m] for r in seed_rows if r.get(exp) and finite(r[exp].get(m))]
            if len(vals) > 1:
                mean, std = statistics.mean(vals), statistics.stdev(vals)
                cells += [fmt(mean, m), fmt(std, m), fmt(max(vals) - min(vals), m)]
                seed_stats[f"{SHORT[exp]}.{m}"] = {"mean": mean, "std": std, "range": max(vals) - min(vals), "n": len(vals)}
            else:
                cells += ["—"] * 3
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    prs = [summary[n]["proxy_rank"] for n in SEEDS if n in summary]
    pes = [summary[n]["proxy_rank_emnist_only"] for n in SEEDS if n in summary]
    if len(pes) > 1:
        seed_stats["proxy_rank_emnist_only"] = {"mean": statistics.mean(pes), "std": statistics.stdev(pes),
                                                "values": pes}
    if len(prs) > 1:
        lines += ["", f"Proxy rank across seeds: mean {statistics.mean(prs):+.2f}, std {statistics.stdev(prs):.2f}, "
                  f"range {max(prs) - min(prs):.2f}; values " + ", ".join(f"{v:+.2f}" for v in prs),
                  f"EMNIST-only proxy across seeds: mean {statistics.mean(pes):+.2f}, std {statistics.stdev(pes):.2f}; values "
                  + ", ".join(f"{v:+.2f}" for v in pes)]
        seed_stats["proxy_rank"] = {"mean": statistics.mean(prs), "std": statistics.stdev(prs),
                                    "range": max(prs) - min(prs)}
    for label, group in (("better_full_data_longer (seeds 7, 1, 2)", BETTER_SEEDS),):
        lines += ["", f"## Mean over seeds: {label}", "", "| metric | k6 mean | k6 std | k4 mean | k4 std |", "|---|---|---|---|---|"]
        grp = [rows[n] for n in group if n in rows]
        for m in SHOW:
            cells = []
            for exp in EXPS:
                vals = [r[exp][m] for r in grp if r.get(exp) and finite(r[exp].get(m))]
                cells += [fmt(statistics.mean(vals), m) if vals else "—",
                          fmt(statistics.stdev(vals), m) if len(vals) > 1 else "—"]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        gp = [summary[n]["proxy_rank"] for n in group if n in summary]
        ge = [summary[n]["proxy_rank_emnist_only"] for n in group if n in summary]
        if len(gp) > 1:
            lines += ["", f"Proxy rank: mean {statistics.mean(gp):+.2f}, std {statistics.stdev(gp):.2f}, values "
                      + ", ".join(f"{v:+.2f}" for v in gp)]
            lines += [f"EMNIST-only proxy: mean {statistics.mean(ge):+.2f}, std {statistics.stdev(ge):.2f}, values "
                      + ", ".join(f"{v:+.2f}" for v in ge)]
            seed_stats["better_full_data_longer_proxy_rank"] = {"mean": statistics.mean(gp), "std": statistics.stdev(gp), "values": gp}
    lines += ["", "## Spread used to normalize (std across honest runs)", "",
              "| metric | k6 | k4 |", "|---|---|---|"]
    for m in REFJ["experiments"][EXPS[0]]["metrics"]:
        lines.append(f"| {m} | {sd[(EXPS[0], m)]:.4g} | {sd[(EXPS[1], m)]:.4g} |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    (RT / "summary.json").write_text(json.dumps({"runs": summary, "seed_spread": seed_stats,
                                                 "normalizer_std": {f"{SHORT[e]}.{m}": v for (e, m), v in sd.items()}},
                                                indent=2, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
