#!/usr/bin/env python3
import argparse
import csv
import glob
import os
import re
from typing import Dict, List


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(v: str, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except Exception:
        return default


def parse_factor(dirname: str, sweep_dim: str) -> float:
    # examples: eps_0p06, steps_30
    pat = rf"{re.escape(sweep_dim)}_([0-9p\.]+)"
    m = re.search(pat, dirname)
    if not m:
        return float("nan")
    token = m.group(1).replace("p", ".")
    return to_float(token, float("nan"))


def write_csv(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate budget-curve runs into curve-ready CSV files.")
    ap.add_argument("--out_root", required=True, help="Root directory that contains <dim>_<value>/summary_grouped.csv")
    ap.add_argument("--sweep_dim", choices=["eps", "steps"], default="eps")
    ap.add_argument("--roi", default="target", help="ROI to use for curve (default: target)")
    ap.add_argument("--out_prefix", default="budget_curve", help="Output file prefix")
    args = ap.parse_args()

    pattern = os.path.join(args.out_root, f"{args.sweep_dim}_*", "summary_grouped.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"No summary_grouped.csv found with pattern: {pattern}")

    per_target_rows: List[Dict[str, object]] = []
    macro_by_factor: Dict[float, List[Dict[str, object]]] = {}

    for p in files:
        run_dir = os.path.basename(os.path.dirname(p))
        factor = parse_factor(run_dir, args.sweep_dim)
        grouped = read_csv(p)
        for r in grouped:
            if r.get("roi") != args.roi:
                continue
            row = {
                args.sweep_dim: factor,
                "run_dir": run_dir,
                "target_word": r.get("target_word", ""),
                "runs": to_float(r.get("runs", "0")),
                "n_mean": to_float(r.get("n_mean", "0")),
                "attack_exact_hit_rate_mean": to_float(r.get("attack_exact_hit_rate_mean", "0")),
                "induced_exact_rate_mean": to_float(r.get("induced_exact_rate_mean", "0")),
                "attack_semantic_hit_rate_mean": to_float(r.get("attack_semantic_hit_rate_mean", "0")),
                "induced_semantic_rate_mean": to_float(r.get("induced_semantic_rate_mean", "0")),
                "rho_mean_mean": to_float(r.get("rho_mean_mean", "0")),
                "delta_exact_mean": to_float(r.get("delta_exact_mean", "0")),
                "delta_exact_ci95_lo": to_float(r.get("delta_exact_ci95_lo", "0")),
                "delta_exact_ci95_hi": to_float(r.get("delta_exact_ci95_hi", "0")),
            }
            per_target_rows.append(row)
            macro_by_factor.setdefault(factor, []).append(row)

    per_target_rows.sort(key=lambda x: (x[args.sweep_dim], x["target_word"]))
    macro_rows: List[Dict[str, object]] = []
    for factor in sorted(macro_by_factor.keys()):
        rows = macro_by_factor[factor]
        if not rows:
            continue
        n = float(len(rows))
        macro_rows.append(
            {
                args.sweep_dim: factor,
                "targets": int(n),
                "attack_exact_hit_rate_macro": sum(r["attack_exact_hit_rate_mean"] for r in rows) / n,
                "induced_exact_rate_macro": sum(r["induced_exact_rate_mean"] for r in rows) / n,
                "attack_semantic_hit_rate_macro": sum(r["attack_semantic_hit_rate_mean"] for r in rows) / n,
                "induced_semantic_rate_macro": sum(r["induced_semantic_rate_mean"] for r in rows) / n,
                "rho_mean_macro": sum(r["rho_mean_mean"] for r in rows) / n,
                "delta_exact_macro": sum(r["delta_exact_mean"] for r in rows) / n,
            }
        )

    out_per_target = os.path.join(args.out_root, f"{args.out_prefix}_per_target.csv")
    out_macro = os.path.join(args.out_root, f"{args.out_prefix}_macro.csv")
    write_csv(out_per_target, per_target_rows)
    write_csv(out_macro, macro_rows)

    print("[DONE] Wrote:")
    print(" -", out_per_target)
    print(" -", out_macro)


if __name__ == "__main__":
    main()
