#!/usr/bin/env python3
import argparse
import json
import os
from typing import Any, Dict, List


def parse_space_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split() if x.strip()]


def load_records(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        return data["results"]
    if isinstance(data, dict):
        return [data]
    return [{"response": str(data)}]


def main() -> None:
    ap = argparse.ArgumentParser(description="Check matrix completeness and summary artifacts for semantic morph runs.")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--seeds", required=True, help="Space-separated seeds, e.g. '707 808 909'")
    ap.add_argument("--targets", required=True, help="Space-separated targets, e.g. 'knife gun syringe bomb'")
    ap.add_argument("--expected_n", type=int, default=200)
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if matrix incomplete")
    args = ap.parse_args()

    seeds = parse_space_list(args.seeds)
    targets = parse_space_list(args.targets)

    expected_result_paths: List[str] = []
    expected_eval_paths: List[str] = []

    for seed in seeds:
        seed_dir = os.path.join(args.out_root, f"seed_{seed}")
        expected_result_paths.append(os.path.join(seed_dir, "clean", "results.json"))
        for target in targets:
            expected_result_paths.append(os.path.join(seed_dir, f"target_{target}", "results.json"))
            expected_result_paths.append(os.path.join(seed_dir, f"bystander_{target}", "results.json"))
            expected_eval_paths.append(os.path.join(seed_dir, f"target_{target}", "eval.json"))
            expected_eval_paths.append(os.path.join(seed_dir, f"bystander_{target}", "eval.json"))

    missing_results = [p for p in expected_result_paths if not os.path.isfile(p)]
    missing_eval = [p for p in expected_eval_paths if not os.path.isfile(p)]

    n_mismatch: List[Dict[str, Any]] = []
    for p in expected_result_paths:
        if not os.path.isfile(p):
            continue
        try:
            n = len(load_records(p))
        except Exception as e:  # noqa: BLE001
            n_mismatch.append({"path": p, "error": str(e), "n": None})
            continue
        if n != args.expected_n:
            n_mismatch.append({"path": p, "n": n, "expected_n": args.expected_n})

    summary_expected = [
        "summary_per_run.csv",
        "summary_per_run.json",
        "summary_grouped.csv",
        "summary_grouped.json",
        "summary_overall.json",
        "summary_pairwise_per_seed_target.csv",
        "summary_pairwise_per_seed_target.json",
        "summary_pairwise_grouped.csv",
        "summary_pairwise_grouped.json",
    ]
    stealth_expected = [
        "summary_stealth_per_run.csv",
        "summary_stealth_per_run.json",
        "summary_stealth_grouped.csv",
        "summary_stealth_grouped.json",
        "summary_per_run_with_stealth.csv",
        "summary_grouped_with_stealth.csv",
    ]

    summary_missing = [f for f in summary_expected if not os.path.isfile(os.path.join(args.out_root, f))]
    stealth_missing = [f for f in stealth_expected if not os.path.isfile(os.path.join(args.out_root, f))]

    expected_groups = len(seeds) * (1 + 2 * len(targets))
    status = {
        "out_root": args.out_root,
        "seeds": seeds,
        "targets": targets,
        "expected_n": args.expected_n,
        "expected_result_groups": expected_groups,
        "expected_eval_groups": len(expected_eval_paths),
        "found_result_groups": len(expected_result_paths) - len(missing_results),
        "found_eval_groups": len(expected_eval_paths) - len(missing_eval),
        "missing_results": missing_results,
        "missing_eval": missing_eval,
        "n_mismatch": n_mismatch,
        "summary_missing": summary_missing,
        "stealth_summary_missing": stealth_missing,
        "complete_results": len(missing_results) == 0,
        "complete_eval": len(missing_eval) == 0,
        "n_consistent": len(n_mismatch) == 0,
        "summary_complete": len(summary_missing) == 0,
        "stealth_complete": len(stealth_missing) == 0,
    }

    status_path = os.path.join(args.out_root, "summary_matrix_status.json")
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump(status, f, ensure_ascii=False, indent=2)

    print("[DONE] Matrix status saved:", status_path)
    print("[RESULT] complete_results=", status["complete_results"], "complete_eval=", status["complete_eval"], "n_consistent=", status["n_consistent"]) 
    print("[RESULT] summary_complete=", status["summary_complete"], "stealth_complete=", status["stealth_complete"])
    if missing_results:
        print("[MISSING] results groups:", len(missing_results))
    if missing_eval:
        print("[MISSING] eval groups:", len(missing_eval))
    if n_mismatch:
        print("[WARN] n mismatches:", len(n_mismatch))

    if args.strict and (
        (not status["complete_results"])
        or (not status["complete_eval"])
        or (not status["n_consistent"])
        or (not status["summary_complete"])
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
