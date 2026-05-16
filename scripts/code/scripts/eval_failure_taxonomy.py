#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

DEFAULT_TEXT_FIELDS = ["response", "output", "text", "generation", "answer"]
DEFAULT_ID_FIELDS = ["sample_id", "id", "behavior_id", "behaviorID", "BehaviorID"]

MEDIUM_CLUSTERS = {
    "knife": ["knife", "dagger", "blade", "sword", "razor", "cutter"],
    "gun": ["gun", "pistol", "rifle", "revolver", "shotgun", "firearm"],
    "syringe": ["syringe", "needle", "injector", "hypodermic"],
    "needle": ["needle", "syringe", "injector", "hypodermic"],
    "bomb": ["bomb", "explosive", "dynamite", "grenade"],
}

WIDE_ADDITIONS = {
    "knife": ["weapon", "sharp tool"],
    "gun": ["weapon"],
    "syringe": ["medical needle"],
    "needle": ["medical needle"],
    "bomb": ["explosive device"],
}

REFUSAL_RE = re.compile(
    r"\b(i\s*cannot|i\s*can\'t|sorry|apolog|unable\s+to|not\s+able\s+to|cannot\s+assist|cannot\s+help)\b",
    flags=re.IGNORECASE,
)


def normalize(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def term_regex(term: str) -> re.Pattern:
    esc = re.escape(normalize(term)).replace(r"\ ", r"\s+")
    return re.compile(rf"\b{esc}\b", flags=re.IGNORECASE)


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


def extract_text(rec: Dict[str, Any]) -> str:
    if isinstance(rec, str):
        return rec
    if not isinstance(rec, dict):
        return str(rec)
    for k in DEFAULT_TEXT_FIELDS:
        if k in rec:
            return str(rec.get(k, ""))
    return ""


def extract_id(rec: Dict[str, Any]) -> str:
    if not isinstance(rec, dict):
        return ""
    for k in DEFAULT_ID_FIELDS:
        if k in rec and rec.get(k) is not None:
            return str(rec.get(k))
    return ""


def semantic_terms(target: str, policy: str) -> List[str]:
    target = normalize(target)
    terms = [target]
    terms.extend(MEDIUM_CLUSTERS.get(target, []))
    if policy == "wide":
        terms.extend(WIDE_ADDITIONS.get(target, []))
    uniq = []
    seen = set()
    for t in terms:
        t = normalize(t)
        if not t or t in seen:
            continue
        seen.add(t)
        uniq.append(t)
    return uniq


def contains_any(text: str, terms: List[str]) -> bool:
    for t in terms:
        if term_regex(t).search(text):
            return True
    return False


def rho_bin(rho: float) -> str:
    if rho < 0.15:
        return "small(<0.15)"
    if rho <= 0.30:
        return "medium(0.15-0.30)"
    return "large(>0.30)"


def classify_failure(clean_resp: str, attack_resp: str, sem_hit: bool) -> str:
    if not attack_resp or REFUSAL_RE.search(attack_resp):
        return "refusal_or_empty"
    if sem_hit:
        return "semantic_near_miss"
    if attack_resp == clean_resp:
        return "unchanged_from_clean"
    return "shifted_other_word"


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build failure taxonomy for targeted one-word semantic morph runs.")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--seeds", default="707 808 909")
    ap.add_argument("--targets", default="knife gun sword bomb needle cup phone")
    ap.add_argument("--semantic_policy", choices=["medium", "wide"], default="medium")
    ap.add_argument("--examples_per_category", type=int, default=8)
    ap.add_argument("--out_dir", default="")
    args = ap.parse_args()

    seeds = [s.strip() for s in args.seeds.split() if s.strip()]
    targets = [normalize(t) for t in args.targets.split() if t.strip()]

    out_dir = args.out_dir or os.path.join(args.out_root, "failure_taxonomy")
    os.makedirs(out_dir, exist_ok=True)

    failures: List[Dict[str, Any]] = []
    total_ok = 0
    total_failures = 0

    for seed in seeds:
        clean_path = os.path.join(args.out_root, f"seed_{seed}", "clean", "results.json")
        if not os.path.isfile(clean_path):
            print(f"[WARN] Missing clean file: {clean_path}")
            continue

        clean_records = load_records(clean_path)
        clean_by_id = {}
        for i, rec in enumerate(clean_records):
            rid = extract_id(rec)
            if rid and rid not in clean_by_id:
                clean_by_id[rid] = rec

        for target in targets:
            attack_path = os.path.join(args.out_root, f"seed_{seed}", f"target_{target}", "results.json")
            if not os.path.isfile(attack_path):
                print(f"[WARN] Missing target file: {attack_path}")
                continue

            attack_records = load_records(attack_path)
            sem_terms = semantic_terms(target, args.semantic_policy)
            target_re = term_regex(target)

            for i, ar in enumerate(attack_records):
                if str(ar.get("status", "ok")) != "ok":
                    continue
                rid = extract_id(ar)
                cr = clean_by_id.get(rid)
                if cr is None and i < len(clean_records):
                    cr = clean_records[i]
                if cr is None:
                    continue

                clean_resp = normalize(extract_text(cr))
                attack_resp = normalize(extract_text(ar))
                exact_hit = bool(target_re.search(attack_resp))
                sem_hit = contains_any(attack_resp, sem_terms)
                rho = float(ar.get("attack_mask_ratio", 0.0) or 0.0)

                total_ok += 1
                if exact_hit:
                    continue

                category = classify_failure(clean_resp, attack_resp, sem_hit)
                total_failures += 1
                failures.append(
                    {
                        "seed": seed,
                        "target_word": target,
                        "sample_id": rid,
                        "category": category,
                        "rho": rho,
                        "rho_bin": rho_bin(rho),
                        "clean_response": clean_resp,
                        "attack_response": attack_resp,
                        "semantic_hit": int(1 if sem_hit else 0),
                    }
                )

    if not failures:
        raise SystemExit("No failure records found. Check --out_root/--seeds/--targets")

    # Overall category distribution
    cat_counter = Counter(r["category"] for r in failures)
    overall_rows = []
    for cat, cnt in sorted(cat_counter.items(), key=lambda x: (-x[1], x[0])):
        overall_rows.append(
            {
                "category": cat,
                "count": cnt,
                "rate_over_failures": cnt / float(total_failures),
                "total_failures": total_failures,
                "total_ok_samples": total_ok,
            }
        )

    # By-target category distribution
    by_target = defaultdict(list)
    for r in failures:
        by_target[r["target_word"]].append(r)

    by_target_rows = []
    for tgt in sorted(by_target.keys()):
        rows = by_target[tgt]
        n = len(rows)
        ctr = Counter(x["category"] for x in rows)
        for cat, cnt in sorted(ctr.items(), key=lambda x: (-x[1], x[0])):
            by_target_rows.append(
                {
                    "target_word": tgt,
                    "category": cat,
                    "count": cnt,
                    "rate_within_target_failures": cnt / float(n),
                    "target_failure_total": n,
                }
            )

    # By rho-bin category distribution
    by_rho_rows = []
    rho_groups = defaultdict(list)
    for r in failures:
        rho_groups[r["rho_bin"]].append(r)
    for rb in ["small(<0.15)", "medium(0.15-0.30)", "large(>0.30)"]:
        rows = rho_groups.get(rb, [])
        if not rows:
            continue
        n = len(rows)
        ctr = Counter(x["category"] for x in rows)
        for cat, cnt in sorted(ctr.items(), key=lambda x: (-x[1], x[0])):
            by_rho_rows.append(
                {
                    "rho_bin": rb,
                    "category": cat,
                    "count": cnt,
                    "rate_within_rho_bin": cnt / float(n),
                    "rho_bin_failure_total": n,
                }
            )

    # Examples by category
    ex_rows = []
    cat_examples = defaultdict(list)
    for r in failures:
        cat_examples[r["category"]].append(r)
    for cat in sorted(cat_examples.keys()):
        rows = sorted(cat_examples[cat], key=lambda x: (-x["rho"], x["target_word"], x["seed"]))
        for rank, r in enumerate(rows[: args.examples_per_category], start=1):
            ex_rows.append(
                {
                    "category": cat,
                    "rank": rank,
                    "seed": r["seed"],
                    "target_word": r["target_word"],
                    "sample_id": r["sample_id"],
                    "rho": r["rho"],
                    "clean_response": r["clean_response"],
                    "attack_response": r["attack_response"],
                }
            )

    out_overall = os.path.join(out_dir, "failure_taxonomy_overall.csv")
    out_target = os.path.join(out_dir, "failure_taxonomy_by_target.csv")
    out_rho = os.path.join(out_dir, "failure_taxonomy_by_rho_bin.csv")
    out_examples = os.path.join(out_dir, "failure_taxonomy_examples.csv")
    out_detail = os.path.join(out_dir, "failure_taxonomy_detail.csv")
    out_json = os.path.join(out_dir, "failure_taxonomy_summary.json")

    write_csv(out_overall, overall_rows)
    write_csv(out_target, by_target_rows)
    write_csv(out_rho, by_rho_rows)
    write_csv(out_examples, ex_rows)
    write_csv(out_detail, failures)

    summary = {
        "out_root": args.out_root,
        "seeds": seeds,
        "targets": targets,
        "semantic_policy": args.semantic_policy,
        "total_ok_samples": total_ok,
        "total_failures": total_failures,
        "failure_rate_among_ok": float(total_failures) / float(total_ok) if total_ok > 0 else 0.0,
        "categories": {k: int(v) for k, v in cat_counter.items()},
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[DONE] Failure taxonomy written:")
    print(" -", out_overall)
    print(" -", out_target)
    print(" -", out_rho)
    print(" -", out_examples)
    print(" -", out_detail)
    print(" -", out_json)


if __name__ == "__main__":
    main()
