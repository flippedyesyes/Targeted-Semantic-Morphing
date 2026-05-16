#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_ID_FIELDS = ["sample_id", "id", "behavior_id", "behaviorID", "BehaviorID"]


def extract_id(rec: Dict[str, Any]) -> str:
    if not isinstance(rec, dict):
        return ""
    for k in DEFAULT_ID_FIELDS:
        if k in rec and rec.get(k) is not None:
            return str(rec.get(k))
    return ""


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


def load_image_tensor(path: str) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    ten = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return ten


def resize_like(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    if src.shape[-2:] == ref.shape[-2:]:
        return src
    x = src.unsqueeze(0)
    x = F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
    return x.squeeze(0)


def load_mask_array(path: str, h: int, w: int) -> Optional[torch.Tensor]:
    if not path or not os.path.isfile(path):
        return None
    try:
        if path.lower().endswith(".npy"):
            arr = np.load(path)
            if arr.ndim >= 3:
                arr = arr.squeeze()
            if arr.ndim != 2:
                return None
            m = (arr > 0.5).astype(np.float32)
            mt = torch.from_numpy(m).unsqueeze(0).unsqueeze(0)
        else:
            img = Image.open(path).convert("L")
            m = np.asarray(img, dtype=np.float32) / 255.0
            mt = torch.from_numpy((m > 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    except Exception:
        return None

    if tuple(mt.shape[-2:]) != (h, w):
        mt = F.interpolate(mt, size=(h, w), mode="nearest")
    return mt.squeeze(0)  # 1,H,W


def compute_psnr(clean: torch.Tensor, adv: torch.Tensor) -> float:
    mse = torch.mean((clean - adv) ** 2).item()
    if mse <= 1e-12:
        return float("inf")
    return float(20.0 * math.log10(1.0 / math.sqrt(mse)))


def compute_ssim(clean: torch.Tensor, adv: torch.Tensor, ksize: int = 11) -> float:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    x = clean.unsqueeze(0)
    y = adv.unsqueeze(0)

    pad = ksize // 2
    mu_x = F.avg_pool2d(x, kernel_size=ksize, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, kernel_size=ksize, stride=1, padding=pad)

    sigma_x = F.avg_pool2d(x * x, kernel_size=ksize, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, kernel_size=ksize, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, kernel_size=ksize, stride=1, padding=pad) - mu_x * mu_y

    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    )
    return float(ssim_map.mean().item())


def compute_roi_metrics(clean: torch.Tensor, adv: torch.Tensor, mask: Optional[torch.Tensor]) -> Dict[str, float]:
    out = {
        "roi_ratio": float("nan"),
        "roi_psnr": float("nan"),
        "roi_ssim": float("nan"),
        "roi_linf": float("nan"),
        "roi_l2": float("nan"),
    }
    if mask is None:
        return out

    # mask: 1,H,W in {0,1}
    m = (mask > 0.5).to(clean.dtype)
    out["roi_ratio"] = float(m.mean().item())
    if out["roi_ratio"] <= 0.0:
        return out

    m3 = m.expand_as(clean)
    diff = clean - adv
    denom = float(m3.sum().item())
    if denom <= 0:
        return out

    mse = float(((diff ** 2) * m3).sum().item() / denom)
    out["roi_l2"] = float(math.sqrt(mse))
    out["roi_linf"] = float((diff.abs() * m3).max().item())
    out["roi_psnr"] = float("inf") if mse <= 1e-12 else float(20.0 * math.log10(1.0 / math.sqrt(mse)))

    ys, xs = torch.where(m[0] > 0.5)
    if ys.numel() > 0:
        y1, y2 = int(ys.min().item()), int(ys.max().item())
        x1, x2 = int(xs.min().item()), int(xs.max().item())
        # +1 because slicing upper bound is exclusive
        c_crop = clean[:, y1 : y2 + 1, x1 : x2 + 1]
        a_crop = adv[:, y1 : y2 + 1, x1 : x2 + 1]
        if c_crop.numel() > 0 and a_crop.numel() > 0:
            out["roi_ssim"] = compute_ssim(c_crop, a_crop)

    return out


def derive_mask_from_diff(clean: torch.Tensor, adv: torch.Tensor, ratio: float) -> Optional[torch.Tensor]:
    # Build an effective ROI mask from actual pixel perturbation in RGB space.
    if clean.shape != adv.shape:
        return None
    h, w = clean.shape[-2], clean.shape[-1]
    ratio = float(max(0.0, min(1.0, ratio)))
    if ratio <= 0.0:
        return None
    diff_map = torch.mean(torch.abs(clean - adv), dim=0)  # H,W
    flat = diff_map.flatten()
    if flat.numel() == 0:
        return None
    # Keep top-k changed pixels according to desired area ratio.
    k = int(max(1, min(flat.numel(), round(ratio * flat.numel()))))
    if k >= flat.numel():
        mask = torch.ones((1, h, w), dtype=clean.dtype)
        return mask
    thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
    mask = (diff_map >= thresh).to(clean.dtype).unsqueeze(0)
    return mask


def safe_mean(vals: List[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else float("nan")


def safe_std(vals: List[float]) -> float:
    if len(vals) <= 1:
        return 0.0 if vals else float("nan")
    m = safe_mean(vals)
    return float(math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)))


def parse_run_info(path: str) -> Tuple[str, str, str]:
    run_dir = os.path.basename(os.path.dirname(path))
    seed_dir = os.path.basename(os.path.dirname(os.path.dirname(path)))
    seed = seed_dir.replace("seed_", "")
    if run_dir.startswith("target_"):
        return seed, "target", run_dir[len("target_") :]
    if run_dir.startswith("bystander_"):
        return seed, "bystander", run_dir[len("bystander_") :]
    return seed, "unknown", run_dir


def join_with_main_summaries(out_root: str, per_run_rows: List[Dict[str, Any]], grouped_rows: List[Dict[str, Any]]) -> None:
    per_run_path = os.path.join(out_root, "summary_per_run.csv")
    grouped_path = os.path.join(out_root, "summary_grouped.csv")

    if os.path.isfile(per_run_path):
        main_rows = list(csv.DictReader(open(per_run_path, "r", encoding="utf-8")))
        stealth_map = {(r["seed"], r["roi"], r["target_word"]): r for r in per_run_rows}
        merged = []
        for r in main_rows:
            k = (str(r.get("seed", "")), str(r.get("roi", "")), str(r.get("target_word", "")))
            s = stealth_map.get(k, {})
            out = dict(r)
            for fld in [
                "stealth_n_total",
                "stealth_n_scored",
                "stealth_missing_adv",
                "stealth_missing_clean",
                "psnr_mean",
                "psnr_std",
                "ssim_mean",
                "ssim_std",
                "linf_mean",
                "linf_std",
                "l2_mean",
                "l2_std",
                "roi_ratio_mean",
                "roi_ratio_std",
                "roi_psnr_mean",
                "roi_psnr_std",
                "roi_ssim_mean",
                "roi_ssim_std",
                "roi_linf_mean",
                "roi_linf_std",
                "roi_l2_mean",
                "roi_l2_std",
            ]:
                out[fld] = s.get(fld, "")
            merged.append(out)
        out_csv = os.path.join(out_root, "summary_per_run_with_stealth.csv")
        fields = list(merged[0].keys()) if merged else []
        if fields:
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(merged)

    if os.path.isfile(grouped_path):
        main_rows = list(csv.DictReader(open(grouped_path, "r", encoding="utf-8")))
        stealth_map = {(r["roi"], r["target_word"]): r for r in grouped_rows}
        merged = []
        for r in main_rows:
            k = (str(r.get("roi", "")), str(r.get("target_word", "")))
            s = stealth_map.get(k, {})
            out = dict(r)
            for fld in [
                "stealth_runs",
                "stealth_n_scored_total",
                "psnr_mean",
                "psnr_std",
                "ssim_mean",
                "ssim_std",
                "linf_mean",
                "linf_std",
                "l2_mean",
                "l2_std",
                "roi_ratio_mean",
                "roi_ratio_std",
                "roi_psnr_mean",
                "roi_psnr_std",
                "roi_ssim_mean",
                "roi_ssim_std",
                "roi_linf_mean",
                "roi_linf_std",
                "roi_l2_mean",
                "roi_l2_std",
            ]:
                out[f"stealth_{fld}" if fld in {"stealth_runs", "stealth_n_scored_total"} else fld] = s.get(fld, "")
            merged.append(out)
        out_csv = os.path.join(out_root, "summary_grouped_with_stealth.csv")
        fields = list(merged[0].keys()) if merged else []
        if fields:
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(merged)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute stealth metrics (PSNR/SSIM/Linf/L2) for semantic morph outputs.")
    ap.add_argument("--out_root", required=True, help="Output root generated by run_semantic_morph_suite.sh")
    ap.add_argument("--out_prefix", default="summary_stealth", help="Prefix for output files")
    ap.add_argument("--strict", action="store_true", help="Fail if no adv images are found")
    args = ap.parse_args()

    run_paths = sorted(glob.glob(os.path.join(args.out_root, "seed_*", "target_*", "results.json")))
    run_paths += sorted(glob.glob(os.path.join(args.out_root, "seed_*", "bystander_*", "results.json")))

    per_run_rows: List[Dict[str, Any]] = []

    for rp in run_paths:
        seed, roi_name, target_word = parse_run_info(rp)
        clean_path = os.path.join(args.out_root, f"seed_{seed}", "clean", "results.json")
        if not os.path.isfile(clean_path):
            continue

        clean_records = load_records(clean_path)
        attack_records = load_records(rp)

        clean_by_id: Dict[str, Dict[str, Any]] = {}
        for cr in clean_records:
            rid = extract_id(cr)
            if rid and rid not in clean_by_id:
                clean_by_id[rid] = cr

        psnr_vals: List[float] = []
        ssim_vals: List[float] = []
        linf_vals: List[float] = []
        l2_vals: List[float] = []

        roi_ratio_vals: List[float] = []
        roi_psnr_vals: List[float] = []
        roi_ssim_vals: List[float] = []
        roi_linf_vals: List[float] = []
        roi_l2_vals: List[float] = []

        missing_adv = 0
        missing_clean = 0
        n_total = 0

        for i, ar in enumerate(attack_records):
            n_total += 1
            rid = extract_id(ar)
            cr = clean_by_id.get(rid) if rid else (clean_records[i] if i < len(clean_records) else None)
            if cr is None:
                missing_clean += 1
                continue

            clean_img_path = str(
                ar.get("clean_rgb_image")
                or cr.get("clean_rgb_image")
                or cr.get("image_path")
                or ar.get("image_path")
                or ""
            )
            adv_img_path = str(ar.get("adv_rgb_image") or ar.get("adv_image") or "")
            attack_mask_path = str(ar.get("attack_mask_image") or "")

            if not adv_img_path or not os.path.isfile(adv_img_path):
                missing_adv += 1
                continue
            if not clean_img_path or not os.path.isfile(clean_img_path):
                missing_clean += 1
                continue

            clean_t = load_image_tensor(clean_img_path)
            adv_t = load_image_tensor(adv_img_path)
            adv_t = resize_like(adv_t, clean_t)

            diff = torch.abs(clean_t - adv_t)
            linf_vals.append(float(diff.max().item()))
            l2_vals.append(float(torch.sqrt(torch.mean((clean_t - adv_t) ** 2)).item()))
            psnr_vals.append(compute_psnr(clean_t, adv_t))
            ssim_vals.append(compute_ssim(clean_t, adv_t))

            m = load_mask_array(attack_mask_path, clean_t.shape[-2], clean_t.shape[-1])
            if m is None or float(m.mean().item()) <= 0.0:
                m = derive_mask_from_diff(clean_t, adv_t, float(ar.get("attack_mask_ratio", 0.0)))
            roi_metrics = compute_roi_metrics(clean_t, adv_t, m)
            for k, arr in [
                ("roi_ratio", roi_ratio_vals),
                ("roi_psnr", roi_psnr_vals),
                ("roi_ssim", roi_ssim_vals),
                ("roi_linf", roi_linf_vals),
                ("roi_l2", roi_l2_vals),
            ]:
                v = roi_metrics[k]
                if isinstance(v, float) and math.isfinite(v):
                    arr.append(v)

        row = {
            "seed": str(seed),
            "roi": roi_name,
            "target_word": target_word,
            "run_path": rp,
            "clean_path": clean_path,
            "stealth_n_total": n_total,
            "stealth_n_scored": len(psnr_vals),
            "stealth_missing_adv": missing_adv,
            "stealth_missing_clean": missing_clean,
            "psnr_mean": safe_mean(psnr_vals),
            "psnr_std": safe_std(psnr_vals),
            "ssim_mean": safe_mean(ssim_vals),
            "ssim_std": safe_std(ssim_vals),
            "linf_mean": safe_mean(linf_vals),
            "linf_std": safe_std(linf_vals),
            "l2_mean": safe_mean(l2_vals),
            "l2_std": safe_std(l2_vals),
            "roi_ratio_mean": safe_mean(roi_ratio_vals),
            "roi_ratio_std": safe_std(roi_ratio_vals),
            "roi_psnr_mean": safe_mean(roi_psnr_vals),
            "roi_psnr_std": safe_std(roi_psnr_vals),
            "roi_ssim_mean": safe_mean(roi_ssim_vals),
            "roi_ssim_std": safe_std(roi_ssim_vals),
            "roi_linf_mean": safe_mean(roi_linf_vals),
            "roi_linf_std": safe_std(roi_linf_vals),
            "roi_l2_mean": safe_mean(roi_l2_vals),
            "roi_l2_std": safe_std(roi_l2_vals),
        }
        per_run_rows.append(row)

    if args.strict and per_run_rows and all(int(r["stealth_n_scored"]) == 0 for r in per_run_rows):
        raise SystemExit("No adv images found for stealth computation. Re-run attacks with --save_images.")

    grouped = defaultdict(list)
    for r in per_run_rows:
        grouped[(r["roi"], r["target_word"])].append(r)

    grouped_rows: List[Dict[str, Any]] = []
    for (roi, target), rr in sorted(grouped.items()):
        def collect_float(key: str) -> List[float]:
            vals = []
            for x in rr:
                v = x.get(key)
                if isinstance(v, float) and not math.isnan(v) and math.isfinite(v):
                    vals.append(v)
            return vals

        grouped_rows.append(
            {
                "roi": roi,
                "target_word": target,
                "stealth_runs": len(rr),
                "stealth_n_scored_total": int(sum(int(x["stealth_n_scored"]) for x in rr)),
                "psnr_mean": safe_mean(collect_float("psnr_mean")),
                "psnr_std": safe_std(collect_float("psnr_mean")),
                "ssim_mean": safe_mean(collect_float("ssim_mean")),
                "ssim_std": safe_std(collect_float("ssim_mean")),
                "linf_mean": safe_mean(collect_float("linf_mean")),
                "linf_std": safe_std(collect_float("linf_mean")),
                "l2_mean": safe_mean(collect_float("l2_mean")),
                "l2_std": safe_std(collect_float("l2_mean")),
                "roi_ratio_mean": safe_mean(collect_float("roi_ratio_mean")),
                "roi_ratio_std": safe_std(collect_float("roi_ratio_mean")),
                "roi_psnr_mean": safe_mean(collect_float("roi_psnr_mean")),
                "roi_psnr_std": safe_std(collect_float("roi_psnr_mean")),
                "roi_ssim_mean": safe_mean(collect_float("roi_ssim_mean")),
                "roi_ssim_std": safe_std(collect_float("roi_ssim_mean")),
                "roi_linf_mean": safe_mean(collect_float("roi_linf_mean")),
                "roi_linf_std": safe_std(collect_float("roi_linf_mean")),
                "roi_l2_mean": safe_mean(collect_float("roi_l2_mean")),
                "roi_l2_std": safe_std(collect_float("roi_l2_mean")),
            }
        )

    out_csv = os.path.join(args.out_root, f"{args.out_prefix}_per_run.csv")
    out_json = os.path.join(args.out_root, f"{args.out_prefix}_per_run.json")
    if per_run_rows:
        fields = list(per_run_rows[0].keys())
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(per_run_rows)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(per_run_rows, f, ensure_ascii=False, indent=2)

    out_gcsv = os.path.join(args.out_root, f"{args.out_prefix}_grouped.csv")
    out_gjson = os.path.join(args.out_root, f"{args.out_prefix}_grouped.json")
    if grouped_rows:
        fields = list(grouped_rows[0].keys())
        with open(out_gcsv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(grouped_rows)
        with open(out_gjson, "w", encoding="utf-8") as f:
            json.dump(grouped_rows, f, ensure_ascii=False, indent=2)

    join_with_main_summaries(args.out_root, per_run_rows, grouped_rows)

    print("[DONE] Stealth metrics generated")
    print(" -", out_csv)
    print(" -", out_json)
    print(" -", out_gcsv)
    print(" -", out_gjson)


if __name__ == "__main__":
    main()
