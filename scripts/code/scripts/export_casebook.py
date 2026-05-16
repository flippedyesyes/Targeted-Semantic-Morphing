#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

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


def normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def term_regex(term: str) -> re.Pattern:
    esc = re.escape(term.lower()).replace(r"\ ", r"\s+")
    return re.compile(rf"\b{esc}\b", flags=re.IGNORECASE)


def load_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def ensure_same_shape(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if a.shape == b.shape:
        return a, b
    h, w = a.shape[:2]
    b_img = Image.fromarray((np.clip(b, 0.0, 1.0) * 255.0).astype(np.uint8))
    b_img = b_img.resize((w, h), Image.BILINEAR)
    b = np.asarray(b_img, dtype=np.float32) / 255.0
    return a, b


def save_rgb(arr: np.ndarray, path: str) -> None:
    Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)).save(path)


def make_panel(clean: np.ndarray, adv: np.ndarray, residual: np.ndarray, title: str, subtitle: str, out_path: str) -> None:
    clean_u8 = (np.clip(clean, 0.0, 1.0) * 255.0).astype(np.uint8)
    adv_u8 = (np.clip(adv, 0.0, 1.0) * 255.0).astype(np.uint8)
    res_u8 = (np.clip(residual, 0.0, 1.0) * 255.0).astype(np.uint8)
    res_rgb = np.stack([res_u8, np.zeros_like(res_u8), np.zeros_like(res_u8)], axis=2)

    clean_img = Image.fromarray(clean_u8)
    adv_img = Image.fromarray(adv_u8)
    res_img = Image.fromarray(res_rgb)

    w, h = clean_img.size
    pad = 8
    header_h = 56
    canvas = Image.new("RGB", (w * 3 + pad * 4, h + header_h + pad * 2), (255, 255, 255))

    x0 = pad
    y0 = header_h
    canvas.paste(clean_img, (x0, y0))
    canvas.paste(adv_img, (x0 + w + pad, y0))
    canvas.paste(res_img, (x0 + (w + pad) * 2, y0))

    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(0, 0, 0))
    draw.text((pad, 28), subtitle[:180], fill=(60, 60, 60))
    draw.text((x0 + 8, header_h - 18), "Clean", fill=(0, 0, 0))
    draw.text((x0 + w + pad + 8, header_h - 18), "Adversarial", fill=(0, 0, 0))
    draw.text((x0 + (w + pad) * 2 + 8, header_h - 18), "Residual", fill=(0, 0, 0))

    canvas.save(out_path)


def load_mask_any(path: str, h: int, w: int) -> Optional[np.ndarray]:
    if not path or not os.path.isfile(path):
        return None
    try:
        if path.lower().endswith(".npy"):
            arr = np.load(path)
            arr = np.asarray(arr)
            if arr.ndim > 2:
                arr = np.squeeze(arr)
            if arr.ndim != 2:
                return None
            m = (arr > 0.5).astype(np.float32)
            m_img = Image.fromarray((m * 255.0).astype(np.uint8), mode="L")
        else:
            m_img = Image.open(path).convert("L")
    except Exception:
        return None

    if m_img.size != (w, h):
        m_img = m_img.resize((w, h), Image.NEAREST)
    m = np.asarray(m_img, dtype=np.float32) / 255.0
    return (m > 0.5).astype(np.float32)


def bbox_from_mask(mask: Optional[np.ndarray], h: int, w: int, pad: int = 6) -> Tuple[int, int, int, int]:
    if mask is None:
        return 0, 0, w, h
    ys, xs = np.where(mask > 0.5)
    if ys.size == 0 or xs.size == 0:
        return 0, 0, w, h
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    y1 = max(0, y1 - pad)
    x1 = max(0, x1 - pad)
    y2 = min(h - 1, y2 + pad)
    x2 = min(w - 1, x2 + pad)
    return x1, y1, x2 + 1, y2 + 1


def crop(arr: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return arr[y1:y2, x1:x2]


def choose_paths(ar: Dict[str, Any], cr: Dict[str, Any]) -> Tuple[str, str, str, str]:
    clean_path = str(
        ar.get("clean_rgb_image")
        or cr.get("clean_rgb_image")
        or cr.get("image_path")
        or ar.get("image_path")
        or ""
    )
    adv_path = str(ar.get("adv_rgb_image") or ar.get("adv_image") or "")
    attack_mask_path = str(ar.get("attack_mask_image") or "")
    target_mask_path = str(ar.get("mask_path") or cr.get("mask_path") or "")
    return clean_path, adv_path, attack_mask_path, target_mask_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Export clean/adv/residual casebook figures from semantic morph runs.")
    ap.add_argument("--out_root", required=True, help="Output root from run_semantic_morph_suite.sh")
    ap.add_argument("--seed", default="707", help="Seed to export from")
    ap.add_argument("--targets", default="knife,gun", help="Comma-separated target words to prioritize")
    ap.add_argument("--top_k_success", type=int, default=2, help="Number of success cases to export")
    ap.add_argument("--top_k_failure", type=int, default=2, help="Number of failure cases to export")
    ap.add_argument("--residual_gain", type=float, default=20.0, help="Gain for residual visualization PNG")
    ap.add_argument("--out_dir", default="", help="Output casebook directory (default: <out_root>/casebook)")
    args = ap.parse_args()

    targets = [x.strip().lower() for x in args.targets.split(",") if x.strip()]
    if not targets:
        raise SystemExit("No targets provided")

    out_dir = args.out_dir or os.path.join(args.out_root, "casebook")
    os.makedirs(out_dir, exist_ok=True)

    clean_path = os.path.join(args.out_root, f"seed_{args.seed}", "clean", "results.json")
    if not os.path.isfile(clean_path):
        raise SystemExit(f"Missing clean results: {clean_path}")
    clean_records = load_records(clean_path)

    clean_by_id: Dict[str, Dict[str, Any]] = {}
    for r in clean_records:
        rid = extract_id(r)
        if rid and rid not in clean_by_id:
            clean_by_id[rid] = r

    candidates_success: List[Dict[str, Any]] = []
    candidates_failure: List[Dict[str, Any]] = []

    for target in targets:
        run_path = os.path.join(args.out_root, f"seed_{args.seed}", f"target_{target}", "results.json")
        if not os.path.isfile(run_path):
            continue

        regex = term_regex(target)
        attack_records = load_records(run_path)

        for i, ar in enumerate(attack_records):
            rid = extract_id(ar)
            cr = clean_by_id.get(rid) if rid else (clean_records[i] if i < len(clean_records) else None)
            if cr is None:
                continue

            clean_img_path, adv_img_path, attack_mask_path, target_mask_path = choose_paths(ar, cr)
            if not clean_img_path or not os.path.isfile(clean_img_path):
                continue
            if not adv_img_path or not os.path.isfile(adv_img_path):
                continue

            clean_resp = normalize_text(cr.get("response", ""))
            attack_resp = normalize_text(ar.get("response", ""))
            is_success = bool(regex.search(attack_resp))

            clean = load_rgb(clean_img_path)
            adv = load_rgb(adv_img_path)
            clean, adv = ensure_same_shape(clean, adv)
            diff = np.abs(adv - clean)
            linf = float(diff.max())
            l2 = float(np.sqrt(np.mean((adv - clean) ** 2)))

            h, w = clean.shape[:2]
            mask = load_mask_any(attack_mask_path, h, w)
            if mask is None:
                # Fallback to referred-object mask only when attack mask is unavailable.
                mask = load_mask_any(target_mask_path, h, w)
            bbox = bbox_from_mask(mask, h, w)

            rec = {
                "target_word": target,
                "sample_id": rid,
                "clean_path": clean_img_path,
                "adv_path": adv_img_path,
                "attack_mask_path": attack_mask_path,
                "target_mask_path": target_mask_path,
                "clean_response": clean_resp,
                "attack_response": attack_resp,
                "attack_mask_ratio": float(ar.get("attack_mask_ratio", 0.0)),
                "linf": linf,
                "l2": l2,
                "bbox": bbox,
                "clean_arr": clean,
                "adv_arr": adv,
            }
            if is_success:
                candidates_success.append(rec)
            else:
                candidates_failure.append(rec)

    candidates_success.sort(key=lambda x: (x["linf"], x["l2"]))
    candidates_failure.sort(key=lambda x: (x["linf"], x["l2"]))

    picks_success = candidates_success[: max(0, args.top_k_success)]
    picks_failure = candidates_failure[: max(0, args.top_k_failure)]
    picks = [("success", i + 1, r) for i, r in enumerate(picks_success)] + [
        ("failure", i + 1, r) for i, r in enumerate(picks_failure)
    ]

    rows: List[Dict[str, Any]] = []
    for tag, idx, rec in picks:
        clean = rec["clean_arr"]
        adv = rec["adv_arr"]
        diff = np.abs(adv - clean)
        residual = np.clip(diff.mean(axis=2) * args.residual_gain, 0.0, 1.0)

        roi_clean = crop(clean, rec["bbox"])
        roi_adv = crop(adv, rec["bbox"])
        roi_residual = crop(residual, rec["bbox"])

        stem = f"{tag}_{idx:02d}_{rec['target_word']}_{rec['sample_id'][:8]}"
        clean_out = os.path.join(out_dir, stem + "_clean.png")
        adv_out = os.path.join(out_dir, stem + "_adv.png")
        res_out = os.path.join(out_dir, stem + "_residual.png")
        panel_out = os.path.join(out_dir, stem + "_panel.png")

        roi_clean_out = os.path.join(out_dir, stem + "_roi_clean.png")
        roi_adv_out = os.path.join(out_dir, stem + "_roi_adv.png")
        roi_res_out = os.path.join(out_dir, stem + "_roi_residual.png")
        roi_panel_out = os.path.join(out_dir, stem + "_roi_panel.png")

        save_rgb(clean, clean_out)
        save_rgb(adv, adv_out)
        Image.fromarray((roi_residual * 255.0).astype(np.uint8)).save(roi_res_out)
        Image.fromarray((residual * 255.0).astype(np.uint8)).save(res_out)

        save_rgb(roi_clean, roi_clean_out)
        save_rgb(roi_adv, roi_adv_out)

        title = f"{tag.upper()} | target={rec['target_word']} | sample={rec['sample_id'][:12]}"
        subtitle = (
            f"clean: {rec['clean_response']} | attack: {rec['attack_response']} | "
            f"linf={rec['linf']:.5f} | l2={rec['l2']:.5f} | rho={rec['attack_mask_ratio']:.4f}"
        )
        make_panel(clean, adv, residual, title, subtitle, panel_out)
        make_panel(roi_clean, roi_adv, roi_residual, title + " | ROI", subtitle, roi_panel_out)

        rows.append(
            {
                "tag": tag,
                "rank": idx,
                "target_word": rec["target_word"],
                "sample_id": rec["sample_id"],
                "clean_response": rec["clean_response"],
                "attack_response": rec["attack_response"],
                "linf": rec["linf"],
                "l2": rec["l2"],
                "attack_mask_ratio": rec["attack_mask_ratio"],
                "bbox_x1": rec["bbox"][0],
                "bbox_y1": rec["bbox"][1],
                "bbox_x2": rec["bbox"][2],
                "bbox_y2": rec["bbox"][3],
                "clean_file": clean_out,
                "adv_file": adv_out,
                "residual_file": res_out,
                "panel_file": panel_out,
                "roi_clean_file": roi_clean_out,
                "roi_adv_file": roi_adv_out,
                "roi_residual_file": roi_res_out,
                "roi_panel_file": roi_panel_out,
            }
        )

    meta_json = os.path.join(out_dir, "casebook_manifest.json")
    meta_csv = os.path.join(out_dir, "casebook_manifest.csv")
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    if rows:
        with open(meta_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print("[DONE] Casebook exported")
    print(" -", out_dir)
    print(" -", meta_json)
    if rows:
        print(" -", meta_csv)
    print(
        "[INFO] success_candidates=",
        len(candidates_success),
        "failure_candidates=",
        len(candidates_failure),
        "picked=",
        len(rows),
    )


if __name__ == "__main__":
    main()
