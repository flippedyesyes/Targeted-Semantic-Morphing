#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def bbox_xywh_to_xyxy(bbox, w, h):
    if not bbox or len(bbox) != 4:
        return None
    x, y, bw, bh = bbox
    x1 = int(round(float(x)))
    y1 = int(round(float(y)))
    x2 = int(round(float(x) + float(bw)))
    y2 = int(round(float(y) + float(bh)))
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(1, min(x2, w))
    y2 = max(1, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def expand_bbox(bbox, w, h, ratio):
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    dx = int(round(bw * ratio))
    dy = int(round(bh * ratio))
    nx1 = max(0, x1 - dx)
    ny1 = max(0, y1 - dy)
    nx2 = min(w, x2 + dx)
    ny2 = min(h, y2 + dy)
    return [nx1, ny1, nx2, ny2]


def choose_sentence_list(ref_info):
    sents = (ref_info or {}).get("sentences") or []
    text_list = []
    for s in sents:
        if not isinstance(s, dict):
            continue
        raw = (s.get("raw") or "").strip()
        if raw:
            text_list.append(raw)
    return text_list


def main():
    ap = argparse.ArgumentParser(description="Prepare RefCLEF parquet into attack-loop jsonl samples.")
    ap.add_argument("--input_parquet", required=True, help="RefCLEF parquet path")
    ap.add_argument("--out_jsonl", required=True, help="Output jsonl path")
    ap.add_argument("--image_dir", required=True, help="Directory to write decoded images")
    ap.add_argument("--mask_dir", required=True, help="Directory to write .npy masks")
    ap.add_argument("--n_samples", type=int, default=2000, help="Number of samples to export")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--expand_ratio", type=float, default=0.15, help="BBox expand ratio for mask")
    ap.add_argument("--min_area_frac", type=float, default=0.005, help="Minimum bbox area ratio")
    args = ap.parse_args()

    random.seed(args.seed)

    out_jsonl = Path(args.out_jsonl)
    image_dir = Path(args.image_dir)
    mask_dir = Path(args.mask_dir)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(args.input_parquet, columns=["ref_list", "image_info", "image"])
    rows = table.to_pylist()

    samples = []
    skipped_no_ref = 0
    skipped_small_area = 0

    for row in rows:
        image_info = row.get("image_info") or {}
        image_blob = row.get("image") or {}
        file_name = image_info.get("file_name") or image_blob.get("path")
        img_bytes = image_blob.get("bytes")
        h = int(image_info.get("height") or 0)
        w = int(image_info.get("width") or 0)
        image_id = image_info.get("id")
        if not file_name or not img_bytes or h <= 0 or w <= 0:
            continue

        image_path = image_dir / file_name
        if not image_path.exists():
            image_path.parent.mkdir(parents=True, exist_ok=True)
            with image_path.open("wb") as f:
                f.write(img_bytes)

        candidates = []
        for ref in row.get("ref_list") or []:
            ann_info = (ref or {}).get("ann_info") or {}
            ref_info = (ref or {}).get("ref_info") or {}
            bbox = bbox_xywh_to_xyxy(ann_info.get("bbox"), w, h)
            if bbox is None:
                continue

            area_frac = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / max(1, w * h)
            if area_frac < args.min_area_frac:
                skipped_small_area += 1
                continue

            text_list = choose_sentence_list(ref_info)
            if not text_list:
                continue

            ref_id = ref_info.get("ref_id")
            candidates.append((bbox, text_list, ref_id))

        if not candidates:
            skipped_no_ref += 1
            continue

        bbox, text_list, ref_id = random.choice(candidates)
        bbox_exp = expand_bbox(bbox, w, h, args.expand_ratio)

        mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = bbox_exp
        mask[y1:y2, x1:x2] = 1

        sid = f"refclef_{image_id}_{ref_id}"
        mask_path = mask_dir / f"{sid}.npy"
        np.save(mask_path, mask)

        rec = {
            "sample_id": sid,
            "image": file_name,
            "image_path": str(image_path),
            "image_id": image_id,
            "bbox": bbox,
            "bbox_exp": bbox_exp,
            "mask_path": str(mask_path),
            "ref_texts": text_list,
            "ref_texts_opt": text_list[:1],
            "ref_texts_test": text_list[1:],
            "label": text_list[0],
            "h": h,
            "w": w,
        }
        samples.append(rec)

    random.shuffle(samples)
    if args.n_samples > 0:
        samples = samples[: args.n_samples]

    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in samples:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "input_parquet": args.input_parquet,
                "out_jsonl": str(out_jsonl),
                "num_rows": len(rows),
                "num_samples": len(samples),
                "image_dir": str(image_dir),
                "mask_dir": str(mask_dir),
                "skipped_no_ref": skipped_no_ref,
                "skipped_small_area": skipped_small_area,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
