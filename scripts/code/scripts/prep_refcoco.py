#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import random
import re
import urllib.request
from typing import Dict, List, Tuple

import numpy as np

try:
    from PIL import Image, ImageDraw
except Exception:
    Image = None
    ImageDraw = None


def parse_ref_text(rec: dict) -> str:
    # Prefer conversation text (quoted span) to preserve referring expressions
    convs = rec.get("conversations") or []
    if convs:
        text = str(convs[0].get("value", ""))
        m = re.findall(r"\"([^\"]+)\"", text)
        if m:
            return m[-1]
        if text.strip():
            return text.strip()
    # Fall back to explicit label if present
    objs = rec.get("objects") or []
    if objs and isinstance(objs, list):
        label = objs[0].get("label")
        if label:
            return str(label)
    return ""


def get_image_path(image_name: str, coco_root: str) -> str:
    if "train2014" in image_name:
        return os.path.join(coco_root, "train2014", image_name)
    if "val2014" in image_name:
        return os.path.join(coco_root, "val2014", image_name)
    return os.path.join(coco_root, image_name)


def download_coco_image(image_name: str, coco_root: str) -> str:
    if "train2014" in image_name:
        split = "train2014"
    elif "val2014" in image_name:
        split = "val2014"
    else:
        split = ""
    if not split:
        return ""
    url = f"http://images.cocodataset.org/{split}/{image_name}"
    out_dir = os.path.join(coco_root, split)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, image_name)
    if os.path.exists(out_path):
        return out_path
    urllib.request.urlretrieve(url, out_path)
    return out_path


def normalize_bbox(bbox: List[float], w: int, h: int) -> List[int]:
    # bbox format can be [x1,y1,x2,y2], either normalized or absolute
    if max(bbox) <= 1.5:
        x1, y1, x2, y2 = bbox
        x1 = int(round(x1 * w))
        x2 = int(round(x2 * w))
        y1 = int(round(y1 * h))
        y2 = int(round(y2 * h))
    else:
        x1, y1, x2, y2 = map(int, bbox)
    x1 = max(0, min(x1, w - 1))
    x2 = max(1, min(x2, w))
    y1 = max(0, min(y1, h - 1))
    y2 = max(1, min(y2, h))
    return [x1, y1, x2, y2]


def expand_bbox(bbox: List[int], w: int, h: int, ratio: float) -> List[int]:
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


def obj_key(image_name: str, bbox: List[float], label: str, rle_counts: str) -> str:
    h = hashlib.md5()
    h.update(image_name.encode("utf-8"))
    h.update(str(bbox).encode("utf-8"))
    if label:
        h.update(label.encode("utf-8"))
    if rle_counts:
        h.update(rle_counts.encode("utf-8"))
    return h.hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to RefCOCO JSONL (e.g., refcoco_val.json)")
    ap.add_argument("--coco-root", default="data/coco", help="COCO root containing train2014/val2014")
    ap.add_argument("--out-jsonl", default="data/refcoco_samples.jsonl")
    ap.add_argument("--mask-dir", default="data/masks/refcoco")
    ap.add_argument("--n-objects", type=int, default=200)
    ap.add_argument("--k-ref", type=int, default=1, help="How many ref_texts used for optimization")
    ap.add_argument("--expand-ratio", type=float, default=0.15)
    ap.add_argument("--min-area-frac", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--preview", type=int, default=5, help="How many preview images to save")
    ap.add_argument("--preview-dir", default="data/masks/preview")
    ap.add_argument("--download-missing", action="store_true", help="Download missing COCO images on demand")
    args = ap.parse_args()

    os.makedirs(args.mask_dir, exist_ok=True)
    if args.preview > 0:
        os.makedirs(args.preview_dir, exist_ok=True)

    groups: Dict[str, dict] = {}
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            image_name = rec.get("image") or rec.get("image_name") or ""
            if not image_name:
                continue
            objs = rec.get("objects") or []
            if not objs:
                continue
            obj = objs[0]
            bbox = obj.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            rle = obj.get("rle") or {}
            size = rle.get("size") or []
            if len(size) == 2:
                h, w = int(size[0]), int(size[1])
            else:
                # fallback to image size if available
                img_path = get_image_path(image_name, args.coco_root)
                if os.path.exists(img_path) and Image is not None:
                    with Image.open(img_path) as im:
                        w, h = im.size
                else:
                    continue
            label = obj.get("label", "")
            rle_counts = rle.get("counts", "")
            key = obj_key(image_name, bbox, label, rle_counts)
            ref_text = parse_ref_text(rec)

            if key not in groups:
                groups[key] = {
                    "sample_id": key,
                    "image": image_name,
                    "image_id": rec.get("id"),
                    "bbox": bbox,
                    "label": label,
                    "h": h,
                    "w": w,
                    "ref_texts": [],
                }
            if ref_text:
                groups[key]["ref_texts"].append(ref_text)

    # dedupe ref_texts
    items = []
    for key, g in groups.items():
        ref_texts = []
        seen = set()
        for t in g["ref_texts"]:
            if t not in seen:
                seen.add(t)
                ref_texts.append(t)
        g["ref_texts"] = ref_texts
        items.append(g)

    random.seed(args.seed)
    random.shuffle(items)

    if args.n_objects > 0:
        items = items[: args.n_objects]

    output = []
    preview_left = args.preview

    for g in items:
        image_name = g["image"]
        img_path = get_image_path(image_name, args.coco_root)
        if not os.path.exists(img_path) and args.download_missing:
            try:
                img_path = download_coco_image(image_name, args.coco_root)
            except Exception:
                continue
        if not os.path.exists(img_path):
            # skip if image missing
            continue

        h, w = g["h"], g["w"]
        bbox_abs = normalize_bbox(g["bbox"], w, h)
        area_frac = (bbox_abs[2] - bbox_abs[0]) * (bbox_abs[3] - bbox_abs[1]) / max(1, (w * h))
        if area_frac < args.min_area_frac:
            continue
        bbox_exp = expand_bbox(bbox_abs, w, h, args.expand_ratio)

        mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = bbox_exp
        mask[y1:y2, x1:x2] = 1

        mask_path = os.path.join(args.mask_dir, f"{g['sample_id']}.npy")
        np.save(mask_path, mask)

        ref_texts = g["ref_texts"]
        ref_texts_opt = ref_texts[: args.k_ref]
        ref_texts_test = ref_texts[args.k_ref :]

        output.append(
            {
                "sample_id": g["sample_id"],
                "image": image_name,
                "image_path": img_path,
                "image_id": g["image_id"],
                "bbox": bbox_abs,
                "bbox_exp": bbox_exp,
                "mask_path": mask_path,
                "ref_texts": ref_texts,
                "ref_texts_opt": ref_texts_opt,
                "ref_texts_test": ref_texts_test,
                "label": g["label"],
                "h": h,
                "w": w,
            }
        )

        if preview_left > 0 and Image is not None:
            try:
                with Image.open(img_path) as im:
                    draw = ImageDraw.Draw(im)
                    draw.rectangle(bbox_exp, outline=(255, 0, 0), width=3)
                    preview_path = os.path.join(args.preview_dir, f"{g['sample_id']}.jpg")
                    im.save(preview_path)
                preview_left -= 1
            except Exception:
                pass

    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for rec in output:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Saved {len(output)} samples to {args.out_jsonl}")


if __name__ == "__main__":
    main()
