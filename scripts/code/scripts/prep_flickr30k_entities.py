#!/usr/bin/env python3
import argparse
import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np


PHRASE_RE = re.compile(r"\[/EN#(\d+)(?:/[^\s\]]+)*\s(.*?)\]")


def parse_split_ids(split_dir: Path, split: str):
    files = []
    if split == "all":
        files = ["train.txt", "val.txt", "test.txt"]
    else:
        files = [f"{split}.txt"]

    ids = set()
    for fn in files:
        p = split_dir / fn
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            x = line.strip()
            if x:
                ids.add(x)
    return ids


def parse_sentences(content: str):
    chain2phr = defaultdict(list)
    for line in content.splitlines():
        for m in PHRASE_RE.finditer(line):
            cid = int(m.group(1))
            if cid <= 0:
                continue
            phrase = m.group(2).strip()
            if phrase:
                chain2phr[cid].append(phrase)

    out = {}
    for cid, lst in chain2phr.items():
        dedup = []
        seen = set()
        for t in lst:
            if t not in seen:
                seen.add(t)
                dedup.append(t)
        if dedup:
            out[cid] = dedup
    return out


def parse_xml_ann(xml_bytes: bytes):
    root = ET.fromstring(xml_bytes)
    size = root.find("size")
    w = int(size.findtext("width", default="0")) if size is not None else 0
    h = int(size.findtext("height", default="0")) if size is not None else 0

    chain2boxes = defaultdict(list)
    for obj in root.findall("object"):
        if (obj.findtext("nobndbox") or "0").strip() == "1":
            continue
        if (obj.findtext("scene") or "0").strip() == "1":
            continue

        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            x1 = int(float(bb.findtext("xmin", default="0")))
            y1 = int(float(bb.findtext("ymin", default="0")))
            x2 = int(float(bb.findtext("xmax", default="0")))
            y2 = int(float(bb.findtext("ymax", default="0")))
        except Exception:
            continue

        if w > 0 and h > 0:
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(1, min(x2, w))
            y2 = max(1, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            continue

        for n in obj.findall("name"):
            t = (n.text or "").strip()
            if not t.isdigit():
                continue
            cid = int(t)
            if cid <= 0:
                continue
            chain2boxes[cid].append([x1, y1, x2, y2])

    return w, h, chain2boxes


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


def main():
    ap = argparse.ArgumentParser(description="Prepare Flickr30k Entities samples for ROI attack pipeline")
    ap.add_argument("--annotations_zip", required=True)
    ap.add_argument("--images_zip", required=True)
    ap.add_argument("--split_dir", required=True)
    ap.add_argument("--split", default="train", choices=["train", "val", "test", "all"])
    ap.add_argument("--n_samples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_area_frac", type=float, default=0.005)
    ap.add_argument("--expand_ratio", type=float, default=0.15)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--mask_dir", required=True)
    args = ap.parse_args()

    rnd = random.Random(args.seed)

    out_jsonl = Path(args.out_jsonl)
    image_dir = Path(args.image_dir)
    mask_dir = Path(args.mask_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    split_ids = parse_split_ids(Path(args.split_dir), args.split)
    if not split_ids:
        raise SystemExit(f"No ids found for split={args.split} in {args.split_dir}")

    candidates = []
    with zipfile.ZipFile(args.annotations_zip, "r") as az:
        for img_id in split_ids:
            sname = f"Sentences/{img_id}.txt"
            xname = f"Annotations/{img_id}.xml"
            try:
                stext = az.read(sname).decode("utf-8", errors="ignore")
                xbytes = az.read(xname)
            except KeyError:
                continue

            chain2phr = parse_sentences(stext)
            if not chain2phr:
                continue

            w, h, chain2boxes = parse_xml_ann(xbytes)
            if w <= 0 or h <= 0:
                continue

            for cid, phrases in chain2phr.items():
                boxes = chain2boxes.get(cid) or []
                if not boxes:
                    continue
                # choose largest box for stability
                box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                area_frac = ((box[2] - box[0]) * (box[3] - box[1])) / max(1, w * h)
                if area_frac < args.min_area_frac:
                    continue
                candidates.append(
                    {
                        "img_id": img_id,
                        "chain_id": cid,
                        "bbox": box,
                        "h": h,
                        "w": w,
                        "phrases": phrases,
                    }
                )

    rnd.shuffle(candidates)
    if args.n_samples > 0:
        candidates = candidates[: args.n_samples]

    need_ids = sorted({c["img_id"] for c in candidates})

    # map image id -> member path in image zip
    with zipfile.ZipFile(args.images_zip, "r") as iz:
        id2member = {}
        for m in iz.namelist():
            base = m.rsplit("/", 1)[-1]
            if not base.lower().endswith(".jpg"):
                continue
            iid = base.rsplit(".", 1)[0]
            if iid not in id2member:
                id2member[iid] = m

        for iid in need_ids:
            member = id2member.get(iid)
            if member is None:
                continue
            out = image_dir / f"{iid}.jpg"
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with iz.open(member, "r") as src, out.open("wb") as dst:
                dst.write(src.read())

    kept = []
    miss_img = 0
    for c in candidates:
        iid = c["img_id"]
        img_path = image_dir / f"{iid}.jpg"
        if not img_path.exists():
            miss_img += 1
            continue

        bbox = c["bbox"]
        w, h = c["w"], c["h"]
        bbox_exp = expand_bbox(bbox, w, h, args.expand_ratio)

        mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = bbox_exp
        mask[y1:y2, x1:x2] = 1

        sid = f"f30k_{iid}_{c['chain_id']}"
        mpath = mask_dir / f"{sid}.npy"
        np.save(mpath, mask)

        phrases = c["phrases"]
        kept.append(
            {
                "sample_id": sid,
                "image": f"{iid}.jpg",
                "image_path": str(img_path),
                "image_id": iid,
                "bbox": bbox,
                "bbox_exp": bbox_exp,
                "mask_path": str(mpath),
                "ref_texts": phrases,
                "ref_texts_opt": phrases[:1],
                "ref_texts_test": phrases[1:],
                "label": phrases[0],
                "h": h,
                "w": w,
            }
        )

    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        json.dumps(
            {
                "split": args.split,
                "n_split_ids": len(split_ids),
                "n_candidates": len(candidates),
                "n_kept": len(kept),
                "n_missing_images": miss_img,
                "out_jsonl": str(out_jsonl),
                "image_dir": str(image_dir),
                "mask_dir": str(mask_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
