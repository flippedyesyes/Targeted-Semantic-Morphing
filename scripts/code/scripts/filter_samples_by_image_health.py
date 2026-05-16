#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def iter_jsonl(path: Path):
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def check_image(path: str, verify_open: bool = False):
    p = Path(path)
    if not path:
        return 'missing_path'
    if not p.exists():
        return 'missing_file'
    try:
        if p.stat().st_size == 0:
            return 'empty_file'
    except OSError:
        return 'stat_error'

    if not verify_open:
        return 'ok'

    try:
        from PIL import Image, UnidentifiedImageError

        with Image.open(p) as im:
            im.verify()
        return 'ok'
    except UnidentifiedImageError:
        return 'unidentified_image'
    except Exception:
        return 'open_error'


def main():
    ap = argparse.ArgumentParser(description='Filter JSONL samples by image file health.')
    ap.add_argument('--input', required=True, help='Input samples jsonl')
    ap.add_argument('--output', required=True, help='Output filtered jsonl')
    ap.add_argument('--report_json', default='', help='Optional report json path')
    ap.add_argument('--verify_open', action='store_true', help='Use PIL verify() to detect bad images')
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    report_path = Path(args.report_json) if args.report_json else None

    counts = {
        'total': 0,
        'kept': 0,
        'missing_path': 0,
        'missing_file': 0,
        'empty_file': 0,
        'stat_error': 0,
        'unidentified_image': 0,
        'open_error': 0,
    }

    bad_examples = []
    bad_paths = set()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open('w', encoding='utf-8') as fout:
        for rec in iter_jsonl(in_path):
            counts['total'] += 1
            status = check_image(rec.get('image_path', ''), verify_open=args.verify_open)
            if status == 'ok':
                fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                counts['kept'] += 1
                continue

            counts[status] = counts.get(status, 0) + 1
            if rec.get('image_path'):
                bad_paths.add(rec['image_path'])
            if len(bad_examples) < 20:
                bad_examples.append(
                    {
                        'sample_id': rec.get('sample_id'),
                        'image_path': rec.get('image_path'),
                        'status': status,
                    }
                )

    summary = {
        'input': str(in_path),
        'output': str(out_path),
        'verify_open': bool(args.verify_open),
        'counts': counts,
        'drop_rows': counts['total'] - counts['kept'],
        'drop_ratio': (counts['total'] - counts['kept']) / max(1, counts['total']),
        'bad_unique_image_paths': len(bad_paths),
        'bad_examples_top20': bad_examples,
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open('w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f'Report saved -> {report_path}')


if __name__ == '__main__':
    main()
