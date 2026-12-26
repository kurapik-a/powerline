"""Download official TTPLA test split (187 aerial images + COCO polygon annotations)
from HuggingFace datasets-server into _external_datasets/ttpla_test/ (gitignored).

Uses stdlib urllib + ThreadPoolExecutor(max_workers=6) with retries. Zero new packages.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / '_external_datasets/ttpla_test'
IMG_DIR = DEST / 'images'
DATASET = 'grantmwilkinson/epri-transmission-ttpla'
BASE_URL = f'https://datasets-server.huggingface.co/rows?dataset={DATASET}&config=default&split=test'


def fetch_json(url: str, retries: int = 3) -> dict:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode('utf-8'))
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f'Failed GET {url}: {last_err}')


def download_file(url: str, out_path: Path, retries: int = 3):
    if out_path.exists() and out_path.stat().st_size > 1000:
        return out_path, True
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=45) as r:
                data = r.read()
            tmp = out_path.with_suffix(out_path.suffix + '.tmp')
            tmp.write_bytes(data)
            tmp.replace(out_path)
            return out_path, False
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f'Failed image {out_path.name}: {last_err}')


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    offset = 0
    page_size = 20
    total = None
    while total is None or offset < total:
        url = f'{BASE_URL}&offset={offset}&length={page_size}'
        print(f'[FETCH] offset={offset} length={page_size}', flush=True)
        d = fetch_json(url)
        rows = d.get('rows', [])
        total = int(d.get('num_rows_total', 187))
        print(f'  got {len(rows)} rows (total={total})', flush=True)
        if not rows:
            break
        all_rows.extend(rows)
        offset += len(rows)

    assert len(all_rows) == 187, f'Expected 187 TTPLA test rows, got {len(all_rows)}'

    # Build annotation index and download jobs immediately before signed URLs expire
    records = []
    jobs = []
    for item in all_rows:
        row = item['row']
        iid = int(row['image_id'])
        fname = f"{iid:05d}_{Path(row['file_name']).name}"
        img_url = row['image']['src']
        out_path = IMG_DIR / fname
        jobs.append((img_url, out_path))
        records.append({
            'image_id': iid,
            'file_name': fname,
            'orig_file_name': row['file_name'],
            'width': int(row['width']),
            'height': int(row['height']),
            'annotations': row['annotations'],
        })

    print(f'[DOWNLOAD] Fetching {len(jobs)} images with 6 workers...', flush=True)
    t0 = time.time()
    n_ok = 0
    n_cached = 0
    errors = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(download_file, u, p): p.name for u, p in jobs}
        for fut in as_completed(futs):
            name = futs[fut]
            try:
                _, cached = fut.result()
                n_ok += 1
                n_cached += int(cached)
                if n_ok % 40 == 0 or n_ok == len(jobs):
                    print(f'  {n_ok}/{len(jobs)} downloaded (cached={n_cached}) elapsed={time.time()-t0:.1f}s', flush=True)
            except Exception as e:
                errors.append(f'{name}: {e}')

    assert not errors, f'{len(errors)} downloads failed: {errors[:5]}'

    # Verify every image opens with PIL and record SHA-256
    manifest = []
    for rec in records:
        p = IMG_DIR / rec['file_name']
        with Image.open(p) as im:
            w, h = im.size
        assert (w, h) == (rec['width'], rec['height']), f'Size mismatch {p.name}: {(w,h)} vs {(rec["width"], rec["height"])}'
        cats = rec['annotations'].get('category_name', [])
        manifest.append({
            'image_id': rec['image_id'],
            'file_name': rec['file_name'],
            'width': w,
            'height': h,
            'n_cable': sum(1 for c in cats if c == 'cable'),
            'n_tower': sum(1 for c in cats if str(c).startswith('tower')),
            'sha256': sha256(p),
        })

    (DEST / 'annotations.json').write_text(json.dumps(records, ensure_ascii=False), encoding='utf-8')
    (DEST / 'manifest_sha256.json').write_text(json.dumps({
        'dataset': DATASET,
        'split': 'test',
        'count': len(manifest),
        'n_with_cable': sum(1 for m in manifest if m['n_cable'] > 0),
        'n_empty_cable': sum(1 for m in manifest if m['n_cable'] == 0),
        'n_with_tower': sum(1 for m in manifest if m['n_tower'] > 0),
        'items': manifest,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[DONE] TTPLA test: {len(manifest)} verified | cable={sum(1 for m in manifest if m["n_cable"]>0)} '
          f'empty={sum(1 for m in manifest if m["n_cable"]==0)} tower={sum(1 for m in manifest if m["n_tower"]>0)} '
          f'({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
