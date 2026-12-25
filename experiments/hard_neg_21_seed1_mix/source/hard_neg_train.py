"""Hard-negative fine-tuning for FullMask-Base-v1 using the 21-image misdetection review.

Frozen baseline (`full_ep10_seed0/fine_phase2.pt`) is fine-tuned on the 21 external
"broken" fault images whose seed0 predictions were manually reviewed on the local
frontend (`D:\\实验室\\paper\\_review21_stage`). Human review classifies each candidate as
`wire` (positive) or `tower_hard_negative` (explicit hard negative: tower / insulator /
fitting structure that must NOT fire as a wire).

Training target (per reviewed image):
  - `wire` curves       -> positive heat / direction / offset / instance-id supervision
                           (reuses `local_data.build_target`).
  - `tower_hard_negative` curves -> dilated hard-negative raster; heat response on these
                           pixels is explicitly suppressed (top-64 softplus(logits),
                           weight `hard_lambda`), on top of the ordinary background BCE.

Each epoch also mixes `--mix-train` crops from the standard 64 gold train images
(`--mix-train 0` disables mixing). Mixing is important: fine-tuning on only the 21
external broken-wire images with strong hard-negative weight causes catastrophic
forgetting of normal wires (22-val recall collapses). Defaults use the tuned recipe
(mix 64, `hard_lambda=0.15`, 20 epochs).

Reports:
  1. 22-val regression check (precision / recall / short / empty-false-path must not
     collapse relative to the frozen baseline),
  2. tower-region false-positive suppression on the 21 images (before vs after), and
  3. heat overlays on the 21 images (red = heat >= 0.35, green = wire, yellow = tower).

Read-only with respect to the review annotations and gold labels: the script never
writes them, and the protected-hash set is verified unchanged before/after.

Run (from D:\\Code\\PowerLine-Baseline):

    & 'D:\\ProgramData\\anaconda3\\envs\\unet\\python.exe' 'PowerLine-Curve-Detection\\hard_neg_train.py' --check-inputs
    & 'D:\\ProgramData\\anaconda3\\envs\\unet\\python.exe' 'PowerLine-Curve-Detection\\hard_neg_train.py'
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

from b0_freeze import set_seed, state_digest
from data import DATA_ROOT, ROOT, sha256
from local_ablation import extra_metrics
from local_data import LocalStore, build_target, load_documents
from local_focus import crop_at, evaluate
from local_model import LocalDetector, local_loss, predict_maps
from local_run import dump, optimizer
from train import protected_hashes

BASE = ROOT / 'experiments/fullmask_multiseed_20261215/full_ep10_seed0/fine_phase2.pt'
DEFAULT_REVIEW = DATA_ROOT.parent / '_review21_stage' / 'review100' / 'annotations'
OUT = DATA_ROOT / 'experiments/hard_neg_21_seed0_mix'


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_review_docs(ann_dir):
    ann_dir = Path(ann_dir)
    docs = []
    for f in sorted(ann_dir.glob('*.json')):
        d = json.loads(f.read_text(encoding='utf-8'))
        assert d.get('review_complete'), f'Review not complete: {d["image_id"]}'
        img = (f.parent / d['image_path']).resolve()
        assert img.is_file(), f'Missing image: {img}'
        d['image_path'] = str(img)
        with Image.open(img) as im:
            assert im.size == (d['width'], d['height']), f'Size mismatch: {d["image_id"]}'
        docs.append(d)
    return docs


def build_hard_neg_target(doc, dilate_radius=4):
    h, w = doc['height'], doc['width']
    by_id, order = {}, []
    for c in doc['curves']:
        if c.get('annotation_class') != 'wire':
            continue
        key = str(c.get('physical_instance_id'))
        if key not in by_id:
            by_id[key] = []
            order.append(key)
        by_id[key].append(c['centerline'])
    instances = [{'fragments': [{'polyline_xy': pts} for pts in by_id[k]]} for k in order]
    t = build_target({'height': h, 'width': w, 'instances': instances})
    towers = [c['centerline'] for c in doc['curves'] if c.get('annotation_class') == 'tower_hard_negative']
    hard = np.zeros((h, w), np.uint8)
    for pts in towers:
        q = np.rint(np.asarray(pts, np.float64)).astype(int)
        q[:, 0] = np.clip(q[:, 0], 0, w - 1)
        q[:, 1] = np.clip(q[:, 1], 0, h - 1)
        cv2.polylines(hard, [q], isClosed=False, color=1, thickness=1)
    if hard.any():
        k = 2 * dilate_radius + 1
        hard = cv2.dilate(hard, np.ones((k, k), np.uint8))
    # Never fight the positive wire supervision on overlapping pixels.
    hard = (hard > 0) & (t['heat'] < 0.01)
    t['hard_neg'] = hard.astype(np.float16)
    return t


class HardNegStore:
    def __init__(self, docs, cache_dir):
        self.docs = docs
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.mem = {}

    def get(self, doc):
        key = doc['image_id']
        if key not in self.mem:
            fp = hashlib.sha256(
                (json.dumps(doc, sort_keys=True) + Path(__file__).read_text(encoding='utf-8')).encode()
            ).hexdigest()[:16]
            path = self.cache / f'{key}_{fp}.npz'
            if path.exists():
                with np.load(path) as data:
                    t = {k: data[k] for k in data.files}
            else:
                t = build_hard_neg_target(doc)
                np.savez_compressed(path, **{k: v for k, v in t.items()})
            t['rgb'] = np.array(Image.open(doc['image_path']).convert('RGB'))
            self.mem[key] = t
        return self.mem[key]

    def patch(self, doc, rng, size=256):
        t = self.get(doc)
        h, w = t['heat'].shape
        ys_pos, xs_pos = np.nonzero(t['ids'])
        ys_neg, xs_neg = np.nonzero(t['hard_neg'])
        use_neg = bool(len(xs_neg)) and (rng.random() < 0.5 or not len(xs_pos))
        ys, xs = (ys_neg, xs_neg) if use_neg else (ys_pos, xs_pos)
        if len(xs) and rng.random() < 0.9:
            k = int(rng.integers(len(xs)))
            x = int(np.clip(xs[k] - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, max(0, w - size)))
            y = int(np.clip(ys[k] - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, max(0, h - size)))
        else:
            x = int(rng.integers(max(1, w - size + 1)))
            y = int(rng.integers(max(1, h - size + 1)))
        p = crop_at(t, x, y)
        p['crop'] = [x, y, min(size, w - x), min(size, h - y)]
        return p


def batch_tensors_hn(patches, device='cuda'):
    rgb = torch.from_numpy(np.stack([p['rgb'] for p in patches])).to(device).permute(0, 3, 1, 2).float() / 255
    mean = rgb.new_tensor([.485, .456, .406])[None, :, None, None]
    std = rgb.new_tensor([.229, .224, .225])[None, :, None, None]
    target = {k: torch.from_numpy(np.stack([p[k] for p in patches])).to(device)
              for k in ['heat', 'direction', 'offset', 'ids', 'valid', 'hard_neg']}
    return (rgb - mean) / std, target


def hard_neg_loss(output, t, hard_lambda=0.5, topk=64):
    loss, stats = local_loss(output, t)
    logits = output['heat'].float()[:, 0]
    hn = t['hard_neg'] > 0
    # softplus(logits) == BCE_with_logits(logits, 0); focus on the hardest tower pixels
    # (top-k per image) so the term targets false-positive response instead of being
    # diluted by the surrounding low-heat region.
    parts = []
    for bi in range(len(logits)):
        m = hn[bi]
        if m.any():
            v = F.softplus(logits[bi][m])
            k = min(topk, len(v))
            parts.append(v.topk(k).values.mean())
    hard = torch.stack(parts).mean() if parts else (logits.sum() * 0)
    loss = loss + hard_lambda * hard
    stats.update(loss=float(loss.detach()), hard_neg=float(hard.detach()))
    return loss, stats


@torch.no_grad()
def suppression_metrics(model, docs, store):
    rows = []
    for d in docs:
        t = store.get(d)
        heat = predict_maps(model, t['rgb'])['heat'][0]
        hn = t['hard_neg'] > 0
        pos = t['ids'] > 0
        rows.append({
            'image_id': d['image_id'],
            'tower_pixels': int(hn.sum()),
            'tower_heat_mean': float(heat[hn].mean()) if hn.any() else 0.0,
            'tower_above035_frac': float((heat[hn] >= 0.35).mean()) if hn.any() else 0.0,
            'wire_pixels': int(pos.sum()),
            'wire_heat_mean': float(heat[pos].mean()) if pos.any() else 0.0,
            'wire_above035_frac': float((heat[pos] >= 0.35).mean()) if pos.any() else 0.0,
        })
    tp = sum(r['tower_pixels'] for r in rows)
    wp = sum(r['wire_pixels'] for r in rows)
    summary = {
        'tower_pixels': tp,
        'tower_heat_mean': sum(r['tower_heat_mean'] * r['tower_pixels'] for r in rows) / max(1, tp),
        'tower_above035_frac': sum(r['tower_above035_frac'] * r['tower_pixels'] for r in rows) / max(1, tp),
        'wire_pixels': wp,
        'wire_heat_mean': sum(r['wire_heat_mean'] * r['wire_pixels'] for r in rows) / max(1, wp),
        'wire_above035_frac': sum(r['wire_above035_frac'] * r['wire_pixels'] for r in rows) / max(1, wp),
    }
    return summary, rows


@torch.no_grad()
def save_overlays(model, docs, store, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for d in docs:
        t = store.get(d)
        rgb = t['rgb'].copy()
        heat = predict_maps(model, rgb)['heat'][0]
        mask = heat >= 0.35
        rgb[mask] = (0.55 * rgb[mask] + 0.45 * np.array([255, 40, 40])).astype(np.uint8)
        canvas = Image.fromarray(rgb)
        draw = ImageDraw.Draw(canvas)
        for c in d['curves']:
            cls = c.get('annotation_class')
            color = '#54e39b' if cls == 'wire' else '#ffd166' if cls == 'tower_hard_negative' else '#56cbd4'
            pts = [tuple(map(float, p)) for p in c['centerline']]
            if len(pts) >= 2:
                draw.line(pts, fill=color, width=2)
        canvas.save(folder / f"{d['image_id']}.png")


def summarize_review(docs):
    return {
        'review_images': len(docs),
        'wire_curves': sum(1 for d in docs for c in d['curves'] if c.get('annotation_class') == 'wire'),
        'tower_hard_negative_curves': sum(1 for d in docs for c in d['curves'] if c.get('annotation_class') == 'tower_hard_negative'),
        'other_curves': sum(1 for d in docs for c in d['curves'] if c.get('annotation_class') not in ('wire', 'tower_hard_negative')),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--review-annotations', type=Path, default=DEFAULT_REVIEW)
    ap.add_argument('--base', type=Path, default=BASE)
    ap.add_argument('--output-dir', type=Path, default=OUT)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--crops-per-image', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--patch', type=int, default=256)
    ap.add_argument('--hard-lambda', type=float, default=0.15)
    ap.add_argument('--hard-dilate-radius', type=int, default=4)
    ap.add_argument('--mix-train', type=int, default=64,
                    help='Standard gold train crops mixed in each epoch to prevent catastrophic forgetting (0 disables).')
    ap.add_argument('--seed', type=int, default=0, help='Training-loop seed (match the base checkpoint seed for paired runs).')
    ap.add_argument('--check-inputs', action='store_true')
    args = ap.parse_args()

    review_docs = load_review_docs(args.review_annotations)
    if args.check_inputs:
        print(json.dumps({
            'review': summarize_review(review_docs),
            'base': str(args.base),
            'base_exists': args.base.is_file(),
            'base_sha256': file_sha(args.base) if args.base.is_file() else None,
            'review_annotations_dir': str(args.review_annotations),
            'output_dir': str(args.output_dir),
            'recipe': {'epochs': args.epochs, 'mix_train_crops_per_epoch': args.mix_train,
                       'hard_lambda': args.hard_lambda, 'crops_per_image': args.crops_per_image,
                       'seed': args.seed},
            'cuda_available': torch.cuda.is_available(),
        }, ensure_ascii=False, indent=2))
        return

    if not torch.cuda.is_available():
        ap.error('Training requires CUDA and a CUDA-enabled PyTorch environment.')

    out = args.output_dir.expanduser().resolve()
    if any((out / n).exists() for n in ('history.jsonl', 'train_summary.json', 'final.pt')):
        raise RuntimeError(f'Existing run preserved; refusing to overwrite {out}')
    out.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    before = protected_hashes()
    dump(out / 'protected_before.json', before)
    dump(out / 'config.json', {
        'experiment': f'hard_neg_21_seed{args.seed}',
        'seed': args.seed,
        'base': str(args.base),
        'base_sha256': file_sha(args.base),
        'review_annotations_dir': str(args.review_annotations),
        'review': summarize_review(review_docs),
        'review_annotation_sha256': {d['image_id']: file_sha(args.review_annotations / f"{d['image_id']}.json") for d in review_docs},
        'review_image_sha256': {d['image_id']: file_sha(d['image_path']) for d in review_docs},
        'epochs': args.epochs,
        'crops_per_image': args.crops_per_image,
        'batch': args.batch,
        'patch': args.patch,
        'hard_lambda': args.hard_lambda,
        'hard_dilate_radius': args.hard_dilate_radius,
        'mix_train_crops_per_epoch': args.mix_train,
        'loss': 'local_loss (wire positive, review + mixed standard train) + hard_lambda * mean over images of top-64 softplus(logits) on tower hard-negative pixels',
        'deterministic': True,
        'threshold': 0.35,
        'min_path': 12,
        'linking': False,
    })
    dump(out / 'environment.json', {
        'python': sys.version,
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'gpu': torch.cuda.get_device_name(0),
        'deterministic': True,
    })
    src = out / 'source'
    src.mkdir(parents=True, exist_ok=True)
    import shutil
    for p in Path(__file__).parent.glob('*.py'):
        shutil.copy2(p, src / p.name)

    store = HardNegStore(review_docs, out / 'hard_targets')
    store.get(review_docs[0])  # eager-build the first target to fail fast on any bad polyline

    # Standard gold train images are mixed in to prevent catastrophic forgetting of normal wires.
    docs, manifest = load_documents()
    train_docs = docs['train']
    train_store = LocalStore(docs, out / 'train_targets')

    # Baseline (before) suppression metrics.
    set_seed(args.seed)
    model = LocalDetector(False).cuda()
    model.load_state_dict(torch.load(args.base, map_location='cpu', weights_only=True), strict=True)
    initial = state_digest(model.state_dict())
    before_summary, before_rows = suppression_metrics(model, review_docs, store)
    dump(out / 'suppression_before.json', {'summary': before_summary, 'rows': before_rows})

    opt = optimizer(model)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    rng = np.random.default_rng(args.seed)
    start = time.time()
    total_skip = 0
    attempted_updates = 0
    plan_hash = hashlib.sha256()
    per_epoch = []
    for ep in range(1, args.epochs + 1):
        factor = min(1.0, ep / 5.0) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, ep - 5) / max(1, args.epochs - 5))))
        for g, lr in zip(opt.param_groups, [5e-5, 5e-4]):
            g['lr'] = lr * factor
        patches, specs = [], []
        for k in rng.permutation(len(review_docs)):
            d = review_docs[k]
            for _ in range(args.crops_per_image):
                p = store.patch(d, rng, size=args.patch)
                patches.append(p)
                specs.append({'image_id': d['image_id'], 'crop': p['crop'], 'mix': False})
        if args.mix_train > 0 and train_docs:
            order = rng.permutation(len(train_docs))
            for i in range(args.mix_train):
                d = train_docs[int(order[i % len(order)])]
                p = train_store.patch(d, rng, size=args.patch)
                p['hard_neg'] = np.zeros((args.patch, args.patch), np.float16)
                patches.append(p)
                specs.append({'image_id': d['image_id'], 'crop': p['crop'], 'mix': True})
        stats = []
        for j in range(0, len(patches), args.batch):
            batch = patches[j:j + args.batch]
            attempted_updates += 1
            x, t = batch_tensors_hn(batch)
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                loss, st = hard_neg_loss(model(x), t, args.hard_lambda)
            if not torch.isfinite(loss):
                raise FloatingPointError(st)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skip = scaler.get_scale() < old
            total_skip += skip
            st.update(grad_norm=float(norm), skipped=skip)
            stats.append(st)
        plan_hash.update(json.dumps(specs, sort_keys=True).encode())
        ep_loss = float(np.mean([s['loss'] for s in stats]))
        per_epoch.append({'epoch': ep, 'mean_loss': ep_loss, 'lr_factor': factor})
        with (out / 'history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'epoch': ep, 'mean_loss': ep_loss, 'lr_factor': factor, 'steps': stats, 'inputs': specs}) + '\n')
        if ep % 5 == 0:
            print(f'HARD-NEG ep={ep}/{args.epochs} loss={ep_loss:.4f} hard={np.mean([s["hard_neg"] for s in stats]):.4f} skips={total_skip}', flush=True)

    torch.save(model.state_dict(), out / 'final.pt')
    dump(out / 'train_summary.json', {
        'seed': args.seed,
        'base_sha256': file_sha(args.base),
        'initial_state_sha256': initial,
        'final_state_sha256': state_digest(model.state_dict()),
        'final_sha256': file_sha(out / 'final.pt'),
        'input_plan_sha256': plan_hash.hexdigest(),
        'attempted_updates': attempted_updates,
        'skipped': total_skip,
        'training_seconds': time.time() - start,
        'epochs': args.epochs,
        'crops_per_image': args.crops_per_image,
        'mix_train_crops_per_epoch': args.mix_train,
        'hard_lambda': args.hard_lambda,
    })

    after_summary, after_rows = suppression_metrics(model, review_docs, store)
    dump(out / 'suppression_after.json', {'summary': after_summary, 'rows': after_rows})
    save_overlays(model, review_docs, store, out / 'overlays')

    # 22-val regression check (frozen gold v1.1 validation set).
    val_store = LocalStore(docs, out / 'val_targets')
    val_result = evaluate(model, docs['val'], val_store, out / 'val')
    focused = extra_metrics(out / 'val')

    assert protected_hashes() == before, 'Protected hashes modified during training!'
    dump(out / 'audit.json', {
        'protected_files_unchanged': True,
        'protected_count': len(before),
        'review_annotations_read_only': True,
        'review_annotation_sha256': {d['image_id']: file_sha(args.review_annotations / f"{d['image_id']}.json") for d in review_docs},
        'test_geometry_read': False,
        'complete': True,
    })
    dump(out / 'regression_val.json', {'summary': val_result, 'focused': focused})

    print(json.dumps({
        'tower_before_above035': round(before_summary['tower_above035_frac'], 4),
        'tower_after_above035': round(after_summary['tower_above035_frac'], 4),
        'tower_heat_mean_before': round(before_summary['tower_heat_mean'], 4),
        'tower_heat_mean_after': round(after_summary['tower_heat_mean'], 4),
        'wire_before_above035': round(before_summary['wire_above035_frac'], 4),
        'wire_after_above035': round(after_summary['wire_above035_frac'], 4),
        'val_precision4': round(val_result['precision4'], 4),
        'val_recall4': round(val_result['recall4'], 4),
        'val_empty_false_paths': val_result['empty_false_paths'],
        'output_dir': str(out),
    }, ensure_ascii=False, indent=2))
    print('HARD-NEG COMPLETE', flush=True)


if __name__ == '__main__':
    main()
