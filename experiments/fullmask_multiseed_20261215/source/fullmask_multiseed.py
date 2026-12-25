"""Multi-seed paired full-mask (1492 v2 manifest) vs equal-update small-mask control.

Follows experiments/fullmask_multiseed_20261215/实验方案.md strictly:
- Unchanged LocalDetector architecture, strict determinism, no photometric aug, no relation linking.
- Read-only gold v1.1 labels (64 train / 22 val; 14 test never read) and v2 train mask manifest (1492).
- Refuses to overwrite any existing run directory; verifies all 699 protected files and 1492 train RGB/Mask hashes.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import convolve, distance_transform_edt
from skimage.morphology import skeletonize
from torch.nn import functional as F

from b0_freeze import set_seed, state_digest
from data import LABELS, ROOT, TRAIN_MASK_MANIFEST_V2, resolve_project_path, sha256
from local_ablation import extra_metrics
from local_data import LocalStore, load_documents
from local_focus import crop_at, evaluate
from local_model import LocalDetector, batch_tensors, local_loss
from local_run import dump, optimizer
from train import protected_hashes

OUT = ROOT / 'experiments/fullmask_multiseed_20261215'
USAGE_V2 = TRAIN_MASK_MANIFEST_V2.parent / 'training_usage_v2.json'


def read(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class WeakStoreV2:
    """Cache mask-skeleton heat targets keyed by (image_id, mask_sha256[:12])."""

    def __init__(self, cache_dir: Path):
        self.mem = OrderedDict()
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)

    def get(self, row):
        key = f"{row['image_id']}_{row['mask_sha256'][:12]}"
        if key in self.mem:
            self.mem.move_to_end(key)
            return self.mem[key]
        hp = self.cache / f'{key}_heat.npy'
        vp = self.cache / f'{key}_valid.npy'
        mask_path = resolve_project_path(row['mask_path'])
        image_path = resolve_project_path(row['image_path'])
        if not hp.exists() or not vp.exists():
            fg = np.array(Image.open(mask_path)) == 1
            sk = skeletonize(fg)
            if sk.any():
                heat = np.exp(-0.5 * (distance_transform_edt(~sk) / 1.25) ** 2).astype(np.float16)
            else:
                heat = np.zeros(fg.shape, np.float16)
            deg = convolve(sk.astype(np.int16), np.ones((3, 3), np.int16)) - sk
            valid = (1 - cv2.dilate(((deg > 2) & sk).astype(np.uint8), np.ones((3, 3), np.uint8))).astype(np.uint8)
            np.save(hp, heat)
            np.save(vp, valid)
        t = {
            'rgb': np.array(Image.open(image_path).convert('RGB')),
            'heat': np.load(hp),
            'valid': np.load(vp),
        }
        self.mem[key] = t
        if len(self.mem) > 48:
            self.mem.popitem(last=False)
        return t

    def patch(self, row, rng):
        t = self.get(row)
        h, w = t['heat'].shape
        ys, xs = np.where(t['heat'] > 0.8)
        if len(xs) and rng.random() < 0.75:
            k = int(rng.integers(len(xs)))
            x = int(np.clip(xs[k] - 128 + rng.integers(-64, 65), 0, max(0, w - 256)))
            y = int(np.clip(ys[k] - 128 + rng.integers(-64, 65), 0, max(0, h - 256)))
        else:
            x = int(rng.integers(max(1, w - 256 + 1)))
            y = int(rng.integers(max(1, h - 256 + 1)))
        p = crop_at(t, x, y)
        p['crop'] = [x, y, min(256, w - x), min(256, h - y)]
        return p


def weak_loss(output, t, weights):
    logits = output['heat'].float()
    h = t['heat'].float()[:, None]
    v = t['valid'].float()[:, None]
    p = logits.sigmoid()
    bce = (F.binary_cross_entropy_with_logits(logits, h, reduction='none') * (1 + 15 * h) * v).sum((1, 2, 3)) / v.sum((1, 2, 3)).clamp_min(1)
    dice = 1 - (2 * (p * h * v).sum((1, 2, 3)) + 1) / ((p * v).sum((1, 2, 3)) + (h * v).sum((1, 2, 3)) + 1)
    return ((bce + dice) * logits.new_tensor(weights)).mean()


def update_step(m, opt, scaler, patches, weak=False, weights=None):
    if weak:
        for p in patches:
            p['direction'] = np.zeros((2, 256, 256), np.float16)
            p['offset'] = p['direction'].copy()
            p['ids'] = np.zeros((256, 256), np.int16)
    x, t = batch_tensors(patches)
    m.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.float16):
        o = m(x)
        loss = weak_loss(o, t, weights) if weak else local_loss(o, t)[0]
    if not torch.isfinite(loss):
        raise FloatingPointError('nonfinite loss')
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    old = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    return {'loss': float(loss.detach()), 'grad_norm': float(norm), 'skipped': scaler.get_scale() < old}


def run_single(pool_type: str, pretrain_epochs: int, seed: int, pool, docs, manual: LocalStore, weakstore: WeakStoreV2, full_count: int):
    run_name = f'{pool_type}_ep{pretrain_epochs}_seed{seed}'
    dest = OUT / run_name
    if (dest / 'pretrain_history.jsonl').exists() or (dest / 'fine_history.jsonl').exists() or (dest / 'final_summary.json').exists():
        raise RuntimeError(f'Existing run preserved; refusing to overwrite {dest}')
    dest.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    m = LocalDetector(True).cuda()
    initial = state_digest(m.state_dict())

    opt = optimizer(m)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    rng = np.random.default_rng(seed)
    counter = 0
    skips = 0
    start = time.time()

    for ep in range(1, pretrain_epochs + 1):
        denom = max(1, pretrain_epochs - 1)
        factor = min(1.0, ep) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / denom)))
        for g, lr in zip(opt.param_groups, [5e-5, 5e-4]):
            g['lr'] = lr * factor
        if pool_type == 'full':
            sequence = [pool[k] for k in rng.permutation(len(pool))]
        else:
            sequence = []
            while len(sequence) < full_count:
                sequence.extend(pool[k] for k in rng.permutation(len(pool)))
            sequence = sequence[:full_count]
        specs = []
        stats = []
        for j in range(0, full_count, 8):
            rr = sequence[j:j + 8]
            pp = [weakstore.patch(r, rng) for r in rr]
            weights = [float(r['sample_weight']) for r in rr]
            st = update_step(m, opt, scaler, pp, weak=True, weights=weights)
            stats.append(st)
            skips += int(st['skipped'])
            counter += 1
            specs.extend({'image_id': r['image_id'], 'crop': p['crop'], 'weight': w} for r, p, w in zip(rr, pp, weights))
        ep_loss = float(np.mean([s['loss'] for s in stats]))
        print(f'PRETRAIN {run_name} ep={ep}/{pretrain_epochs} steps={counter} mean_loss={ep_loss:.4f} skips={skips}', flush=True)
        with (dest / 'pretrain_history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps({'epoch': ep, 'lr_factor': factor, 'mean_loss': ep_loss, 'updates': stats, 'inputs': specs}) + '\n')

    torch.save(m.state_dict(), dest / 'pretrain.pt')
    pre_seconds = time.time() - start

    finehash = hashlib.sha256()
    fine_skips = 0
    for phase in [1, 2]:
        set_seed(seed)
        rng = np.random.default_rng(seed)
        opt = optimizer(m)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        for ep in range(1, 101):
            factor = min(1.0, ep / 5.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * max(0, ep - 5) / 95.0)))
            for g, lr in zip(opt.param_groups, [5e-5, 5e-4]):
                g['lr'] = lr * factor
            seq = [docs['train'][k] for k in rng.permutation(len(docs['train']))]
            stats = []
            specs = []
            for j in range(0, len(seq), 8):
                ds = seq[j:j + 8]
                pp = [manual.patch(d, rng) for d in ds]
                st = update_step(m, opt, scaler, pp, weak=False)
                stats.append(st)
                fine_skips += int(st['skipped'])
                specs.extend({'image_id': d['image_id'], 'crop': p['crop']} for d, p in zip(ds, pp))
            finehash.update(json.dumps(specs, sort_keys=True).encode())
            ep_loss = float(np.mean([s['loss'] for s in stats]))
            with (dest / 'fine_history.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps({'phase': phase, 'epoch': ep, 'mean_loss': ep_loss, 'steps': stats, 'inputs': specs}) + '\n')
            if ep % 25 == 0:
                print(f'FINE {run_name} phase={phase} ep={ep}/100 loss={ep_loss:.4f} skips={fine_skips}', flush=True)
        torch.save(m.state_dict(), dest / f'fine_phase{phase}.pt')

    total_seconds = time.time() - start
    info = {
        'run_name': run_name,
        'pool_type': pool_type,
        'pretrain_epochs': pretrain_epochs,
        'seed': seed,
        'initial_state_sha256': initial,
        'pretrain_pool': len(pool),
        'pretrain_updates': counter,
        'pretrain_presentations': pretrain_epochs * full_count,
        'pretrain_skips': skips,
        'fine_updates': 1600,
        'fine_skips': fine_skips,
        'fine_plan_sha256': finehash.hexdigest(),
        'pretrain_seconds': pre_seconds,
        'total_training_seconds': total_seconds,
        'final_state_sha256': state_digest(m.state_dict()),
    }
    dump(dest / 'train_summary.json', info)

    result = evaluate(m, docs['val'], manual, dest / 'val')
    result['focused'] = extra_metrics(dest / 'val')
    dump(dest / 'final_summary.json', result)
    print(
        f"DONE {run_name}: P4={result['precision4']:.2%} R4={result['recall4']:.2%} "
        f"ShortR4={result['short_recall4']:.2%} Miss={result['near_total_misses']}/{result['majority_misses']} "
        f"Empty={result['empty_false_paths']}/{result['focused']['empty_arc_length_px']:.1f}px ({total_seconds:.1f}s)",
        flush=True,
    )
    del m, opt
    torch.cuda.empty_cache()
    return result, info


def init_or_verify_experiment_meta(rows, usage_v2, docs, manifest):
    plan_path = OUT / '实验方案.md'
    assert plan_path.exists(), f'Plan must be written before running training: {plan_path}'
    before = protected_hashes()
    prot_file = OUT / 'protected_before.json'
    if prot_file.exists():
        assert before == read(prot_file), 'Protected hashes changed since experiment initialization!'
    else:
        dump(prot_file, before)

    # Verify all 1492 train image & selected mask hashes before running
    for r in rows:
        assert r['split'] == 'train' and r['decode_valid']
        assert sha256(r['image_path']) == r['image_sha256'], f"Image hash mismatch: {r['image_id']}"
        assert sha256(r['mask_path']) == r['mask_sha256'], f"Mask hash mismatch: {r['image_id']}"

    if not (OUT / 'manifest.json').exists():
        dump(OUT / 'manifest.json', manifest)
    if not (OUT / 'training_usage.json').exists():
        dump(OUT / 'training_usage.json', {
            'source_manifest_v2': str(TRAIN_MASK_MANIFEST_V2.relative_to(ROOT)).replace('\\', '/'),
            'source_manifest_v2_sha256': sha256(TRAIN_MASK_MANIFEST_V2),
            'source_usage_v2': str(USAGE_V2.relative_to(ROOT)).replace('\\', '/'),
            'source_usage_v2_sha256': sha256(USAGE_V2),
            'pool_count': len(rows),
            'small_control_count': len(docs['train']),
            'confirmed_empty_ids': usage_v2['confirmed_empty_ids'],
            'deferred_empty_ids': usage_v2['deferred_empty_ids'],
            'weight_1_0_count': sum(float(r['sample_weight']) == 1.0 for r in rows),
            'weight_0_5_count': sum(float(r['sample_weight']) == 0.5 for r in rows),
            'all_training_split': 'train',
            'test_geometry_read': False,
        })
    if not (OUT / 'config.json').exists():
        dump(OUT / 'config.json', {
            'experiment': 'fullmask_multiseed_20261215',
            'labels_dir': str(LABELS.relative_to(ROOT)).replace('\\', '/'),
            'manifest_v2': str(TRAIN_MASK_MANIFEST_V2.relative_to(ROOT)).replace('\\', '/'),
            'full_pool': len(rows),
            'small_pool': len(docs['train']),
            'updates_per_pretrain_epoch': math.ceil(len(rows) / 8),
            'fine_epochs': [100, 100],
            'architecture': 'unchanged LocalDetector',
            'pretrain_targets': 'auto_suggested mask skeleton heat only (v2 manifest)',
            'threshold': 0.35,
            'min_path': 12,
            'deterministic': True,
            'plan_sha256': sha256(plan_path),
            'pretrained_sha256': sha256(ROOT / 'PowerLine-Curve-Detection/weights/resnet18-f37072fd.pth'),
        })
    if not (OUT / 'environment.json').exists():
        dump(OUT / 'environment.json', {
            'python': sys.version,
            'platform': platform.platform(),
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(),
            'gpu': torch.cuda.get_device_name(0),
            'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
            'tf32_cudnn': torch.backends.cudnn.allow_tf32,
            'deterministic': True,
        })
    if not (OUT / 'requirements_freeze.txt').exists():
        pkgs = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions() if d.metadata.get('Name'))
        (OUT / 'requirements_freeze.txt').write_text('\n'.join(pkgs) + '\n', encoding='utf-8')

    src = OUT / 'source'
    if not src.exists():
        src.mkdir(parents=True, exist_ok=True)
        for p in Path(__file__).parent.glob('*.py'):
            shutil.copy2(p, src / p.name)
        shutil.copy2(plan_path, src / plan_path.name)
    return before


def parse_spec(spec: str):
    # format: small_ep5_seed0 or full_ep10_seed2
    parts = spec.split('_')
    assert len(parts) == 3 and parts[0] in ('small', 'full') and parts[1].startswith('ep') and parts[2].startswith('seed'), f'Bad run spec: {spec}'
    return parts[0], int(parts[1][2:]), int(parts[2][4:])


def main():
    parser = argparse.ArgumentParser(description='Run paired multi-seed full-mask vs small-mask experiments.')
    parser.add_argument(
        '--runs',
        nargs='+',
        required=True,
        help='Ordered run specs like small_ep5_seed0 full_ep5_seed0 small_ep10_seed0 full_ep10_seed0',
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    set_seed(0)

    rows = read(TRAIN_MASK_MANIFEST_V2)
    usage_v2 = read(USAGE_V2)
    docs, manifest = load_documents()

    train64_ids = {d['image_id'] for d in docs['train']}
    val22_ids = {d['image_id'] for d in docs['val']}
    assert len(rows) == 1492 and usage_v2['pool_count'] == 1492 and len(usage_v2['deferred_empty_ids']) == 0
    assert train64_ids <= {r['image_id'] for r in rows}
    assert val22_ids.isdisjoint({r['image_id'] for r in rows})
    small = [r for r in rows if r['image_id'] in train64_ids]
    assert len(small) == 64

    before = init_or_verify_experiment_meta(rows, usage_v2, docs, manifest)

    manual = LocalStore(docs, OUT / 'manual_targets')
    ws = WeakStoreV2(OUT / 'weak_targets')

    comp_path = OUT / 'comparison.json'
    results = read(comp_path) if comp_path.exists() else {}

    for spec in args.runs:
        pool_type, pretrain_epochs, seed = parse_spec(spec)
        rr = rows if pool_type == 'full' else small
        res, _ = run_single(pool_type, pretrain_epochs, seed, rr, docs, manual, ws, len(rows))
        results[spec] = res
        dump(comp_path, results)

    # Verify paired invariants across all completed runs in OUT
    paired_checks = {}
    all_summaries = {p.parent.name: read(p) for p in OUT.glob('*/train_summary.json')}
    for name, s_info in sorted(all_summaries.items()):
        if not name.startswith('small_'):
            continue
        f_name = 'full_' + name[len('small_'):]
        if f_name not in all_summaries:
            continue
        f_info = all_summaries[f_name]
        assert s_info['initial_state_sha256'] == f_info['initial_state_sha256'], f'Init mismatch: {name} vs {f_name}'
        assert s_info['fine_plan_sha256'] == f_info['fine_plan_sha256'], f'Fine plan mismatch: {name} vs {f_name}'
        assert s_info['pretrain_updates'] == f_info['pretrain_updates']
        assert s_info['pretrain_presentations'] == f_info['pretrain_presentations']
        assert s_info['fine_updates'] == f_info['fine_updates'] == 1600
        paired_checks[f'{name}_vs_{f_name}'] = {
            'same_initial_model': True,
            'shared_fine_input_plan': True,
            'equal_pretrain_updates': s_info['pretrain_updates'],
            'equal_fine_updates': s_info['fine_updates'],
        }

    assert protected_hashes() == before, 'Protected hashes modified during training!'
    all_1492_ok = all(
        sha256(r['image_path']) == r['image_sha256'] and sha256(r['mask_path']) == r['mask_sha256']
        for r in rows
    )
    assert all_1492_ok, 'One or more of the 1492 train RGB/Mask files changed!'

    dump(OUT / 'audit_final.json', {
        'manual_protected_unchanged': True,
        'protected_count': len(before),
        'all_1492_image_mask_hashes_unchanged': True,
        'training_only_original_train': True,
        'test_geometry_read': False,
        'completed_runs': sorted(all_summaries.keys()),
        'paired_checks': paired_checks,
        'complete': True,
    })
    print('BATCH COMPLETE:', args.runs, flush=True)


if __name__ == '__main__':
    main()
