"""Phase 2: Apples-to-apples public segmentation baselines (zero custom modules):
  - DeepLabV3-ResNet50 (heavy classic ASPP baseline, COCO_WITH_VOC_LABELS_V1 pretrained)
  - LR-ASPP-MobileNetV3-Large (lightweight modern mobile baseline, COCO_WITH_VOC_LABELS_V1 pretrained)

Evaluates on:
  1. Fixed-camera monitor: train64 + B3 train1492 -> confirmed val22 (22-img det + 19-img integrity)
     (Stage 1 weak 5 epochs batch=4 @512, Stage 2 manual 80 epochs w/ 0.35 weak replay @512).
  2. TTPLA official 905/109/220 -> cable class (exact ttfit.py recipe: 362 steps, batch=5, 384x384).

Uses standard `skeletonize(prob >= 0.35)` + walk_skeleton(min_length=12) to extract paths.
Strict batch_size >= 2 for BatchNorm stability, Seed 0, FP16 AMP, skips == 0.
Never touches sealed test14.
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from torch import nn
from torch.nn import functional as F
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    LRASPP_MobileNet_V3_Large_Weights,
    deeplabv3_resnet50,
    lraspp_mobilenet_v3_large,
)

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'
TT_CACHE_RO = P / 'ttcache'
TT_MANIFEST_RO = P / 'ttmanifest.json'

sys.path[:0] = [
    str(OUT),
    str(P),
    str(SRC),
    str(TOOLS),
    str(EX / 'l4_hn_ms_seed0_20261226'),
    str(EX / 'ttpla_zeroshot_20261226'),
    str(TT_CACHE_RO / 'vendor'),
]

from b0_freeze import read, set_seed, state_digest
from local_graph import length
from reeval_b0_full import extra, ig, integrity_summary, score_image as local_score
from run_l4_hn_ms import MANUAL_CACHE_RO, ScaledManualStore, crop_manual_patch, crop_weak_scaled, verify_splits_and_load
from eval_ttpla_zeroshot import _agg_run, _score_one
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as masklib
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_public_model(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == 'deeplabv3_r50':
        w = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
        m = deeplabv3_resnet50(weights=w, aux_loss=True if pretrained else False)
        m.aux_classifier = None
        m.classifier[-1] = nn.Conv2d(256, 1, kernel_size=1)
        nn.init.normal_(m.classifier[-1].weight, std=0.01)
        nn.init.constant_(m.classifier[-1].bias, -2.0)
        return m
    elif arch == 'lraspp_mnv3':
        w = LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
        m = lraspp_mobilenet_v3_large(weights=w)
        m.classifier.low_classifier = nn.Conv2d(40, 1, kernel_size=1)
        m.classifier.high_classifier = nn.Conv2d(128, 1, kernel_size=1)
        for layer in (m.classifier.low_classifier, m.classifier.high_classifier):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.constant_(layer.bias, -1.0)
        return m
    raise ValueError(f'Unknown arch: {arch}')


@torch.no_grad()
def predict_prob(model: nn.Module, rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    x = torch.from_numpy(np.asarray(rgb).copy()).cuda().permute(2, 0, 1)[None].float() / 255.0
    mu = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    sd = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    x = (x - mu) / sd
    ph, pw = (-h) % 32, (-w) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
    model.eval()
    z = model(x)['out'][0, 0, :h, :w].float().sigmoid().cpu().numpy()
    return z


def trace_prob_skeleton(prob: np.ndarray, threshold: float = 0.35, min_length: float = 12.0):
    """Standard threshold + morphological skeletonization + degree-walk (no direction/offset heads)."""
    sk = skeletonize(prob >= threshold)
    ys, xs = np.nonzero(sk)
    pixels = set(zip(xs.tolist(), ys.tolist()))
    adj = {}
    for x, y in pixels:
        nb = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = (x + dx, y + dy)
                if (dx == 0 and dy == 0) or q not in pixels:
                    continue
                if dx and dy and ((x + dx, y) in pixels or (x, y + dy) in pixels):
                    continue
                nb.append(q)
        adj[(x, y)] = sorted(nb)
    visited = set()
    paths = []
    starts = sorted(k for k, v in adj.items() if len(v) != 2)

    def walk(a, b):
        res = [a]
        prev, cur = a, b
        while True:
            visited.add(tuple(sorted((prev, cur))))
            res.append(cur)
            if len(adj[cur]) != 2:
                break
            nxt = adj[cur][0] if adj[cur][1] == prev else adj[cur][1]
            if tuple(sorted((cur, nxt))) in visited:
                break
            prev, cur = cur, nxt
        return res

    for a in starts + sorted(pixels):
        for b in adj[a]:
            if tuple(sorted((a, b))) in visited:
                continue
            q = np.asarray(walk(a, b), np.float32)
            if length(q) < min_length:
                continue
            paths.append(q)
    return paths


def _seg_heat_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, pos_w: float = 15.0, dice_w: float = 1.0):
    lf = logits.float()
    h = target.float()
    v = valid.float()
    p = lf.sigmoid()
    bce = (F.binary_cross_entropy_with_logits(lf, h, reduction='none') * (1.0 + pos_w * h) * v).sum() / v.sum().clamp_min(1)
    dice = 1.0 - (2.0 * (p * h * v).sum() + 1.0) / ((p * v).sum() + (h * v).sum() + 1.0)
    return bce + dice_w * dice


def _rle(xs, ys):
    v = np.sort(xs * 2160 + ys)
    ends = np.flatnonzero(np.diff(v) != 1)
    lo = np.r_[v[0], v[ends + 1]]
    hi = np.r_[v[ends] + 1, v[-1] + 1]
    counts = np.r_[np.column_stack([lo - np.r_[0, hi[:-1]], hi - lo]).ravel(), 8294400 - hi[-1]]
    return masklib.frPyObjects({'counts': counts.tolist(), 'size': [2160, 3840]}, 2160, 3840)


def _proposals_from_prob(prob: np.ndarray, ps, iid: int):
    if not ps:
        return []
    pts = np.concatenate(ps)
    ids = np.repeat(np.arange(len(ps)), [len(p) for p in ps])
    y, x = np.nonzero(prob >= 0.5)
    if not len(y):
        return []
    dist, idx = cKDTree(pts).query(np.column_stack([x, y]))
    canvas = np.zeros_like(prob, dtype=np.int32)
    good = dist <= 3.0
    canvas[y[good], x[good]] = ids[idx[good]] + 1
    ymap = np.floor((np.arange(2160) + 0.5) * 0.225).astype(int)
    xmap = np.floor((np.arange(3840) + 0.5) * 0.225).astype(int)
    cy, cx = np.nonzero(canvas)
    if not len(cy):
        return []
    x0 = np.ceil(cx / 0.225 - 0.5).astype(int)
    y0 = np.ceil(cy / 0.225 - 0.5).astype(int)
    xx = x0[:, None] + np.tile(np.arange(5), 5)
    yy = y0[:, None] + np.repeat(np.arange(5), 5)
    valid = (xx < 3840) & (yy < 2160) & (xmap[xx.clip(0, 3839)] == cx[:, None]) & (ymap[yy.clip(0, 2159)] == cy[:, None])
    labels = np.broadcast_to(canvas[cy, cx, None], valid.shape)[valid]
    xx = xx[valid]
    yy = yy[valid]
    out = []
    for k in np.unique(labels):
        take = labels == k
        rm = _rle(xx[take], yy[take])
        assert int(masklib.area(rm)) == int(take.sum())
        path = np.rint(ps[k - 1]).astype(int)
        path[:, 0] = path[:, 0].clip(0, prob.shape[1] - 1)
        path[:, 1] = path[:, 1].clip(0, prob.shape[0] - 1)
        conf = float(prob[path[:, 1], path[:, 0]].mean() * min(1.0, len(path) / 80.0) ** 0.25)
        rm['counts'] = rm['counts'].decode()
        out.append({'image_id': iid, 'category_id': 1, 'score': conf, 'segmentation': rm})
    return out


def _make_batch(patches):
    rgb = torch.from_numpy(np.stack([p['rgb'] for p in patches])).cuda().permute(0, 3, 1, 2).float() / 255.0
    mu = rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    sd = rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    h = torch.from_numpy(np.stack([p['heat'] for p in patches])).cuda().float()[:, None]
    v = torch.from_numpy(np.stack([p['valid'] for p in patches])).cuda().float()[:, None]
    return (rgb - mu) / sd, h, v


def train_eval_monitor(arch: str):
    adir = OUT / 'monitor_baselines' / arch
    adir.mkdir(parents=True, exist_ok=True)
    res_p = adir / 'val22_summary.json'
    if res_p.exists() and (adir / 'final.pt').exists():
        print(f'[mon {arch}] already done, skipping.', flush=True)
        return read(res_p)

    verify_frozen_integrity()
    prot_before = protected_hashes()
    train_docs, val_docs, pool, weak_access, _ = verify_splits_and_load()
    ms_store = ScaledManualStore(MANUAL_CACHE_RO, EX / 'l4_hn_ms_seed0_20261226/ms_cache')
    for d in train_docs:
        _ = ms_store.get(d, 1.0)

    set_seed(0)
    model = build_public_model(arch, pretrained=True).cuda().train()
    bb_ids = {id(p) for p in model.backbone.parameters()}
    lr_bb = 5e-5 if arch == 'deeplabv3_r50' else 1e-4
    lr_hd = 5e-4 if arch == 'deeplabv3_r50' else 1e-3
    opt = torch.optim.AdamW([
        {'params': list(model.backbone.parameters()), 'lr': lr_bb},
        {'params': [p for p in model.parameters() if id(p) not in bb_ids], 'lr': lr_hd},
    ], weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', init_scale=2048)
    rng = np.random.default_rng(20261227)
    t0 = time.time()
    skips = 0
    steps = 0

    # Stage 1: weak pretraining (5 epochs on train1492, batch=4, drop tail len<2)
    n_pre_ep = 5
    pre_steps = n_pre_ep * (len(pool) // 4)
    log_rows = []
    for ep in range(n_pre_ep):
        order = rng.permutation(len(pool))
        for j in range(0, len(order) - 3, 4):
            prog = steps / max(1, pre_steps)
            mult = min(1.0, (steps + 1) / 30.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg, bl in zip(opt.param_groups, (lr_bb, lr_hd)):
                pg['lr'] = mult * bl
            patches = [crop_weak_scaled(weak_access.get(pool[int(k)]['image_id']), None, None, 1.0, rng, size=512) for k in order[j:j + 4]]
            x, h, v = _make_batch(patches)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                z = model(x)['out']
                loss = _seg_heat_loss(z, h, v, pos_w=15.0, dice_w=1.0)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            prev = scaler.get_scale()
            scaler.step(opt); scaler.update()
            sk = bool(scaler.get_scale() < prev)
            skips += int(sk)
            steps += 1
            log_rows.append({'stage': 'weak', 'step': steps, 'loss': round(float(loss.detach()), 5), 'skip': sk})
        print(f'[mon {arch}] weak ep {ep+1}/{n_pre_ep} steps={steps} skips={skips} t={time.time()-t0:.0f}s', flush=True)

    # Stage 2: manual train64 fine-tuning (80 epochs, batch=4 + 2 weak replay, cosine)
    n_ft_ep = 80
    ft_steps = 0
    total_ft = n_ft_ep * (len(train_docs) // 4)
    w_order, w_ptr = [], 0
    for ep in range(n_ft_ep):
        order = rng.permutation(len(train_docs))
        for j in range(0, len(order), 4):
            prog = ft_steps / max(1, total_ft)
            mult = min(1.0, (ft_steps + 1) / 40.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg, bl in zip(opt.param_groups, (lr_bb * 0.5, lr_hd * 0.5)):
                pg['lr'] = mult * bl
            m_patches = [crop_manual_patch(ms_store.get(train_docs[int(k)], 1.0), rng, bool(train_docs[int(k)]['instances']), size=512) for k in order[j:j + 4]]
            xm, hm, vm = _make_batch(m_patches)
            if w_ptr + 2 > len(w_order):
                w_order = rng.permutation(len(pool)).tolist()
                w_ptr = 0
            w_patches = [crop_weak_scaled(weak_access.get(pool[k]['image_id']), None, None, 1.0, rng, size=512) for k in w_order[w_ptr:w_ptr + 2]]
            w_ptr += 2
            xw, hw, vw = _make_batch(w_patches)

            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                lm = _seg_heat_loss(model(xm)['out'], hm, vm, pos_w=15.0, dice_w=1.0)
                lw = _seg_heat_loss(model(xw)['out'], hw, vw, pos_w=15.0, dice_w=1.0)
                loss = lm + 0.35 * lw
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            prev = scaler.get_scale()
            scaler.step(opt); scaler.update()
            sk = bool(scaler.get_scale() < prev)
            skips += int(sk)
            steps += 1
            ft_steps += 1
            log_rows.append({'stage': 'fine', 'step': steps, 'loss': round(float(loss.detach()), 5), 'skip': sk})
        if (ep + 1) % 20 == 0 or ep == 0:
            print(f'[mon {arch}] fine ep {ep+1}/{n_ft_ep} loss={float(loss.detach()):.4f} skips={skips} t={time.time()-t0:.0f}s', flush=True)

    assert protected_hashes() == prot_before
    verify_frozen_integrity()
    ckpt = adir / 'final.pt'
    torch.save(model.state_dict(), ckpt)
    (adir / 'train_log.jsonl').write_text('\n'.join(json.dumps(r) for r in log_rows) + '\n', encoding='utf-8')

    # Evaluate on confirmed val22 (exact same metrics as monitor_eval.py)
    model.eval()
    raw_rows, region = [], {}
    ig.fragments, ig.images, ig.endpoints, ig.branches = [], [], [], []
    for d in val_docs:
        rgb = np.array(Image.open(d['image_path']).convert('RGB'))
        prob = predict_prob(model, rgb)
        ps = trace_prob_skeleton(prob, 0.35, 12.0)
        q, sub = local_score(d, ps)
        q['arc'] = sum(float(length(p)) for p in ps)
        raw_rows.append(q)
        region.update(sub)
        if d['instances'] and '032001' not in d['image_id']:
            with patch.object(ig, 'pred', return_value=ps):
                ig.evaluate(d, 0)
    a_ex = extra(raw_rows)
    b_ig = integrity_summary(0)
    def _pl(x): return x.item() if isinstance(x, np.generic) else x
    summary = {
        'arch': arch, 'domain': 'monitor_val22', 'seed': 0,
        'steps': steps, 'weak_steps': steps - ft_steps, 'fine_steps': ft_steps, 'skips': skips,
        'train_seconds': round(time.time() - t0, 1),
        'weight_sha256': sha256_file(ckpt),
        'state_sha256': state_digest(model.state_dict()),
        'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        'f1_2': round(100.0 * a_ex['f1_2'], 4),
        'f1_4': round(100.0 * a_ex['f1_4'], 4),
        'short4': round(100.0 * a_ex['short_recall4'], 4),
        'short_ex1854': round(100.0 * extra([x for x in raw_rows if '1854' not in x['image_id']])['short_recall4'], 4),
        'complete': int(b_ig['complete']), 'multi': int(b_ig['multi']), 'gap': int(b_ig['gap']),
        'dup': int(b_ig['dup']), 'ep_hit': int(b_ig['hit']),
        'ep_med': round(float(b_ig['median']), 3), 'ep_p90': round(float(b_ig['p90']), 3),
        'empty': {q['image_id']: [int(q['paths']), round(float(q['arc']), 2)] for q in raw_rows if not q['gt_points']},
        'targets': {q['image_id']: round(100.0 * q['gt_covered4'] / q['gt_points'], 2) for q in raw_rows if any(t in q['image_id'] for t in ('1854', '031501', '063014', '020214'))},
    }
    res_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[mon {arch} DONE] F1@2={summary["f1_2"]:.2f} F1@4={summary["f1_4"]:.2f} short4={summary["short4"]:.2f} comp={summary["complete"]}/218 multi={summary["multi"]} gap={summary["gap"]} empty={summary["empty"]} skips={skips}', flush=True)
    del model
    torch.cuda.empty_cache()
    return summary


def train_eval_ttpla(arch: str):
    adir = OUT / 'ttpla_baselines' / arch
    adir.mkdir(parents=True, exist_ok=True)
    res_p = adir / 'ttpla_summary.json'
    if res_p.exists() and (adir / 'final.pt').exists():
        print(f'[ttpla {arch}] already done, skipping.', flush=True)
        return read(res_p)

    tt = read(TT_MANIFEST_RO)
    assert [len(tt[s]) for s in ('train', 'val', 'test')] == [905, 109, 220]
    rs_train = tt['train']
    set_seed(0)
    model = build_public_model(arch, pretrained=True).cuda().train()
    bb_ids = {id(p) for p in model.backbone.parameters()}
    lr_bb = 5e-5 if arch == 'deeplabv3_r50' else 1e-4
    lr_hd = 5e-4 if arch == 'deeplabv3_r50' else 1e-3
    opt = torch.optim.AdamW([
        {'params': list(model.backbone.parameters()), 'lr': lr_bb},
        {'params': [p for p in model.parameters() if id(p) not in bb_ids], 'lr': lr_hd},
    ], weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', init_scale=2048)
    mu = torch.tensor([0.485, 0.456, 0.406], device='cuda')[None, :, None, None]
    sd = torch.tensor([0.229, 0.224, 0.225], device='cuda')[None, :, None, None]
    rng = np.random.default_rng(0)
    batch = 5
    epochs = 2
    total = epochs * (len(rs_train) // batch)
    step = skips = 0
    t0 = time.time()
    log_rows = []
    for ep in range(epochs):
        ids = rng.permutation(len(rs_train))
        for start in range(0, len(rs_train) - batch + 1, batch):
            crops = []
            for i in ids[start:start + batch]:
                a = np.load(TT_CACHE_RO / (rs_train[i]['key'] + '.npy'), mmap_mode='r')
                for _ in range(3 if rng.random() < 0.8 else 1):
                    y, x = rng.integers([0, 0], [103, 481])
                    b = a[y:y + 384, x:x + 384]
                    if b[:, :, 5].any():
                        break
                b = b.copy()
                if rng.random() < 0.5:
                    b = b[:, ::-1]
                if rng.random() < 0.5:
                    b = b[::-1]
                crops.append(b.copy())
            u = torch.from_numpy(np.stack(crops)).cuda().permute(0, 3, 1, 2).float()
            x = u[:, :3] / 255.0
            x = ((x - 0.5) * torch.empty(batch, 1, 1, 1, device='cuda').uniform_(0.8, 1.2) + 0.5 + torch.empty(batch, 1, 1, 1, device='cuda').uniform_(-0.09, 0.09)).clamp(0.0, 1.0)
            gt_m, valid, sk = u[:, 3:4], 1.0 - u[:, 4:5], u[:, 5:6]
            t = torch.maximum(sk, 0.65 * gt_m)
            t = torch.maximum(t, 0.32 * F.max_pool2d(sk, 3, 1, 1))
            mult = min(1.0, (step + 1) / 20.0) * (0.15 + 0.85 * (1.0 + math.cos(math.pi * step / total)) / 2.0)
            for pg, bl in zip(opt.param_groups, (lr_bb, lr_hd)):
                pg['lr'] = mult * bl
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                z = model((x - mu) / sd)['out']
                loss = _seg_heat_loss(z, t, valid, pos_w=3.0, dice_w=0.35)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            prev = scaler.get_scale()
            scaler.step(opt); scaler.update()
            sk_flag = bool(scaler.get_scale() < prev)
            skips += int(sk_flag)
            step += 1
            log_rows.append({'step': step, 'loss': round(float(loss.detach()), 5), 'skip': sk_flag})
            if step % 100 == 0 or step == total:
                print(f'[ttpla {arch}] step {step}/{total} loss={float(loss.detach()):.4f} skips={skips} t={time.time()-t0:.0f}s', flush=True)

    ckpt = adir / 'final.pt'
    torch.save(model.state_dict(), ckpt)
    (adir / 'train_log.jsonl').write_text('\n'.join(json.dumps(r) for r in log_rows) + '\n', encoding='utf-8')

    # Evaluate on val109 and test220
    tbl = {}
    for sp in ('train', 'val', 'test'):
        z = ROOT / '_external_datasets' / f'ttpla_{sp}'
        for rec in json.loads((z / ('annotations.json' if sp == 'test' else 'records.json')).read_text(encoding='utf-8')):
            tbl[Path(rec.get('orig_file_name', rec['file_name'])).stem] = rec

    model.eval()
    split_stats = {}
    for split in ('val', 'test'):
        gt = COCO()
        images, anns, rows, preds = [], [], [], []
        for rm in tt[split]:
            key = rm['key']
            rec = tbl[key]
            iid = rec['image_id']
            images.append({'id': iid, 'width': 3840, 'height': 2160})
            for cat, poly in zip(rec['annotations']['category_id'], rec['annotations']['segmentation']):
                if cat != 1 or len(poly) < 6:
                    continue
                rr = masklib.frPyObjects([poly], 2160, 3840)[0]
                anns.append({
                    'id': len(anns) + 1, 'image_id': iid, 'category_id': 1,
                    'segmentation': [poly], 'bbox': masklib.toBbox(rr).tolist(),
                    'area': float(masklib.area(rr)), 'iscrowd': 0,
                })
            a = np.load(TT_CACHE_RO / f'{key}.npy')
            rgb = np.ascontiguousarray(a[:, :, :3])
            mask = a[:, :, 3]
            valid = a[:, :, 4] == 0
            sk = a[:, :, 5]
            prob = predict_prob(model, rgb)
            ps = trace_prob_skeleton(prob, 0.35, 12.0)
            row = _score_one(ps, mask, sk, np.zeros_like(mask), 1.0)
            row['id'] = iid
            b = prob >= 0.5
            row['inter'] = int((b & (mask > 0) & valid).sum())
            row['union'] = int(((mask > 0) | b)[valid].sum())
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype('float32')
            dz = gray - cv2.blur(gray, (15, 15))
            y, x = np.nonzero((sk > 0) & valid)
            hit = (cKDTree(np.concatenate(ps)).query(np.column_stack([x, y]))[0] <= 4.0) if (ps and len(x)) else np.zeros(len(x), bool)
            for pol, sel in (('bright', dz[y, x] > 5), ('dark', dz[y, x] < -5)):
                row[pol] = int(sel.sum())
                row[pol + '_hits'] = int(hit[sel].sum())
            preds.extend(_proposals_from_prob(prob, ps, iid))
            rows.append(row)
        gt.dataset = {'info': {}, 'images': images, 'annotations': anns, 'categories': [{'id': 1, 'name': 'cable'}]}
        gt.createIndex()
        stat = _agg_run(rows, f'tt_{split}_{arch}', arch, 0, '864')
        for k in ('tower_fp_arc_per_img', 'tower_fp_pt_pct'):
            stat.pop(k, None)
        if preds:
            dt = gt.loadRes(preds)
            for typ in ('segm', 'bbox'):
                ev = COCOeval(gt, dt, typ)
                ev.evaluate(); ev.accumulate(); ev.summarize()
                for k, n in enumerate(('AP', 'AP50', 'AP75')):
                    stat[typ + n] = round(float(100.0 * ev.stats[k]), 4)
        for pol in ('bright', 'dark'):
            stat[pol] = round(float(100.0 * sum(r[pol + '_hits'] for r in rows) / max(1, sum(r[pol] for r in rows))), 4)
        stat['IoU'] = round(float(100.0 * sum(r['inter'] for r in rows) / max(1, sum(r['union'] for r in rows))), 4)
        split_stats[split] = stat
        print(f'[ttpla {arch} {split}] skel_f1_4={stat["skel_f1_4"]:.2f} bright={stat["bright"]:.2f} dark={stat["dark"]:.2f} IoU={stat["IoU"]:.2f} segmAP={stat.get("segmAP",0):.2f} bboxAP={stat.get("bboxAP",0):.2f} empty={stat["empty_fp_paths"]}/{stat["empty_fp_arc_864"]:.1f}px', flush=True)

    summary = {
        'arch': arch, 'domain': 'ttpla_official', 'seed': 0,
        'steps': step, 'skips': skips, 'train_seconds': round(time.time() - t0, 1),
        'weight_sha256': sha256_file(ckpt), 'state_sha256': state_digest(model.state_dict()),
        'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        'val': split_stats['val'], 'test': split_stats['test'],
    }
    res_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    del model
    torch.cuda.empty_cache()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['all', 'monitor', 'ttpla'], default='all')
    args = ap.parse_args()

    archs = ('lraspp_mnv3', 'deeplabv3_r50')
    if args.task in ('all', 'monitor'):
        mon_rows = [train_eval_monitor(a) for a in archs]
        flat = []
        for s in mon_rows:
            flat.append({
                'arch': s['arch'], 'params_M': s['params_M'], 'steps': s['steps'], 'skips': s['skips'],
                'f1_2': s['f1_2'], 'f1_4': s['f1_4'], 'short4': s['short4'], 'short_ex1854': s['short_ex1854'],
                'complete': s['complete'], 'multi': s['multi'], 'gap': s['gap'], 'dup': s['dup'],
                'ep_hit': s['ep_hit'], 'ep_med': s['ep_med'], 'ep_p90': s['ep_p90'],
                'snow14_paths': s['empty']['snow_14_2_1'][0], 'snow14_px': s['empty']['snow_14_2_1'][1],
                'snow15_paths': s['empty']['snow_15_2_1'][0], 'snow15_px': s['empty']['snow_15_2_1'][1],
                'cov_1854': s['targets'].get('1854_20240520_050214_2_0_2_1'),
                'cov_063014': s['targets'].get('20240519_063014_2_0_2_1'),
                'cov_020214': s['targets'].get('20240520_020214_2_0_2_1'),
                'cov_031501': s['targets'].get('20240520_031501_2_0_2_1'),
            })
        pd.DataFrame(flat).to_csv(OUT / 'public_baselines_val22.csv', index=False, encoding='utf-8-sig')
    if args.task in ('all', 'ttpla'):
        tt_rows = [train_eval_ttpla(a) for a in archs]
        flat = []
        for s in tt_rows:
            for sp in ('val', 'test'):
                st = s[sp]
                flat.append({
                    'arch': s['arch'], 'params_M': s['params_M'], 'split': sp, 'steps': s['steps'], 'skips': s['skips'],
                    'skel_f1_4': round(st['skel_f1_4'], 4), 'mask_f1_4': round(st['mask_f1_4'], 4),
                    'bright': st['bright'], 'dark': st['dark'], 'IoU': st['IoU'],
                    'segmAP': st.get('segmAP', 0.0), 'segmAP50': st.get('segmAP50', 0.0),
                    'bboxAP': st.get('bboxAP', 0.0), 'bboxAP50': st.get('bboxAP50', 0.0),
                    'empty_fp_paths': st['empty_fp_paths'], 'empty_fp_arc_864': round(st['empty_fp_arc_864'], 2),
                })
        pd.DataFrame(flat).to_csv(OUT / 'public_baselines_ttpla.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
