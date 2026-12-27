"""Phase 1 & 2 training script for mixed_domains_v2_20261226.

Arms:
  D1_long_anchor : 724 steps (1,810 TTPLA crops = 2 full epochs, matching B),
                   plus anchored monitoring train64 (local_loss: heat+dir+offset+embed)
                   and train1492 weak replay (weak_loss, NO weak OHEM).
                   Monitoring fixed scale=1.0, no OSD, no extra empty oversampling, no OHEM.
                   TTPLA fg resample p=0.80, batch dice.
  D2_empty_ohem  : Same 724 steps & base sampling streams as D1, plus:
                   - TTPLA: 10% empty-image sampling from 6 empty train images,
                     non-empty fg resample p=0.65, per-sample Dice ONLY on fg-bearing crops,
                     gentle far-bg OHEM (lambda=0.06, topk=1024, outside 9x9 mask dilation & void).
                   - Monitoring train64: v2 multi-scale {0.70,1.00,1.35,1.75}, fg bias 0.70,
                     OSD (p=0.45, lambda=0.20), far-bg OHEM (lambda=0.06, topk=1024),
                     no Dice on empty crops.
                   - Monitoring weak replay: 15% slots replaced by 3 confirmed empty train images
                     (BCE + far-bg OHEM + OSD, NO Dice); non-empty weak uses v2 multi-scale + OSD,
                     strictly NO weak OHEM.

Strictly read-only on all historical directories and never touches sealed test14 / 320 test IDs.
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

import numpy as np
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'
V2_DIR = EX / 'l4_hn_ms_v2_3seeds_20261226'
V1_MS_CACHE_RO = EX / 'l4_hn_ms_seed0_20261226/ms_cache'
TT_CACHE_RO = P / 'ttcache'
TT_MANIFEST_RO = P / 'ttmanifest.json'
REVIEWED_MANIFEST_RO = EX / 'fullmask_reviewed_v1/manifest.json'

sys.path[:0] = [
    str(OUT),
    str(SRC),
    str(TOOLS),
    str(EX / 'l4_hn_ms_seed0_20261226'),
]

from b0_freeze import read, set_seed, state_digest
from dred_frontend_run import weak_loss
from light_hr_frontend_run import ThinLineHRNetDetector
from local_model import local_loss
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes

from run_l4_hn_ms import (
    MANUAL_CACHE_RO,
    SCALES,
    SCALE_PROBS,
    ScaledManualStore,
    batch_tensors_hn,
    crop_manual_patch,
    crop_weak_scaled,
    finalize_patch,
    verify_splits_and_load,
)

# Fixed hyperparams
TOTAL_STEPS = 724
WARMUP_STEPS = 36
LR_BB = 2e-5
LR_DEC = 2e-4
WD = 0.01
GRAD_CLIP = 2.0

W_TT = 1.0
W_MON_MANUAL = 0.50
W_MON_WEAK = 0.25

LAMBDA_OHEM = 0.06
LAMBDA_OHEM_TT_D3 = 0.03
OHEM_TOPK = 1024
LAMBDA_OSD = 0.20

TT_EMPTY_PROB = 0.10
MON_EMPTY_PROB = 0.15

MON_EMPTY_IDS_EXPECTED = {
    '20240520_092900_1_0_2_1',
    '20_20240518_210214_2_0_2_1',
    'snow_164_2_1',
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def load_v2_init(seed: int):
    ckpt = V2_DIR / f'seed{seed}/fine_final.pt'
    meta = read(V2_DIR / f'seed{seed}/train_summary.json')
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    assert state_digest(sd) == meta['final_state_sha256'], f'v2 seed{seed} digest mismatch!'
    model = ThinLineHRNetDetector(pretrained=False)
    model.load_state_dict(sd)
    return model, meta['final_state_sha256'], sha256_file(ckpt), str(ckpt.relative_to(ROOT)).replace('\\', '/')


def _far_bg_ohem(logits: torch.Tensor, fg_mask: torch.Tensor, valid: torch.Tensor, topk: int = OHEM_TOPK) -> torch.Tensor:
    logits_f = logits.float()
    bce_zero = F.binary_cross_entropy_with_logits(logits_f, torch.zeros_like(logits_f), reduction='none')
    near_pos = F.max_pool2d(fg_mask.float(), kernel_size=9, stride=1, padding=4) >= 0.05
    far_neg = (~near_pos) & (valid.float() > 0.5)
    total = logits_f.sum() * 0.0
    n = 0
    for bi in range(logits_f.shape[0]):
        vals = bce_zero[bi, 0][far_neg[bi, 0]]
        if vals.numel() == 0:
            continue
        if vals.numel() > topk:
            vals = torch.topk(vals, k=topk, sorted=False).values
        total = total + vals.mean()
        n += 1
    return total / max(1, n)


def _osd_bce(logits: torch.Tensor, osd_neg: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    logits_f = logits.float()
    m = (osd_neg.float() > 0.5) & (valid.float() > 0.5)
    if not m.any():
        return logits_f.sum() * 0.0
    bce_zero = F.binary_cross_entropy_with_logits(logits_f, torch.zeros_like(logits_f), reduction='none')
    return bce_zero[m].mean()


def _empty_patch_512(t: dict, rng: np.random.Generator, size: int = 512) -> dict:
    h, w = t['heat'].shape
    assert float(t['heat'].max()) == 0.0
    if h >= size and w >= size:
        x = int(rng.integers(0, w - size + 1))
        y = int(rng.integers(0, h - size + 1))
        rgb_c = t['rgb'][y:y + size, x:x + size].copy()
        valid_c = t['valid'][y:y + size, x:x + size].astype(np.uint8).copy()
    else:
        dy, dx = max(0, size - h), max(0, size - w)
        rgb_p = np.pad(t['rgb'], ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2), (0, 0)), mode='reflect')
        val_p = np.pad(t['valid'].astype(np.uint8), ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2)), mode='constant', constant_values=0)
        x = int(rng.integers(0, rgb_p.shape[1] - size + 1))
        y = int(rng.integers(0, rgb_p.shape[0] - size + 1))
        rgb_c = rgb_p[y:y + size, x:x + size].copy()
        valid_c = val_p[y:y + size, x:x + size].copy()
    return {
        'rgb': rgb_c,
        'heat': np.zeros((size, size), np.float16),
        'valid': valid_c,
        'direction': np.zeros((2, size, size), np.float16),
        'offset': np.zeros((2, size, size), np.float16),
        'ids': np.zeros((size, size), np.int16),
    }


def _manual_crop_safe(t: dict, rng: np.random.Generator, has_instances: bool, fg_prob: float, size: int = 512) -> dict:
    h, w = t['heat'].shape
    if h < size or w < size:
        dy, dx = max(0, size - h), max(0, size - w)
        pad_cfg = ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2))
        t = dict(t)
        t['rgb'] = np.pad(t['rgb'], pad_cfg + ((0, 0),), mode='reflect')
        t['heat'] = np.pad(t['heat'], pad_cfg, mode='constant', constant_values=0)
        t['direction'] = np.pad(t['direction'], ((0, 0),) + pad_cfg, mode='constant', constant_values=0)
        t['offset'] = np.pad(t['offset'], ((0, 0),) + pad_cfg, mode='constant', constant_values=0)
        t['ids'] = np.pad(t['ids'], pad_cfg, mode='constant', constant_values=0)
        t['valid'] = np.pad(t['valid'], pad_cfg, mode='constant', constant_values=0)
        h, w = t['heat'].shape
    if has_instances and rng.random() < fg_prob:
        ys, xs = np.nonzero(t['ids'])
        if len(xs):
            j = int(rng.integers(len(xs)))
            cx, cy = int(xs[j]), int(ys[j])
            x = int(np.clip(cx - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, w - size))
            y = int(np.clip(cy - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, h - size))
        else:
            x = int(rng.integers(0, w - size + 1))
            y = int(rng.integers(0, h - size + 1))
    else:
        x = int(rng.integers(0, w - size + 1))
        y = int(rng.integers(0, h - size + 1))
    from dred_frontend_run import crop_patch_512
    p = crop_patch_512(t, x, y, size=size, is_weak=False)
    p.pop('skel_ids', None)
    return p


def _manual_loss_empty_safe(output, t, is_d2: bool):
    """Exact local_loss when crop has foreground; skips Dice on empty crops."""
    h = t['heat'].float()[:, None]
    valid = t['valid'].float()[:, None]
    has_fg = ((h * valid).sum() > 0.0)
    if has_fg:
        base_l, parts = local_loss(output, t)
    else:
        logits_f = output['heat'].float()
        bce = (F.binary_cross_entropy_with_logits(logits_f, h, reduction='none') * valid).sum() / valid.sum().clamp_min(1)
        base_l = bce
        parts = {'loss': float(bce.detach()), 'bce': float(bce.detach()), 'dice': 0.0, 'empty_skip_dice': 1.0}
    if not is_d2:
        return base_l, parts
    osd_neg = t['osd_neg'].float()[:, None]
    ohem_l = _far_bg_ohem(output['heat'], h, valid, topk=OHEM_TOPK)
    osd_l = _osd_bce(output['heat'], osd_neg, valid)
    loss = base_l + LAMBDA_OHEM * ohem_l + LAMBDA_OSD * osd_l
    parts['ohem_loss'] = float(ohem_l.detach())
    parts['osd_loss'] = float(osd_l.detach())
    parts['loss'] = float(loss.detach())
    return loss, parts


def _weak_loss_empty_safe(output, t, weights, is_empty_flags, is_d2: bool):
    """For non-empty weak crops: exact weak_loss (NO weak OHEM).
    For confirmed empty crops (D2 only): pure BCE + far-bg OHEM (NO Dice).
    In both cases, add OSD loss when is_d2.
    """
    logits = output['heat'].float()
    h = t['heat'].float()[:, None]
    v = t['valid'].float()[:, None]
    osd_neg = t['osd_neg'].float()[:, None] if is_d2 else None
    p = logits.sigmoid()

    losses = []
    empty_cnt = 0
    for bi in range(logits.shape[0]):
        w_i = float(weights[bi])
        if is_empty_flags[bi] or (h[bi] * v[bi]).sum() == 0:
            # Pure BCE + far-bg OHEM, NO Dice!
            bce_i = (F.binary_cross_entropy_with_logits(logits[bi:bi + 1], torch.zeros_like(h[bi:bi + 1]), reduction='none') * v[bi:bi + 1]).sum() / v[bi:bi + 1].sum().clamp_min(1)
            if is_d2:
                ohem_i = _far_bg_ohem(logits[bi:bi + 1], torch.zeros_like(h[bi:bi + 1]), v[bi:bi + 1], topk=OHEM_TOPK)
                li = (bce_i + LAMBDA_OHEM * ohem_i) * w_i
            else:
                li = bce_i * w_i
            empty_cnt += 1
        else:
            bce_i = (F.binary_cross_entropy_with_logits(logits[bi:bi + 1], h[bi:bi + 1], reduction='none') * (1.0 + 15.0 * h[bi:bi + 1]) * v[bi:bi + 1]).sum() / v[bi:bi + 1].sum().clamp_min(1)
            dice_i = 1.0 - (2.0 * (p[bi:bi + 1] * h[bi:bi + 1] * v[bi:bi + 1]).sum() + 1.0) / ((p[bi:bi + 1] * v[bi:bi + 1]).sum() + (h[bi:bi + 1] * v[bi:bi + 1]).sum() + 1.0)
            li = (bce_i + dice_i) * w_i
        losses.append(li)
    base_l = torch.stack(losses).mean()
    if is_d2:
        osd_l = _osd_bce(logits, osd_neg, v)
        return base_l + LAMBDA_OSD * osd_l, {'empty_cnt': empty_cnt, 'osd_w': float(osd_l.detach())}
    return base_l, {'empty_cnt': empty_cnt, 'osd_w': 0.0}


def _crop_tt(path: Path, rng: np.random.Generator, fg_prob: float):
    a = np.load(path, mmap_mode='r')
    if min(a.shape[:2]) < 384:
        hh, ww = a.shape[:2]
        dy, dx = max(0, 384 - hh), max(0, 384 - ww)
        a = np.pad(a, ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2), (0, 0)), mode='reflect')
        a = a.copy()
        outside = np.ones(a.shape[:2], bool)
        outside[dy // 2:dy // 2 + hh, dx // 2:dx // 2 + ww] = False
        a[outside, 4] = 1
        a[outside, 5] = 0
    tries = 3 if rng.random() < fg_prob else 1
    for _ in range(tries):
        y, x = rng.integers([0, 0], [a.shape[0] - 383, a.shape[1] - 383])
        b = a[y:y + 384, x:x + 384]
        if b[:, :, 5].any():
            break
    fx, fy = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
    b = b.copy()
    if fx:
        b = b[:, ::-1]
    if fy:
        b = b[::-1]
    return b.copy(), (int(y), int(x), int(fx), int(fy))


def _tt_loss(logits: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor, sk: torch.Tensor, tt_empty_ohem: bool, lam_ohem_tt: float = LAMBDA_OHEM):
    logits_f = logits.float()
    t = torch.maximum(sk, 0.65 * gt)
    t = torch.maximum(t, 0.32 * F.max_pool2d(sk, 3, 1, 1))
    pred = logits_f.sigmoid()
    loss_b = (F.binary_cross_entropy_with_logits(logits_f, t, reduction='none') * valid * (1.0 + 3.0 * t)).sum() / valid.sum().clamp_min(1)
    if not tt_empty_ohem:
        dice = 1.0 - (2.0 * (pred * t * valid).sum() + 1.0) / (((pred + t) * valid).sum() + 1.0)
        return loss_b + 0.35 * dice, {'bce': float(loss_b.detach()), 'dice': float(dice.detach()), 'ohem': 0.0, 'fg_crops': int(((t * valid).sum((1, 2, 3)) > 0).sum())}

    # D2/D3: per-sample Dice ONLY on foreground-bearing crops + gentle far-bg OHEM outside 9x9 mask dilation
    fg_dices = []
    for bi in range(logits_f.shape[0]):
        if (t[bi] * valid[bi]).sum() > 0:
            di = 1.0 - (2.0 * (pred[bi] * t[bi] * valid[bi]).sum() + 1.0) / (((pred[bi] + t[bi]) * valid[bi]).sum() + 1.0)
            fg_dices.append(di)
    dice = torch.stack(fg_dices).mean() if fg_dices else (logits_f.sum() * 0.0)
    ohem = _far_bg_ohem(logits_f, gt, valid, topk=OHEM_TOPK)
    return loss_b + 0.35 * dice + lam_ohem_tt * ohem, {
        'bce': float(loss_b.detach()),
        'dice': float(dice.detach()),
        'ohem': float(ohem.detach()),
        'fg_crops': len(fg_dices),
    }


def _check_tt_splits():
    tt = read(TT_MANIFEST_RO)
    assert [len(tt[s]) for s in ('train', 'val', 'test')] == [905, 109, 220]
    tr_k = {r['key'] for r in tt['train']}
    va_k = {r['key'] for r in tt['val']}
    te_k = {r['key'] for r in tt['test']}
    assert tr_k.isdisjoint(va_k) and tr_k.isdisjoint(te_k) and va_k.isdisjoint(te_k)
    tr_sha = {r['sha'] for r in tt['train']}
    va_sha = {r['sha'] for r in tt['val']}
    te_sha = {r['sha'] for r in tt['test']}
    assert tr_sha.isdisjoint(va_sha) and tr_sha.isdisjoint(te_sha) and va_sha.isdisjoint(te_sha)
    empty_keys = [r['key'] for r in tt['train'] if r['all'] == 0]
    assert len(empty_keys) == 6, f'Expected 6 TTPLA empty train images, got {len(empty_keys)}'
    tt_paths = [TT_CACHE_RO / f"{r['key']}.npy" for r in tt['train']]
    tt_empty_paths = [TT_CACHE_RO / f"{k}.npy" for k in empty_keys]
    assert all(p.exists() for p in tt_paths)
    return tt_paths, tt_empty_paths, empty_keys, tt


def _check_mon_empty_ids(pool):
    rm = read(REVIEWED_MANIFEST_RO)
    empties = [r['image_id'] for r in rm['pool'] if r.get('empty')]
    assert set(empties) == MON_EMPTY_IDS_EXPECTED, f'Unexpected empty IDs: {empties}'
    pool_ids = {r['image_id'] for r in pool}
    assert set(empties).issubset(pool_ids)
    return sorted(empties)


def train_arm(arm: str, seed: int):
    assert arm in ('D1_long_anchor', 'D2_empty_ohem', 'D3_tt_empty')
    is_d2 = (arm == 'D2_empty_ohem')
    tt_empty_ohem = (arm in ('D2_empty_ohem', 'D3_tt_empty'))
    lam_ohem_tt = LAMBDA_OHEM_TT_D3 if arm == 'D3_tt_empty' else LAMBDA_OHEM
    adir = OUT / arm / f'seed{seed}'
    if (adir / 'final.pt').exists() and (adir / 'train_summary.json').exists():
        print(f'[{arm} s{seed}] Already trained, skipping.', flush=True)
        return

    t0 = time.time()
    verify_frozen_integrity()
    prot_before = protected_hashes()
    train_docs, val_docs, pool, weak_access, test_ids = verify_splits_and_load()
    tt_paths, tt_empty_paths, tt_empty_keys, tt_manifest = _check_tt_splits()
    mon_empty_ids = _check_mon_empty_ids(pool)
    pool_by_id = {r['image_id']: r for r in pool}
    assert set(mon_empty_ids).isdisjoint({d['image_id'] for d in val_docs})
    assert set(mon_empty_ids).isdisjoint(set(test_ids))

    model, init_state_sha, init_file_sha, init_rel = load_v2_init(seed)
    ms_store = ScaledManualStore(MANUAL_CACHE_RO, V1_MS_CACHE_RO)
    # Warm read-only caches
    for d in train_docs:
        _ = ms_store.get(d, 1.0)
        if is_d2:
            for sc in SCALES:
                if abs(sc - 1.0) > 1e-6:
                    _ = ms_store.get(d, sc)

    adir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model.cuda().train()
    bb_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    opt = torch.optim.AdamW(
        [
            {'params': bb_params, 'lr': LR_BB},
            {'params': [p for p in model.parameters() if id(p) not in bb_ids], 'lr': LR_DEC},
        ],
        weight_decay=WD,
    )
    scaler = torch.amp.GradScaler('cuda', init_scale=2048)

    mu = torch.tensor([0.485, 0.456, 0.406], device='cuda')[None, :, None, None]
    sd_t = torch.tensor([0.229, 0.224, 0.225], device='cuda')[None, :, None, None]

    # Paired RNG streams across D1/D2 for identical base image ordering per seed
    rng_tt_id = np.random.default_rng(1100 + seed * 101)
    rng_tt_geo = np.random.default_rng(1200 + seed * 101)
    rng_tt_emp = np.random.default_rng(1300 + seed * 101)
    rng_m_id = np.random.default_rng(2100 + seed * 101)
    rng_m_aug = np.random.default_rng(2200 + seed * 101)
    rng_w_id = np.random.default_rng(3100 + seed * 101)
    rng_w_aug = np.random.default_rng(3200 + seed * 101)
    rng_w_emp = np.random.default_rng(3300 + seed * 101)

    tt_order = np.concatenate([rng_tt_id.permutation(len(tt_paths)) for _ in range(2)])
    assert len(tt_order) == 1810
    tt_ptr = 0

    m_order, m_ptr = [], 0
    w_order, w_ptr = [], 0

    tt_empty_sampled = 0
    mon_empty_sampled = 0
    tt_total_crops = 0
    m_total_crops = 0
    w_total_crops = 0
    total_skips = 0
    plan_digest_h = hashlib.sha256()

    t_tr = time.time()
    with (adir / 'train_log.jsonl').open('w', encoding='utf-8') as log:
        for step in range(TOTAL_STEPS):
            # LR schedule: 36-step linear warmup, cosine to 0.15x
            if step < WARMUP_STEPS:
                mult = (step + 1) / float(WARMUP_STEPS)
            else:
                prog = (step - WARMUP_STEPS) / float(max(1, TOTAL_STEPS - WARMUP_STEPS))
                mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg, base_lr in zip(opt.param_groups, (LR_BB, LR_DEC)):
                pg['lr'] = mult * base_lr

            opt.zero_grad(set_to_none=True)

            # ---- 1. TTPLA sub-batch (even: 3, odd: 2 => 1,810 total = 2 full epochs) ----
            n_tt = 3 if (step % 2 == 0) else 2
            tt_crops = []
            tt_emp_flags = []
            for _ in range(n_tt):
                base_idx = int(tt_order[tt_ptr])
                tt_ptr += 1
                use_emp = bool(tt_empty_ohem and rng_tt_emp.random() < TT_EMPTY_PROB)
                if use_emp:
                    ep_idx = int(rng_tt_emp.integers(0, len(tt_empty_paths)))
                    p = tt_empty_paths[ep_idx]
                    tt_empty_sampled += 1
                else:
                    p = tt_paths[base_idx]
                b, geo = _crop_tt(p, rng_tt_geo, fg_prob=(0.65 if tt_empty_ohem else 0.80))
                tt_crops.append(b)
                tt_emp_flags.append(int(use_emp))
                plan_digest_h.update(f'tt:{p.stem}:{geo}:{int(use_emp)}|'.encode())
            tt_total_crops += n_tt

            u = torch.from_numpy(np.stack(tt_crops)).cuda().permute(0, 3, 1, 2).float()
            x_tt = u[:, :3] / 255.0
            c_jit = torch.empty(n_tt, 1, 1, 1, device='cuda').uniform_(0.8, 1.2)
            b_jit = torch.empty(n_tt, 1, 1, 1, device='cuda').uniform_(-0.09, 0.09)
            x_tt = ((x_tt - 0.5) * c_jit + 0.5 + b_jit).clamp(0.0, 1.0)
            gt_tt, valid_tt, sk_tt = u[:, 3:4], 1.0 - u[:, 4:5], u[:, 5:6]
            with torch.autocast('cuda', dtype=torch.float16):
                z_tt = model((x_tt - mu) / sd_t)['heat']
                l_tt, tt_parts = _tt_loss(z_tt, gt_tt, valid_tt, sk_tt, tt_empty_ohem=tt_empty_ohem, lam_ohem_tt=lam_ohem_tt)
                l_tt_scaled = l_tt * W_TT
            if not torch.isfinite(l_tt_scaled):
                raise FloatingPointError(f'{arm} s{seed} non-finite TTPLA loss at step {step+1}')
            scaler.scale(l_tt_scaled).backward()

            # ---- 2. Monitoring manual train64 sub-batch (1 crop/step, 724 total) ----
            if m_ptr >= len(m_order):
                m_order = [int(k) for k in rng_m_id.permutation(len(train_docs))]
                m_ptr = 0
            d_m = train_docs[m_order[m_ptr]]
            m_ptr += 1
            m_total_crops += 1
            if is_d2:
                sc_m = float(rng_m_aug.choice(SCALES, p=SCALE_PROBS))
                p_m = _manual_crop_safe(ms_store.get(d_m, sc_m), rng_m_aug, bool(d_m['instances']), fg_prob=0.70, size=512)
                p_m = finalize_patch(p_m, rng_m_aug, allow_osd=True)
            else:
                sc_m = 1.0
                p_m = _manual_crop_safe(ms_store.get(d_m, 1.0), rng_m_aug, bool(d_m['instances']), fg_prob=0.75, size=512)
                p_m = finalize_patch(p_m, rng_m_aug, allow_osd=False)
            plan_digest_h.update(f'm:{d_m["image_id"]}:{sc_m}|'.encode())

            xm, tm = batch_tensors_hn([p_m])
            with torch.autocast('cuda', dtype=torch.float16):
                om = model(xm)
                l_m, m_parts = _manual_loss_empty_safe(om, tm, is_d2=is_d2)
                l_m_scaled = l_m * W_MON_MANUAL
            if not torch.isfinite(l_m_scaled):
                raise FloatingPointError(f'{arm} s{seed} non-finite manual loss at step {step+1}')
            scaler.scale(l_m_scaled).backward()

            # ---- 3. Monitoring weak train1492 replay sub-batch (2 crops/step, 1,448 total) ----
            w_patches, w_weights, w_emp_flags = [], [], []
            for _ in range(2):
                if w_ptr >= len(w_order):
                    w_order = [int(k) for k in rng_w_id.permutation(len(pool))]
                    w_ptr = 0
                r_base = pool[w_order[w_ptr]]
                w_ptr += 1
                use_emp_m = bool(is_d2 and rng_w_emp.random() < MON_EMPTY_PROB)
                if use_emp_m:
                    eid = mon_empty_ids[int(rng_w_emp.integers(0, len(mon_empty_ids)))]
                    t_emp = weak_access.get(eid)
                    p_w = _empty_patch_512(t_emp, rng_w_aug, size=512)
                    p_w = finalize_patch(p_w, rng_w_aug, allow_osd=True)
                    w_patches.append(p_w)
                    w_weights.append(1.0)
                    w_emp_flags.append(True)
                    mon_empty_sampled += 1
                    plan_digest_h.update(f'we:{eid}|'.encode())
                else:
                    sc_w = float(rng_w_aug.choice(SCALES, p=SCALE_PROBS)) if is_d2 else 1.0
                    p_w = crop_weak_scaled(weak_access.get(r_base['image_id']), None, None, sc_w, rng_w_aug, size=512)
                    p_w = finalize_patch(p_w, rng_w_aug, allow_osd=is_d2)
                    w_patches.append(p_w)
                    w_weights.append(0.5 if (r_base['mask_conflict'] and not r_base.get('reviewed')) else 1.0)
                    w_emp_flags.append(bool(r_base.get('empty', False)))
                    plan_digest_h.update(f'w:{r_base["image_id"]}:{sc_w}|'.encode())
            w_total_crops += 2

            xw, tw = batch_tensors_hn(w_patches)
            with torch.autocast('cuda', dtype=torch.float16):
                ow = model(xw)
                l_w, w_parts = _weak_loss_empty_safe(ow, tw, w_weights, w_emp_flags, is_d2=is_d2)
                l_w_scaled = l_w * W_MON_WEAK
            if not torch.isfinite(l_w_scaled):
                raise FloatingPointError(f'{arm} s{seed} non-finite weak loss at step {step+1}')
            scaler.scale(l_w_scaled).backward()

            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP))
            prev_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            sk = bool(scaler.get_scale() < prev_scale)
            if sk:
                total_skips += 1

            log.write(json.dumps({
                'step': step + 1,
                'lr_mult': round(mult, 6),
                'n_tt': n_tt,
                'l_tt': round(float(l_tt.detach()), 5),
                'tt_ohem': round(tt_parts['ohem'], 5),
                'tt_fg': tt_parts['fg_crops'],
                'l_m': round(float(l_m.detach()), 5),
                'm_ohem': round(m_parts.get('ohem_loss', 0.0), 5),
                'm_osd': round(m_parts.get('osd_loss', 0.0), 5),
                'l_w': round(float(l_w.detach()), 5),
                'w_osd': round(w_parts['osd_w'], 5),
                'w_emp': w_parts['empty_cnt'],
                'grad_norm': round(gn, 4),
                'skip': sk,
            }) + '\n')
            if (step + 1) % 100 == 0 or step == 0 or (step + 1) == TOTAL_STEPS:
                print(
                    f'[{arm} s{seed} {step+1:3d}/{TOTAL_STEPS}] '
                    f'tt={float(l_tt.detach()):.4f}(ohem={tt_parts["ohem"]:.4f}) '
                    f'm={float(l_m.detach()):.4f} w={float(l_w.detach()):.4f} '
                    f'gn={gn:.2f} skips={total_skips} t={time.time()-t_tr:.1f}s',
                    flush=True,
                )

    assert tt_total_crops == 1810
    assert m_total_crops == 724
    assert w_total_crops == 1448
    assert protected_hashes() == prot_before
    verify_frozen_integrity()

    dest = adir / 'final.pt'
    torch.save(model.state_dict(), dest)
    summary = {
        'arm': arm,
        'seed': seed,
        'init_ckpt': init_rel,
        'init_file_sha256': init_file_sha,
        'init_state_sha256': init_state_sha,
        'final_weight_sha256': sha256_file(dest),
        'final_state_sha256': state_digest(model.state_dict()),
        'steps': TOTAL_STEPS,
        'skips': total_skips,
        'tt_total_crops': tt_total_crops,
        'tt_empty_sampled': tt_empty_sampled,
        'm_total_crops': m_total_crops,
        'w_total_crops': w_total_crops,
        'mon_empty_sampled': mon_empty_sampled,
        'mon_empty_ids': mon_empty_ids,
        'tt_empty_keys': tt_empty_keys,
        'plan_sha256': plan_digest_h.hexdigest(),
        'train_seconds': round(time.time() - t_tr, 1),
        'total_seconds': round(time.time() - t0, 1),
        'peak_mem_MB': round(torch.cuda.max_memory_allocated() / 1e6, 1),
        'protected_hashes_unchanged': True,
        'test_sealed_disjoint': True,
    }
    (adir / 'train_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[{arm} s{seed} DONE] skips={total_skips} tt_emp={tt_empty_sampled} mon_emp={mon_empty_sampled} t={time.time()-t0:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['D1_long_anchor', 'D2_empty_ohem', 'D3_tt_empty'], required=True)
    ap.add_argument('--seed', type=int, choices=[0, 1, 2], required=True)
    args = ap.parse_args()
    train_arm(args.arm, args.seed)


if __name__ == '__main__':
    main()
