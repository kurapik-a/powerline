"""Controlled leak-free Seed 0 hard-negative + multi-scale + synthetic OSD fine-tuning
for L4_thinline_hrnet (100% identical architecture, zero external images, zero test access).

Modes:
  --probe  : Verify integrity, disjointness, hflip math, generate sanity_crops.jpg, run 1 AMP step
  --train  : Mine train1492 hard-negative peaks, cache scaled train64 targets, fine-tune 80 epochs
  --eval   : Evaluate on val22 (M0_formal + anchored), ext_val11 (dual tol), img61 01-12 OSD probe + visuals

Outputs exclusively to: experiments/l4_hn_ms_seed0_20261226/
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import copy
import csv
import hashlib
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'

sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(EX / 'ext_val15_prep_20261226'))
sys.path.insert(0, str(EX / 'c2f_corridor_img61_20261226'))
sys.path.insert(0, str(EX / 'short_cross_20261226'))
sys.path.insert(0, str(EX / 'assoc_rescue_20261226'))

from b0_freeze import read, set_seed, state_digest
from data import sha256
from dred_frontend_run import (
    B3WeakPoolAccess,
    crop_patch_512,
    load_confirmed_splits,
    weak_loss,
)
from light_hr_frontend_run import ThinLineHRNetDetector, make_optimizer, write_csv
from local_data import build_target, sample_line
from local_graph import length, trace_maps
from local_model import local_loss, predict_maps
from local_run import dump
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes

L4_SEED0_DIR = EX / 'light_hr_3seeds_v1_20261225/seed0/L4_thinline_hrnet'
L4_SEED0_CKPT = L4_SEED0_DIR / 'fine_phase2.pt'
MANUAL_CACHE_RO = EX / 'dred_frontend_v1_seed0_20261224/manual_cache'
UPDATED_TARGETS_RO = EX / 'dred_frontend_v1_seed0_20261224/updated_targets'
TEST_TXT = ROOT / 'transmission_line_dataset_v1_20261024/VOCdevkit/VOC2007/ImageSets/Segmentation/test.txt'
INF_DIR = EX / 'img_inference_20261226'
EXT_DIR = EX / 'ext_val15_prep_20261226'
C2F_BASE_DIR = EX / 'c2f_corridor_img61_20261226'

SCALES = (1.00, 0.70, 1.35, 1.75)
SCALE_PROBS = (0.50, 0.15, 0.20, 0.15)
FONT_PATHS = [
    r'C:\Windows\Fonts\msyh.ttc',
    r'C:\Windows\Fonts\simhei.ttf',
    r'C:\Windows\Fonts\consola.ttf',
    r'C:\Windows\Fonts\arial.ttf',
]

# Training hyperparams (fixed before training)
EPOCHS = 80
WARMUP_EPOCHS = 5
LR_BB = 2.5e-5
LR_DEC = 2.5e-4
WEAK_REPLAY_WEIGHT = 0.40
LAMBDA_OHEM = 0.15
OHEM_TOPK = 2048
LAMBDA_OSD = 0.20
P_OSD = 0.45
P_HFLIP = 0.50
P_PHOTO = 0.50
HN_TOP_K_IMAGES = 250


# ==============================================================================
# 1. Leak-Free Split Assertions & Target Caches
# ==============================================================================

def verify_splits_and_load():
    train_meta, train_docs, val_manifest, val_docs, pool = load_confirmed_splits()
    train_ids = {d['image_id'] for d in train_docs}
    val_ids = {d['image_id'] for d in val_docs}
    pool_ids = {r['image_id'] for r in pool}
    assert train_ids.isdisjoint(val_ids), 'train/val overlap!'
    assert pool_ids.isdisjoint(val_ids), 'pool/val overlap!'
    assert train_ids <= pool_ids, 'train64 must be subset of pool'
    # Read ONLY official test ID strings for strict exclusion check (never read test images or labels)
    test_ids = set(TEST_TXT.read_text(encoding='utf-8-sig').split())
    assert len(test_ids) >= 14, f'Unexpectedly few official test IDs: {len(test_ids)}'
    assert pool_ids.isdisjoint(test_ids), 'FATAL: pool overlaps official test split!'
    assert train_ids.isdisjoint(test_ids), 'FATAL: train64 overlaps official test split!'
    assert val_ids.isdisjoint(test_ids), 'FATAL: val22 overlaps official test split!'
    changed_ids = [r['image'] for r in csv.DictReader((UPDATED_TARGETS_RO / 'supervision.csv').open(encoding='utf-8-sig'))]
    weak_access = B3WeakPoolAccess(pool, changed_ids, UPDATED_TARGETS_RO)
    return train_docs, val_docs, pool, weak_access, test_ids


def load_frozen_l4_seed0():
    meta = read(L4_SEED0_DIR / 'train_summary.json')
    sd = torch.load(L4_SEED0_CKPT, map_location='cpu', weights_only=True)
    assert state_digest(sd) == meta['final_state_sha256'], 'L4 seed0 digest mismatch!'
    model = ThinLineHRNetDetector(pretrained=False)
    model.load_state_dict(sd)
    return model, meta['final_state_sha256']


def _scale_doc_for_target(doc: dict, scale: float) -> dict:
    h0, w0 = doc['height'], doc['width']
    hn, wn = max(16, int(round(h0 * scale))), max(16, int(round(w0 * scale)))
    sx, sy = wn / float(w0), hn / float(h0)
    d2 = copy.deepcopy(doc)
    d2['height'], d2['width'] = hn, wn
    for ins in d2['instances']:
        for f in ins['fragments']:
            xy = np.asarray(f['polyline_xy'], dtype=np.float64)
            # Match OpenCV resize center convention: (x+0.5)*s - 0.5
            xy_s = np.empty_like(xy)
            xy_s[:, 0] = np.clip((xy[:, 0] + 0.5) * sx - 0.5, 0.0, wn - 1.0)
            xy_s[:, 1] = np.clip((xy[:, 1] + 0.5) * sy - 0.5, 0.0, hn - 1.0)
            f['polyline_xy'] = xy_s.tolist()
    return d2


class ScaledManualStore:
    """Reuses read-only dred manual_cache for s=1.0; caches scaled targets under OUT/ms_cache."""
    def __init__(self, ro_cache_dir: Path, ms_cache_dir: Path):
        self.ro_cache = Path(ro_cache_dir)
        self.ms_cache = Path(ms_cache_dir)
        self.ms_cache.mkdir(parents=True, exist_ok=True)
        self.mem = {}

    def get(self, doc: dict, scale: float):
        skey = round(float(scale), 2)
        key = (doc['image_id'], skey)
        if key in self.mem:
            return self.mem[key]
        if abs(skey - 1.0) < 1e-6:
            fp = hashlib.sha256(('std0' + json.dumps(doc, sort_keys=True)).encode()).hexdigest()[:16]
            ro_path = self.ro_cache / f"{doc['image_id']}_std0_{fp}.npz"
            if ro_path.exists():
                with np.load(ro_path) as z:
                    t = {k: z[k] for k in z.files if k != 'skel_ids'}
            else:
                t = build_target(doc)
            rgb = np.array(Image.open(doc['image_path']).convert('RGB'))
            t['rgb'] = rgb
            self.mem[key] = t
            return t

        fp = hashlib.sha256((f'ms_{skey:.2f}' + json.dumps(doc, sort_keys=True)).encode()).hexdigest()[:16]
        path = self.ms_cache / f"{doc['image_id']}_s{int(round(skey*100))}_{fp}.npz"
        rgb0 = np.array(Image.open(doc['image_path']).convert('RGB'))
        h0, w0 = doc['height'], doc['width']
        hn, wn = max(16, int(round(h0 * skey))), max(16, int(round(w0 * skey)))
        interp = cv2.INTER_AREA if skey < 1.0 else cv2.INTER_LINEAR
        rgb_s = cv2.resize(rgb0, (wn, hn), interpolation=interp)
        if path.exists():
            with np.load(path) as z:
                t = {k: z[k] for k in z.files}
        else:
            d_s = _scale_doc_for_target(doc, skey)
            t = build_target(d_s)
            np.savez_compressed(path, **t)
        t['rgb'] = rgb_s
        self.mem[key] = t
        return t


# ==============================================================================
# 2. Augmentations: Multi-Scale Crop, Exact HFlip, Photo Jitter, Synthetic OSD
# ==============================================================================

def crop_manual_patch(t: dict, rng: np.random.Generator, has_instances: bool, size: int = 512) -> dict:
    h, w = t['heat'].shape
    if has_instances and rng.random() < 0.75:
        ys, xs = np.nonzero(t['ids'])
        if len(xs):
            j = int(rng.integers(len(xs)))
            cx, cy = int(xs[j]), int(ys[j])
            x = int(np.clip(cx - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, max(0, w - size)))
            y = int(np.clip(cy - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, max(0, h - size)))
        else:
            x = y = 0
    else:
        x = int(rng.integers(max(1, w - size + 1)))
        y = int(rng.integers(max(1, h - size + 1)))
    p = crop_patch_512(t, x, y, size=size, is_weak=False)
    p.pop('skel_ids', None)
    return p


def crop_weak_scaled(t: dict, cx: int | None, cy: int | None, scale: float, rng: np.random.Generator, size: int = 512) -> dict:
    """Crops src_sz = round(512/scale) centered near (cx, cy) or random wire/bg, then resizes to 512x512."""
    h, w = t['heat'].shape
    src_sz = max(64, int(round(size / scale)))
    if cx is None or cy is None:
        pos = (t['heat'] > 0.8) & (t['valid'] > 0)
        ys, xs = np.where(pos)
        if len(xs) and rng.random() < 0.65:
            k = int(rng.integers(len(xs)))
            cx, cy = int(xs[k]), int(ys[k])
        else:
            cx = int(rng.integers(0, w))
            cy = int(rng.integers(0, h))
    jx = int(rng.integers(-src_sz // 4, src_sz // 4 + 1))
    jy = int(rng.integers(-src_sz // 4, src_sz // 4 + 1))
    x0 = int(np.clip(cx + jx - src_sz // 2, 0, max(0, w - src_sz))) if src_sz <= w else 0
    y0 = int(np.clip(cy + jy - src_sz // 2, 0, max(0, h - src_sz))) if src_sz <= h else 0
    x1 = min(w, x0 + src_sz)
    y1 = min(h, y0 + src_sz)

    rgb_c = np.zeros((src_sz, src_sz, 3), np.uint8)
    heat_c = np.zeros((src_sz, src_sz), np.float32)
    valid_c = np.zeros((src_sz, src_sz), np.uint8)
    sh, sw = y1 - y0, x1 - x0
    rgb_c[:sh, :sw] = t['rgb'][y0:y1, x0:x1]
    heat_c[:sh, :sw] = t['heat'][y0:y1, x0:x1].astype(np.float32)
    valid_c[:sh, :sw] = t['valid'][y0:y1, x0:x1].astype(np.uint8)

    if src_sz != size:
        interp_rgb = cv2.INTER_AREA if src_sz > size else cv2.INTER_LINEAR
        rgb_o = cv2.resize(rgb_c, (size, size), interpolation=interp_rgb)
        heat_o = cv2.resize(heat_c, (size, size), interpolation=cv2.INTER_LINEAR)
        if scale > 1.0:
            pwr = min(scale * scale, 2.5)
            heat_o = np.where(heat_o > 0.05, np.power(np.clip(heat_o, 0.0, 1.0), pwr), 0.0).astype(np.float32)
        else:
            heat_o = np.clip(heat_o, 0.0, 1.0).astype(np.float32)
        valid_o = cv2.resize(valid_c, (size, size), interpolation=cv2.INTER_NEAREST)
        valid_o = cv2.erode(valid_o, np.ones((3, 3), np.uint8), iterations=1)
    else:
        rgb_o, heat_o, valid_o = rgb_c, heat_c, valid_c

    return {
        'rgb': rgb_o,
        'heat': heat_o.astype(np.float16),
        'valid': valid_o.astype(np.uint8),
        'direction': np.zeros((2, size, size), np.float16),
        'offset': np.zeros((2, size, size), np.float16),
        'ids': np.zeros((size, size), np.int16),
    }


def hflip_patch(p: dict) -> dict:
    out = dict(p)
    out['rgb'] = np.ascontiguousarray(p['rgb'][:, ::-1, :])
    out['heat'] = np.ascontiguousarray(p['heat'][:, ::-1])
    out['valid'] = np.ascontiguousarray(p['valid'][:, ::-1])
    out['ids'] = np.ascontiguousarray(p['ids'][:, ::-1])
    # Direction: (tx^2 - ty^2, 2*tx*ty). Under x -> -x: tx -> -tx, ty -> ty => ch0 same, ch1 negated.
    d = np.ascontiguousarray(p['direction'][:, :, ::-1]).copy()
    d[1] = -d[1]
    out['direction'] = d
    # Offset: (dx, dy)/4. Under x -> -x: dx -> -dx, dy -> dy => ch0 negated, ch1 same.
    o = np.ascontiguousarray(p['offset'][:, :, ::-1]).copy()
    o[0] = -o[0]
    out['offset'] = o
    if 'osd_neg' in p:
        out['osd_neg'] = np.ascontiguousarray(p['osd_neg'][:, ::-1])
    return out


def apply_photometric_jitter(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = rgb.astype(np.float32)
    alpha = float(rng.uniform(0.82, 1.18))
    beta = float(rng.uniform(-14.0, 14.0))
    x = np.clip(x * alpha + beta, 0.0, 255.0)
    gamma = float(rng.uniform(0.85, 1.15))
    x = 255.0 * np.power(x / 255.0, gamma)
    if rng.random() < 0.5:
        std = float(rng.uniform(0.5, 4.0))
        x = x + rng.normal(0.0, std, size=x.shape).astype(np.float32)
    return np.clip(x, 0.0, 255.0).astype(np.uint8)


def _random_osd_lines(rng: np.random.Generator, allow_cjk: bool = True) -> list[str]:
    yr = int(rng.integers(2022, 2027))
    mo = int(rng.integers(1, 13))
    dy = int(rng.integers(1, 29))
    hh = int(rng.integers(0, 24))
    mm = int(rng.integers(0, 60))
    ss = int(rng.integers(0, 60))
    sep = rng.choice(['-', '/'])
    if allow_cjk:
        wk = rng.choice(['星期一', '星期二', '星期三', '星期四', '星期五', '星期六', '星期日', ''])
    else:
        wk = rng.choice(['MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT', 'SUN', ''])
    ts = f'{yr}{sep}{mo:02d}{sep}{dy:02d} {hh:02d}:{mm:02d}:{ss:02d}' + (f' {wk}' if wk else '')

    kv = rng.choice(['110kV', '220kV', '500kV', '35kV'])
    tid = int(rng.integers(1, 999))
    ch = int(rng.integers(1, 17))
    volt = float(rng.uniform(11.2, 14.8))
    batt = int(rng.integers(18, 100))
    temp = float(rng.uniform(-8.0, 39.5))
    hum = int(rng.integers(20, 95))
    if allow_cjk:
        pool_lines = [
            ts,
            f'{kv} {tid:03d}#塔 通道{ch:02d}',
            f'电压:{volt:.1f}V 电量:{batt}%',
            f'温度:{temp:.1f}℃ 湿度:{hum}%',
            f'IPC-CAM-{ch:02d}  L{int(rng.integers(1, 5))}',
            f'ID:{int(rng.integers(100000, 999999))} {kv}',
        ]
    else:
        pool_lines = [
            ts,
            f'{kv} T{tid:03d} CH{ch:02d}',
            f'V:{volt:.1f}V BAT:{batt}%',
            f'T:{temp:.1f}C RH:{hum}%',
            f'IPC-CAM-{ch:02d}  L{int(rng.integers(1, 5))}',
            f'ID:{int(rng.integers(100000, 999999))} {kv}',
        ]
    n_lines = int(rng.integers(1, 4))
    chosen = [pool_lines[0]] if rng.random() < 0.75 else []
    rest = [s for s in pool_lines if s not in chosen]
    idx = rng.choice(len(rest), size=max(0, n_lines - len(chosen)), replace=False)
    for k in idx:
        chosen.append(rest[int(k)])
    return chosen


def apply_synthetic_osd(p: dict, rng: np.random.Generator) -> dict:
    """Draws realistic monitoring OSD watermark onto RGB with safe wire-occlusion masking."""
    rgb = p['rgb']
    h, w = rgb.shape[:2]
    font_path = str(rng.choice(FONT_PATHS))
    allow_cjk = any(k in font_path.lower() for k in ('msyh', 'simhei'))
    lines = _random_osd_lines(rng, allow_cjk=allow_cjk)
    font_size = int(rng.integers(14, 37))
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception:
        font = ImageFont.load_default()

    im = Image.fromarray(rgb).convert('RGBA')
    overlay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    mask_im = Image.new('L', (w, h), 0)
    mdraw = ImageDraw.Draw(mask_im)

    line_gap = max(2, int(font_size * 0.25))
    bboxes = [draw.textbbox((0, 0), s, font=font) for s in lines]
    max_tw = max(b[2] - b[0] for b in bboxes)
    line_hs = [max(font_size, b[3] - b[1]) for b in bboxes]
    tot_th = sum(line_hs) + line_gap * (len(lines) - 1)

    # 80% corners/top-bottom edges, 20% random interior
    margin = int(rng.integers(4, 24))
    if rng.random() < 0.80:
        corner = int(rng.integers(0, 4))
        x = margin if corner in (0, 2) else max(2, w - max_tw - margin)
        y = margin if corner in (0, 1) else max(2, h - tot_th - margin)
    else:
        x = int(rng.integers(2, max(3, w - max_tw - 2)))
        y = int(rng.integers(2, max(3, h - tot_th - 2)))

    use_bar = bool(rng.random() < 0.30)
    if use_bar:
        pad_x, pad_y = 6, 4
        alpha_bg = int(rng.integers(110, 195))
        box = (max(0, x - pad_x), max(0, y - pad_y), min(w - 1, x + max_tw + pad_x), min(h - 1, y + tot_th + pad_y))
        draw.rectangle(box, fill=(0, 0, 0, alpha_bg))
        mdraw.rectangle(box, fill=255)

    text_color = (255, 255, 255, 255) if rng.random() < 0.80 else (255, 242, 120, 255)
    stroke_w = 0 if use_bar else int(rng.integers(1, 3))
    cy = y
    for s, lh in zip(lines, line_hs):
        draw.text((x, cy), s, font=font, fill=text_color, stroke_width=stroke_w, stroke_fill=(0, 0, 0, 255))
        bb = mdraw.textbbox((x, cy), s, font=font, stroke_width=max(stroke_w, 1))
        mdraw.rectangle((max(0, bb[0] - 2), max(0, bb[1] - 2), min(w - 1, bb[2] + 2), min(h - 1, bb[3] + 2)), fill=255)
        cy += lh + line_gap

    out_rgb = np.asarray(Image.alpha_composite(im, overlay).convert('RGB'), dtype=np.uint8)
    osd_mask = np.asarray(mask_im) > 0

    heat_orig = p['heat'].astype(np.float32)
    valid = p['valid'].copy()
    heat = p['heat'].copy()
    ids = p['ids'].copy()

    # Safe rule: never train negative on occluded true wire pixels!
    wire_hit = osd_mask & (heat_orig > 0.05)
    valid[wire_hit] = 0

    # Clean background under OSD becomes explicit targeted negative
    osd_neg = osd_mask & (heat_orig <= 0.05) & (valid > 0)
    heat[osd_neg] = 0.0
    ids[osd_neg] = 0

    out = dict(p)
    out['rgb'] = out_rgb
    out['heat'] = heat
    out['valid'] = valid
    out['ids'] = ids
    out['osd_neg'] = osd_neg.astype(np.uint8)
    return out


def finalize_patch(p: dict, rng: np.random.Generator, allow_osd: bool = True) -> dict:
    if 'osd_neg' not in p:
        p = dict(p)
        p['osd_neg'] = np.zeros(p['heat'].shape, dtype=np.uint8)
    if rng.random() < P_HFLIP:
        p = hflip_patch(p)
    if rng.random() < P_PHOTO:
        p = dict(p)
        p['rgb'] = apply_photometric_jitter(p['rgb'], rng)
    if allow_osd and rng.random() < P_OSD:
        p = apply_synthetic_osd(p, rng)
    return p


def batch_tensors_hn(patches: list[dict], device: str = 'cuda'):
    rgb = torch.from_numpy(np.stack([p['rgb'] for p in patches])).to(device).permute(0, 3, 1, 2).float() / 255.0
    mean = rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = rgb.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    keys = ['heat', 'direction', 'offset', 'ids', 'valid', 'osd_neg']
    target = {k: torch.from_numpy(np.stack([p[k] for p in patches])).to(device) for k in keys}
    return (rgb - mean) / std, target


# ==============================================================================
# 3. Far-Background OHEM + Targeted OSD Negative Losses
# ==============================================================================

def _ohem_and_osd_losses(logits: torch.Tensor, h: torch.Tensor, valid: torch.Tensor, osd_neg: torch.Tensor):
    logits_f = logits.float()
    # Far background strictly >= 4 px away from any wire response (9x9 max-pool < 0.05)
    near_pos = F.max_pool2d(h, kernel_size=9, stride=1, padding=4) >= 0.05
    far_neg = (~near_pos) & (valid > 0.5)
    bce_zero = F.binary_cross_entropy_with_logits(logits_f, torch.zeros_like(logits_f), reduction='none')

    ohem_sum = logits_f.sum() * 0.0
    ohem_n = 0
    for bi in range(logits_f.shape[0]):
        vals = bce_zero[bi, 0][far_neg[bi, 0]]
        if vals.numel() == 0:
            continue
        if vals.numel() > OHEM_TOPK:
            vals = torch.topk(vals, k=OHEM_TOPK, sorted=False).values
        ohem_sum = ohem_sum + vals.mean()
        ohem_n += 1
    ohem_loss = ohem_sum / max(1, ohem_n)

    osd_mask = (osd_neg > 0.5) & (valid > 0.5)
    if osd_mask.any():
        osd_loss = bce_zero[osd_mask].mean()
    else:
        osd_loss = logits_f.sum() * 0.0
    return ohem_loss, osd_loss


def hn_local_loss(output, t):
    base_l, parts = local_loss(output, t)
    h = t['heat'].float()[:, None]
    valid = t['valid'].float()[:, None]
    osd_neg = t['osd_neg'].float()[:, None]
    ohem_l, osd_l = _ohem_and_osd_losses(output['heat'], h, valid, osd_neg)
    loss = base_l + LAMBDA_OHEM * ohem_l + LAMBDA_OSD * osd_l
    parts['base_loss'] = parts['loss']
    parts['ohem_loss'] = float(ohem_l.detach())
    parts['osd_loss'] = float(osd_l.detach())
    parts['loss'] = float(loss.detach())
    return loss, parts


def hn_weak_loss(output, t, weights):
    base_l = weak_loss(output, t, weights)
    h = t['heat'].float()[:, None]
    valid = t['valid'].float()[:, None]
    osd_neg = t['osd_neg'].float()[:, None]
    ohem_l, osd_l = _ohem_and_osd_losses(output['heat'], h, valid, osd_neg)
    loss = base_l + LAMBDA_OHEM * ohem_l + LAMBDA_OSD * osd_l
    return loss, {
        'base_wloss': float(base_l.detach()),
        'ohem_wloss': float(ohem_l.detach()),
        'osd_wloss': float(osd_l.detach()),
    }


# ==============================================================================
# 4. Training-Pool-Only Hard-Negative Mining
# ==============================================================================

def _extract_peaks(heat: np.ndarray, mask: np.ndarray, max_peaks: int = 5, radius: int = 64, min_val: float = 0.20):
    sc = np.where(mask, heat, 0.0).astype(np.float32)
    peaks = []
    h, w = sc.shape
    for _ in range(max_peaks):
        idx = int(np.argmax(sc))
        val = float(sc.flat[idx])
        if val < min_val:
            break
        py, px = divmod(idx, w)
        peaks.append([int(px), int(py), round(val, 4)])
        y0, y1 = max(0, py - radius), min(h, py + radius + 1)
        x0, x1 = max(0, px - radius), min(w, px + radius + 1)
        sc[y0:y1, x0:x1] = 0.0
    return peaks


@torch.no_grad()
def mine_weak_hard_negatives(model, pool, weak_access, out_path: Path):
    if out_path.exists():
        data = read(out_path)
        print(f'[MINE REUSE] Loaded {len(data["top_hn"])} hard-negative pool images from {out_path.name}', flush=True)
        return data

    print(f'[MINE] Scanning {len(pool)} train1492 pool images with frozen L4 Seed 0...', flush=True)
    model.cuda().eval()
    k9 = np.ones((9, 9), np.uint8)
    records = []
    t0 = time.time()
    for idx, r in enumerate(pool, 1):
        t = weak_access.get(r['image_id'])
        rgb = t['rgb']
        gt_h = t['heat'].astype(np.float32)
        valid = t['valid'].astype(np.uint8)
        with torch.autocast('cuda', dtype=torch.float16):
            pm = predict_maps(model, rgb)
        ph = pm['heat'][0]
        dil_pos = cv2.dilate((gt_h > 0.05).astype(np.uint8), k9)
        far_neg = (dil_pos == 0) & (valid > 0)
        fp_score = float(np.sum(ph[far_neg] > 0.25))
        fp_max = float(ph[far_neg].max()) if far_neg.any() else 0.0
        peaks = _extract_peaks(ph, far_neg, max_peaks=5, radius=64, min_val=0.20)
        records.append({
            'image_id': r['image_id'],
            'fp_score': fp_score,
            'fp_max': round(fp_max, 4),
            'peaks': peaks,
            'weight': 0.5 if (r['mask_conflict'] and not r.get('reviewed')) else 1.0,
        })
        if idx % 300 == 0 or idx == len(pool):
            print(f'  scanned {idx}/{len(pool)} elapsed={time.time()-t0:.1f}s', flush=True)

    records.sort(key=lambda x: (x['fp_score'], x['fp_max']), reverse=True)
    top_hn = [x for x in records[:HN_TOP_K_IMAGES] if x['peaks']]
    payload = {
        'total_pool': len(pool),
        'n_with_fp_gt_025': sum(1 for x in records if x['fp_score'] > 0),
        'n_top_hn': len(top_hn),
        'top_10_preview': records[:10],
        'top_hn': top_hn,
    }
    dump(out_path, payload)
    print(f'[MINE DONE] {payload["n_with_fp_gt_025"]}/{len(pool)} pool images have far-bg heat>0.25 | '
          f'top_hn={len(top_hn)} | top1={records[0]["image_id"]} fp={records[0]["fp_score"]:.0f} ({time.time()-t0:.1f}s)', flush=True)
    return payload


# ==============================================================================
# 5. Probe Mode (--probe)
# ==============================================================================

def run_probe():
    print('=== L4_hn_ms Seed 0 Pre-Flight Probe ===', flush=True)
    verify_frozen_integrity()
    train_docs, val_docs, pool, weak_access, test_ids = verify_splits_and_load()
    print(f'[OK] Splits disjoint: train={len(train_docs)}, val={len(val_docs)}, pool={len(pool)}, sealed_test={len(test_ids)}', flush=True)

    model, l4_sha = load_frozen_l4_seed0()
    print(f'[OK] Loaded frozen L4 Seed 0 SHA={l4_sha[:16]} params={sum(p.numel() for p in model.parameters())/1e6:.3f}M', flush=True)

    # Verify exact horizontal flip math against rebuilt target on horizontally flipped polylines
    sample_doc = next(d for d in train_docs if len(d['instances']) >= 5)
    t_orig = build_target(sample_doc)
    rgb_orig = np.array(Image.open(sample_doc['image_path']).convert('RGB'))
    p_orig = {**t_orig, 'rgb': rgb_orig}
    p_flip = hflip_patch(p_orig)

    doc_flip = copy.deepcopy(sample_doc)
    w0 = sample_doc['width']
    for ins in doc_flip['instances']:
        for f in ins['fragments']:
            xy = np.asarray(f['polyline_xy'], dtype=np.float64)
            xy[:, 0] = (w0 - 1.0) - xy[:, 0]
            f['polyline_xy'] = xy.tolist()
    t_rebuilt = build_target(doc_flip)

    diff_heat = float(np.max(np.abs(p_flip['heat'].astype(np.float32) - t_rebuilt['heat'].astype(np.float32))))
    near_wire = t_rebuilt['heat'].astype(np.float32) > 0.2
    dir_arr = np.abs(p_flip['direction'].astype(np.float32) - t_rebuilt['direction'].astype(np.float32))[:, near_wire]
    off_arr = np.abs(p_flip['offset'].astype(np.float32) - t_rebuilt['offset'].astype(np.float32))[:, near_wire]
    dir_q999 = float(np.quantile(dir_arr, 0.999))
    off_q999 = float(np.quantile(off_arr, 0.999))
    # Verify wrong-sign would fail hugely
    off_wrong = float(np.median(np.abs(-p_flip['offset'][0, near_wire].astype(np.float32) - t_rebuilt['offset'][0, near_wire].astype(np.float32))))
    print(f'[HFLIP CHK] heat_max={diff_heat:.5f} dir_q999={dir_q999:.5f} off_q999={off_q999:.5f} '
          f'off_gt_1e-3={int((off_arr > 1e-3).sum())}/{off_arr.size} wrong_sign_med={off_wrong:.3f}', flush=True)
    assert diff_heat < 1e-2 and dir_q999 < 1e-3 and off_q999 < 1e-3 and off_wrong > 0.1, 'Horizontal flip math mismatch!'

    # Generate 4 visual sanity crops (manual 1.0, manual 1.75, weak 0.70, weak 1.35) all with OSD
    OUT.mkdir(parents=True, exist_ok=True)
    ms_store = ScaledManualStore(MANUAL_CACHE_RO, OUT / 'ms_cache')
    rng = np.random.default_rng(42)
    samples = []
    specs = [
        ('manual s=1.00 + OSD', crop_manual_patch(ms_store.get(sample_doc, 1.00), rng, True)),
        ('manual s=1.75 + OSD', crop_manual_patch(ms_store.get(sample_doc, 1.75), rng, True)),
        ('weak s=0.70 + OSD', crop_weak_scaled(weak_access.get(pool[0]['image_id']), None, None, 0.70, rng)),
        ('weak s=1.35 + OSD', crop_weak_scaled(weak_access.get(pool[10]['image_id']), None, None, 1.35, rng)),
    ]
    for title, p in specs:
        p = apply_synthetic_osd(hflip_patch(p) if rng.random() < 0.5 else p, rng)
        samples.append((title, p))

    # Render sanity_crops.jpg: 4 rows x 3 cols (RGB+OSD | GT heat | far_neg / osd_neg / valid=0)
    cw, ch = 512 * 3, 512 * 4
    canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
    for row_i, (title, p) in enumerate(samples):
        y0 = row_i * 512
        rgb_vis = p['rgb'].copy()
        cv2.putText(rgb_vis, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        h_f = p['heat'].astype(np.float32)
        h_vis = cv2.applyColorMap((np.clip(h_f, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        h_vis = cv2.cvtColor(h_vis, cv2.COLOR_BGR2RGB)
        # Mask visualization: blue=far_neg valid, red=osd_neg, yellow=ignored(valid==0)
        v = p['valid']
        osd = p['osd_neg']
        near_pos = cv2.dilate((h_f > 0.05).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        m_vis = np.zeros((512, 512, 3), dtype=np.uint8)
        m_vis[(~near_pos) & (v > 0)] = (40, 80, 160)
        m_vis[osd > 0] = (255, 50, 50)
        m_vis[v == 0] = (255, 220, 0)
        m_vis[h_f > 0.35] = (50, 255, 100)
        canvas[y0:y0 + 512, 0:512] = rgb_vis
        canvas[y0:y0 + 512, 512:1024] = h_vis
        canvas[y0:y0 + 512, 1024:1536] = m_vis
    Image.fromarray(canvas).resize((1152, 1536), Image.Resampling.BILINEAR).save(OUT / 'sanity_crops.jpg', quality=90)
    print(f'[OK] Wrote {OUT / "sanity_crops.jpg"}', flush=True)

    # AMP backward probe
    model.cuda().train()
    opt, _, _ = make_optimizer(model)
    for g, lr in zip(opt.param_groups, [LR_BB, LR_DEC]):
        g['lr'] = lr
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    torch.cuda.reset_peak_memory_stats()
    x, tgt = batch_tensors_hn([s[1] for s in samples])
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.float16):
        o = model(x)
        loss, parts = hn_local_loss(o, tgt)
    assert torch.isfinite(loss), 'Non-finite probe loss!'
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    assert math.isfinite(gn), 'Non-finite probe grad_norm!'
    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    print(f'[PROBE OK] loss={parts["loss"]:.4f} (base={parts["base_loss"]:.4f}, ohem={parts["ohem_loss"]:.4f}, osd={parts["osd_loss"]:.4f}) | gn={gn:.4f} | VRAM={vram_mb:.1f} MB', flush=True)


# ==============================================================================
# 6. Training Mode (--train)
# ==============================================================================

def run_train():
    t_start = time.time()
    verify_frozen_integrity()
    prot_before = protected_hashes()
    train_docs, val_docs, pool, weak_access, test_ids = verify_splits_and_load()
    pool_by_id = {r['image_id']: r for r in pool}

    OUT.mkdir(parents=True, exist_ok=True)
    model, l4_sha = load_frozen_l4_seed0()

    # Step 1: Mine hard-negative peaks ONLY on train1492 pool
    hn_data = mine_weak_hard_negatives(model, pool, weak_access, OUT / 'weak_hn_index.json')
    hn_list = hn_data['top_hn']
    assert len(hn_list) >= 50, 'Too few mined hard-negative pool images!'

    # Step 2: Precompute scaled manual train64 targets (s in 0.70, 1.35, 1.75)
    ms_store = ScaledManualStore(MANUAL_CACHE_RO, OUT / 'ms_cache')
    t_cache = time.time()
    for sc in SCALES:
        for d in train_docs:
            _ = ms_store.get(d, sc)
    print(f'[CACHE OK] Precomputed/verified {len(train_docs)*len(SCALES)} manual targets in {time.time()-t_cache:.1f}s', flush=True)

    # Step 3: Fine-tune L4 Seed 0 for 80 epochs (640 optimizer updates)
    set_seed(0)
    model.cuda().train()
    opt, n_bb, n_ot = make_optimizer(model)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    rng_aug = np.random.default_rng(20261226)
    rng_m = np.random.default_rng(100)
    rng_w = np.random.default_rng(200)
    rng_hn = np.random.default_rng(300)

    weak_order, weak_ptr = [], 0
    hn_order, hn_ptr = [], 0
    total_updates = 0
    total_skips = 0
    t_tr = time.time()

    with (OUT / 'train_log.jsonl').open('w', encoding='utf-8') as log:
        for ep in range(1, EPOCHS + 1):
            if ep <= WARMUP_EPOCHS:
                factor = ep / float(WARMUP_EPOCHS)
            else:
                prog = (ep - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
                factor = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g, lr in zip(opt.param_groups, [LR_BB, LR_DEC]):
                g['lr'] = lr * factor

            seq_m = [train_docs[int(k)] for k in rng_m.permutation(len(train_docs))]
            ep_stats = []
            for j in range(0, 64, 8):
                sub_m = seq_m[j:j + 8]
                # 2 uniform weak + 2 mined hard-negative weak
                if weak_ptr + 2 > len(weak_order):
                    weak_order = [pool[int(k)] for k in rng_w.permutation(len(pool))]
                    weak_ptr = 0
                sub_wu = weak_order[weak_ptr:weak_ptr + 2]
                weak_ptr += 2

                if hn_ptr + 2 > len(hn_order):
                    hn_order = [hn_list[int(k)] for k in rng_hn.permutation(len(hn_list))]
                    hn_ptr = 0
                sub_whn = hn_order[hn_ptr:hn_ptr + 2]
                hn_ptr += 2

                model.train()
                opt.zero_grad(set_to_none=True)

                ml_val = 0.0
                ohem_m_val = 0.0
                osd_m_val = 0.0
                for m0 in (0, 4):
                    m_patches = []
                    for d in sub_m[m0:m0 + 4]:
                        sc = float(rng_aug.choice(SCALES, p=SCALE_PROBS))
                        p = crop_manual_patch(ms_store.get(d, sc), rng_aug, bool(d['instances']), size=512)
                        p = finalize_patch(p, rng_aug, allow_osd=True)
                        m_patches.append(p)
                    xm, tm = batch_tensors_hn(m_patches)
                    with torch.autocast('cuda', dtype=torch.float16):
                        om = model(xm)
                        lm, mp = hn_local_loss(om, tm)
                        lm = lm * 0.5
                    if not torch.isfinite(lm):
                        raise FloatingPointError(f'Non-finite manual loss at ep {ep}')
                    scaler.scale(lm).backward()
                    ml_val += float(lm.detach())
                    ohem_m_val += 0.5 * mp['ohem_loss']
                    osd_m_val += 0.5 * mp['osd_loss']

                w_patches = []
                w_weights = []
                for r in sub_wu:
                    sc = float(rng_aug.choice(SCALES, p=SCALE_PROBS))
                    p = crop_weak_scaled(weak_access.get(r['image_id']), None, None, sc, rng_aug, size=512)
                    p = finalize_patch(p, rng_aug, allow_osd=True)
                    w_patches.append(p)
                    w_weights.append(0.5 if (r['mask_conflict'] and not r.get('reviewed')) else 1.0)
                for hrec in sub_whn:
                    r = pool_by_id[hrec['image_id']]
                    sc = float(rng_aug.choice(SCALES, p=SCALE_PROBS))
                    pk = hrec['peaks'][int(rng_aug.integers(len(hrec['peaks'])))]
                    p = crop_weak_scaled(weak_access.get(hrec['image_id']), pk[0], pk[1], sc, rng_aug, size=512)
                    p = finalize_patch(p, rng_aug, allow_osd=True)
                    w_patches.append(p)
                    w_weights.append(hrec['weight'])

                xw, tw = batch_tensors_hn(w_patches)
                with torch.autocast('cuda', dtype=torch.float16):
                    ow = model(xw)
                    lw, wp = hn_weak_loss(ow, tw, w_weights)
                    lw = lw * WEAK_REPLAY_WEIGHT
                if not torch.isfinite(lw):
                    raise FloatingPointError(f'Non-finite weak loss at ep {ep}')
                scaler.scale(lw).backward()

                scaler.unscale_(opt)
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                old_sc = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                sk = int(scaler.get_scale() < old_sc)
                total_skips += sk
                total_updates += 1
                ep_stats.append({
                    'mloss': ml_val, 'ohem_m': ohem_m_val, 'osd_m': osd_m_val,
                    'wloss': float(lw.detach()), 'ohem_w': wp['ohem_wloss'], 'osd_w': wp['osd_wloss'],
                    'grad_norm': gn, 'skipped': bool(sk),
                })

            log.write(json.dumps({'epoch': ep, 'lr_factor': round(factor, 5), 'steps': ep_stats}) + '\n')
            log.flush()
            if ep == 40:
                torch.save(model.state_dict(), OUT / 'fine_ep40.pt')
            if ep == 1 or ep % 10 == 0:
                print(
                    f'[ep {ep:02d}/{EPOCHS}] lr_f={factor:.3f} '
                    f'm={np.mean([s["mloss"] for s in ep_stats]):.4f} '
                    f'(ohem={np.mean([s["ohem_m"] for s in ep_stats]):.4f}, osd={np.mean([s["osd_m"] for s in ep_stats]):.4f}) '
                    f'w={np.mean([s["wloss"] for s in ep_stats]):.4f} '
                    f'gn={np.mean([s["grad_norm"] for s in ep_stats]):.2f} skips={total_skips} '
                    f'elapsed={time.time()-t_tr:.0f}s',
                    flush=True,
                )

    torch.save(model.state_dict(), OUT / 'fine_final.pt')
    prot_after = protected_hashes()
    assert prot_before == prot_after, 'Protected files changed during training!'
    verify_frozen_integrity()

    summary = {
        'arm': 'L4_hn_ms',
        'seed': 0,
        'init_ckpt': str(L4_SEED0_CKPT.relative_to(ROOT)).replace('\\', '/'),
        'init_state_sha256': l4_sha,
        'ep40_state_sha256': state_digest(torch.load(OUT / 'fine_ep40.pt', map_location='cpu', weights_only=True)),
        'final_state_sha256': state_digest(model.state_dict()),
        'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        'epochs': EPOCHS,
        'updates': total_updates,
        'skips': total_skips,
        'scales': list(SCALES),
        'scale_probs': list(SCALE_PROBS),
        'lr_bb': LR_BB,
        'lr_dec': LR_DEC,
        'weak_replay_weight': WEAK_REPLAY_WEIGHT,
        'lambda_ohem': LAMBDA_OHEM,
        'ohem_topk': OHEM_TOPK,
        'lambda_osd': LAMBDA_OSD,
        'p_osd': P_OSD,
        'hn_top_k_images': len(hn_list),
        'train_seconds': round(time.time() - t_tr, 1),
        'total_seconds': round(time.time() - t_start, 1),
        'protected_hashes_unchanged': True,
        'test_sealed_disjoint': True,
    }
    dump(OUT / 'train_summary.json', summary)
    print(f'[TRAIN DONE] updates={total_updates} skips={total_skips} time={summary["total_seconds"]:.1f}s '
          f'final_sha={summary["final_state_sha256"][:16]}', flush=True)


# ==============================================================================
# 7. Comprehensive Evaluation Mode (--eval)
# ==============================================================================

def _eval_val22_local(va_m: dict, val_docs: list[dict]) -> dict:
    from reeval_b0_full import extra, ig, integrity_summary, score_image
    data, arc, regions = [], 0.0, {}
    ig.fragments, ig.images, ig.endpoints, ig.branches = [], [], [], []
    per_img = {}
    for d in val_docs:
        iid = d['image_id']
        ps, _ = trace_maps(va_m[iid])
        row, reg = score_image(d, ps)
        data.append(row)
        regions.update(reg)
        per_img[iid] = {'row': row, 'reg': reg, 'n_paths': len(ps), 'arc': sum(length(np.asarray(p)) for p in ps)}
        if not d['instances']:
            arc += per_img[iid]['arc']
        elif '032001' not in iid:
            with patch.object(ig, 'pred', return_value=ps):
                ig.evaluate(d, 0)
    a = dict(**extra(data), empty_arc_length_px=arc, **regions)
    b = integrity_summary(0)

    def _frag_rec(iid):
        r = per_img[iid]['row']
        return 100.0 * r['gt_covered4'] / max(1, r['gt_points'])

    r1854 = [d for d in data if d['image_id'].startswith('1854_')]
    r_ex1854 = [d for d in data if not d['image_id'].startswith('1854_')]
    sh_ex = extra(r_ex1854)['short_recall4']
    return {
        'f1_2': round(100 * a['f1_2'], 2),
        'f1_4': round(100 * a['f1_4'], 2),
        'short4': round(100 * a['short_recall4'], 2),
        'short4_ex1854': round(100 * sh_ex, 2),
        'complete': int(b['complete']),
        'visible_whole': int(b['whole']),
        'splits': int(b['multi']),
        'gaps': int(b['gap']),
        'dup': int(b['dup']),
        'ep_hit4': int(b['hit']),
        'ep_med': round(float(b['median']), 2),
        'ep_p90': round(float(b['p90']), 2),
        'empty_fp': int(a['empty_false_paths']),
        'empty_arc': round(float(arc), 1),
        'snow14_arc': round(float(per_img['snow_14_2_1']['arc']), 1) if 'snow_14_2_1' in per_img else 0.0,
        '063014_bldg': round(100.0 * regions['building_hit'] / max(1, regions['building_n']), 2),
        '031501_r4': round(_frag_rec('20240520_031501_2_0_2_1'), 2),
        '020214_r4': round(_frag_rec('20240520_020214_2_0_2_1'), 2),
        '1854_r4': round(_frag_rec(r1854[0]['image_id']), 2),
    }


def _eval_val22_anchored(model_name: str, tr_m: dict, va_m: dict, train_docs: list[dict], val_docs: list[dict], bundle_path: Path):
    import pickle
    import bv_physcat_v3_graph as g
    from paired import decode
    from detection_metrics import score_image as det_score_image
    from bv_physcat_v3_run import docs_to_truth

    if bundle_path.exists():
        with bundle_path.open('rb') as f:
            bundle = pickle.load(f)
    else:
        bundle = g.fit_bv_physcat_v3_bundle(train_docs, tr_m, seed=0, max_gap=g.MAX_GAP_DEFAULT, n_folds=5)
        with bundle_path.open('wb') as f:
            pickle.dump(bundle, f)

    tp = fp_p = gt_p = 0
    same = cross = unk = 0
    empty_fp = 0
    for d in val_docs:
        iid = d['image_id']
        rgb = np.asarray(Image.open(d['image_path']).convert('RGB'))
        ps, _ = trace_maps(va_m[iid])
        paths, sel, pi = decode(ps, va_m[iid], rgb, bundle, plus='anchored')
        dr = det_score_image(pi, docs_to_truth(d), width=d['width'], height=d['height'])
        inst = dr['detection']['4']['instance']
        tp += inst['tp']
        fp_p += inst['pred'] - inst['tp']
        gt_p += inst['gt']
        if not d['instances']:
            empty_fp += len(pi)
        owners = [v[0] for v in g._assign_paths_to_gt(paths, d)]
        for (a, b) in sel:
            ia, ib = owners[a // 2], owners[b // 2]
            if min(ia, ib) < 0:
                unk += 1
            elif ia == ib:
                same += 1
            else:
                cross += 1
    inst_f1 = 100.0 * 2 * tp / max(1, 2 * tp + fp_p + gt_p - tp)
    # exact F1: 2*tp / (pred + gt)
    pred_tot = tp + fp_p
    inst_f1 = 100.0 * 2 * tp / max(1, pred_tot + gt_p)
    cwsr = 100.0 * cross / max(1, same + cross) if (same + cross) else 0.0
    return {
        'model': model_name,
        'inst_tp': tp, 'inst_pred': pred_tot, 'inst_gt': gt_p,
        'inst_f1_4': round(inst_f1, 2),
        'link_same': same, 'link_cross': cross, 'link_unk': unk,
        'cwsr': round(cwsr, 2),
        'empty_fp_after_assoc': empty_fp,
    }, bundle


def _render_side_by_side(out_dir: Path, iid: str, w: int, h: int, l4_c2f_rec: dict, hn_c2f_rec: dict, l4_nat_rec: dict, hn_nat_rec: dict):
    pic = Image.open(INF_DIR / f'rgb/{iid}.png').convert('RGB')
    tw = 640
    th = round(h * tw / w)
    pal = ['#00ffff', '#ff3653', '#79ff13', '#ffc525', '#be73ff', '#ff54dc']
    font_lg = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 22)
    font_sm = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)

    def draw_p(rec, key):
        im = pic.resize((tw, th), Image.Resampling.BICUBIC)
        d = ImageDraw.Draw(im)
        pw, ph = rec['size']
        for j, grp in enumerate(rec[key]['groups']):
            for p in grp:
                if len(p) >= 2:
                    pts = [((u[0] + 0.5) * tw / pw - 0.5, (u[1] + 0.5) * th / ph - 0.5) for u in p]
                    d.line(pts, pal[j % 6], width=2)
        return im

    panels = [
        (f"L4 Seed0 · A_native ({len(l4_nat_rec['A']['groups'])})", draw_p(l4_nat_rec, 'A')),
        (f"L4_hn_ms · A_native ({len(hn_nat_rec['A']['groups'])})", draw_p(hn_nat_rec, 'A')),
        (f"L4 Seed0 · C2F_A_scale ({len(l4_c2f_rec['C2F_A_scale']['groups'])})", draw_p(l4_c2f_rec, 'C2F_A_scale')),
        (f"L4_hn_ms · C2F_A_scale ({len(hn_c2f_rec['C2F_A_scale']['groups'])})", draw_p(hn_c2f_rec, 'C2F_A_scale')),
    ]
    canvas = Image.new('RGB', (tw * 2 + 24, th * 2 + 115), '#101b28')
    pen = ImageDraw.Draw(canvas)
    pen.text((16, 12), f'#{iid} ({w}x{h}) · L4 Seed0 vs L4_hn_ms（零泄漏难负例+多尺度+OSD）', 'white', font=font_lg)
    pos = [(8, 52), (tw + 16, 52), (8, th + 84), (tw + 16, th + 84)]
    for (title, pim), (px, py) in zip(panels, pos):
        pen.text((px, py - 24), title, '#7dd3fc', font=font_sm)
        canvas.paste(pim, (px, py))
    canvas.save(out_dir / f'grid_{iid}.jpg', quality=90)


def _render_detail04_compare(out_dir: Path, l4_c2f_04: dict, hn_c2f_04: dict, hn_nat_04: dict):
    pic = Image.open(INF_DIR / 'rgb/04.png').convert('RGB')
    canvas = Image.new('RGB', (1250, 820), '#101b28')
    pen = ImageDraw.Draw(canvas)
    font_lg = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 24)
    font_md = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 19)
    pen.text((20, 14), '04 / 左侧 4 子导线局部放大 · L4 Seed0 vs L4_hn_ms 对比', 'white', font=font_lg)
    pal = ['#00ffff', '#ff3653', '#79ff13', '#ffc525', '#be73ff', '#ff54dc']
    specs = [
        ('原图', None, None),
        ('L4 · C2F_A_scale', l4_c2f_04, 'C2F_A_scale'),
        ('L4_hn_ms · A_native', hn_nat_04, 'A'),
        ('L4_hn_ms · C2F_A_scale', hn_c2f_04, 'C2F_A_scale'),
    ]
    for k, (title, rec, key) in enumerate(specs):
        x = 20 + k * 304
        pen.text((x, 60), title, '#6aead9', font=font_md)
        crop = pic.crop((752, 0, 897, 340)).resize((290, 680), Image.Resampling.BICUBIC)
        d = ImageDraw.Draw(crop)
        if rec is not None:
            pw, ph = rec['size']
            def pt(u):
                return tuple(((np.array(u) + 0.5) * [1920, 1080] / [pw, ph] - [752, 0]) * 2)
            for j, grp in enumerate(rec[key]['groups']):
                for p in grp:
                    if len(p) >= 2:
                        d.line(list(map(pt, p)), pal[j % 6], width=3)
        canvas.paste(crop, (x, 96))
    canvas.save(out_dir / 'detail04_compare.jpg', quality=95, subsampling=0)


def run_eval(ckpt_name: str):
    import pickle
    from run_c2f61 import BLUR_SIGMA_COARSE, COARSE_SIDE, FLOOR_WEIGHT, build_global_corridor, decode_scale_normalized, pack
    from paired import decode
    from eval_ext_val15 import aggregate_rows, load_suite_pred, point_f1, score_predictions

    verify_frozen_integrity()
    tag_dir = OUT / ('eval_' + Path(ckpt_name).stem)
    tag_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = tag_dir / 'pred'
    pred_dir.mkdir(exist_ok=True)

    ckpt_path = OUT / ckpt_name
    assert ckpt_path.exists(), f'Missing checkpoint: {ckpt_path}'
    sd = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model = ThinLineHRNetDetector(pretrained=False)
    model.load_state_dict(sd)
    model.cuda().eval()
    print(f'[EVAL] Loaded {ckpt_name} SHA={state_digest(sd)[:16]}', flush=True)

    train_docs, val_docs, _, _, _ = verify_splits_and_load()
    tr_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in train_docs}
    va_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}

    # 1. val22 M0_formal
    v_hn = _eval_val22_local(va_m, val_docs)
    # Also evaluate frozen L4 Seed 0 directly for exact apples-to-apples comparison
    l4_m, _ = load_frozen_l4_seed0()
    l4_m.cuda().eval()
    l4_va_m = {d['image_id']: predict_maps(l4_m, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}
    v_l4 = _eval_val22_local(l4_va_m, val_docs)
    l4_tr_m = None
    del l4_m, l4_va_m
    torch.cuda.empty_cache()

    # 2. val22 anchored (refit bundle on L4_hn_ms train64 maps)
    a_hn, bundle_hn = _eval_val22_anchored('L4_hn_ms_anchored', tr_m, va_m, train_docs, val_docs, tag_dir / 'l4_hn_ms_bundle.pkl')
    # Compare against frozen L40 bundle from fair_assoc
    l40_bundle_path = EX / 'fair_assoc_20261226/L40/train.pkl'
    with l40_bundle_path.open('rb') as f:
        l40_saved = pickle.load(f)
    l40_bundle = l40_saved[0] if isinstance(l40_saved, tuple) else l40_saved
    # Recompute L4 seed0 anchored on val22 for exact same metric code
    l4_m2, _ = load_frozen_l4_seed0()
    l4_m2.cuda().eval()
    l4_va_m2 = {d['image_id']: predict_maps(l4_m2, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}
    a_l4, _ = _eval_val22_anchored('L4_seed0_anchored', {}, l4_va_m2, train_docs, val_docs, l40_bundle_path if False else tag_dir / '_tmp_none.pkl') if False else (None, None)
    # Direct reuse of l40_bundle
    from detection_metrics import score_image as det_score_image
    from bv_physcat_v3_run import docs_to_truth
    import bv_physcat_v3_graph as g
    tp = fp_p = gt_p = same = cross = unk = efp = 0
    for d in val_docs:
        rgb = np.asarray(Image.open(d['image_path']).convert('RGB'))
        ps, _ = trace_maps(l4_va_m2[d['image_id']])
        paths, sel, pi = decode(ps, l4_va_m2[d['image_id']], rgb, l40_bundle, plus='anchored')
        dr = det_score_image(pi, docs_to_truth(d), width=d['width'], height=d['height'])
        ins = dr['detection']['4']['instance']
        tp += ins['tp']; fp_p += ins['pred'] - ins['tp']; gt_p += ins['gt']
        if not d['instances']: efp += len(pi)
        owners = [v[0] for v in g._assign_paths_to_gt(paths, d)]
        for (aa, bb) in sel:
            ia, ib = owners[aa // 2], owners[bb // 2]
            if min(ia, ib) < 0: unk += 1
            elif ia == ib: same += 1
            else: cross += 1
    a_l4 = {
        'model': 'L4_seed0_anchored', 'inst_tp': tp, 'inst_pred': tp + fp_p, 'inst_gt': gt_p,
        'inst_f1_4': round(100.0 * 2 * tp / max(1, tp + fp_p + gt_p), 2),
        'link_same': same, 'link_cross': cross, 'link_unk': unk,
        'cwsr': round(100.0 * cross / max(1, same + cross), 2) if (same + cross) else 0.0,
        'empty_fp_after_assoc': efp,
    }
    del l4_m2, l4_va_m2
    torch.cuda.empty_cache()

    val22_rows = [
        {'model': 'L4_seed0', **v_l4, 'anch_inst_f1_4': a_l4['inst_f1_4'], 'anch_cwsr': a_l4['cwsr'], 'anch_empty_fp': a_l4['empty_fp_after_assoc']},
        {'model': f'L4_hn_ms_{Path(ckpt_name).stem}', **v_hn, 'anch_inst_f1_4': a_hn['inst_f1_4'], 'anch_cwsr': a_hn['cwsr'], 'anch_empty_fp': a_hn['empty_fp_after_assoc']},
    ]
    write_csv(tag_dir / 'comparison_val22.csv', val22_rows)
    print('[VAL22] L4_seed0:', val22_rows[0], flush=True)
    print('[VAL22] L4_hn_ms:', val22_rows[1], flush=True)

    # 3. Inference on ext_val11 + images 01..12 (for OSD probe & detail04)
    ext_manifest = read(EXT_DIR / 'ext_val11_manifest.json')
    ext_ids = {it['id'] for it in ext_manifest['items']}
    eval_ids = sorted(ext_ids | {f'{i:02d}' for i in range(1, 13)})
    print(f'[EXT+PROBE] Running L4_hn_ms inference (native, 864, C2F) on {len(eval_ids)} images...', flush=True)

    recs_nat = {}
    recs_864 = {}
    recs_c2f = {}
    for iid in eval_ids:
        im = Image.open(INF_DIR / f'rgb/{iid}.png').convert('RGB')
        w, h = im.size
        rgb = np.asarray(im)
        scale = max(w, h) / float(COARSE_SIDE)

        # Native
        maps_nat = predict_maps(model, rgb)
        ps_nat, _ = trace_maps(maps_nat, 0.35, 12.0)
        paths_an, sel_an, pi_an = decode(ps_nat, maps_nat, rgb, bundle_hn)
        lnks_an = [[paths_an[u // 2][-(u % 2)].tolist(), paths_an[v // 2][-(v % 2)].tolist(), bool(z)] for (u, v), z in sel_an.items()]
        rec_nat = {'size': [w, h], 'L4': pack([[p] for p in ps_nat]), 'A': pack(pi_an, lnks_an)}
        (pred_dir / f'{iid}_native.json').write_text(json.dumps(rec_nat, separators=(',', ':')), encoding='utf-8')
        recs_nat[iid] = rec_nat

        # 864 + C2F
        if max(w, h) > 1000:
            im_c = im.resize((round(w * COARSE_SIDE / max(w, h)), round(h * COARSE_SIDE / max(w, h))), Image.Resampling.BICUBIC)
            rgb_c = np.asarray(im_c)
            maps_c = predict_maps(model, rgb_c)
            ps_c, _ = trace_maps(maps_c, 0.35, 12.0)
            paths_ac, sel_ac, pi_ac = decode(ps_c, maps_c, rgb_c, bundle_hn)
            lnks_ac = [[paths_ac[u // 2][-(u % 2)].tolist(), paths_ac[v // 2][-(v % 2)].tolist(), bool(z)] for (u, v), z in sel_ac.items()]
            rec_864 = {'size': [rgb_c.shape[1], rgb_c.shape[0]], 'L4': pack([[p] for p in ps_c]), 'A': pack(pi_ac, lnks_ac)}

            g_nat, act_frac = build_global_corridor(maps_c['heat'][0], (h, w))
            weight = FLOOR_WEIGHT + (1.0 - FLOOR_WEIGHT) * g_nat
            maps_g = {k: v for k, v in maps_nat.items()}
            maps_g['heat'] = (maps_nat['heat'] * weight[None]).astype(np.float32)
            ps_cl, _ = trace_maps(maps_g, 0.35, 12.0)
            pa_ca, sa_ca, pi_ca = decode(ps_cl, maps_g, rgb, bundle_hn)
            lk_ca = [[pa_ca[u // 2][-(u % 2)].tolist(), pa_ca[v // 2][-(v % 2)].tolist(), bool(z)] for (u, v), z in sa_ca.items()]
            ps_sc, _ = trace_maps(maps_g, 0.35, float(12.0 * min(scale, 2.0)))
            pa_cs, sa_cs, pi_cs = decode_scale_normalized(ps_sc, maps_g, rgb, bundle_hn, scale)
            lk_cs = [[pa_cs[u // 2][-(u % 2)].tolist(), pa_cs[v // 2][-(v % 2)].tolist(), bool(z)] for (u, v), z in sa_cs.items()]
            rec_c2f = {'size': [w, h], 'guided': True, 'corridor_active_frac': round(act_frac, 4),
                       'C2F_L4': pack([[p] for p in ps_cl]), 'C2F_A': pack(pi_ca, lk_ca), 'C2F_A_scale': pack(pi_cs, lk_cs)}
            del maps_c, maps_g, g_nat
        else:
            rec_864 = rec_nat
            rec_c2f = {'size': [w, h], 'guided': False, 'corridor_active_frac': 1.0,
                       'C2F_L4': rec_nat['L4'], 'C2F_A': rec_nat['A'], 'C2F_A_scale': rec_nat['A']}
        (pred_dir / f'{iid}_864.json').write_text(json.dumps(rec_864, separators=(',', ':')), encoding='utf-8')
        (pred_dir / f'{iid}_c2f.json').write_text(json.dumps(rec_c2f, separators=(',', ':')), encoding='utf-8')
        recs_864[iid] = rec_864
        recs_c2f[iid] = rec_c2f
        del maps_nat
        torch.cuda.empty_cache()

    # Score ext_val11
    def _unpack(item, rec, key):
        pw, ph = rec['size']
        sx, sy = item['width'] / pw, item['height'] / ph
        grps = [[((np.asarray(p, float) + 0.5) * [sx, sy] - 0.5) for p in g] for g in rec[key]['groups']]
        lnks = [[((np.asarray(l[0], float) + 0.5) * [sx, sy] - 0.5),
                 ((np.asarray(l[1], float) + 0.5) * [sx, sy] - 0.5), l[2]] for l in rec[key].get('links', [])]
        return grps, lnks

    # Load frozen L4 Seed 0 baseline summary rows from ext_val11_baseline_summary.csv
    base_sum_rows = [r for r in csv.DictReader((EXT_DIR / 'ext_val11_baseline_summary.csv').open(encoding='utf-8-sig'))
                     if r['model'] in ('L4_native', 'L4_864', 'A_native', 'A_864', 'C2F_L4', 'C2F_A', 'C2F_A_scale')]
    base_pi_rows = [r for r in csv.DictReader((EXT_DIR / 'ext_val11_baseline_per_image.csv').open(encoding='utf-8-sig'))
                    if r['model'] in ('A_native', 'C2F_A', 'C2F_A_scale')]

    hn_pi_rows = []
    hn_sum_rows = []
    ext_specs = [
        ('HN_L4_native', recs_nat, 'L4'),
        ('HN_L4_864', recs_864, 'L4'),
        ('HN_A_native', recs_nat, 'A'),
        ('HN_A_864', recs_864, 'A'),
        ('HN_C2F_L4', recs_c2f, 'C2F_L4'),
        ('HN_C2F_A', recs_c2f, 'C2F_A'),
        ('HN_C2F_A_scale', recs_c2f, 'C2F_A_scale'),
    ]
    for mname, store, key in ext_specs:
        m_rows = []
        for it in ext_manifest['items']:
            iid = it['id']
            doc = read(ROOT / it['annotation_file'])
            grps, lnks = _unpack(it, store[iid], key)
            st = float(it['scale_vs_864'])
            sc = score_predictions(grps, doc, links=lnks, scale_tol=st)
            pp_n, pt_n, pg_n, gt_n = point_f1(grps, doc, 4.0)
            pp_e, pt_e, pg_e, gt_e = point_f1(grps, doc, 4.0 * st)
            ptp_n = 100.0 * pp_n / max(pt_n, 1); ptr_n = 100.0 * pg_n / max(gt_n, 1)
            ptp_e = 100.0 * pp_e / max(pt_e, 1); ptr_e = 100.0 * pg_e / max(gt_e, 1)
            row = {
                'model': mname, 'id': iid, 'vp': it['viewpoint_group'], 'cat': it['category'],
                'w': it['width'], 'h': it['height'], 'scale_vs_864': it['scale_vs_864'], **sc,
                'pt_tp_p_nat4': pp_n, 'pt_pred_nat4': pt_n, 'pt_tp_g_nat4': pg_n, 'pt_gt_nat4': gt_n,
                'pt_p_nat4': round(ptp_n, 2), 'pt_r_nat4': round(ptr_n, 2), 'pt_f1_nat4': round(2 * ptp_n * ptr_n / max(ptp_n + ptr_n, 1e-9), 2),
                'pt_tp_p_eq4': pp_e, 'pt_pred_eq4': pt_e, 'pt_tp_g_eq4': pg_e, 'pt_gt_eq4': gt_e,
                'pt_p_eq4': round(ptp_e, 2), 'pt_r_eq4': round(ptr_e, 2), 'pt_f1_eq4': round(2 * ptp_e * ptr_e / max(ptp_e + ptr_e, 1e-9), 2),
            }
            m_rows.append(row)
            hn_pi_rows.append(row)
        for sub_name, sub_rows in [
            ('overall', m_rows),
            ('field', [r for r in m_rows if r['cat'] == 'field']),
            ('closeup', [r for r in m_rows if r['cat'] == 'closeup']),
        ]:
            hn_sum_rows.append(aggregate_rows(sub_rows, sub_name, mname))

    write_csv(tag_dir / 'comparison_ext_val11.csv', base_sum_rows + hn_sum_rows)
    write_csv(tag_dir / 'comparison_ext_val11_per_image.csv', base_pi_rows + hn_pi_rows)

    print('\n=== ext_val11 Overall Comparison ===', flush=True)
    for r in base_sum_rows + hn_sum_rows:
        if r['subset'] == 'overall':
            print(f"{r['model']:<15} pred={str(r['n_pred']):>3} PtP={float(r['pt_p_eq4']):>5.2f} PtR={float(r['pt_r_eq4']):>5.2f} "
                  f"PtF1_eq={float(r['pt_f1_eq4']):>5.2f} PtF1_n4={float(r['pt_f1_nat4']):>5.2f} "
                  f"InF1_eq={float(r['inst_f1_eq4']):>5.2f} InF1_n4={float(r['inst_f1_nat4']):>5.2f} "
                  f"TP={r['inst_tp_eq4']} FP={r['inst_fp_eq4']}", flush=True)

    # 4. OSD & 4-wire probe on 01..12
    def _probe_01_12(label, loader):
        totals = np.zeros(7, dtype=int)
        for i in range(1, 13):
            iid = f'{i:02d}'
            rec, key = loader(iid)
            sz = rec['size']
            groups = [[((np.array(p) + 0.5) * [1920, 1080] / sz - 0.5) for p in grp] for grp in rec[key]['groups']]
            def hits(y, x0, x1):
                ids = set()
                for j, grp in enumerate(groups):
                    for p in grp:
                        a, b = p[:-1], p[1:]
                        use = (a[:, 1] > y) != (b[:, 1] > y)
                        a, b = a[use], b[use]
                        if len(a) == 0: continue
                        x = a[:, 0] + (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1])
                        if np.any((x >= x0) & (x < x1)): ids.add(j)
                return ids
            text = int(any(np.any((p[:, 0] < 480) & (p[:, 1] < 125)) for grp in groups for p in grp))
            la, lb = hits(45, 700, 960), hits(290, 700, 960)
            ra, rb = hits(45, 960, 1280), hits(290, 960, 1280)
            totals += np.array([text, len(la), len(lb), len(la & lb), len(ra), len(rb), len(ra & rb)])
        return {
            'model': label,
            'text_hit_12': int(totals[0]),
            'top_res_96': int(totals[1] + totals[4]),
            'L45': int(totals[1]), 'R45': int(totals[4]),
            'through_60': int(totals[3] + totals[6]),
        }

    probe_rows = [
        _probe_01_12('L4_A_native', lambda iid: (read(INF_DIR / f'pred/{iid}_native_L4.json'), 'A')),
        _probe_01_12('L4_A_864', lambda iid: (read(INF_DIR / f'pred/{iid}_864_L4.json'), 'A')),
        _probe_01_12('L4_C2F_A', lambda iid: (read(C2F_BASE_DIR / f'pred/{iid}_c2f.json'), 'C2F_A')),
        _probe_01_12('L4_C2F_A_scale', lambda iid: (read(C2F_BASE_DIR / f'pred/{iid}_c2f.json'), 'C2F_A_scale')),
        _probe_01_12('HN_A_native', lambda iid: (recs_nat[iid], 'A')),
        _probe_01_12('HN_A_864', lambda iid: (recs_864[iid], 'A')),
        _probe_01_12('HN_C2F_A', lambda iid: (recs_c2f[iid], 'C2F_A')),
        _probe_01_12('HN_C2F_A_scale', lambda iid: (recs_c2f[iid], 'C2F_A_scale')),
    ]
    write_csv(tag_dir / 'probe_01_12.csv', probe_rows)
    print('\n=== 01-12 OSD & 4-Wire Probe ===', flush=True)
    for pr in probe_rows:
        print(f"{pr['model']:<15} text_hit={pr['text_hit_12']}/12 | top_res={pr['top_res_96']}/96 | through={pr['through_60']}/60", flush=True)

    # 5. Visual comparisons
    vis_dir = tag_dir / 'visuals'
    vis_dir.mkdir(exist_ok=True)
    _render_detail04_compare(vis_dir, read(C2F_BASE_DIR / 'pred/04_c2f.json'), recs_c2f['04'], recs_nat['04'])
    for iid in ('34', '16', '45', '19'):
        it = next(x for x in ext_manifest['items'] if x['id'] == iid)
        _render_side_by_side(
            vis_dir, iid, it['width'], it['height'],
            read(C2F_BASE_DIR / f'pred/{iid}_c2f.json'), recs_c2f[iid],
            read(INF_DIR / f'pred/{iid}_native_L4.json'), recs_nat[iid],
        )

    verify_frozen_integrity()
    dump(tag_dir / 'complete.json', {
        'ckpt': ckpt_name,
        'ckpt_sha256': state_digest(sd),
        'val22': val22_rows,
        'probe_01_12': probe_rows,
        'frozen_verified': True,
    })
    print(f'[EVAL DONE] Outputs written to {tag_dir}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--ckpt', default='fine_final.pt')
    args = parser.parse_args()
    if args.probe:
        run_probe()
    elif args.train:
        run_train()
    elif args.eval:
        run_eval(args.ckpt)
    else:
        parser.error('Specify one of --probe, --train, --eval')


if __name__ == '__main__':
    main()
