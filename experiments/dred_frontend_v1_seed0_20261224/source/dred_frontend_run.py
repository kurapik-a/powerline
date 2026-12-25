"""DRED-Net (Innovation I-1) Seed 0 progressive ablation on confirmed v2 train/val snapshot.

Arms (all on 512x512 paired crops, 50%/50% dual-pool replay, exact B0-Full cosine LR, Seed 0):
- C0_vgg512_base: VggUnetDetector + fixed sigma=1.25 target + standard local_loss (935 pretrain + 1600 fine)
- C1_ada_skel:    VggUnetDetector (reusing C0 pretrain.pt) + spacing-adaptive normal kernel + Instance-Balanced Visibility-Masked Skeleton Recall Loss
- C2_dred_full:   DREDVggUnetDetector (Bilateral Ridge-vs-Step-Edge Descriptor + Context-Ridge Shallow Gate + 4-Orientation Anisotropic Strip Block)
                  + spacing-adaptive normal kernel + Skeleton Recall Loss + Offset Inward-Convergence Loss

Strictly read-only on all historical experiments, original annotations, and reviews.sqlite3.
Test split is NEVER loaded or read.
Outputs exclusively to: experiments/dred_frontend_v1_seed0_20261224/
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import csv
import hashlib
import json
import math
import shutil
import sqlite3
import sys
import time
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F
from torchvision.models import vgg16

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
SRC = ROOT / 'PowerLine-Curve-Detection'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(SRC))

from b0_freeze import read, set_seed, state_digest
from continuous_targets import ContinuousWeakStore, heatmap
from data import sha256
from local_ablation import extra_metrics
from local_data import build_target, sample_line
from local_focus import cloud, evaluate
from local_graph import length, trace_maps
from local_model import batch_tensors, local_loss, predict_maps
from local_run import dump
from train import protected_hashes
from trace_v2_eval import make_formal_tracer
from trace_v2_verify import evaluate_all_metrics, verify_frozen_integrity

EX = ROOT / 'experiments'
DB = ROOT / 'review_records_v1'
BASE = EX / 'fullmask_reviewed_v1'
VAL_DIR = EX / 'b0_full_reeval_20261224'
V2_WEAK = EX / 'wire_continuous_20261220'
V1_CLEAN = EX / 'wire_clean_20261219'
M2_DIR = EX / 'm2_goldv1_20261025_v3'
OUT = EX / 'dred_frontend_v1_seed0_20261224'
VGG16_IMAGENET = Path(r'D:\实验室\项目\线路舞动\输电线舞动部署代码\UNet\artifacts\models\pretrained\vgg16-397923af.pth')
ARMS = ('C0_vgg512_base', 'C1_ada_skel', 'C2_dred_full')


def csv_rows(p):
    with Path(p).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(p, table):
    with Path(p).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


# ==============================================================================
# 1. Model Architectures: VggUnetDetector (C0/C1) & DREDVggUnetDetector (C2)
# ==============================================================================

def gn_conv(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
    )


class VggUnetDetector(nn.Module):
    """VGG16-UNet full-resolution (1/1, 64ch) frontend + 13-ch multi-task local head."""
    def __init__(self, pretrained=True):
        super().__init__()
        v = vgg16(weights=None)
        if pretrained:
            assert VGG16_IMAGENET.exists(), f'Missing ImageNet VGG16 weights: {VGG16_IMAGENET}'
            v.load_state_dict(torch.load(str(VGG16_IMAGENET), map_location='cpu', weights_only=True))
        fe = v.features
        self.backbone = nn.ModuleDict({
            's1': fe[:4],     # 1/1, 64ch
            's2': fe[4:9],    # 1/2, 128ch
            's3': fe[9:16],   # 1/4, 256ch
            's4': fe[16:23],  # 1/8, 512ch
            's5': fe[23:30],  # 1/16, 512ch
        })
        self.u4 = nn.Sequential(gn_conv(1024, 256), gn_conv(256, 256))
        self.u3 = nn.Sequential(gn_conv(512, 128), gn_conv(128, 128))
        self.u2 = nn.Sequential(gn_conv(256, 64), gn_conv(64, 64))
        self.u1 = nn.Sequential(gn_conv(128, 64), gn_conv(64, 64))
        self.head = nn.Conv2d(64, 13, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = -2.0
            self.head.bias[1] = 1.0

    def forward(self, rgb):
        f1 = self.backbone['s1'](rgb)
        f2 = self.backbone['s2'](f1)
        f3 = self.backbone['s3'](f2)
        f4 = self.backbone['s4'](f3)
        f5 = self.backbone['s5'](f4)
        z4 = self.u4(torch.cat([f4, F.interpolate(f5, size=f4.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z3 = self.u3(torch.cat([f3, F.interpolate(z4, size=f3.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z2 = self.u2(torch.cat([f2, F.interpolate(z3, size=f2.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z1 = self.u1(torch.cat([f1, F.interpolate(z2, size=f1.shape[-2:], mode='bilinear', align_corners=False)], 1))
        out = self.head(z1)
        return {'heat': out[:, :1], 'direction': out[:, 1:3], 'offset': out[:, 3:5], 'embedding': out[:, 5:]}


class BilateralRidgeExtractor(nn.Module):
    """Differential-geometric second-order bilateral ridge prominence vs first-order monotonic step edges.
    Across 4 orientations (0, 90, +45, -45 deg) and 3 radii r in {1, 2, 3} px, computes dark & bright
    bilateral prominence ReLU(min(I_+ - I, I_- - I)) and ReLU(min(I - I_+, I - I_-)).
    Strictly 0 on any monotonic step edge (e.g. building facade window frame), >0 on thin sub-conductors.
    """
    def __init__(self, out_ch=16):
        super().__init__()
        self.radii = (1, 2, 3)
        self.dirs = ((1, 0), (0, 1), (1, 1), (1, -1))
        in_ch = len(self.radii) * len(self.dirs) * 2  # 24 channels
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.GroupNorm(4, out_ch),
            nn.SiLU(inplace=True),
        )

    def raw_responses(self, rgb):
        # Denormalize ImageNet RGB slightly or use linear luminance combination directly (affine scale invariant up to std)
        lum = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        _, _, h, w = lum.shape
        feats = []
        for r in self.radii:
            pad = F.pad(lum, (r, r, r, r), mode='replicate')
            for dx0, dy0 in self.dirs:
                dx, dy = dx0 * r, dy0 * r
                p_plus = pad[:, :, r + dy:r + dy + h, r + dx:r + dx + w]
                p_minus = pad[:, :, r - dy:r - dy + h, r - dx:r - dx + w]
                dark_ridge = F.relu(torch.minimum(p_plus - lum, p_minus - lum))
                bright_ridge = F.relu(torch.minimum(lum - p_plus, lum - p_minus))
                feats.extend((dark_ridge, bright_ridge))
        return torch.cat(feats, dim=1)

    def forward(self, rgb):
        return self.proj(self.raw_responses(rgb))


class OrientedStripBlock(nn.Module):
    """4-orientation (0, 90, +45, -45 deg) anisotropic depthwise strip context residual block."""
    def __init__(self, channels=64, mid=32):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.GroupNorm(4, mid),
            nn.SiLU(inplace=True),
        )
        self.h_strip = nn.Conv2d(mid, mid, kernel_size=(1, 11), padding=(0, 5), groups=mid, bias=False)
        self.v_strip = nn.Conv2d(mid, mid, kernel_size=(11, 1), padding=(5, 0), groups=mid, bias=False)
        self.d1_weight = nn.Parameter(torch.empty(mid, 1, 9, 9))
        self.d2_weight = nn.Parameter(torch.empty(mid, 1, 9, 9))
        nn.init.kaiming_normal_(self.d1_weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.d2_weight, mode='fan_out', nonlinearity='relu')

        m1 = torch.eye(9, dtype=torch.float32)[None, None]
        m2 = torch.fliplr(torch.eye(9, dtype=torch.float32))[None, None]
        self.register_buffer('mask_d1', m1)
        self.register_buffer('mask_d2', m2)

        self.fuse = nn.Sequential(
            nn.Conv2d(mid * 4, channels, 1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
        )
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.10))

    def forward(self, x):
        u = self.reduce(x)
        fh = self.h_strip(u)
        fv = self.v_strip(u)
        fd1 = F.conv2d(u, self.d1_weight * self.mask_d1, padding=4, groups=u.shape[1])
        fd2 = F.conv2d(u, self.d2_weight * self.mask_d2, padding=4, groups=u.shape[1])
        out = self.fuse(torch.cat([fh, fv, fd1, fd2], dim=1))
        return x + self.gamma * out


class DREDVggUnetDetector(nn.Module):
    """DRED-Net (Innovation I-1): VGG16-UNet + Bilateral Ridge-Edge Decoupled Gating + 4-Orientation Strip Block."""
    def __init__(self, pretrained=True):
        super().__init__()
        v = vgg16(weights=None)
        if pretrained:
            assert VGG16_IMAGENET.exists(), f'Missing ImageNet VGG16 weights: {VGG16_IMAGENET}'
            v.load_state_dict(torch.load(str(VGG16_IMAGENET), map_location='cpu', weights_only=True))
        fe = v.features
        self.backbone = nn.ModuleDict({
            's1': fe[:4],     # 1/1, 64ch
            's2': fe[4:9],    # 1/2, 128ch
            's3': fe[9:16],   # 1/4, 256ch
            's4': fe[16:23],  # 1/8, 512ch
            's5': fe[23:30],  # 1/16, 512ch
        })
        self.u4 = nn.Sequential(gn_conv(1024, 256), gn_conv(256, 256))
        self.u3 = nn.Sequential(gn_conv(512, 128), gn_conv(128, 128))
        self.u2 = nn.Sequential(gn_conv(256, 64), gn_conv(64, 64))

        self.ridge = BilateralRidgeExtractor(out_ch=16)
        self.shallow_gate = nn.Conv2d(64 + 16, 64, 3, padding=1)
        nn.init.normal_(self.shallow_gate.weight, std=0.01)
        nn.init.zeros_(self.shallow_gate.bias)  # 2 * sigmoid(0) = 1.0 identity gate at step 0

        self.u1 = nn.Sequential(gn_conv(64 + 64 + 16, 64), gn_conv(64, 64))
        self.strip = OrientedStripBlock(channels=64, mid=32)
        self.head = nn.Conv2d(64, 13, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = -2.0
            self.head.bias[1] = 1.0

    def forward(self, rgb):
        f1 = self.backbone['s1'](rgb)
        f2 = self.backbone['s2'](f1)
        f3 = self.backbone['s3'](f2)
        f4 = self.backbone['s4'](f3)
        f5 = self.backbone['s5'](f4)
        z4 = self.u4(torch.cat([f4, F.interpolate(f5, size=f4.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z3 = self.u3(torch.cat([f3, F.interpolate(z4, size=f3.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z2 = self.u2(torch.cat([f2, F.interpolate(z3, size=f2.shape[-2:], mode='bilinear', align_corners=False)], 1))

        z2_up = F.interpolate(z2, size=f1.shape[-2:], mode='bilinear', align_corners=False)
        r_feat = self.ridge(rgb)
        gate = 2.0 * torch.sigmoid(self.shallow_gate(torch.cat([z2_up, r_feat], dim=1)))
        z1 = self.u1(torch.cat([f1 * gate, z2_up, r_feat], dim=1))
        z1 = self.strip(z1)
        out = self.head(z1)
        return {'heat': out[:, :1], 'direction': out[:, 1:3], 'offset': out[:, 3:5], 'embedding': out[:, 5:]}


def make_optimizer(model):
    bb = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb}
    other = [p for p in model.parameters() if id(p) not in bb_ids]
    return torch.optim.AdamW([{'params': bb, 'lr': 5e-5}, {'params': other, 'lr': 5e-4}], weight_decay=1e-4)


# ==============================================================================
# 2. Spacing-Adaptive Target & Topology / Convergence Losses
# ==============================================================================

def build_target_v2(doc, adaptive=False):
    """Builds dense targets. When adaptive=False, reproduces build_target(doc) identically + zero skel_ids.
    When adaptive=True, uses inter-instance spacing-adaptive normal sigma in [0.78, 1.25] and 1-px skel_ids.
    """
    h, w = doc['height'], doc['width']
    if not adaptive:
        base = build_target(doc)
        base['skel_ids'] = np.zeros((h, w), np.int16)
        return base

    pts_list = []
    tan_list = []
    labels = []
    occupied = np.zeros((h, w), np.int16)
    collision = np.zeros((h, w), np.uint8)
    skel_map = np.zeros((h, w), np.int16)

    for i, ins in enumerate(doc['instances'], 1):
        for f in ins['fragments']:
            xy, t = sample_line(f['polyline_xy'], spacing=0.5)
            pts_list.append(xy)
            tan_list.append(t)
            labels.extend([i] * len(xy))
            q = np.rint(xy).astype(int)
            q[:, 0] = q[:, 0].clip(0, w - 1)
            q[:, 1] = q[:, 1].clip(0, h - 1)
            existing = occupied[q[:, 1], q[:, 0]]
            collision[q[:, 1], q[:, 0]] |= ((existing != 0) & (existing != i)).astype(np.uint8)
            occupied[q[:, 1], q[:, 0]] = i
            skel_map[q[:, 1], q[:, 0]] = i

    if not pts_list:
        return {
            'heat': np.zeros((h, w), np.float16),
            'direction': np.zeros((2, h, w), np.float16),
            'offset': np.zeros((2, h, w), np.float16),
            'ids': np.zeros((h, w), np.int16),
            'valid': np.ones((h, w), np.uint8),
            'skel_ids': np.zeros((h, w), np.int16),
        }

    points = np.concatenate(pts_list)
    tangents = np.concatenate(tan_list)
    labels_arr = np.asarray(labels, np.int16)

    # Compute nearest distance to ANY OTHER physical instance for each sampled point
    unique_ids = np.unique(labels_arr)
    sigma_pts = np.full(len(points), 1.25, dtype=np.float32)
    if len(unique_ids) > 1:
        for uid in unique_ids:
            own_mask = labels_arr == uid
            other_pts = points[~own_mask]
            d_other, _ = cKDTree(other_pts).query(points[own_mask], workers=1)
            sigma_pts[own_mask] = np.clip(0.28 * d_other, 0.78, 1.25).astype(np.float32)

    yy, xx = np.mgrid[:h, :w]
    grid = np.stack([xx, yy], -1).reshape(-1, 2)
    dist, index = cKDTree(points).query(grid, workers=1)
    offset = (points[index] - grid).reshape(h, w, 2)
    t = tangents[index].reshape(h, w, 2)
    direction = np.stack([t[..., 0] ** 2 - t[..., 1] ** 2, 2 * t[..., 0] * t[..., 1]])
    local_sigma = sigma_pts[index].reshape(h, w)
    heat = np.exp(-0.5 * (dist.reshape(h, w) / local_sigma) ** 2)
    ids = labels_arr[index].reshape(h, w)
    ids[dist.reshape(h, w) > 1.1] = 0
    valid = 1 - cv2.dilate(collision, np.ones((3, 3), np.uint8))
    skel_map[valid == 0] = 0
    return {
        'heat': heat.astype(np.float16),
        'direction': direction.astype(np.float16),
        'offset': np.moveaxis((offset / 4).clip(-1, 1), -1, 0).astype(np.float16),
        'ids': ids,
        'valid': valid,
        'skel_ids': skel_map,
    }


def batch_tensors_v2(patches, device='cuda'):
    rgb, target = batch_tensors(patches, device=device)
    target['skel_ids'] = torch.from_numpy(np.stack([p['skel_ids'] for p in patches])).to(device)
    return rgb, target


def inward_convergence(off):
    """Discrete inward convergence (-div) of 2D offset field off: (B, 2, H, W) -> (B, H-2, W-2)."""
    ox = off[:, 0]
    oy = off[:, 1]
    cx = ox[:, 1:-1, :-2] - ox[:, 1:-1, 2:]
    cy = oy[:, :-2, 1:-1] - oy[:, 2:, 1:-1]
    return cx + cy


def dred_manual_loss(output, t, use_skel=False, use_conv=False, skel_weight=0.5, conv_weight=0.25):
    loss, parts = local_loss(output, t)
    if use_skel:
        p = output['heat'].float().sigmoid()[:, 0]
        skel_ids = t['skel_ids'].long()
        v_bool = t['valid'].bool()
        skel_l = p.sum() * 0.0
        n_inst = 0
        for bi in range(p.shape[0]):
            sb = skel_ids[bi]
            active = (sb > 0) & v_bool[bi]
            for lb in sb[active].unique():
                m_mask = active & (sb == lb)
                cnt = m_mask.sum()
                if cnt < 2:
                    continue
                rec = (p[bi][m_mask].sum() + 1.0) / (cnt.float() + 1.0)
                skel_l = skel_l + (1.0 - rec)
                n_inst += 1
        if n_inst > 0:
            skel_l = skel_l / n_inst
        loss = loss + skel_weight * skel_l
        parts['skel_recall_loss'] = float(skel_l.detach())
    if use_conv:
        pred_c = inward_convergence(output['offset'].float())
        gt_c = inward_convergence(t['offset'].float())
        v = t['valid'].float()
        v_int = v[:, 1:-1, :-2] * v[:, 1:-1, 2:] * v[:, :-2, 1:-1] * v[:, 2:, 1:-1]
        h_int = t['heat'].float()[:, 1:-1, 1:-1]
        cl = (F.smooth_l1_loss(pred_c, gt_c, reduction='none', beta=0.05) * (1.0 + 6.0 * h_int) * v_int).sum() / v_int.sum().clamp_min(1.0)
        loss = loss + conv_weight * cl
        parts['conv_loss'] = float(cl.detach())
    parts['loss'] = float(loss.detach())
    return loss, parts


def weak_loss(output, t, weights):
    logits = output['heat'].float()
    h = t['heat'].float()[:, None]
    v = t['valid'].float()[:, None]
    p = logits.sigmoid()
    bce = (F.binary_cross_entropy_with_logits(logits, h, reduction='none') * (1 + 15 * h) * v).sum((1, 2, 3)) / v.sum((1, 2, 3)).clamp_min(1)
    dice = 1 - (2 * (p * h * v).sum((1, 2, 3)) + 1) / ((p * v).sum((1, 2, 3)) + (h * v).sum((1, 2, 3)) + 1)
    return ((bce + dice) * logits.new_tensor(weights)).mean()


# ==============================================================================
# 3. Frozen Confirmed Data Stores & Paired 512x512 Crop Planner
# ==============================================================================

def load_confirmed_splits():
    db = sqlite3.connect((DB / 'reviews.sqlite3').as_uri() + '?mode=ro', uri=True)
    db.execute('BEGIN')
    rec = {k: json.loads(b) for k, b in db.execute('select k,body from journal order by rowid')}
    ed = {k: json.loads(b) for k, b in db.execute('select k,body from edits order by rowid')}
    db.close()

    train_ids = sorted((M2_DIR / 'train.txt').read_text(encoding='utf-8-sig').split())
    assert len(train_ids) == 64
    train_meta = {}
    train_docs = []
    for i in train_ids:
        key = 'fine-' + i
        a = rec.get(key, {})
        b = ed.get(key, {})
        orig = M2_DIR / 'labels_train_val' / f'{i}.json'
        p = DB / b['file'] if b else orig
        assert a.get('status') == '通过' and a.get('labelVersion') == b.get('id'), f'Unconfirmed train label: {i}'
        assert a.get('sha') == sha256(orig)
        d = read(p)
        assert d['image_id'] == i and d['split'] == 'train' and not d.get('unknown_or_ignored_regions')
        train_meta[i] = dict(image=i, split='train', path=str(p.relative_to(ROOT)), sha=sha256(p),
                             revision=b.get('id', 'original'), status=a['status'], confirmed=a['updated'])
        train_docs.append(d)

    val_manifest = csv_rows(VAL_DIR / 'manifest.csv')
    assert len(val_manifest) == 22
    val_docs = []
    for r in val_manifest:
        i = r['image']
        p = VAL_DIR / 'new' / f'{i}.json'
        assert r['status'] == '通过' and sha256(p) == r['new_sha']
        d = read(p)
        assert d['image_id'] == i and d['split'] == 'val'
        val_docs.append(d)

    pool = read(BASE / 'manifest.json')['pool']
    assert len(pool) == 1492
    val_set = {d['image_id'] for d in val_docs}
    assert set(train_ids) <= {r['image_id'] for r in pool} and not ({r['image_id'] for r in pool} & val_set)
    return train_meta, train_docs, val_manifest, val_docs, pool


def prepare_updated_weak_targets(train_meta, dest_root):
    import wire_conflict
    import wire_v2
    delta = dest_root / 'updated_targets'
    before = {r['image']: r for r in csv_rows(V1_CLEAN / 'fine86.csv') if r['split'] == 'train'}
    v1 = {x['image']: x for x in csv_rows(V1_CLEAN / 'clean_train/release.csv')}
    changed = [i for i in sorted(train_meta) if train_meta[i]['sha'] != before[i]['sha']]
    if not changed:
        return changed
    if (delta / 'supervision.csv').exists():
        return changed
    for sub in ('weak_targets', 'centerlines', 'ignore_shared'):
        (delta / sub).mkdir(parents=True, exist_ok=True)
    wire_v2.dest = wire_conflict.dest = delta
    sup = []
    shared = []
    for i in changed:
        f = train_meta[i]
        r = v1[i]
        result, _, _ = wire_v2.process(r, f, True)
        doc = read(delta / 'centerlines' / f'{i}.json')
        paths = [np.array(a['xy'], float) for a in doc['paths']]
        heat = heatmap(paths, doc['height'], doc['width'])
        valid = np.load(BASE / 'weak_targets' / f'{i}_valid.npy')
        file = delta / 'weak_targets' / f'{i}.npz'
        np.savez_compressed(file, heat=heat, valid=valid)
        x = next(a for a in csv_rows(V2_WEAK / 'supervision.csv') if a['image'] == i)
        x.update(target_sha=sha256(file), vector_sha=result['vector_sha'],
                 max_heat=float(heat.max()), positive_pixels=int((heat > 0.8).sum()))
        sup.append(x)
        if result['reference']:
            _, b = wire_conflict.screen(r, f)
            shared.append(dict(image=i, ignore_sha=b['ignore_sha']))
        else:
            shared.append(dict(image=i, ignore_sha=''))
    write_csv(delta / 'supervision.csv', sup)
    write_csv(delta / 'shared_summary.csv', shared)
    return changed


class AdaptiveManualStore:
    def __init__(self, docs_train, docs_val, cache_dir, adaptive=False):
        self.adaptive = adaptive
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.mem = {}

    def get(self, doc):
        key = (doc['image_id'], self.adaptive)
        if key not in self.mem:
            tag = 'ada1' if self.adaptive else 'std0'
            fp = hashlib.sha256((tag + json.dumps(doc, sort_keys=True)).encode()).hexdigest()[:16]
            path = self.cache / f"{doc['image_id']}_{tag}_{fp}.npz"
            if path.exists():
                with np.load(path) as z:
                    t = {k: z[k] for k in z.files}
            else:
                t = build_target_v2(doc, adaptive=self.adaptive)
                np.savez_compressed(path, **t)
            t['rgb'] = np.array(Image.open(doc['image_path']).convert('RGB'))
            self.mem[key] = t
        return self.mem[key]


class B3WeakPoolAccess:
    def __init__(self, pool, changed_ids, updated_dir):
        self.by_id = {r['image_id']: r for r in pool}
        self.changed = set(changed_ids)
        self.main_reader = ContinuousWeakStore(V2_WEAK, ignore_shared=True)
        self.delta_reader = ContinuousWeakStore(updated_dir, ignore_shared=True) if changed_ids else None
        self.mem = OrderedDict()

    def get(self, image_id):
        if image_id in self.mem:
            self.mem.move_to_end(image_id)
            return self.mem[image_id]
        row = self.by_id[image_id]
        t = (self.delta_reader if image_id in self.changed else self.main_reader).get(row)
        self.mem[image_id] = t
        if len(self.mem) > 64:
            self.mem.popitem(last=False)
        return t


def crop_patch_512(t, x, y, size=512, is_weak=False):
    out = {}
    for key, value in t.items():
        if key == 'rgb':
            canvas = np.zeros((size, size, 3), np.uint8)
            s = value[y:y + size, x:x + size]
            canvas[:s.shape[0], :s.shape[1]] = s
            out[key] = canvas
        else:
            shape = (*value.shape[:-2], size, size)
            canvas = np.zeros(shape, value.dtype)
            s = value[..., y:y + size, x:x + size]
            canvas[..., :s.shape[-2], :s.shape[-1]] = s
            out[key] = canvas
    if is_weak:
        out['direction'] = np.zeros((2, size, size), np.float16)
        out['offset'] = np.zeros((2, size, size), np.float16)
        out['ids'] = np.zeros((size, size), np.int16)
        out['skel_ids'] = np.zeros((size, size), np.int16)
    return out


def generate_frozen_512_plans(pool, train_docs, weak_access, std_manual_store, seed=0, size=512):
    """Pre-computes deterministic 512x512 crop coordinates shared identically across C0, C1, C2."""
    rng_pre = np.random.default_rng(seed)
    pretrain_plan = []
    for ep in range(1, 6):
        seq = [pool[k] for k in rng_pre.permutation(len(pool))]
        ep_specs = []
        for r in seq:
            t = weak_access.get(r['image_id'])
            h, w = t['heat'].shape
            pos = (t['heat'] > 0.8) & (t['valid'] > 0)
            ys, xs = np.where(pos)
            if len(xs) and rng_pre.random() < 0.75:
                k = int(rng_pre.integers(len(xs)))
                x = int(np.clip(xs[k] - size // 2 + rng_pre.integers(-size // 4, size // 4 + 1), 0, max(0, w - size)))
                y = int(np.clip(ys[k] - size // 2 + rng_pre.integers(-size // 4, size // 4 + 1), 0, max(0, h - size)))
            else:
                x = int(rng_pre.integers(max(1, w - size + 1)))
                y = int(rng_pre.integers(max(1, h - size + 1)))
            wt = 0.5 if (r['mask_conflict'] and not r.get('reviewed')) else 1.0
            ep_specs.append({'image_id': r['image_id'], 'crop': [x, y, min(size, w - x), min(size, h - y)], 'weight': wt})
        pretrain_plan.append(ep_specs)

    fine_plan = []
    for phase in (1, 2):
        rng_m = np.random.default_rng(seed + 100 * phase)
        rng_w = np.random.default_rng(seed + 1000 + 100 * phase)
        weak_order = []
        weak_ptr = 0
        phase_epochs = []
        for ep in range(1, 101):
            seq_m = [train_docs[k] for k in rng_m.permutation(len(train_docs))]
            ep_steps = []
            for j in range(0, 64, 8):
                sub_m = seq_m[j:j + 8]
                if weak_ptr + 4 > len(weak_order):
                    weak_order = [pool[k] for k in rng_w.permutation(len(pool))]
                    weak_ptr = 0
                sub_w = weak_order[weak_ptr:weak_ptr + 4]
                weak_ptr += 4

                m_specs = []
                for d in sub_m:
                    t = std_manual_store.get(d)
                    h, w = t['heat'].shape
                    if d['instances'] and rng_m.random() < 0.75:
                        ys, xs = np.nonzero(t['ids'])
                        if len(xs):
                            idx = int(rng_m.integers(len(xs)))
                            cx, cy = int(xs[idx]), int(ys[idx])
                            x = int(np.clip(cx - size // 2 + rng_m.integers(-size // 4, size // 4 + 1), 0, max(0, w - size)))
                            y = int(np.clip(cy - size // 2 + rng_m.integers(-size // 4, size // 4 + 1), 0, max(0, h - size)))
                        else:
                            x = y = 0
                    else:
                        x = int(rng_m.integers(max(1, w - size + 1)))
                        y = int(rng_m.integers(max(1, h - size + 1)))
                    m_specs.append({'image_id': d['image_id'], 'crop': [x, y, min(size, w - x), min(size, h - y)]})

                w_specs = []
                for r in sub_w:
                    t = weak_access.get(r['image_id'])
                    h, w = t['heat'].shape
                    pos = (t['heat'] > 0.8) & (t['valid'] > 0)
                    ys, xs = np.where(pos)
                    if len(xs) and rng_w.random() < 0.75:
                        idx = int(rng_w.integers(len(xs)))
                        x = int(np.clip(xs[idx] - size // 2 + rng_w.integers(-size // 4, size // 4 + 1), 0, max(0, w - size)))
                        y = int(np.clip(ys[idx] - size // 2 + rng_w.integers(-size // 4, size // 4 + 1), 0, max(0, h - size)))
                    else:
                        x = int(rng_w.integers(max(1, w - size + 1)))
                        y = int(rng_w.integers(max(1, h - size + 1)))
                    wt = 0.5 if (r['mask_conflict'] and not r.get('reviewed')) else 1.0
                    w_specs.append({'image_id': r['image_id'], 'crop': [x, y, min(size, w - x), min(size, h - y)], 'weight': wt})

                ep_steps.append({'manual': m_specs, 'weak': w_specs})
            phase_epochs.append(ep_steps)
        fine_plan.append(phase_epochs)
    return {'pretrain': pretrain_plan, 'fine': fine_plan}


# ==============================================================================
# 4. Deterministic Probe & Training Runner
# ==============================================================================

def run_probe():
    """10-second deterministic CUDA forward/backward/AMP & math sanity check."""
    print('=== Running DRED-Net Deterministic CUDA & Differential Geometry Probe ===', flush=True)
    set_seed(0)
    assert torch.cuda.is_available(), 'CUDA unavailable'
    verify_frozen_integrity()

    # 1. Verify mathematical zero response of BilateralRidgeExtractor on a pure monotonic step edge
    extractor = BilateralRidgeExtractor(out_ch=16).cuda().eval()
    step_img = torch.zeros((1, 3, 64, 64), device='cuda')
    step_img[:, :, :, 32:] = 2.0  # sharp vertical step edge
    ramp_img = torch.linspace(0, 2.0, 64, device='cuda')[None, None, None, :].expand(1, 3, 64, 64)
    wire_dark = torch.full((1, 3, 64, 64), 2.0, device='cuda')
    wire_dark[:, :, :, 31:33] = -1.0  # 2-px dark wire
    wire_bright = torch.full((1, 3, 64, 64), -1.0, device='cuda')
    wire_bright[:, :, 25, :] = 1.5  # 1-px bright horizontal wire

    with torch.no_grad():
        r_step = float(extractor.raw_responses(step_img).max())
        r_ramp = float(extractor.raw_responses(ramp_img).max())
        r_dark = float(extractor.raw_responses(wire_dark).max())
        r_bright = float(extractor.raw_responses(wire_bright).max())
    print(f'BilateralRidge raw max -> step_edge={r_step:.6f}, linear_ramp={r_ramp:.6f}, dark_2px_wire={r_dark:.4f}, bright_1px_wire={r_bright:.4f}', flush=True)
    assert r_step == 0.0 and r_ramp == 0.0 and r_dark > 2.5 and r_bright > 2.0

    # 2. Verify build_target_v2(adaptive=False) matches build_target(doc) bit-for-bit, and adaptive=True sharpens close pairs
    _, train_docs, _, val_docs, _ = load_confirmed_splits()
    sample_doc = next(d for d in train_docs if len(d['instances']) >= 5)
    t_orig = build_target(sample_doc)
    t_std = build_target_v2(sample_doc, adaptive=False)
    for k in ('heat', 'direction', 'offset', 'ids', 'valid'):
        assert np.array_equal(t_orig[k], t_std[k]), f'Mismatch on {k}'
    t_ada = build_target_v2(sample_doc, adaptive=True)
    skel_cnt = int((t_ada['skel_ids'] > 0).sum())
    print(f"Target check on {sample_doc['image_id']}: std==orig EXACT, adaptive skel_pixels={skel_cnt}, "
          f"mean_heat_diff={float(np.abs(t_std['heat'].astype(float)-t_ada['heat'].astype(float)).mean()):.5f}", flush=True)
    assert skel_cnt > 100

    # 3. Deterministic CUDA forward + backward + AMP probe on 512x512 batch=4 for both VggUnetDetector & DREDVggUnetDetector
    t_std['rgb'] = np.array(Image.open(sample_doc['image_path']).convert('RGB'))
    t_ada['rgb'] = t_std['rgb']
    patches = [crop_patch_512(t_ada, 0, 0, size=512, is_weak=False) for _ in range(4)]
    x, tgt = batch_tensors_v2(patches)

    for name, cls, use_sk, use_cv in [
        ('VggUnetDetector', VggUnetDetector, True, False),
        ('DREDVggUnetDetector', DREDVggUnetDetector, True, True),
    ]:
        set_seed(0)
        m_net = cls(pretrained=True).cuda()
        n_params = sum(p.numel() for p in m_net.parameters())
        opt = make_optimizer(m_net)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            out = m_net(x)
            loss, parts = dred_manual_loss(out, tgt, use_skel=use_sk, use_conv=use_cv)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(m_net.parameters(), 1.0))
        scaler.step(opt)
        scaler.update()
        vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f'[PROBE OK] {name:20s} | params={n_params/1e6:.3f}M | loss={parts["loss"]:.4f} | grad_norm={gn:.4f} | peak_VRAM={vram_mb:.1f} MB | parts={parts}', flush=True)
        del m_net, opt
        torch.cuda.empty_cache()

    print('=== ALL DETERMINISTIC PROBES PASSED ===', flush=True)


def run_single_arm(arm, plans, train_docs_by_id, val_docs, weak_access, std_store, ada_store, seed=0):
    dest = OUT / arm
    if (dest / 'fine_phase2.pt').exists() and (dest / 'final_summary.json').exists():
        print(f'[{arm}] Already completed, skipping.', flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    if arm == 'C0_vgg512_base':
        model = VggUnetDetector(pretrained=True).cuda()
        m_store = std_store
        use_skel, use_conv = False, False
        reuse_pretrain = None
    elif arm == 'C1_ada_skel':
        model = VggUnetDetector(pretrained=True).cuda()
        m_store = ada_store
        use_skel, use_conv = True, False
        reuse_pretrain = OUT / 'C0_vgg512_base/pretrain.pt'
        assert reuse_pretrain.exists(), 'Run C0_vgg512_base first so C1 reuses exact pretrain.pt'
    elif arm == 'C2_dred_full':
        model = DREDVggUnetDetector(pretrained=True).cuda()
        m_store = ada_store
        use_skel, use_conv = True, True
        reuse_pretrain = None
    else:
        raise ValueError(arm)

    initial_sha = state_digest(model.state_dict())
    t0 = time.time()
    pre_updates = 0
    pre_skips = 0

    if reuse_pretrain is not None:
        w_pre = torch.load(str(reuse_pretrain), map_location='cpu', weights_only=True)
        model.load_state_dict(w_pre)
        shutil.copyfile(reuse_pretrain, dest / 'pretrain.pt')
        c0_info = read(OUT / 'C0_vgg512_base/train_summary.json')
        pre_updates = c0_info['pretrain_updates']
        pre_skips = c0_info['pretrain_skips']
        pre_sec = 0.0
        print(f'[{arm}] Reused exact C0 pretrain.pt ({state_digest(w_pre)[:16]}...)', flush=True)
    else:
        opt = make_optimizer(model)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        with (dest / 'phase0.jsonl').open('w', encoding='utf-8') as log:
            for ep, specs in enumerate(plans['pretrain'], 1):
                factor = min(1, ep) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (ep - 1) / 4)))
                for g, lr in zip(opt.param_groups, [5e-5, 5e-4]):
                    g['lr'] = lr * factor
                ep_stats = []
                for j in range(0, len(specs), 8):
                    chunk = specs[j:j + 8]
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    total_w = len(chunk)
                    c_loss = 0.0
                    for m0 in range(0, len(chunk), 4):
                        sub = chunk[m0:m0 + 4]
                        pp = [crop_patch_512(weak_access.get(s['image_id']), s['crop'][0], s['crop'][1], size=512, is_weak=True) for s in sub]
                        ww = [s['weight'] for s in sub]
                        x, t = batch_tensors_v2(pp)
                        with torch.autocast('cuda', dtype=torch.float16):
                            o = model(x)
                            loss = weak_loss(o, t, ww) * (len(sub) / total_w)
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f'{arm} nonfinite pretrain loss')
                        scaler.scale(loss).backward()
                        c_loss += float(loss.detach())
                    scaler.unscale_(opt)
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    old_sc = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    sk = int(scaler.get_scale() < old_sc)
                    pre_skips += sk
                    pre_updates += 1
                    ep_stats.append({'loss': c_loss, 'grad_norm': gn, 'skipped': bool(sk)})
                    if pre_updates % 200 == 0:
                        print(f'[{arm}] PRE ep={ep} step={pre_updates}/935 loss={np.mean([s["loss"] for s in ep_stats[-40:]]):.4f} elapsed={time.time()-t0:.0f}s', flush=True)
                log.write(json.dumps({'epoch': ep, 'steps': ep_stats}) + '\n')
                log.flush()
                print(f'[{arm}] PRE epoch {ep}/5 mean_loss={np.mean([s["loss"] for s in ep_stats]):.4f} skips={pre_skips} elapsed={time.time()-t0:.0f}s', flush=True)
        torch.save(model.state_dict(), dest / 'pretrain.pt')
        pre_sec = time.time() - t0

    # Phase 1 & Phase 2 fine-tuning (2 x 100 epochs = 1600 updates, 8 manual + 4 weak replay per step)
    fine_updates = 0
    fine_skips = 0
    weak_replay_weight = 0.3
    for phase_idx in (0, 1):
        phase_num = phase_idx + 1
        set_seed(seed)
        opt = make_optimizer(model)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        with (dest / f'phase{phase_num}.jsonl').open('w', encoding='utf-8') as log:
            for ep, step_list in enumerate(plans['fine'][phase_idx], 1):
                factor = min(1, ep / 5) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, ep - 5) / 95)))
                for g, lr in zip(opt.param_groups, [5e-5, 5e-4]):
                    g['lr'] = lr * factor
                ep_stats = []
                for step_spec in step_list:
                    m_specs = step_spec['manual']
                    w_specs = step_spec['weak']
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    ml_val = 0.0
                    for m0 in (0, 4):
                        sub_m = m_specs[m0:m0 + 4]
                        ppm = [crop_patch_512(m_store.get(train_docs_by_id[s['image_id']]), s['crop'][0], s['crop'][1], size=512, is_weak=False) for s in sub_m]
                        xm, tm = batch_tensors_v2(ppm)
                        with torch.autocast('cuda', dtype=torch.float16):
                            om = model(xm)
                            lm, _ = dred_manual_loss(om, tm, use_skel=use_skel, use_conv=use_conv)
                            lm = lm * 0.5
                        if not torch.isfinite(lm):
                            raise FloatingPointError(f'{arm} nonfinite manual loss')
                        scaler.scale(lm).backward()
                        ml_val += float(lm.detach())

                    ppw = [crop_patch_512(weak_access.get(s['image_id']), s['crop'][0], s['crop'][1], size=512, is_weak=True) for s in w_specs]
                    ww = [s['weight'] for s in w_specs]
                    xw, tw = batch_tensors_v2(ppw)
                    with torch.autocast('cuda', dtype=torch.float16):
                        ow = model(xw)
                        lw = weak_loss(ow, tw, ww) * weak_replay_weight
                    if not torch.isfinite(lw):
                        raise FloatingPointError(f'{arm} nonfinite weak replay loss')
                    scaler.scale(lw).backward()
                    wl_val = float(lw.detach())

                    scaler.unscale_(opt)
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    old_sc = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    sk = int(scaler.get_scale() < old_sc)
                    fine_skips += sk
                    fine_updates += 1
                    ep_stats.append({'mloss': ml_val, 'wloss': wl_val, 'grad_norm': gn, 'skipped': bool(sk)})
                log.write(json.dumps({'epoch': ep, 'steps': ep_stats}) + '\n')
                log.flush()
                if ep % 25 == 0:
                    print(f'[{arm}] FINE p{phase_num} ep={ep}/100 mloss={np.mean([s["mloss"] for s in ep_stats]):.4f} '
                          f'wloss={np.mean([s["wloss"] for s in ep_stats]):.4f} skips={fine_skips} elapsed={time.time()-t0:.0f}s', flush=True)
        torch.save(model.state_dict(), dest / f'fine_phase{phase_num}.pt')

    assert pre_updates == 935 and fine_updates == 1600
    total_sec = time.time() - t0
    info = dict(
        arm=arm, seed=seed, crop_size=512, lr_schedule='exact_B0_Full_aligned',
        adaptive_target=bool(m_store.adaptive), use_skel_loss=use_skel, use_conv_loss=use_conv,
        reused_c0_pretrain=bool(reuse_pretrain is not None),
        weak_replay_weight=weak_replay_weight,
        initial_state_sha256=initial_sha,
        pretrain_state_sha256=state_digest(torch.load(dest / 'pretrain.pt', map_location='cpu', weights_only=True)),
        final_state_sha256=state_digest(model.state_dict()),
        pretrain_updates=pre_updates, pretrain_skips=pre_skips,
        fine_updates=fine_updates, fine_skips=fine_skips,
        pretrain_seconds=round(pre_sec, 1), total_seconds=round(total_sec, 1),
        plan_sha256=sha256(OUT / 'crops_512_seed0.json'),
    )
    dump(dest / 'train_summary.json', info)

    result = evaluate(model, val_docs, std_store, dest / 'val')
    result['focused'] = extra_metrics(dest / 'val')
    dump(dest / 'final_summary.json', result)
    print(f'[{arm}] COMPLETED in {total_sec:.1f}s | F1@4={100*result["f1_4"]:.2f}% | short4={100*result["short_recall4"]:.2f}% '
          f'| empty={result["empty_false_paths"]}/{result["focused"]["empty_arc_length_px"]:.1f}', flush=True)
    del model
    torch.cuda.empty_cache()


# ==============================================================================
# 5. Unified Offline Evaluation (M0 formal + M2_high_stitch auxiliary + visuals)
# ==============================================================================

def evaluate_and_report():
    from reeval_b0_full import extra, ig, integrity_summary, score_image
    from local_model import LocalDetector

    _, _, val_manifest, val_docs, _ = load_confirmed_splits()
    lr_aligned_dir = EX / 'paired_B123_lr_aligned_seed0_20261224'

    candidates = [
        ('B0-Full', 'res18', BASE / 'seed0/full_mask/fine_phase2.pt'),
    ]
    if (lr_aligned_dir / 'complete.json').exists():
        candidates.extend([
            ('B1_aligned', 'res18', lr_aligned_dir / 'B1/fine_phase2.pt'),
            ('B3_aligned', 'res18', lr_aligned_dir / 'B3/fine_phase2.pt'),
        ])
    for arm in ARMS:
        arch = 'dred' if arm == 'C2_dred_full' else 'vgg'
        wpath = OUT / arm / 'fine_phase2.pt'
        if wpath.exists():
            candidates.append((arm, arch, wpath))

    m2_tracer = make_formal_tracer('M2_high_stitch')
    summary_rows = []
    short_rows = []
    preds_m0 = {}
    heats_map = {}

    for label, arch, wpath in candidates:
        if arch == 'res18':
            model = LocalDetector(False)
        elif arch == 'vgg':
            model = VggUnetDetector(False)
        elif arch == 'dred':
            model = DREDVggUnetDetector(False)
        else:
            raise ValueError(arch)
        model.load_state_dict(torch.load(str(wpath), map_location='cpu', weights_only=True))
        model.cuda().eval()

        maps_by_id = {}
        for d in val_docs:
            rgb = np.array(Image.open(d['image_path']).convert('RGB'))
            maps_by_id[d['image_id']] = predict_maps(model, rgb)
        heats_map[label] = {k: v['heat'][0] for k, v in maps_by_id.items()}

        for decode_name, tracer_fn in [('M0_formal', trace_maps), ('M2_high_stitch', m2_tracer)]:
            data = []
            arc = 0.0
            regions = {}
            ig.fragments = []
            ig.images = []
            ig.endpoints = []
            ig.branches = []
            cur_preds = {}
            for d in val_docs:
                iid = d['image_id']
                ps, _ = tracer_fn(maps_by_id[iid])
                cur_preds[iid] = ps
                row, reg = score_image(d, ps)
                data.append(row)
                regions.update(reg)
                if not d['instances']:
                    arc += sum(length(np.asarray(p)) for p in ps)
                elif '032001' not in iid:
                    with patch.object(ig, 'pred', return_value=ps):
                        ig.evaluate(d, 0)
                if decode_name == 'M0_formal':
                    for f in row['fragments']:
                        if f['length_px'] < 120:
                            ins = d['instances'][f['instance']]
                            short_rows.append(dict(
                                arm=label, image=iid, id=ins['instance_id'], **f,
                                recall4=round(100 * f['covered4'] / f['points'], 2),
                            ))
            if decode_name == 'M0_formal':
                preds_m0[label] = cur_preds

            a = dict(**extra(data), empty_arc_length_px=arc, **regions)
            b = integrity_summary(0)
            sub_no1854 = extra([r for r in data if not r['image_id'].startswith('1854_')])

            # Specific scene diagnostics: 1854 splits/complete, 063014 building & ID 6, 020214 ID 15/16, 031501, snow_14/15
            im_1854 = next(x for x in ig.images if x['image'].startswith('1854_'))
            fr_1854 = [x for x in ig.fragments if x['image'].startswith('1854_')]
            split_1854 = sum(x['multi'] >= 2 for x in fr_1854)

            d0630 = next(r for r in data if '063014' in r['image_id'])
            doc0630 = next(d for d in val_docs if '063014' in d['image_id'])
            id6_cov = next((f['covered4'] for f in d0630['fragments'] if doc0630['instances'][f['instance']]['instance_id'] == '6'), -1)

            d0202 = next(r for r in data if '020214' in r['image_id'])
            doc0202 = next(d for d in val_docs if '020214' in d['image_id'])
            id15_cov = next((f['covered4'] for f in d0202['fragments'] if doc0202['instances'][f['instance']]['instance_id'] == '15'), -1)
            id16_cov = next((f['covered4'] for f in d0202['fragments'] if doc0202['instances'][f['instance']]['instance_id'] == '16'), -1)

            d0315 = next(r for r in data if '031501' in r['image_id'])
            rec0315 = d0315['gt_covered4'] / max(1, d0315['gt_points'])

            s14_arc = sum(length(np.asarray(p)) for p in cur_preds['snow_14_2_1'])
            s15_arc = sum(length(np.asarray(p)) for p in cur_preds['snow_15_2_1'])

            rec_row = dict(
                arm=label,
                decoder=decode_name,
                f1_2px=round(100 * a['f1_2'], 2),
                prec4=round(100 * a['precision4'], 2),
                rec4=round(100 * a['recall4'], 2),
                f1_4px=round(100 * a['f1_4'], 2),
                short_rec4=round(100 * a['short_recall4'], 2),
                short_no1854_rec4=round(100 * sub_no1854['short_recall4'], 2),
                short_near_miss=a['short_near_total_misses'],
                short_maj_miss=a['short_majority_misses'],
                complete_218=b['complete'],
                complete_pct=round(100 * b['complete_rate'], 2),
                whole_223=b['whole'],
                multi_splits=b['multi'],
                internal_gaps=b['gap'],
                dup_frags=b['dup'],
                pseudo_branches=b['branches'],
                ep_hit_446=b['hit'],
                ep_hit_pct=round(100 * b['end_rate'], 2),
                ep_med_px=round(float(b['median']), 2),
                ep_p90_px=round(float(b['p90']), 2),
                empty_paths=a['empty_false_paths'],
                empty_arc_px=round(float(arc), 1),
                snow14_arc=round(float(s14_arc), 1),
                snow15_arc=round(float(s15_arc), 1),
                bldg_063014_rec4=round(100 * regions['building_hit'] / max(1, regions['building_n']), 2),
                id6_063014_pts=id6_cov,
                id15_020214_pts=id15_cov,
                id16_020214_pts=id16_cov,
                img1854_comp=im_1854['complete'],
                img1854_splits=split_1854,
                night_031501_rec4=round(100 * rec0315, 2),
            )
            summary_rows.append(rec_row)
            print(f"[{label:15s} | {decode_name:14s}] F1@4={rec_row['f1_4px']:.2f}% | short4={rec_row['short_rec4']:.2f}% "
                  f"(no1854={rec_row['short_no1854_rec4']:.2f}%) | comp={rec_row['complete_218']}/218 | splits={rec_row['multi_splits']} "
                  f"(1854:{rec_row['img1854_splits']}) | gaps={rec_row['internal_gaps']} | ep={rec_row['ep_hit_446']}/446 ({rec_row['ep_med_px']}px) "
                  f"| 063014_bldg={rec_row['bldg_063014_rec4']:.2f}% | empty={rec_row['empty_paths']}/{rec_row['empty_arc_px']:.1f}", flush=True)

        del model
        torch.cuda.empty_cache()

    comp_dir = OUT / 'comparison'
    comp_dir.mkdir(exist_ok=True)
    write_csv(comp_dir / 'summary_all.csv', summary_rows)
    write_csv(comp_dir / 'short_fragments_detail.csv', short_rows)
    clean_rows = [{k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v)
                   for k, v in r.items()} for r in summary_rows]
    dump(comp_dir / 'summary_all.json', clean_rows)

    # Render visual comparisons across B0-Full / C0 / C1 / C2 if all 3 C-arms exist
    vis_arms = [k for k in ('B0-Full', 'C0_vgg512_base', 'C1_ada_skel', 'C2_dred_full') if k in preds_m0]
    if len(vis_arms) >= 2:
        font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
        vis_dir = comp_dir / 'visual_compare'
        vis_dir.mkdir(exist_ok=True)
        for img_id, title in [
            ('20240519_063014_2_0_2_1', '063014 白天高层建筑与短线 ID 6'),
            ('1854_', '1854 复杂密集多分裂塔线（33实例）'),
            ('20240520_020214_2_0_2_1', '020214 密集平行短线（ID 15/16/22）'),
            ('20240518_183215_2_0_2_1', '183215 带间隔棒双分裂导线'),
            ('20240520_031501_2_0_2_1', '031501 夜间低照度细线'),
        ]:
            matches = [d for d in val_docs if img_id in d['image_id'] or d['image_id'] in img_id]
            if not matches:
                continue
            d = matches[0]
            real_id = d['image_id']
            rgb = np.asarray(Image.open(d['image_path']).convert('RGB'))
            gts = [sample_line(f['polyline_xy'], 1)[0] for ins in d['instances'] for f in ins['fragments']]
            ncols = len(vis_arms)
            fig, axes = plt.subplots(2, ncols, figsize=(5.2 * ncols, 9.2), facecolor='#101c2d')
            fig.suptitle(f'{title}  |  确认版验证集 M0 正式解码对照', fontproperties=font, color='white', fontsize=14, y=0.98)
            for ci, aname in enumerate(vis_arms):
                ax_t = axes[0, ci]
                ax_t.imshow(rgb)
                for g in gts:
                    ax_t.plot(g[:, 0], g[:, 1], color='#ffdc32', lw=1.05, ls='--', alpha=0.82)
                for p in preds_m0[aname][real_id]:
                    arr = np.asarray(p)
                    ax_t.plot(arr[:, 0], arr[:, 1], color='#00e5ff', lw=1.25, alpha=0.95)
                ax_t.set_title(f'{aname}（黄=标注 / 青=预测）', fontproperties=font, color='#dbe7ff', fontsize=10.5)
                ax_t.axis('off')

                ax_b = axes[1, ci]
                ax_b.imshow(heats_map[aname][real_id], cmap='inferno', vmin=0, vmax=1)
                ax_b.set_title(f'{aname} 中心线热图', fontproperties=font, color='#dbe7ff', fontsize=10.5)
                ax_b.axis('off')
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            fig.savefig(vis_dir / f'{real_id}_dred_ablation.png', dpi=135)
            plt.close(fig)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()

    if args.probe:
        run_probe()
        return
    if args.eval_only:
        evaluate_and_report()
        return
    if not args.run:
        return

    verify_frozen_integrity()
    prot_before = protected_hashes()
    train_meta, train_docs, val_manifest, val_docs, pool = load_confirmed_splits()

    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / 'train').exists():
        (OUT / 'train').mkdir()
        for i, m_info in train_meta.items():
            dst = OUT / 'train' / f'{i}.json'
            shutil.copyfile(ROOT / m_info['path'], dst)
            assert sha256(dst) == m_info['sha']
        write_csv(OUT / 'train.csv', list(train_meta.values()))
    if not (OUT / 'source').exists():
        (OUT / 'source').mkdir()
        for p in [*SRC.glob('*.py'), *TOOLS.glob('wire_*.py')]:
            shutil.copyfile(p, OUT / 'source' / p.name)
        if (OUT / '实验方案.md').exists():
            shutil.copyfile(OUT / '实验方案.md', OUT / 'source' / '实验方案.md')

    changed = prepare_updated_weak_targets(train_meta, OUT)
    weak_access = B3WeakPoolAccess(pool, changed, OUT / 'updated_targets')
    std_store = AdaptiveManualStore(train_docs, val_docs, OUT / 'manual_cache', adaptive=False)
    ada_store = AdaptiveManualStore(train_docs, val_docs, OUT / 'manual_cache', adaptive=True)

    crops_file = OUT / 'crops_512_seed0.json'
    if crops_file.exists():
        plans = read(crops_file)
    else:
        print('Generating frozen 512x512 paired crop plans...', flush=True)
        plans = generate_frozen_512_plans(pool, train_docs, weak_access, std_store, seed=0, size=512)
        dump(crops_file, plans)

    dump(OUT / 'plan.json', dict(
        arms=list(ARMS), seed=0, crop_size=512, lr_schedule='exact_B0_Full_aligned',
        refreshed_train_ids=changed,
        val_manifest_sha256=sha256(VAL_DIR / 'manifest.csv'),
        pool_manifest_sha256=sha256(BASE / 'manifest.json'),
        v2_weak_sha256=sha256(V2_WEAK / 'supervision.csv'),
        crops_512_sha256=sha256(crops_file),
        vgg16_imagenet_sha256=sha256(VGG16_IMAGENET),
    ))

    train_docs_by_id = {d['image_id']: d for d in train_docs}
    for arm in args.arms:
        run_single_arm(arm, plans, train_docs_by_id, val_docs, weak_access, std_store, ada_store, seed=0)

    evaluate_and_report()

    prot_after = protected_hashes()
    assert prot_before == prot_after
    verify_frozen_integrity()
    dump(OUT / 'complete.json', dict(
        seed=0, completed_arms=args.arms, protected_files_verified=len(prot_after),
        skips={a: (read(OUT / a / 'train_summary.json')['pretrain_skips'] + read(OUT / a / 'train_summary.json')['fine_skips'])
               for a in args.arms if (OUT / a / 'train_summary.json').exists()},
    ))
    print('DRED-NET SEED 0 ABLATION COMPLETE & ALL INTEGRITY CHECKS PASSED!', flush=True)


if __name__ == '__main__':
    main()
