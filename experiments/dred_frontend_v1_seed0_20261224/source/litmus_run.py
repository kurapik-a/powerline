"""Litmus-test experiment: 512x512 large context + anti-forgetting mixed replay + VGG16-UNet full-res frontend.

Strictly read-only on:
- experiments/fullmask_reviewed_v1/{manifest.json,weak_targets,manual_targets,source}
- 398 protected files (verified before and after)
- D:\\实验室\\...\\UNet\\artifacts\\models\\pretrained\\vgg16-397923af.pth (ImageNet ONLY, zero VOC/powerline leak)
- test split is NEVER read.

Outputs exclusively to: experiments/litmus_unet_frontend_20261218/
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path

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

from b0_freeze import read, set_seed, state_digest
from data import ROOT, sha256
from local_ablation import extra_metrics
from local_data import LocalStore, load_documents, sample_line
from local_focus import cloud, evaluate
from local_graph import length, trace_maps
from local_model import LocalDetector, batch_tensors, local_loss, predict_maps
from local_run import dump
from train import protected_hashes
from trace_v2_verify import evaluate_all_metrics, verify_frozen_integrity

BASE = ROOT / 'experiments/fullmask_reviewed_v1'
OUT = ROOT / 'experiments/litmus_unet_frontend_20261218'
VGG16_IMAGENET = Path(r'D:\实验室\项目\线路舞动\输电线舞动部署代码\UNet\artifacts\models\pretrained\vgg16-397923af.pth')


def gn_conv(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(inplace=True),
    )


class VggUnetDetector(nn.Module):
    """VGG16-UNet full-resolution (1/1, 64ch) frontend + exact same 13-ch LocalDetector output head."""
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
        z = self.u4(torch.cat([f4, F.interpolate(f5, size=f4.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z = self.u3(torch.cat([f3, F.interpolate(z, size=f3.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z = self.u2(torch.cat([f2, F.interpolate(z, size=f2.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z = self.u1(torch.cat([f1, F.interpolate(z, size=f1.shape[-2:], mode='bilinear', align_corners=False)], 1))
        out = self.head(z)
        return {'heat': out[:, :1], 'direction': out[:, 1:3], 'offset': out[:, 3:5], 'embedding': out[:, 5:]}


def make_optimizer(model):
    bb = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb}
    other = [p for p in model.parameters() if id(p) not in bb_ids]
    return torch.optim.AdamW([{'params': bb, 'lr': 5e-5}, {'params': other, 'lr': 5e-4}], weight_decay=1e-4)


def crop_patch(t, x, y, size=512):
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
    return out


class ReadOnlyWeakStore:
    """Reuses cached weak_targets from fullmask_reviewed_v1 without modifying them."""
    def __init__(self):
        self.mem = OrderedDict()
        self.cache = BASE / 'weak_targets'

    def get(self, row):
        i = row['image_id']
        if i in self.mem:
            self.mem.move_to_end(i)
            return self.mem[i]
        hp = self.cache / f'{i}_heat.npy'
        vp = self.cache / f'{i}_valid.npy'
        assert hp.exists() and vp.exists(), f'Missing cached weak target: {i}'
        t = {
            'rgb': np.array(Image.open(row['image_path']).convert('RGB')),
            'heat': np.load(hp),
            'valid': np.load(vp),
        }
        self.mem[i] = t
        if len(self.mem) > 64:
            self.mem.popitem(last=False)
        return t

    def patch(self, row, rng, size=512):
        t = self.get(row)
        h, w = t['heat'].shape
        ys, xs = np.where(t['heat'] > 0.8)
        if len(xs) and rng.random() < 0.75:
            k = int(rng.integers(len(xs)))
            x = int(np.clip(xs[k] - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, max(0, w - size)))
            y = int(np.clip(ys[k] - size // 2 + rng.integers(-size // 4, size // 4 + 1), 0, max(0, h - size)))
        else:
            x = int(rng.integers(max(1, w - size + 1)))
            y = int(rng.integers(max(1, h - size + 1)))
        p = crop_patch(t, x, y, size=size)
        p['direction'] = np.zeros((2, size, size), np.float16)
        p['offset'] = np.zeros((2, size, size), np.float16)
        p['ids'] = np.zeros((size, size), np.int16)
        p['crop'] = [x, y, min(size, w - x), min(size, h - y)]
        return p


def sample_manual_patch(manual_store, doc, rng, size=512):
    t = manual_store.get(doc)
    h, w = t['heat'].shape
    if doc['instances'] and rng.random() < 0.75:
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
    p = crop_patch(t, x, y, size=size)
    p['crop'] = [x, y, min(size, w - x), min(size, h - y)]
    return p


def weak_loss(output, t, weights):
    logits = output['heat'].float()
    h = t['heat'].float()[:, None]
    v = t['valid'].float()[:, None]
    p = logits.sigmoid()
    bce = (F.binary_cross_entropy_with_logits(logits, h, reduction='none') * (1 + 15 * h) * v).sum((1, 2, 3)) / v.sum((1, 2, 3)).clamp_min(1)
    dice = 1 - (2 * (p * h * v).sum((1, 2, 3)) + 1) / ((p * v).sum((1, 2, 3)) + (h * v).sum((1, 2, 3)) + 1)
    return ((bce + dice) * logits.new_tensor(weights)).mean()


def run_arm(arm_name, seed=0):
    dest = OUT / arm_name
    if (dest / 'fine_phase2.pt').exists():
        print(f'Arm {arm_name} already completed; skipping training.', flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    mf = read(BASE / 'manifest.json')
    pool = mf['pool']
    assert len(pool) == 1492
    docs, _ = load_documents()
    manual_store = LocalStore(docs, BASE / 'manual_targets')
    weak_store = ReadOnlyWeakStore()

    if arm_name == 'res18_ctx512_mix':
        model = LocalDetector(True).cuda()
    elif arm_name == 'vgg_unet_ctx512_mix':
        model = VggUnetDetector(True).cuda()
    else:
        raise ValueError(arm_name)

    initial_sha = state_digest(model.state_dict())
    opt = make_optimizer(model)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    rng = np.random.default_rng(seed)

    # Phase 1: 1492 pool x 5 epochs = 935 updates (bs=8 via 2x micro-batch of 4)
    t0 = time.time()
    pre_updates = 0
    pre_skips = 0
    for ep in range(1, 6):
        factor = min(1, ep) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (ep - 1) / 4)))
        for g, lr in zip(opt.param_groups, [5e-5, 5e-4]):
            g['lr'] = lr * factor
        seq = [pool[k] for k in rng.permutation(len(pool))]
        ep_losses = []
        for j in range(0, len(seq), 8):
            chunk = seq[j:j + 8]
            model.train()
            opt.zero_grad(set_to_none=True)
            total_w = len(chunk)
            chunk_loss = 0.0
            for m0 in range(0, len(chunk), 4):
                sub = chunk[m0:m0 + 4]
                pp = [weak_store.patch(r, rng, size=512) for r in sub]
                weights = [0.5 if r['mask_conflict'] and not r.get('reviewed') else 1.0 for r in sub]
                x, t = batch_tensors(pp)
                with torch.autocast('cuda', dtype=torch.float16):
                    o = model(x)
                    loss = weak_loss(o, t, weights) * (len(sub) / total_w)
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite pretrain loss')
                scaler.scale(loss).backward()
                chunk_loss += float(loss.detach())
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            pre_skips += int(scaler.get_scale() < old_scale)
            pre_updates += 1
            ep_losses.append(chunk_loss)
            if pre_updates % 200 == 0:
                print(f'[{arm_name}] PRE ep={ep} step={pre_updates}/935 loss={np.mean(ep_losses[-50:]):.4f} elapsed={time.time()-t0:.0f}s', flush=True)
        print(f'[{arm_name}] PRE epoch {ep}/5 mean_loss={np.mean(ep_losses):.4f} skips={pre_skips} elapsed={time.time()-t0:.0f}s', flush=True)
    torch.save(model.state_dict(), dest / 'pretrain.pt')
    pre_sec = time.time() - t0

    # Phase 2: 2 phases x 100 epochs = 1600 updates (each step: 4 manual + 4 weak replay)
    fine_skips = 0
    fine_updates = 0
    weak_replay_weight = 0.3
    for phase in [1, 2]:
        set_seed(seed)
        rng_m = np.random.default_rng(seed + 100 * phase)
        rng_w = np.random.default_rng(seed + 1000 + 100 * phase)
        opt = make_optimizer(model)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        weak_order = []
        weak_ptr = 0
        for ep in range(1, 101):
            factor = min(1, ep / 5) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, ep - 5) / 95)))
            for g, lr in zip(opt.param_groups, [5e-5, 5e-4]):
                g['lr'] = lr * factor
            seq_m = [docs['train'][k] for k in rng_m.permutation(64)]
            ep_mloss = []
            ep_wloss = []
            # 8 updates per epoch -> 800 updates per phase, 1600 total (matches B0-Full's 1600 updates!)
            # Each update uses 4 manual patches (2 passes over 64 per 2 epochs, or 8 steps of 4 = 32 manual + 32 weak)
            # Better: 16 steps of 4? Wait: B0-Full has 64/8 = 8 updates/epoch -> 800 updates/phase.
            # To keep EXACTLY 800 updates/phase with 4 manual + 4 weak per update, each epoch does 8 steps (first 32 then next 32, or cycle through 64 every 2 epochs).
            # Actually let's use 8 manual (via 2x4) + 4 weak? Wait: 2x4 manual + 4 weak = 3 microbatches (~50% slower).
            # Wait: 4 manual + 4 weak for 8 updates/ep = 6400 manual patches across 200 eps vs B0-Full's 12800 manual patches!
            # Let's match B0-Full's EXACT 12,800 manual presentations AND 1,600 updates by doing:
            # 8 manual (2 micro-batches of 4) + 4 weak replay (1 micro-batch of 4) per step!
            # Wait: let's check time: 1600 * 3 microbatches * 0.15s = 12 min (Arm A) / 16 min (Arm B) — super reasonable AND 100% fair on manual presentations!
            for j in range(0, 64, 8):
                sub_m_all = seq_m[j:j + 8]
                if weak_ptr + 4 > len(weak_order):
                    weak_order = [pool[k] for k in rng_w.permutation(len(pool))]
                    weak_ptr = 0
                sub_w = weak_order[weak_ptr:weak_ptr + 4]
                weak_ptr += 4

                model.train()
                opt.zero_grad(set_to_none=True)
                # Manual micro-batches (8 manual total -> 2x4, exact same 64 manual images per epoch as B0-Full!)
                ml_val = 0.0
                for m0 in (0, 4):
                    ppm = [sample_manual_patch(manual_store, d, rng_m, size=512) for d in sub_m_all[m0:m0 + 4]]
                    xm, tm = batch_tensors(ppm)
                    with torch.autocast('cuda', dtype=torch.float16):
                        om = model(xm)
                        lm = local_loss(om, tm)[0] * 0.5
                    if not torch.isfinite(lm):
                        raise FloatingPointError('nonfinite manual loss')
                    scaler.scale(lm).backward()
                    ml_val += float(lm.detach())
                # Weak replay micro-batch (4 weak images, weight 0.3)
                ppw = [weak_store.patch(r, rng_w, size=512) for r in sub_w]
                ww = [0.5 if r['mask_conflict'] and not r.get('reviewed') else 1.0 for r in sub_w]
                xw, tw = batch_tensors(ppw)
                with torch.autocast('cuda', dtype=torch.float16):
                    ow = model(xw)
                    lw = weak_loss(ow, tw, ww) * weak_replay_weight
                if not torch.isfinite(lw):
                    raise FloatingPointError('nonfinite replay loss')
                scaler.scale(lw).backward()
                wl_val = float(lw.detach())

                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                fine_skips += int(scaler.get_scale() < old_scale)
                fine_updates += 1
                ep_mloss.append(ml_val)
                ep_wloss.append(wl_val)
            if ep % 25 == 0:
                print(f'[{arm_name}] FINE p{phase} ep={ep}/100 mloss={np.mean(ep_mloss):.4f} wloss={np.mean(ep_wloss):.4f} skips={fine_skips} elapsed={time.time()-t0:.0f}s', flush=True)
        torch.save(model.state_dict(), dest / f'fine_phase{phase}.pt')

    total_sec = time.time() - t0
    info = {
        'arm': arm_name, 'seed': seed, 'crop_size': 512,
        'weak_replay_weight': weak_replay_weight,
        'initial_state_sha256': initial_sha,
        'final_state_sha256': state_digest(model.state_dict()),
        'pretrain_updates': pre_updates, 'pretrain_skips': pre_skips,
        'fine_updates': fine_updates, 'fine_skips': fine_skips,
        'pretrain_seconds': round(pre_sec, 1), 'total_seconds': round(total_sec, 1),
    }
    dump(dest / 'train_summary.json', info)

    # Full val evaluation (exact same evaluate() + extra_metrics() as B0-Full)
    result = evaluate(model, docs['val'], manual_store, dest / 'val')
    result['focused'] = extra_metrics(dest / 'val')
    dump(dest / 'final_summary.json', result)
    print(f'[{arm_name}] DONE in {total_sec:.1f}s! rec4={100*result["recall4"]:.2f}% prec4={100*result["precision4"]:.2f}% '
          f'short={100*result["short_recall4"]:.2f}% emp={result["empty_false_paths"]}/{result["focused"]["empty_arc_length_px"]:.1f}', flush=True)
    del model, opt
    torch.cuda.empty_cache()


def eval_and_compare():
    """Compare B0-Full Seed 0, Arm A, and Arm B on all 22 val metrics, 19-image integrity, 063014 facade, 032001/031501, and visuals."""
    docs, _ = load_documents()
    arms = [
        ('B0_Full_s0', 'local', BASE / 'seed0/full_mask/fine_phase2.pt'),
        ('ArmA_res18_512_mix', 'local', OUT / 'res18_ctx512_mix/fine_phase2.pt'),
        ('ArmB_vggunet_512_mix', 'vgg', OUT / 'vgg_unet_ctx512_mix/fine_phase2.pt'),
    ]
    rows = []
    preds_all = {}
    heats_all = {}
    for name, arch, wpath in arms:
        if not wpath.exists():
            print('Missing checkpoint:', wpath)
            continue
        model = LocalDetector(False) if arch == 'local' else VggUnetDetector(False)
        model.load_state_dict(torch.load(str(wpath), map_location='cpu', weights_only=True))
        model.cuda().eval()
        val_maps = {d['image_id']: predict_maps(model, np.array(Image.open(d['image_path']).convert('RGB'))) for d in docs['val']}
        det, integ, preds, frags = evaluate_all_metrics(docs['val'], val_maps, trace_maps, 0, exclude_032001=True)
        preds_all[name] = preds
        heats_all[name] = {k: v['heat'][0] for k, v in val_maps.items()}

        # Specific checks: 063014 facade, 032001, 031501, snow_14, snow_15
        d0630 = next(d for d in docs['val'] if '063014' in d['image_id'])
        gt0630 = np.concatenate([sample_line(f['polyline_xy'], 1)[0] for ins in d0630['instances'] for f in ins['fragments']])
        x, y = gt0630.T
        fac = ((x < 80) & (y > 430)) | ((x > 330) & (y > 365)) | ((x > 165) & (y > 540)) | ((x > 218) & (y > 470))
        c0630 = cloud(preds[d0630['image_id']])
        fac_rec = float((cKDTree(c0630).query(gt0630[fac])[0] <= 4).mean()) if len(c0630) else 0.0
        all0630_rec = float((cKDTree(c0630).query(gt0630)[0] <= 4).mean()) if len(c0630) else 0.0
        all0630_prec = float((cKDTree(gt0630).query(c0630)[0] <= 4).mean()) if len(c0630) else 0.0

        d0320 = next(d for d in docs['val'] if '032001' in d['image_id'])
        gt0320 = sample_line(d0320['instances'][0]['fragments'][0]['polyline_xy'], 1)[0]
        c0320 = cloud(preds[d0320['image_id']])
        rec0320 = float((cKDTree(c0320).query(gt0320)[0] <= 4).mean()) if len(c0320) else 0.0
        ix = np.rint(gt0320[:, 0]).astype(int).clip(0, d0320['width'] - 1)
        iy = np.rint(gt0320[:, 1]).astype(int).clip(0, d0320['height'] - 1)
        h0320_max = float(val_maps[d0320['image_id']]['heat'][0][iy, ix].max())

        d0315 = next(d for d in docs['val'] if '031501' in d['image_id'])
        gt0315 = np.concatenate([sample_line(f['polyline_xy'], 1)[0] for ins in d0315['instances'] for f in ins['fragments']])
        c0315 = cloud(preds[d0315['image_id']])
        rec0315 = float((cKDTree(c0315).query(gt0315)[0] <= 4).mean()) if len(c0315) else 0.0

        s14_p = preds['snow_14_2_1']; s15_p = preds['snow_15_2_1']
        s14_arc = sum(length(np.asarray(p, float)) for p in s14_p)
        s15_arc = sum(length(np.asarray(p, float)) for p in s15_p)

        r = dict(
            arm=name,
            precision4=round(100 * det['precision4'], 2),
            recall4=round(100 * det['recall4'], 2),
            short_recall4=round(100 * det['short_recall4'], 2),
            near_total_misses=det['near_total_misses'],
            empty_paths=det['empty_false_paths'],
            empty_arc=round(det['empty_arc_length_px'], 1),
            snow14_p=len(s14_p), snow14_arc=round(s14_arc, 1),
            snow15_p=len(s15_p), snow15_arc=round(s15_arc, 1),
            complete=integ['complete'], whole=integ['whole'],
            multi=integ['multi'], multi_no_gap=integ['multi_no_gap'], gap=integ['gap'],
            branches=integ['branches'], dup=integ['dup'],
            ep_hit=integ['hit'], ep_med=round(integ['median'], 2), ep_p90=round(integ['p90'], 2),
            f0630_facade_rec=round(100 * fac_rec, 2),
            f0630_all_rec=round(100 * all0630_rec, 2),
            f0630_all_prec=round(100 * all0630_prec, 2),
            f0320_rec=round(100 * rec0320, 2), f0320_hmax=round(h0320_max, 4),
            f0315_rec=round(100 * rec0315, 2),
        )
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False))
        del model
        torch.cuda.empty_cache()

    dump(OUT / 'comparison_summary.json', rows)
    with (OUT / 'comparison_summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Render side-by-side visual comparisons for key val scenes
    if len(rows) == 3:
        font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
        vis_dir = OUT / 'visual_compare'
        vis_dir.mkdir(exist_ok=True)
        for img_id, title in [
            ('20240519_063014_2_0_2_1', '063014 白天高层楼体（val）'),
            ('20240518_183215_2_0_2_1', '183215 分裂导线束（val）'),
            ('20240520_031501_2_0_2_1', '031501 夜间低亮度（val）'),
            ('20240519_032001_2_0_2_1', '032001 高噪极低对比（val）'),
            ('20240520_020214_2_0_2_1', '020214 密集塔线（val）'),
        ]:
            d = next(x for x in docs['val'] if x['image_id'] == img_id)
            rgb = np.asarray(Image.open(d['image_path']).convert('RGB'))
            gts = [sample_line(f['polyline_xy'], 1)[0] for ins in d['instances'] for f in ins['fragments']]
            fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), facecolor='#101c2d')
            fig.suptitle(f'{title}  |  B0-Full vs Arm A (Res18+512+混采) vs Arm B (VGG-UNet+512+混采)', fontproperties=font, color='white', fontsize=14, y=0.98)
            arm_names = ['B0_Full_s0', 'ArmA_res18_512_mix', 'ArmB_vggunet_512_mix']
            titles = ['B0-Full Seed0 (Res18, 256)', 'Arm A (Res18, 512+混采)', 'Arm B (VGG-UNet, 512+混采)']
            for ci, (aname, atitle) in enumerate(zip(arm_names, titles)):
                ax_top = axes[0, ci]
                ax_top.imshow(rgb)
                for g in gts:
                    ax_top.plot(g[:, 0], g[:, 1], color='#ffdc32', lw=1.1, ls='--', alpha=0.85)
                for p in preds_all[aname][img_id]:
                    ax_top.plot(p[:, 0], p[:, 1], color='#00e5ff', lw=1.25, alpha=0.95)
                ax_top.set_title(atitle + '（黄=标注 / 青=预测）', fontproperties=font, color='#dbe7ff', fontsize=10.5)
                ax_top.axis('off')

                ax_bot = axes[1, ci]
                ax_bot.imshow(heats_all[aname][img_id], cmap='inferno', vmin=0, vmax=1)
                ax_bot.set_title(atitle + ' 中心线热图', fontproperties=font, color='#dbe7ff', fontsize=10.5)
                ax_bot.axis('off')
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            fig.savefig(vis_dir / f'{img_id}_litmus.png', dpi=140)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['res18', 'vgg_unet', 'both', 'eval'], default='both')
    args = parser.parse_args()

    verify_frozen_integrity()
    OUT.mkdir(parents=True, exist_ok=True)
    prot_before = protected_hashes()

    if args.arm in ('res18', 'both'):
        run_arm('res18_ctx512_mix', seed=0)
    if args.arm in ('vgg_unet', 'both'):
        run_arm('vgg_unet_ctx512_mix', seed=0)
    if args.arm in ('eval', 'both'):
        eval_and_compare()

    prot_after = protected_hashes()
    assert prot_before == prot_after
    verify_frozen_integrity()
    print('LITMUS AUDIT PASSED! Protected files unchanged:', len(prot_after), flush=True)


if __name__ == '__main__':
    main()
