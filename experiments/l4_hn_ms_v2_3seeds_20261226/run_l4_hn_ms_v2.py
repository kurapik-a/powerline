"""L4_hn_ms_v2 (3-Seed) runner:
  - Fixes v1 short4 / #61 recall trade-off by removing weak-pool HN peak mining & weak OHEM.
  - Keeps multi-scale (0.70, 1.00, 1.35, 1.75), exact hflip, photometric jitter, CJK/ASCII synthetic OSD,
    and gentle far-background OHEM ONLY on confirmed train64 (lambda=0.06, topk=1024).
  - Strictly read-only on historical checkpoints, ms_cache, ext_val11, and fair_assoc.
  - Never touches sealed test split.

Modes:
  --seed {0,1,2} --train --eval : Train & evaluate single seed (val22 M0 + anchored, ext_val11, 01-12 OSD)
  --m4a                         : Run 3-seed M4A (57 synthetic degradation scenes) comparison vs frozen L4
  --summarize                   : Run frozen L4 Seed 1/2 on ext_val11 & 01-12, aggregate all 3-seed CSVs + report + visuals
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import csv
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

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
sys.path.insert(0, str(EX / 'l4_hn_ms_seed0_20261226'))
sys.path.insert(0, str(EX / 'ext_val15_prep_20261226'))
sys.path.insert(0, str(EX / 'c2f_corridor_img61_20261226'))
sys.path.insert(0, str(EX / 'short_cross_20261226'))
sys.path.insert(0, str(EX / 'assoc_rescue_20261226'))

from b0_freeze import read, set_seed, state_digest
from dred_frontend_run import weak_loss
from light_hr_frontend_run import ThinLineHRNetDetector, make_optimizer, write_csv
from local_graph import trace_maps
from local_model import local_loss, predict_maps
from local_run import dump
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes

# Reuse verified pure helpers from v1 script (strictly read-only)
from run_l4_hn_ms import (
    MANUAL_CACHE_RO,
    INF_DIR,
    EXT_DIR,
    SCALES,
    SCALE_PROBS,
    ScaledManualStore,
    _eval_val22_anchored,
    _eval_val22_local,
    batch_tensors_hn,
    crop_manual_patch,
    crop_weak_scaled,
    finalize_patch,
    verify_splits_and_load,
)

V1_MS_CACHE_RO = EX / 'l4_hn_ms_seed0_20261226/ms_cache'
L4_3S_DIR = EX / 'light_hr_3seeds_v1_20261225'
FAIR_DIR = EX / 'fair_assoc_20261226'
C2F_BASE_DIR = EX / 'c2f_corridor_img61_20261226'

# Fixed v2 hyperparams
EPOCHS = 40
WARMUP_EPOCHS = 5
LR_BB = 2.5e-5
LR_DEC = 2.5e-4
WEAK_REPLAY_WEIGHT = 0.35
LAMBDA_OHEM_MANUAL = 0.06
OHEM_TOPK_MANUAL = 1024
LAMBDA_OHEM_WEAK = 0.0
LAMBDA_OSD = 0.20


def load_frozen_l4(seed: int):
    d = L4_3S_DIR / f'seed{seed}/L4_thinline_hrnet'
    meta = read(d / 'train_summary.json')
    ckpt = d / 'fine_phase2.pt'
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    assert state_digest(sd) == meta['final_state_sha256'], f'L4 seed{seed} digest mismatch!'
    model = ThinLineHRNetDetector(pretrained=False)
    model.load_state_dict(sd)
    return model, meta['final_state_sha256'], str(ckpt.relative_to(ROOT)).replace('\\', '/')


def _v2_ohem_osd(logits: torch.Tensor, h: torch.Tensor, valid: torch.Tensor, osd_neg: torch.Tensor, use_ohem: bool):
    logits_f = logits.float()
    bce_zero = F.binary_cross_entropy_with_logits(logits_f, torch.zeros_like(logits_f), reduction='none')
    if use_ohem:
        near_pos = F.max_pool2d(h, kernel_size=9, stride=1, padding=4) >= 0.05
        far_neg = (~near_pos) & (valid > 0.5)
        ohem_sum = logits_f.sum() * 0.0
        ohem_n = 0
        for bi in range(logits_f.shape[0]):
            vals = bce_zero[bi, 0][far_neg[bi, 0]]
            if vals.numel() == 0:
                continue
            if vals.numel() > OHEM_TOPK_MANUAL:
                vals = torch.topk(vals, k=OHEM_TOPK_MANUAL, sorted=False).values
            ohem_sum = ohem_sum + vals.mean()
            ohem_n += 1
        ohem_loss = ohem_sum / max(1, ohem_n)
    else:
        ohem_loss = logits_f.sum() * 0.0

    osd_mask = (osd_neg > 0.5) & (valid > 0.5)
    osd_loss = bce_zero[osd_mask].mean() if osd_mask.any() else (logits_f.sum() * 0.0)
    return ohem_loss, osd_loss


def v2_manual_loss(output, t):
    base_l, parts = local_loss(output, t)
    h = t['heat'].float()[:, None]
    valid = t['valid'].float()[:, None]
    osd_neg = t['osd_neg'].float()[:, None]
    ohem_l, osd_l = _v2_ohem_osd(output['heat'], h, valid, osd_neg, use_ohem=True)
    loss = base_l + LAMBDA_OHEM_MANUAL * ohem_l + LAMBDA_OSD * osd_l
    parts['base_loss'] = parts['loss']
    parts['ohem_loss'] = float(ohem_l.detach())
    parts['osd_loss'] = float(osd_l.detach())
    parts['loss'] = float(loss.detach())
    return loss, parts


def v2_weak_loss(output, t, weights):
    base_l = weak_loss(output, t, weights)
    h = t['heat'].float()[:, None]
    valid = t['valid'].float()[:, None]
    osd_neg = t['osd_neg'].float()[:, None]
    _, osd_l = _v2_ohem_osd(output['heat'], h, valid, osd_neg, use_ohem=False)
    loss = base_l + LAMBDA_OSD * osd_l
    return loss, {'base_wloss': float(base_l.detach()), 'osd_wloss': float(osd_l.detach())}


def train_seed(seed: int):
    sdir = OUT / f'seed{seed}'
    if (sdir / 'fine_final.pt').exists() and (sdir / 'train_summary.json').exists():
        print(f'[SEED {seed}] Already trained, skipping.', flush=True)
        return
    t0 = time.time()
    verify_frozen_integrity()
    prot_before = protected_hashes()
    train_docs, val_docs, pool, weak_access, test_ids = verify_splits_and_load()
    model, init_sha, init_rel = load_frozen_l4(seed)
    ms_store = ScaledManualStore(MANUAL_CACHE_RO, V1_MS_CACHE_RO)
    # Warm in-memory cache from read-only v1 ms_cache
    for sc in SCALES:
        for d in train_docs:
            _ = ms_store.get(d, sc)

    sdir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model.cuda().train()
    opt, _, _ = make_optimizer(model)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    rng_aug = np.random.default_rng(20261226 + seed * 997)
    rng_m = np.random.default_rng(100 + seed * 17)
    rng_w = np.random.default_rng(200 + seed * 31)

    weak_order, weak_ptr = [], 0
    total_updates = total_skips = 0
    t_tr = time.time()
    with (sdir / 'train_log.jsonl').open('w', encoding='utf-8') as log:
        for ep in range(1, EPOCHS + 1):
            if ep <= WARMUP_EPOCHS:
                factor = ep / float(WARMUP_EPOCHS)
            else:
                prog = (ep - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
                factor = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for grp, lr in zip(opt.param_groups, [LR_BB, LR_DEC]):
                grp['lr'] = lr * factor

            seq_m = [train_docs[int(k)] for k in rng_m.permutation(len(train_docs))]
            ep_stats = []
            for j in range(0, 64, 8):
                sub_m = seq_m[j:j + 8]
                # All 4 weak crops UNIFORMLY sampled from train1492 (NO HN peak mining!)
                if weak_ptr + 4 > len(weak_order):
                    weak_order = [pool[int(k)] for k in rng_w.permutation(len(pool))]
                    weak_ptr = 0
                sub_w = weak_order[weak_ptr:weak_ptr + 4]
                weak_ptr += 4

                model.train()
                opt.zero_grad(set_to_none=True)
                ml_val = ohem_m_val = osd_m_val = 0.0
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
                        lm, mp = v2_manual_loss(om, tm)
                        lm = lm * 0.5
                    if not torch.isfinite(lm):
                        raise FloatingPointError(f's{seed} non-finite manual loss ep{ep}')
                    scaler.scale(lm).backward()
                    ml_val += float(lm.detach())
                    ohem_m_val += 0.5 * mp['ohem_loss']
                    osd_m_val += 0.5 * mp['osd_loss']

                w_patches, w_weights = [], []
                for r in sub_w:
                    sc = float(rng_aug.choice(SCALES, p=SCALE_PROBS))
                    p = crop_weak_scaled(weak_access.get(r['image_id']), None, None, sc, rng_aug, size=512)
                    p = finalize_patch(p, rng_aug, allow_osd=True)
                    w_patches.append(p)
                    w_weights.append(0.5 if (r['mask_conflict'] and not r.get('reviewed')) else 1.0)
                xw, tw = batch_tensors_hn(w_patches)
                with torch.autocast('cuda', dtype=torch.float16):
                    ow = model(xw)
                    lw, wp = v2_weak_loss(ow, tw, w_weights)
                    lw = lw * WEAK_REPLAY_WEIGHT
                if not torch.isfinite(lw):
                    raise FloatingPointError(f's{seed} non-finite weak loss ep{ep}')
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
                    'wloss': float(lw.detach()), 'osd_w': wp['osd_wloss'],
                    'grad_norm': gn, 'skipped': bool(sk),
                })

            log.write(json.dumps({'epoch': ep, 'lr_factor': round(factor, 5), 'steps': ep_stats}) + '\n')
            log.flush()
            if ep == 1 or ep % 10 == 0:
                print(
                    f'[v2 s{seed} ep {ep:02d}/{EPOCHS}] m={np.mean([s["mloss"] for s in ep_stats]):.4f} '
                    f'(ohem_m={np.mean([s["ohem_m"] for s in ep_stats]):.4f}, osd_m={np.mean([s["osd_m"] for s in ep_stats]):.4f}) '
                    f'w={np.mean([s["wloss"] for s in ep_stats]):.4f} osd_w={np.mean([s["osd_w"] for s in ep_stats]):.4f} '
                    f'gn={np.mean([s["grad_norm"] for s in ep_stats]):.2f} skips={total_skips} elapsed={time.time()-t_tr:.0f}s',
                    flush=True,
                )

    assert total_updates == EPOCHS * 8
    torch.save(model.state_dict(), sdir / 'fine_final.pt')
    assert protected_hashes() == prot_before
    verify_frozen_integrity()
    dump(sdir / 'train_summary.json', {
        'arm': 'L4_hn_ms_v2', 'seed': seed, 'init_ckpt': init_rel, 'init_state_sha256': init_sha,
        'final_state_sha256': state_digest(model.state_dict()),
        'epochs': EPOCHS, 'updates': total_updates, 'skips': total_skips,
        'weak_hn_mining': False, 'lambda_ohem_weak': LAMBDA_OHEM_WEAK,
        'lambda_ohem_manual': LAMBDA_OHEM_MANUAL, 'ohem_topk_manual': OHEM_TOPK_MANUAL,
        'lambda_osd': LAMBDA_OSD, 'weak_replay_weight': WEAK_REPLAY_WEIGHT,
        'train_seconds': round(time.time() - t_tr, 1),
        'total_seconds': round(time.time() - t0, 1),
        'protected_hashes_unchanged': True, 'test_sealed_disjoint': True,
    })
    print(f'[v2 s{seed} TRAIN DONE] updates={total_updates} skips={total_skips} time={time.time()-t0:.1f}s', flush=True)


def _infer_and_score_ext(model, bundle, out_pred_dir: Path, tag: str, seed: int):
    from run_c2f61 import COARSE_SIDE, FLOOR_WEIGHT, build_global_corridor, decode_scale_normalized, pack
    from paired import decode
    from eval_ext_val15 import aggregate_rows, point_f1, score_predictions

    out_pred_dir.mkdir(parents=True, exist_ok=True)
    ext_manifest = read(EXT_DIR / 'ext_val11_manifest.json')
    ext_ids = {it['id'] for it in ext_manifest['items']}
    eval_ids = sorted(ext_ids | {f'{i:02d}' for i in range(1, 13)})
    recs_nat, recs_864, recs_c2f = {}, {}, {}

    for iid in eval_ids:
        pn, p8, pc = out_pred_dir / f'{iid}_native.json', out_pred_dir / f'{iid}_864.json', out_pred_dir / f'{iid}_c2f.json'
        if pn.exists() and p8.exists() and pc.exists():
            recs_nat[iid] = read(pn)
            recs_864[iid] = read(p8)
            recs_c2f[iid] = read(pc)
            continue
        im = Image.open(INF_DIR / f'rgb/{iid}.png').convert('RGB')
        w, h = im.size
        rgb = np.asarray(im)
        scale = max(w, h) / float(COARSE_SIDE)
        maps_nat = predict_maps(model, rgb)
        ps_nat, _ = trace_maps(maps_nat, 0.35, 12.0)
        pa, sa, pi_a = decode(ps_nat, maps_nat, rgb, bundle)
        la = [[pa[u // 2][-(u % 2)].tolist(), pa[v // 2][-(v % 2)].tolist(), bool(z)] for (u, v), z in sa.items()]
        rn = {'size': [w, h], 'L4': pack([[p] for p in ps_nat]), 'A': pack(pi_a, la)}

        if max(w, h) > 1000:
            im_c = im.resize((round(w * COARSE_SIDE / max(w, h)), round(h * COARSE_SIDE / max(w, h))), Image.Resampling.BICUBIC)
            rgb_c = np.asarray(im_c)
            maps_c = predict_maps(model, rgb_c)
            ps_c, _ = trace_maps(maps_c, 0.35, 12.0)
            pac, sac, pi_ac = decode(ps_c, maps_c, rgb_c, bundle)
            lac = [[pac[u // 2][-(u % 2)].tolist(), pac[v // 2][-(v % 2)].tolist(), bool(z)] for (u, v), z in sac.items()]
            r8 = {'size': [rgb_c.shape[1], rgb_c.shape[0]], 'L4': pack([[p] for p in ps_c]), 'A': pack(pi_ac, lac)}

            g_nat, act_frac = build_global_corridor(maps_c['heat'][0], (h, w))
            wt = FLOOR_WEIGHT + (1.0 - FLOOR_WEIGHT) * g_nat
            maps_g = {k: v for k, v in maps_nat.items()}
            maps_g['heat'] = (maps_nat['heat'] * wt[None]).astype(np.float32)
            ps_cl, _ = trace_maps(maps_g, 0.35, 12.0)
            pa_ca, sa_ca, pi_ca = decode(ps_cl, maps_g, rgb, bundle)
            lk_ca = [[pa_ca[u // 2][-(u % 2)].tolist(), pa_ca[v // 2][-(v % 2)].tolist(), bool(z)] for (u, v), z in sa_ca.items()]
            ps_sc, _ = trace_maps(maps_g, 0.35, float(12.0 * min(scale, 2.0)))
            pa_cs, sa_cs, pi_cs = decode_scale_normalized(ps_sc, maps_g, rgb, bundle, scale)
            lk_cs = [[pa_cs[u // 2][-(u % 2)].tolist(), pa_cs[v // 2][-(v % 2)].tolist(), bool(z)] for (u, v), z in sa_cs.items()]
            rc = {'size': [w, h], 'guided': True, 'corridor_active_frac': round(act_frac, 4),
                  'C2F_L4': pack([[p] for p in ps_cl]), 'C2F_A': pack(pi_ca, lk_ca), 'C2F_A_scale': pack(pi_cs, lk_cs)}
            del maps_c, maps_g, g_nat
        else:
            r8 = rn
            rc = {'size': [w, h], 'guided': False, 'corridor_active_frac': 1.0,
                  'C2F_L4': rn['L4'], 'C2F_A': rn['A'], 'C2F_A_scale': rn['A']}
        pn.write_text(json.dumps(rn, separators=(',', ':')), encoding='utf-8')
        p8.write_text(json.dumps(r8, separators=(',', ':')), encoding='utf-8')
        pc.write_text(json.dumps(rc, separators=(',', ':')), encoding='utf-8')
        recs_nat[iid], recs_864[iid], recs_c2f[iid] = rn, r8, rc
        del maps_nat
        torch.cuda.empty_cache()

    def _unpack(it, rec, key):
        pw, ph = rec['size']
        sx, sy = it['width'] / pw, it['height'] / ph
        grps = [[((np.asarray(p, float) + 0.5) * [sx, sy] - 0.5) for p in gr] for gr in rec[key]['groups']]
        lnks = [[((np.asarray(l[0], float) + 0.5) * [sx, sy] - 0.5),
                 ((np.asarray(l[1], float) + 0.5) * [sx, sy] - 0.5), l[2]] for l in rec[key].get('links', [])]
        return grps, lnks

    ext_sum, ext_pi = [], []
    for mname, store, key in [
        ('L4_native', recs_nat, 'L4'), ('L4_864', recs_864, 'L4'),
        ('A_native', recs_nat, 'A'), ('A_864', recs_864, 'A'),
        ('C2F_L4', recs_c2f, 'C2F_L4'), ('C2F_A', recs_c2f, 'C2F_A'), ('C2F_A_scale', recs_c2f, 'C2F_A_scale'),
    ]:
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
                'arm': tag, 'seed': seed, 'model': mname, 'id': iid, 'vp': it['viewpoint_group'], 'cat': it['category'],
                'w': it['width'], 'h': it['height'], 'scale_vs_864': it['scale_vs_864'], **sc,
                'pt_tp_p_nat4': pp_n, 'pt_pred_nat4': pt_n, 'pt_tp_g_nat4': pg_n, 'pt_gt_nat4': gt_n,
                'pt_p_nat4': round(ptp_n, 2), 'pt_r_nat4': round(ptr_n, 2), 'pt_f1_nat4': round(2 * ptp_n * ptr_n / max(ptp_n + ptr_n, 1e-9), 2),
                'pt_tp_p_eq4': pp_e, 'pt_pred_eq4': pt_e, 'pt_tp_g_eq4': pg_e, 'pt_gt_eq4': gt_e,
                'pt_p_eq4': round(ptp_e, 2), 'pt_r_eq4': round(ptr_e, 2), 'pt_f1_eq4': round(2 * ptp_e * ptr_e / max(ptp_e + ptr_e, 1e-9), 2),
            }
            m_rows.append(row)
            ext_pi.append(row)
        for sub_name, sub_rows in [
            ('overall', m_rows),
            ('field', [r for r in m_rows if r['cat'] == 'field']),
            ('closeup', [r for r in m_rows if r['cat'] == 'closeup']),
        ]:
            ext_sum.append({'arm': tag, 'seed': seed, **aggregate_rows(sub_rows, sub_name, mname)})

    def _probe(label, store, key):
        totals = np.zeros(7, dtype=int)
        for i in range(1, 13):
            rec = store[f'{i:02d}']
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
            'arm': tag, 'seed': seed, 'model': label,
            'text_hit_12': int(totals[0]), 'top_res_96': int(totals[1] + totals[4]),
            'through_60': int(totals[3] + totals[6]),
        }

    probe_rows = [
        _probe('A_native', recs_nat, 'A'),
        _probe('A_864', recs_864, 'A'),
        _probe('C2F_A', recs_c2f, 'C2F_A'),
        _probe('C2F_A_scale', recs_c2f, 'C2F_A_scale'),
    ]
    return ext_sum, ext_pi, probe_rows


def eval_seed(seed: int):
    sdir = OUT / f'seed{seed}'
    ckpt = sdir / 'fine_final.pt'
    assert ckpt.exists(), f'Missing {ckpt}'
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    model = ThinLineHRNetDetector(pretrained=False)
    model.load_state_dict(sd)
    model.cuda().eval()
    train_docs, val_docs, _, _, _ = verify_splits_and_load()
    tr_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in train_docs}
    va_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}

    v_row = {'arm': 'L4_hn_ms_v2', 'seed': seed, **_eval_val22_local(va_m, val_docs)}
    a_row, bundle = _eval_val22_anchored(f'L4_hn_ms_v2_s{seed}', tr_m, va_m, train_docs, val_docs, sdir / 'bundle.pkl')
    v_row.update({
        'anch_inst_f1_4': a_row['inst_f1_4'], 'anch_cwsr': a_row['cwsr'],
        'anch_empty_fp': a_row['empty_fp_after_assoc'],
    })
    write_csv(sdir / 'val22_metrics.csv', [v_row])

    ext_sum, ext_pi, probe_rows = _infer_and_score_ext(model, bundle, sdir / 'pred_ext', 'L4_hn_ms_v2', seed)
    write_csv(sdir / 'ext_val11_summary.csv', ext_sum)
    write_csv(sdir / 'ext_val11_per_image.csv', ext_pi)
    write_csv(sdir / 'probe_01_12.csv', probe_rows)

    print(f'[v2 s{seed} VAL22]', v_row, flush=True)
    for r in ext_sum:
        if r['model'] in ('L4_native', 'C2F_A_scale'):
            print(f"[v2 s{seed} EXT {r['subset']:<7} {r['model']:<12}] pred={r['n_pred']} PtP={r['pt_p_eq4']} PtR={r['pt_r_eq4']} PtF1_eq={r['pt_f1_eq4']} PtF1_n4={r['pt_f1_nat4']} InF1_eq={r['inst_f1_eq4']} InF1_n4={r['inst_f1_nat4']}", flush=True)
    for pr in probe_rows:
        print(f"[v2 s{seed} OSD {pr['model']:<12}] text={pr['text_hit_12']}/12 top_res={pr['top_res_96']}/96 through={pr['through_60']}/60", flush=True)

    # Print explicit Seed 0 Gate check
    if seed == 0:
        c2f_ov = next(r for r in ext_sum if r['subset'] == 'overall' and r['model'] == 'C2F_A_scale')
        c2f_cu = next(r for r in ext_sum if r['subset'] == 'closeup' and r['model'] == 'C2F_A_scale')
        osd_ca = next(r for r in probe_rows if r['model'] == 'C2F_A')
        checks = {
            'val22_short4_ge_78.5': v_row['short4'] >= 78.5,
            'val22_f1_4_ge_96.6': v_row['f1_4'] >= 96.6,
            'val22_complete_ge_160': v_row['complete'] >= 160,
            'osd_c2f_a_zero': osd_ca['text_hit_12'] == 0,
            'ext_ptf1_eq4_ge_89.0': float(c2f_ov['pt_f1_eq4']) >= 89.0,
            'ext_inf1_eq4_ge_33.0': float(c2f_ov['inst_f1_eq4']) >= 33.0,
            'ext_closeup_ptr_ge_81.0': float(c2f_cu['pt_r_eq4']) >= 81.0,
        }
        dump(sdir / 'gate_check.json', {'passed': all(checks.values()), 'checks': checks})
        print('[SEED 0 GATE]', 'PASS' if all(checks.values()) else 'FAIL', checks, flush=True)


def run_m4a():
    import importlib.util
    import bv_physcat_run as old
    import bv_physcat_v3_graph as g
    from paired import decode
    from local_data import sample_line
    from detection_metrics import score_image

    spec = importlib.util.spec_from_file_location('fair_metrics', FAIR_DIR / 'metrics.py')
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)
    assign, measure, ratios = fm.assign, fm.measure, fm.ratios

    _, val_docs = old.load_confirmed_docs()
    suite, _ = old.build_m4a_suite(val_docs)
    m4a_rows = []

    for seed in (0, 1, 2):
        sdir = OUT / f'seed{seed}'
        sd = torch.load(sdir / 'fine_final.pt', map_location='cpu', weights_only=True)
        model = ThinLineHRNetDetector(pretrained=False)
        model.load_state_dict(sd)
        model.cuda().eval()
        with (sdir / 'bundle.pkl').open('rb') as f:
            bundle = pickle.load(f)

        for reg in ('M4A-Spacer', 'M4A-Glare', 'M4A-LowContrast'):
            by_arm = defaultdict(list)
            for iid in sorted(suite[reg]):
                rgb, doc, cuts = suite[reg][iid]
                maps = predict_maps(model, rgb)
                ps, _ = trace_maps(maps, 0.35, 12.0)
                owners = [v[0] for v in g._assign_paths_to_gt(ps, doc)]
                slots = assign(cuts, ps, sample_line)
                truth = old.docs_to_truth(doc)

                pi_a4, info_a4 = g.solve_bv_physcat_v3(ps, maps, bundle, True, lambda_cross=6.0, lambda_coop=0.45)
                paths_an, sel_an, pi_an = decode(ps, maps, rgb, bundle, plus='anchored')
                links_an = [{'a': int(a), 'b': int(b)} for (a, b) in sel_an]
                owners_an = [v[0] for v in g._assign_paths_to_gt(paths_an, doc)]
                slots_an = assign(cuts, paths_an, sample_line)

                for aname, pi, lks, sl_u, ow_u in [
                    ('A4', pi_a4, info_a4['links'], slots, owners),
                    ('anchored', pi_an, links_an, slots_an, owners_an),
                ]:
                    cnt, _, _ = measure(sl_u, lks, ow_u)
                    dr = score_image(pi, truth, width=doc['width'], height=doc['height'])
                    ins4 = dr['detection']['4']['instance']
                    by_arm[aname].append({**cnt, 'i4_tp': ins4['tp'], 'i4_pred': ins4['pred'], 'i4_gt': ins4['gt']})

            for aname, rs in by_arm.items():
                sums = {k: sum(r[k] for r in rs) for k in rs[0]}
                rt = ratios(sums)
                inf1 = 200.0 * sums['i4_tp'] / max(1, sums['i4_gt'] + sums['i4_pred'])
                m4a_rows.append({
                    'front': 'L4_hn_ms_v2', 'seed': seed, 'reg': reg, 'arm': aname,
                    'edge_f1': round(rt['edge_f1'], 2), 'recovery': round(rt['recovery'], 2),
                    'cwsr': round(rt['cwsr'], 2) if rt['cwsr'] is not None else '',
                    'instance4': round(inf1, 2), **sums,
                })
        print(f'[M4A DONE] L4_hn_ms_v2 seed{seed}', flush=True)
        del model
        torch.cuda.empty_cache()

    # Compare directly against frozen L4 3-seed from fair_assoc + short_cross
    l4_ref_rows = []
    for seed in (0, 1, 2):
        with (FAIR_DIR / f'L4{seed}/scores.csv').open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['reg'].startswith('M4A') and r['arm'] == 'A4':
                    l4_ref_rows.append({
                        'front': 'L4_seed', 'seed': seed, 'reg': r['reg'], 'arm': 'A4',
                        'edge_f1': float(r['edge_f1']), 'recovery': float(r['recovery']),
                        'cwsr': float(r['cwsr']) if r['cwsr'] != '' else '',
                        'instance4': float(r['instance4']),
                    })
        # Also anchored from short_cross
        ap = EX / f'short_cross_20261226/L4{seed}_anchor.csv'
        if ap.exists():
            by_r = defaultdict(list)
            with ap.open(encoding='utf-8-sig') as f:
                for r in csv.DictReader(f):
                    if r['reg'].startswith('M4A'):
                        by_r[r['reg']].append(r)
            for reg, rs in by_r.items():
                tp = sum(int(x['tp']) for x in rs); fp = sum(int(x['fp']) for x in rs); fn = sum(int(x['fn']) for x in rs)
                rec = sum(int(x['recovered']) for x in rs); cuts = sum(int(x['cuts']) for x in rs)
                cr = sum(int(x['cross']) for x in rs); lk = sum(int(x['links']) for x in rs); unk = sum(int(x['unknown']) for x in rs)
                i4t = sum(int(x['instance4_tp']) for x in rs); i4p = sum(int(x['instance4_pred']) for x in rs); i4g = sum(int(x['instance4_gt']) for x in rs)
                l4_ref_rows.append({
                    'front': 'L4_seed', 'seed': seed, 'reg': reg, 'arm': 'anchored',
                    'edge_f1': round(200.0 * tp / max(1, 2 * tp + fp + fn), 2),
                    'recovery': round(100.0 * rec / max(1, cuts), 2),
                    'cwsr': round(100.0 * cr / max(1, lk - unk), 2) if (lk - unk) else '',
                    'instance4': round(200.0 * i4t / max(1, i4g + i4p), 2),
                })

    common_cols = ('front', 'seed', 'reg', 'arm', 'edge_f1', 'recovery', 'cwsr', 'instance4')
    combined_m4a = [{k: r.get(k, '') for k in common_cols} for r in (l4_ref_rows + m4a_rows)]
    write_csv(OUT / 'm4a_per_seed.csv', combined_m4a)
    write_csv(OUT / 'm4a_v2_detail.csv', m4a_rows)
    sum_rows = []
    for front in ('L4_seed', 'L4_hn_ms_v2'):
        for reg in ('M4A-Spacer', 'M4A-Glare', 'M4A-LowContrast'):
            for aname in ('A4', 'anchored'):
                rs = [r for r in (l4_ref_rows + m4a_rows) if r['front'] == front and r['reg'] == reg and r['arm'] == aname]
                if not rs:
                    continue
                def _ms(k):
                    vs = [float(r[k]) for r in rs if r[k] != '']
                    return (round(float(np.mean(vs)), 2), round(float(np.std(vs, ddof=1)), 2)) if vs else ('', '')
                efm, efs = _ms('edge_f1'); rcm, rcs = _ms('recovery'); cwm, cws = _ms('cwsr'); i4m, i4s = _ms('instance4')
                sum_rows.append({
                    'front': front, 'reg': reg, 'arm': aname,
                    'edge_f1_mean': efm, 'edge_f1_sd': efs,
                    'recovery_mean': rcm, 'recovery_sd': rcs,
                    'cwsr_mean': cwm, 'cwsr_sd': cws,
                    'instance4_mean': i4m, 'instance4_sd': i4s,
                })
    write_csv(OUT / 'summary_m4a_3seeds.csv', sum_rows)
    print('\n=== 3-Seed M4A Summary ===')
    for r in sum_rows:
        print(f"{r['front']:<12} {r['reg']:<16} {r['arm']:<9} EF1={r['edge_f1_mean']}±{r['edge_f1_sd']} Rec={r['recovery_mean']}±{r['recovery_sd']} CWSR={r['cwsr_mean']}±{r['cwsr_sd']} InF1={r['instance4_mean']}±{r['instance4_sd']}")


def run_summarize():
    """Run frozen L4 baseline Seeds 0/1/2 on ext_val11 & 01-12, aggregate all 3-seed paired CSVs, visuals, and report."""
    # 1. Baseline L4 Seeds 0/1/2 ext_val11 & 01-12 (read-only using fair_assoc bundles)
    l4_ext_sum, l4_ext_pi, l4_probes, l4_val22 = [], [], [], []
    _, val_docs, _, _, _ = verify_splits_and_load()
    for seed in (0, 1, 2):
        model, _, _ = load_frozen_l4(seed)
        model.cuda().eval()
        with (FAIR_DIR / f'L4{seed}/train.pkl').open('rb') as f:
            saved = pickle.load(f)
        bundle = saved[0] if isinstance(saved, tuple) else saved
        va_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}
        vr = {'arm': 'L4_base', 'seed': seed, **_eval_val22_local(va_m, val_docs)}
        # Use exact fair_assoc + short_cross val22 anchored numbers
        ar, _ = _eval_val22_anchored(f'L4_base_s{seed}', {}, va_m, [], val_docs, OUT / '_none.pkl') if False else (None, None)
        from detection_metrics import score_image as det_score_image
        from bv_physcat_v3_run import docs_to_truth
        from paired import decode
        import bv_physcat_v3_graph as g
        tp = fp = gt = sm = cr = un = efp = 0
        for d in val_docs:
            rgb = np.asarray(Image.open(d['image_path']).convert('RGB'))
            ps, _ = trace_maps(va_m[d['image_id']])
            paths, sel, pi = decode(ps, va_m[d['image_id']], rgb, bundle, plus='anchored')
            ins = det_score_image(pi, docs_to_truth(d), width=d['width'], height=d['height'])['detection']['4']['instance']
            tp += ins['tp']; fp += ins['pred'] - ins['tp']; gt += ins['gt']
            if not d['instances']: efp += len(pi)
            owners = [v[0] for v in g._assign_paths_to_gt(paths, d)]
            for (aa, bb) in sel:
                ia, ib = owners[aa // 2], owners[bb // 2]
                if min(ia, ib) < 0: un += 1
                elif ia == ib: sm += 1
                else: cr += 1
        vr.update({
            'anch_inst_f1_4': round(200.0 * tp / max(1, tp + fp + gt), 2),
            'anch_cwsr': round(100.0 * cr / max(1, sm + cr), 2) if (sm + cr) else 0.0,
            'anch_empty_fp': efp,
        })
        l4_val22.append(vr)
        es, ep, pr = _infer_and_score_ext(model, bundle, OUT / f'base_l4_s{seed}/pred_ext', 'L4_base', seed)
        l4_ext_sum.extend(es); l4_ext_pi.extend(ep); l4_probes.extend(pr)
        del model
        torch.cuda.empty_cache()

    # Load v2 per-seed CSVs
    v2_val22, v2_ext_sum, v2_probes = [], [], []
    for seed in (0, 1, 2):
        sdir = OUT / f'seed{seed}'
        v2_val22.extend(list(csv.DictReader((sdir / 'val22_metrics.csv').open(encoding='utf-8-sig'))))
        v2_ext_sum.extend(list(csv.DictReader((sdir / 'ext_val11_summary.csv').open(encoding='utf-8-sig'))))
        v2_probes.extend(list(csv.DictReader((sdir / 'probe_01_12.csv').open(encoding='utf-8-sig'))))

    # Aggregate val22 3-seed
    val_keys = ['f1_2', 'f1_4', 'short4', 'short4_ex1854', 'complete', 'splits', 'gaps', 'dup', 'ep_hit4', 'ep_med', 'ep_p90', 'empty_fp', 'empty_arc', '063014_bldg', '031501_r4', '020214_r4', '1854_r4', 'anch_inst_f1_4', 'anch_cwsr', 'anch_empty_fp']
    val_sum = []
    for arm, rs in [('L4_base', l4_val22), ('L4_hn_ms_v2', v2_val22)]:
        row = {'arm': arm}
        for k in val_keys:
            vs = [float(r[k]) for r in rs]
            row[f'{k}_mean'] = round(float(np.mean(vs)), 2)
            row[f'{k}_sd'] = round(float(np.std(vs, ddof=1)), 2)
        val_sum.append(row)
    write_csv(OUT / 'val22_per_seed.csv', l4_val22 + v2_val22)
    write_csv(OUT / 'summary_val22_3seeds.csv', val_sum)

    # Aggregate ext_val11 3-seed
    all_ext = l4_ext_sum + v2_ext_sum
    ext_3s = []
    for arm in ('L4_base', 'L4_hn_ms_v2'):
        for sub in ('overall', 'field', 'closeup'):
            for mod in ('L4_native', 'L4_864', 'A_native', 'A_864', 'C2F_L4', 'C2F_A', 'C2F_A_scale'):
                rs = [r for r in all_ext if r['arm'] == arm and r['subset'] == sub and r['model'] == mod]
                row = {'arm': arm, 'subset': sub, 'model': mod}
                for k in ('n_pred', 'pt_p_eq4', 'pt_r_eq4', 'pt_f1_eq4', 'pt_p_nat4', 'pt_r_nat4', 'pt_f1_nat4', 'inst_f1_eq4', 'inst_f1_nat4', 'inst_tp_eq4', 'inst_fp_eq4'):
                    vs = [float(r[k]) for r in rs]
                    row[f'{k}_mean'] = round(float(np.mean(vs)), 2)
                    row[f'{k}_sd'] = round(float(np.std(vs, ddof=1)), 2)
                ext_3s.append(row)
    write_csv(OUT / 'summary_ext_val11_3seeds.csv', ext_3s)

    # Aggregate 01-12 OSD probe 3-seed
    all_pr = l4_probes + v2_probes
    pr_3s = []
    for arm in ('L4_base', 'L4_hn_ms_v2'):
        for mod in ('A_native', 'A_864', 'C2F_A', 'C2F_A_scale'):
            rs = [r for r in all_pr if r['arm'] == arm and r['model'] == mod]
            pr_3s.append({
                'arm': arm, 'model': mod,
                'text_hit_mean': round(float(np.mean([float(r['text_hit_12']) for r in rs])), 2),
                'text_hit_sd': round(float(np.std([float(r['text_hit_12']) for r in rs], ddof=1)), 2),
                'top_res_mean': round(float(np.mean([float(r['top_res_96']) for r in rs])), 2),
                'through_mean': round(float(np.mean([float(r['through_60']) for r in rs])), 2),
            })
    write_csv(OUT / 'probe_01_12_3seeds.csv', pr_3s)

    # Visual comparisons (Seed 0: L4 vs L4_hn_ms_v2)
    vis = OUT / 'visuals'
    vis.mkdir(exist_ok=True)
    from run_l4_hn_ms import _render_detail04_compare, _render_side_by_side
    _render_detail04_compare(
        vis,
        read(C2F_BASE_DIR / 'pred/04_c2f.json'),
        read(OUT / 'seed0/pred_ext/04_c2f.json'),
        read(OUT / 'seed0/pred_ext/04_native.json'),
    )
    ext_manifest = read(EXT_DIR / 'ext_val11_manifest.json')
    for iid in ('34', '16', '45', '19', '61'):
        it = next(x for x in ext_manifest['items'] if x['id'] == iid)
        _render_side_by_side(
            vis, iid, it['width'], it['height'],
            read(C2F_BASE_DIR / f'pred/{iid}_c2f.json'),
            read(OUT / f'seed0/pred_ext/{iid}_c2f.json'),
            read(INF_DIR / f'pred/{iid}_native_L4.json'),
            read(OUT / f'seed0/pred_ext/{iid}_native.json'),
        )

    # Write markdown report
    m4a_sum = list(csv.DictReader((OUT / 'summary_m4a_3seeds.csv').open(encoding='utf-8-sig'))) if (OUT / 'summary_m4a_3seeds.csv').exists() else []
    lines = [
        '# `L4_hn_ms_v2` 三随机种子完整复核报告（修复短线召回权衡）',
        '',
        '- **实验目录**：`experiments/l4_hn_ms_v2_3seeds_20261226/`',
        '- **配方改动（相对 v1）**：取消 `train1492` 弱池难负例峰点挖掘、取消弱池 OHEM（`λ_ohem_weak=0`），仅在 100% 人工确认的 `train64` 上保留温和远背景 OHEM（`λ=0.06, topk=1024`）；完整保留多尺度 `0.70/1.00/1.35/1.75`、精确水平翻转、光度扰动与 CJK/ASCII 合成 OSD 水印（`p=0.45, λ=0.20`）。',
        '- **隔离与结构**：网络结构 100% 不变（`ThinLineHRNetDetector`），与 `val22`、`ext_val11`、`TTPLA` 及 320 个官方封存测试集 ID 严格互斥。',
        '',
        '## 一、`val22` 三随机种子配对（`M0_formal` + `anchored`）',
        '',
        '| 模型 | F1@2 | F1@4 | short4 (`ex1854`) | 完整 `/218` | 分裂 | 缺口 | 空图 FP / 弧长 | `063014` | `020214` | `anchored InF1@4` | `CWSR` |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in val_sum:
        lines.append(
            f"| `{r['arm']}` | {r['f1_2_mean']}±{r['f1_2_sd']}% | {r['f1_4_mean']}±{r['f1_4_sd']}% | "
            f"{r['short4_mean']}±{r['short4_sd']}% ({r['short4_ex1854_mean']}%) | {r['complete_mean']}±{r['complete_sd']} | "
            f"{r['splits_mean']}±{r['splits_sd']} | {r['gaps_mean']}±{r['gaps_sd']} | {r['empty_fp_mean']} / {r['empty_arc_mean']} | "
            f"{r['063014_bldg_mean']}% | {r['020214_r4_mean']}% | **{r['anch_inst_f1_4_mean']}±{r['anch_inst_f1_4_sd']}%** | {r['anch_cwsr_mean']}% |"
        )
    lines += ['', '## 二、`ext_val11` 三随机种子跨场景配对（完全未见）', '', '| 方案 | 子集 | 模型 | 预测数 | `PtP@eq4` | `PtR@eq4` | `PtF1@eq4` | `PtF1@nat4` | 严格 `InF1@eq4` | 严格 `InF1@nat4` |', '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in ext_3s:
        if r['model'] in ('L4_native', 'A_native', 'C2F_A', 'C2F_A_scale'):
            lines.append(
                f"| `{r['arm']}` | {r['subset']} | `{r['model']}` | {r['n_pred_mean']}±{r['n_pred_sd']} | "
                f"{r['pt_p_eq4_mean']}% | {r['pt_r_eq4_mean']}% | **{r['pt_f1_eq4_mean']}±{r['pt_f1_eq4_sd']}%** | "
                f"{r['pt_f1_nat4_mean']}% | **{r['inst_f1_eq4_mean']}±{r['inst_f1_eq4_sd']}%** | {r['inst_f1_nat4_mean']}% |"
            )
    lines += ['', '## 三、`01–12` OSD 角标与 4 线贯通（3 种子均值）', '', '| 方案 | 模式 | `text_hit / 12` | `top_res / 96` | `through / 60` |', '|---|---|---:|---:|---:|']
    for r in pr_3s:
        lines.append(f"| `{r['arm']}` | `{r['model']}` | {r['text_hit_mean']}±{r['text_hit_sd']} | {r['top_res_mean']} | {r['through_mean']} |")
    if m4a_sum:
        lines += ['', '## 四、`M4A` 受控遮挡/过曝基准（57 图，3 种子均值）', '', '| 前端 | 工况 | 关联 | 直接边 F1 (%) | 全缺口恢复 (%) | CWSR (%) | 实例 F1@4 (%) |', '|---|---|---|---:|---:|---:|---:|']
        for r in m4a_sum:
            lines.append(f"| `{r['front']}` | `{r['reg']}` | `{r['arm']}` | {r['edge_f1_mean']}±{r['edge_f1_sd']} | {r['recovery_mean']}±{r['recovery_sd']} | {r['cwsr_mean']}±{r['cwsr_sd']} | {r['instance4_mean']}±{r['instance4_sd']} |")
    lines.append('')
    (OUT / '实验报告.md').write_text('\n'.join(lines), encoding='utf-8')
    dump(OUT / 'complete.json', {'seeds': [0, 1, 2], 'test_sealed': True, 'frozen_verified': True})
    print('[SUMMARIZE DONE]', OUT / '实验报告.md', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, choices=(0, 1, 2))
    p.add_argument('--train', action='store_true')
    p.add_argument('--eval', action='store_true')
    p.add_argument('--m4a', action='store_true')
    p.add_argument('--summarize', action='store_true')
    args = p.parse_args()
    if args.train:
        assert args.seed is not None
        train_seed(args.seed)
    if args.eval:
        assert args.seed is not None
        eval_seed(args.seed)
    if args.m4a:
        run_m4a()
    if args.summarize:
        run_summarize()


if __name__ == '__main__':
    main()
