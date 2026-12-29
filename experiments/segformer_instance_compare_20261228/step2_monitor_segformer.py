"""Step 2: Fixed-camera surveillance main benchmark (train64 + B3 train1492 ->
confirmed val22 + M4A 57 occlusion scenes).

2x2 (+A1_geom + L4_adaptive ref) decoupled comparison:
  Frontends: SegFormer-B0 (~3.7M, 1/4-res upsampled) vs ThinLine-HRNet L4_v2 (13.53M, 1/1-res)
  Backends:  raw (no link) | A1_geom (local_graph) | BV-PhysCat anchored (strict train64 5-fold)

Never accesses the 14 sealed private test images.
"""
from __future__ import annotations

import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_eval as ce
from common_eval import (
    EX, OUT, P, ROOT, SRC,
    aggregate_instance_quality, build_segformer_b0, compose_grid, draw_badge,
    match_bridge_colors, patch_segformer_tracing, predict_segformer_prob,
    prob_to_maps, render_multicolor_instances, score_instance_quality,
    segformer_logits, sha256_file, trace_prob_skeleton,
)

# Imports from verified frozen/existing scripts (no modification to them!)
sys.path.insert(0, str(EX / 'l4_hn_ms_seed0_20261226'))
sys.path.insert(0, str(EX / 'pre_unseal_benchmarks_20261227'))
from b0_freeze import read, set_seed, state_digest
from bv_physcat_v3_run import eval_m4a_v3_single
import bv_physcat_v3_graph as g
from detection_metrics import score_image as det_score_image
from light_hr_frontend_run import ThinLineHRNetDetector
from local_data import sample_line
from local_graph import connect_paths, length, trace_maps
from local_model import predict_maps
from reeval_b0_full import extra, ig, integrity_summary, score_image as local_score
from run_l4_hn_ms import MANUAL_CACHE_RO, ScaledManualStore, crop_manual_patch, crop_weak_scaled, verify_splits_and_load
from run_public_baselines import _make_batch, _seg_heat_loss
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes
import adaptive
import inputs as p0_inputs
import links
import paired_eval

assert Path(p0_inputs.__file__).resolve().parent == P
assert Path(paired_eval.__file__).resolve().parent == P

STEP2_DIR = OUT / 'step2_monitor'
SEG_DIR = STEP2_DIR / 'segformer_b0'
VIS_DIR = STEP2_DIR / 'visuals'
PANELS_DIR = STEP2_DIR / 'panels'

L4_CKPT = EX / 'l4_hn_ms_v2_3seeds_20261226' / 'seed0' / 'fine_final.pt'
L4_CKPT_SHA = '2277ffe82797fec3bc969ae85bfe5d1622ae20ede8712d3c3c420e86cb27e256'
L4_FIT = P / 'cache' / 'v20' / 'fit.pkl'
L4_FIT_SHA = '2bb10d94dce1e6b53b803caf902b6f929994a9917a97a07d014179bc4a74f817'

MODES = ['seg_raw', 'seg_a1_geom', 'seg_anchored', 'l4_raw', 'l4_a1_geom', 'l4_anchored', 'l4_adaptive']
MODE_LABELS = {
    'seg_raw': 'SegFormer-B0 raw (no link)',
    'seg_a1_geom': 'SegFormer-B0 + A1_geom',
    'seg_anchored': 'SegFormer-B0 + BV-PhysCat anchored',
    'l4_raw': 'ThinLine-HRNet (L4_v2) raw',
    'l4_a1_geom': 'ThinLine-HRNet (L4_v2) + A1_geom',
    'l4_anchored': 'ThinLine-HRNet (L4_v2) + BV-PhysCat anchored',
    'l4_adaptive': 'ThinLine-HRNet (L4_v2) + BV-PhysCat adaptive (ref)',
}


def doc_to_gt_wires(doc):
    """Sample all visible fragments of each GT instance into a per-instance (M_j, 2) array."""
    wires = []
    for ins in doc.get('instances', []):
        parts = []
        for frag in ins.get('fragments', []):
            xy = np.asarray(frag['polyline_xy'], dtype=np.float64)
            if len(xy) >= 2 and float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) > 1e-6:
                parts.append(sample_line(xy, spacing=1.0)[0].astype(np.float64))
        if parts:
            wires.append(np.concatenate(parts, axis=0))
    return wires


def _extract_hidden_bridges(rec, bundle):
    _, _, _, sel, _, cache = rec
    out = []
    conf = bundle.get('conformal') if bundle else None
    for e, is_vis in sel.items():
        if (not is_vis) and (e in cache) and ('cat_pts' in cache[e]):
            br = cache[e]
            d = {'bridge_xy': np.asarray(br['cat_pts'], dtype=np.float32)}
            if conf is not None:
                try:
                    d['sigma90_px'] = g.predict_epistemic_sigma90(br, conf, n_samples=len(d['bridge_xy']))
                except Exception:
                    pass
            out.append(d)
    return out


def _links_to_info(paths, sel, base_paths):
    return {
        'base_paths': base_paths,
        'links': [{'a': int(u), 'b': int(v), 'visible_bridge': bool(vis)} for (u, v), vis in sel.items()],
        'selected_edges': len(sel),
        'visible_bridges': sum(1 for v in sel.values() if v),
        'identity_only_links': sum(1 for v in sel.values() if not v),
    }


def _legacy_to_info(paths_base, gi):
    return {
        'base_paths': paths_base,
        'links': gi.get('links', []),
        'selected_edges': gi.get('selected_edges', 0),
        'visible_bridges': gi.get('selected_edges', 0) - gi.get('identity_only_links', 0),
        'identity_only_links': gi.get('identity_only_links', 0),
    }


def train_segformer_monitor(train_docs, pool, weak_access):
    """Part 2A: Exact apples-to-apples surveillance training vs run_public_baselines.py."""
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = SEG_DIR / 'final.pt'
    sum_p = SEG_DIR / 'train_summary.json'
    if ckpt.exists() and sum_p.exists():
        print('[Part 2A] SegFormer-B0 checkpoint already exists, reusing.', flush=True)
        model = build_segformer_b0(pretrained_init=False, ckpt_path=ckpt).cuda().eval()
        return model, read(sum_p)

    verify_frozen_integrity()
    prot_before = protected_hashes()
    ms_store = ScaledManualStore(MANUAL_CACHE_RO, EX / 'l4_hn_ms_seed0_20261226' / 'ms_cache')
    for d in train_docs:
        _ = ms_store.get(d, 1.0)

    set_seed(0)
    model = build_segformer_b0(pretrained_init=True).cuda().train()
    bb_ids = {id(p) for p in model.segformer.parameters()}
    lr_bb, lr_hd = 5e-5, 5e-4
    opt = torch.optim.AdamW([
        {'params': list(model.segformer.parameters()), 'lr': lr_bb},
        {'params': [p for p in model.parameters() if id(p) not in bb_ids], 'lr': lr_hd},
    ], weight_decay=0.01)

    rng = np.random.default_rng(20261227)  # identical stream to run_public_baselines.py
    t0 = time.time()
    steps = skips = 0
    log_rows = []

    # Stage 1: Weak pretraining on train1492 (5 epochs, batch=4, 512x512, BF16)
    n_pre_ep = 5
    pre_steps = n_pre_ep * (len(pool) // 4)
    for ep in range(n_pre_ep):
        order = rng.permutation(len(pool))
        for j in range(0, len(order) - 3, 4):
            prog = steps / max(1, pre_steps)
            mult = min(1.0, (steps + 1) / 30.0) * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg, bl in zip(opt.param_groups, (lr_bb, lr_hd)):
                pg['lr'] = mult * bl
            patches = [crop_weak_scaled(weak_access.get(pool[int(k)]['image_id']), None, None, 1.0, rng, size=512) for k in order[j:j + 4]]
            x, h, v = _make_batch(patches)
            # _make_batch already normalizes; un-normalize? Wait: segformer_logits expects [0,1] RGB!
            # Convert back from ImageNet normalized tensor to [0,1] cleanly to match segformer_logits!
            mu = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            sd = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            x01 = (x * sd + mu).clamp(0.0, 1.0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = segformer_logits(model, x01)
            loss = _seg_heat_loss(z.float(), h, v, pos_w=15.0, dice_w=1.0)
            assert torch.isfinite(loss), f'Non-finite weak loss at step {steps+1}'
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            steps += 1
            log_rows.append({'stage': 'weak', 'step': steps, 'loss': round(float(loss.detach()), 5), 'skip': False})
        print(f'[Part 2A SegFormer] weak ep {ep+1}/{n_pre_ep} steps={steps} loss={float(loss.detach()):.4f} t={time.time()-t0:.0f}s', flush=True)

    # Stage 2: Manual train64 fine-tuning (80 epochs, batch=4 manual + 2 weak replay, BF16)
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
            mu = xm.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            sd = xm.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            xm01 = (xm * sd + mu).clamp(0.0, 1.0)
            xw01 = (xw * sd + mu).clamp(0.0, 1.0)

            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                zm = segformer_logits(model, xm01)
                zw = segformer_logits(model, xw01)
            lm = _seg_heat_loss(zm.float(), hm, vm, pos_w=15.0, dice_w=1.0)
            lw = _seg_heat_loss(zw.float(), hw, vw, pos_w=15.0, dice_w=1.0)
            loss = lm + 0.35 * lw
            assert torch.isfinite(loss), f'Non-finite fine loss at step {steps+1}'
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            steps += 1
            ft_steps += 1
            log_rows.append({'stage': 'fine', 'step': steps, 'loss': round(float(loss.detach()), 5), 'skip': False})
        if (ep + 1) % 20 == 0 or ep == 0:
            print(f'[Part 2A SegFormer] fine ep {ep+1}/{n_ft_ep} loss={float(loss.detach()):.4f} t={time.time()-t0:.0f}s', flush=True)

    assert protected_hashes() == prot_before, 'Protected hashes changed!'
    verify_frozen_integrity()

    torch.save(model.state_dict(), ckpt)
    (SEG_DIR / 'train_log.jsonl').write_text('\n'.join(json.dumps(r) for r in log_rows) + '\n', encoding='utf-8')
    summary = {
        'arch': 'segformer_b0',
        'seed': 0,
        'steps': steps,
        'weak_steps': steps - ft_steps,
        'fine_steps': ft_steps,
        'skips': skips,
        'train_seconds': round(time.time() - t0, 1),
        'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        'weight_sha256': sha256_file(ckpt),
        'state_sha256': state_digest(model.state_dict()),
        'protected_hashes_ok': True,
        'frozen_integrity_ok': True,
    }
    sum_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Part 2A DONE] steps={steps} skips={skips} time={summary["train_seconds"]}s params={summary["params_M"]}M', flush=True)
    return model.eval(), summary


def fit_segformer_bundle(seg_model, train_docs):
    """Part 2B: Fit BV-PhysCat strictly on confirmed train64 5-fold (zero val leakage)."""
    fit_p = SEG_DIR / 'train64_fit.pkl'
    if fit_p.exists():
        print('[Part 2B] Reusing existing segformer train64_fit.pkl', flush=True)
        return p0_inputs.load(fit_p)
    print('[Part 2B] Computing train64 maps & fitting BV-PhysCat 5-fold for SegFormer-B0...', flush=True)
    tr_maps = {}
    for d in train_docs:
        rgb = np.array(Image.open(d['image_path']).convert('RGB'))
        tr_maps[d['image_id']] = prob_to_maps(predict_segformer_prob(seg_model, rgb))
    with patch_segformer_tracing():
        bundle = p0_inputs.fit64(train_docs, tr_maps, 0)
    p0_inputs.save(fit_p, bundle)
    print(f'[Part 2B DONE] tau_link={float(bundle["tau_link"]):.4f} tau_vis={float(bundle["tau_vis"]):.4f} n_edges={bundle.get("n_train_edges", "?")}', flush=True)
    return bundle


def measure_efficiency(seg_model, l4_model, val_docs, seg_bundle, l4_bundle):
    """Unified FLOPs@512 + RTX 5060 Ti latency + peak VRAM benchmark."""
    eff_rows = []
    dummy = torch.randn(1, 3, 512, 512, device='cuda')
    for name, model, is_seg, bundle in [
        ('SegFormer-B0', seg_model, True, seg_bundle),
        ('ThinLine-HRNet (L4_v2)', l4_model, False, l4_bundle),
    ]:
        model.eval()
        # FLOPs@512 (forward only)
        with torch.inference_mode(), FlopCounterMode(display=False) as fc:
            if is_seg:
                _ = segformer_logits(model, dummy.clamp(0, 1))
            else:
                _ = model(dummy)
        gflops = float(fc.get_total_flops()) / 1e9
        params_m = sum(p.numel() for p in model.parameters()) / 1e6

        # Warmup on first 2 val images
        rgbs = [np.array(Image.open(d['image_path']).convert('RGB')) for d in val_docs]
        for rgb in rgbs[:2]:
            _ = predict_segformer_prob(model, rgb) if is_seg else predict_maps(model, rgb)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        t_fe = t_tr = t_as = 0.0
        for rgb in rgbs:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if is_seg:
                prob = predict_segformer_prob(model, rgb)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                maps = prob_to_maps(prob)
                _ = trace_prob_skeleton(prob, 0.35, 12.0)
                t2 = time.perf_counter()
                with patch_segformer_tracing():
                    _ = paired_eval.official(maps, rgb, bundle)
                t3 = time.perf_counter()
            else:
                maps = predict_maps(model, rgb)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                _ = trace_maps(maps, 0.35, 12.0)
                t2 = time.perf_counter()
                _ = paired_eval.official(maps, rgb, bundle)
                t3 = time.perf_counter()
            t_fe += (t1 - t0)
            t_tr += (t2 - t1)
            t_as += (t3 - t2)
        n = len(rgbs)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        eff_rows.append({
            'model': name,
            'params_M': round(params_m, 3),
            'GFLOPs_512': round(gflops, 2),
            'peak_vram_MB': round(peak_mb, 1),
            'frontend_ms': round(1000.0 * t_fe / n, 2),
            'trace_ms': round(1000.0 * t_tr / n, 2),
            'assoc_ms': round(1000.0 * t_as / n, 2),
            'total_raw_ms': round(1000.0 * (t_fe + t_tr) / n, 2),
            'total_full_ms': round(1000.0 * (t_fe + t_as) / n, 2),
            'fps_raw': round(n / max(1e-6, t_fe + t_tr), 2),
            'fps_full': round(n / max(1e-6, t_fe + t_as), 2),
        })
    df = pd.DataFrame(eff_rows)
    df.to_csv(STEP2_DIR / 'efficiency_compare.csv', index=False, encoding='utf-8-sig')
    print('\n=== EFFICIENCY COMPARE (RTX 5060 Ti, val22) ===')
    print(df.to_string(index=False))
    return df


def _eval_mode_on_val(mode, docs, maps_by_id, rgbs_by_id, bundles, return_preds=False):
    raw_rows = []
    iq_rows = []
    ig.fragments, ig.images, ig.endpoints, ig.branches = [], [], [], []
    inst_tp = inst_pred = inst_gt = 0
    inst_tp2 = 0
    link_same = link_cross = link_unk = 0
    preds_cache = {}
    per_img = {}

    for d in docs:
        iid = d['image_id']
        maps = maps_by_id[iid]
        rgb = rgbs_by_id[iid]
        hbs = []
        sel = {}
        base_paths = []
        if mode == 'seg_raw':
            ps = trace_prob_skeleton(maps['heat'][0], 0.35, 12.0)
            groups = [[p] for p in ps]
            flat_ps = ps
        elif mode == 'seg_a1_geom':
            base_paths = trace_prob_skeleton(maps['heat'][0], 0.35, 12.0)
            groups, gi = connect_paths(base_paths, maps, relation=None, threshold=0.5)
            sel = {(int(r['a']), int(r['b'])): bool(r['visible_bridge']) for r in gi.get('links', [])}
            flat_ps = [p for grp in groups for p in grp]
        elif mode == 'seg_anchored':
            with patch_segformer_tracing():
                rec = paired_eval.official(maps, rgb, bundles['seg'])
            base_paths = rec[0]
            sel = rec[3]
            groups = paired_eval.assemble(rec[0], rec[3], rec[-1])
            hbs = _extract_hidden_bridges(rec, bundles['seg'])
            flat_ps = [p for grp in groups for p in grp]
        elif mode == 'l4_raw':
            ps, _ = trace_maps(maps, 0.35, 12.0)
            groups = [[p] for p in ps]
            flat_ps = ps
        elif mode == 'l4_a1_geom':
            base_paths, _ = trace_maps(maps, 0.35, 12.0)
            groups, gi = connect_paths(base_paths, maps, relation=None, threshold=0.5)
            sel = {(int(r['a']), int(r['b'])): bool(r['visible_bridge']) for r in gi.get('links', [])}
            flat_ps = [p for grp in groups for p in grp]
        elif mode == 'l4_anchored':
            rec = paired_eval.official(maps, rgb, bundles['l4'])
            base_paths = rec[0]
            sel = rec[3]
            groups = paired_eval.assemble(rec[0], rec[3], rec[-1])
            hbs = _extract_hidden_bridges(rec, bundles['l4'])
            flat_ps = [p for grp in groups for p in grp]
        elif mode == 'l4_adaptive':
            rec = paired_eval.official(maps, rgb, bundles['l4'])
            for x in rec[4].values():
                x['guided'] = False
            _, ps_ada, sel_ada = next(adaptive.options(rec))
            base_paths = ps_ada
            sel = sel_ada
            groups = paired_eval.assemble(ps_ada, sel_ada, rec[-1])
            hbs = _extract_hidden_bridges((ps_ada, rec[1], rec[2], sel_ada, rec[4], rec[5]), bundles['l4'])
            flat_ps = [p for grp in groups for p in grp]
        else:
            raise ValueError(mode)

        # Official M0_formal / assembled detection + 19-image integrity
        q, _ = local_score(d, flat_ps)
        q['arc'] = sum(float(length(p)) for p in flat_ps)
        raw_rows.append(q)

        gt_wires = doc_to_gt_wires(d)
        iq = score_instance_quality(groups, gt_wires, tol=4.0)
        iq_rows.append(iq)

        # Official instance F1@4px & @2px
        if d['instances']:
            det = det_score_image(groups, p0_inputs.old.docs_to_truth(d), thresholds=(2, 4), width=d['width'], height=d['height'])['detection']
            inst_tp += det['4']['instance']['tp']
            inst_pred += det['4']['instance']['pred']
            inst_gt += det['4']['instance']['gt']
            inst_tp2 += det['2']['instance']['tp']
        else:
            inst_pred += len(groups)

        # Pre-assembly link ownership CWSR
        if sel and base_paths and d['instances']:
            own = [z[0] for z in g._assign_paths_to_gt(base_paths, d)]
            for e in sel:
                cat = links.category(own, e)
                if cat == 'same': link_same += 1
                elif cat == 'cross': link_cross += 1
                else: link_unk += 1

        if d['instances'] and '032001' not in iid:
            with patch.object(ig, 'pred', return_value=flat_ps):
                ig.evaluate(d, 0)

        per_img[iid] = {
            'iq': iq,
            'f1_2': round(100.0 * q['f1_2'], 2) if 'f1_2' in q else round(200.0 * (iq['p_hit_2'] / max(1, iq['n_pred_pts'])) * (iq['g_hit_2'] / max(1, iq['n_gt_pts'])) / max(1e-9, (iq['p_hit_2'] / max(1, iq['n_pred_pts'])) + (iq['g_hit_2'] / max(1, iq['n_gt_pts']))), 2) if iq['has_gt'] else None,
            'f1_4': round(100.0 * q['f1_4'], 2) if 'f1_4' in q else round(200.0 * (iq['p_hit_4'] / max(1, iq['n_pred_pts'])) * (iq['g_hit_4'] / max(1, iq['n_gt_pts'])) / max(1e-9, (iq['p_hit_4'] / max(1, iq['n_pred_pts'])) + (iq['g_hit_4'] / max(1, iq['n_gt_pts']))), 2) if iq['has_gt'] else None,
            'n_links': len(sel),
        }
        if return_preds:
            preds_cache[iid] = (groups, hbs, iq, per_img[iid]['f1_2'], per_img[iid]['f1_4'])

    a_ex = extra(raw_rows)
    b_ig = integrity_summary(0)
    iq_agg = aggregate_instance_quality(iq_rows, include_dists=True)
    known = link_same + link_cross
    row = {
        'mode': mode,
        'label': MODE_LABELS[mode],
        'f1_1': iq_agg['pt_f1_1'],
        'f1_2': round(100.0 * a_ex['f1_2'], 2),
        'f1_4': round(100.0 * a_ex['f1_4'], 2),
        'short4': round(100.0 * a_ex['short_recall4'], 2),
        'short_ex1854': round(100.0 * extra([x for x in raw_rows if '1854' not in x['image_id']])['short_recall4'], 2),
        'p2g_med': iq_agg['p2g_med'],
        'p2g_p90': iq_agg['p2g_p90'],
        'g2p_med': iq_agg['g2p_med'],
        'g2p_p90': iq_agg['g2p_p90'],
        'ig_complete': int(b_ig['complete']),
        'ig_multi': int(b_ig['multi']),
        'ig_gap': int(b_ig['gap']),
        'ig_dup': int(b_ig['dup']),
        'ep_hit': int(b_ig['hit']),
        'ep_med': round(float(b_ig['median']), 2),
        'ep_p90': round(float(b_ig['p90']), 2),
        'inst_f1_4': round(200.0 * inst_tp / max(1, inst_pred + inst_gt), 2),
        'inst_f1_2': round(200.0 * inst_tp2 / max(1, inst_pred + inst_gt), 2),
        'inst_complete_90': iq_agg['complete_90'],
        'inst_complete_90_pct': iq_agg['complete_90_pct'],
        'inst_complete_80': iq_agg['complete_80'],
        'inst_complete_80_pct': iq_agg['complete_80_pct'],
        'split_wires': iq_agg['split_wires'],
        'split_rate_pct': iq_agg['split_rate_pct'],
        'cross_wire_inst': iq_agg['cross_wire_inst'],
        'cross_wire_rate_pct': iq_agg['cross_wire_rate_pct'],
        'missed_wires': iq_agg['missed_wires'],
        'mean_pred_inst': iq_agg['mean_pred_inst'],
        'link_same': link_same,
        'link_cross': link_cross,
        'link_unk': link_unk,
        'link_cwsr_pct': round(100.0 * link_cross / known, 2) if known else 0.0,
        'snow14_paths': int(next(q['paths'] for q in raw_rows if 'snow_14' in q['image_id'])),
        'snow14_px': round(float(next(q['arc'] for q in raw_rows if 'snow_14' in q['image_id'])), 1),
        'snow15_paths': int(next(q['paths'] for q in raw_rows if 'snow_15' in q['image_id'])),
        'snow15_px': round(float(next(q['arc'] for q in raw_rows if 'snow_15' in q['image_id'])), 1),
        'cov_1854': round(100.0 * next(q['gt_covered4'] / q['gt_points'] for q in raw_rows if '1854' in q['image_id']), 2),
        'cov_063014': round(100.0 * next(q['gt_covered4'] / q['gt_points'] for q in raw_rows if '063014' in q['image_id']), 2),
        'cov_020214': round(100.0 * next(q['gt_covered4'] / q['gt_points'] for q in raw_rows if '020214' in q['image_id']), 2),
        'cov_031501': round(100.0 * next(q['gt_covered4'] / q['gt_points'] for q in raw_rows if '031501' in q['image_id']), 2),
    }
    return row, per_img, preds_cache


def eval_m4a_all(seg_model, l4_model, val_docs, bundles):
    suite, _ = p0_inputs.old.build_m4a_suite(val_docs)
    m4a_rows = []
    vis_m4a_cache = {}
    target_vis = {
        'M4A-Spacer': ['1854_20240520_050214_2_0_2_1', '20240519_063014_2_0_2_1'],
        'M4A-Glare': ['1854_20240520_050214_2_0_2_1', '20240520_020214_2_0_2_1'],
    }
    for reg, part in suite.items():
        # Precompute maps per regime
        seg_maps_reg = {iid: prob_to_maps(predict_segformer_prob(seg_model, rgb)) for iid, (rgb, _, _) in part.items()}
        l4_maps_reg = {iid: predict_maps(l4_model, rgb) for iid, (rgb, _, _) in part.items()}

        for mode in ['seg_raw', 'seg_a1_geom', 'seg_anchored', 'l4_raw', 'l4_a1_geom', 'l4_anchored']:
            eval_cuts = linked_cuts = edge_tp = edge_cross = edge_unk = 0
            ce_all, be_all, le_all, sv_all = [], [], [], []
            p_hit = p_tot = 0
            inst_tp = inst_pred = inst_gt = 0
            iq_rows = []
            for iid, (rgb, doc_vis, cuts) in part.items():
                maps = seg_maps_reg[iid] if mode.startswith('seg_') else l4_maps_reg[iid]
                hbs = []
                if mode == 'seg_raw':
                    ps = trace_prob_skeleton(maps['heat'][0], 0.35, 12.0)
                    groups = [[p] for p in ps]
                    info = {'base_paths': ps, 'links': []}
                elif mode == 'seg_a1_geom':
                    bp = trace_prob_skeleton(maps['heat'][0], 0.35, 12.0)
                    groups, gi = connect_paths(bp, maps, relation=None, threshold=0.5)
                    info = _legacy_to_info(bp, gi)
                elif mode == 'seg_anchored':
                    with patch_segformer_tracing():
                        rec = paired_eval.official(maps, rgb, bundles['seg'])
                    groups = paired_eval.assemble(rec[0], rec[3], rec[-1])
                    info = _links_to_info(rec[0], rec[3], rec[0])
                    hbs = _extract_hidden_bridges(rec, bundles['seg'])
                elif mode == 'l4_raw':
                    ps, _ = trace_maps(maps, 0.35, 12.0)
                    groups = [[p] for p in ps]
                    info = {'base_paths': ps, 'links': []}
                elif mode == 'l4_a1_geom':
                    bp, _ = trace_maps(maps, 0.35, 12.0)
                    groups, gi = connect_paths(bp, maps, relation=None, threshold=0.5)
                    info = _legacy_to_info(bp, gi)
                elif mode == 'l4_anchored':
                    rec = paired_eval.official(maps, rgb, bundles['l4'])
                    groups = paired_eval.assemble(rec[0], rec[3], rec[-1])
                    info = _links_to_info(rec[0], rec[3], rec[0])
                    hbs = _extract_hidden_bridges(rec, bundles['l4'])

                conf = bundles['seg']['conformal'] if mode == 'seg_anchored' else (bundles['l4']['conformal'] if mode == 'l4_anchored' else None)
                m = eval_m4a_v3_single(doc_vis, cuts, groups, info, conformal=conf)
                eval_cuts += m['eval_cuts']
                linked_cuts += m['linked_cuts']
                edge_tp += m['edge_tp']
                edge_cross += m['edge_cross_fp']
                ce_all.extend(m['ce']); be_all.extend(m['be']); le_all.extend(m['le'])
                p_hit += m['p_hit']; p_tot += m['p_tot']; sv_all.extend(m['sv'])

                det = det_score_image(groups, p0_inputs.old.docs_to_truth(doc_vis), thresholds=(4,), width=doc_vis['width'], height=doc_vis['height'])['detection']['4']['instance']
                inst_tp += det['tp']; inst_pred += det['pred']; inst_gt += det['gt']
                iq_rows.append(score_instance_quality(groups, doc_to_gt_wires(doc_vis), tol=4.0))

                if reg in target_vis and iid in target_vis[reg] and mode in ('seg_raw', 'seg_anchored', 'l4_anchored'):
                    boxes = []
                    for c in cuts:
                        pts_c = np.asarray(c.get('hidden_gt', []), dtype=np.float32)
                        if len(pts_c) >= 2:
                            x1, y1 = pts_c.min(axis=0) - 8
                            x2, y2 = pts_c.max(axis=0) + 8
                            boxes.append((int(x1), int(y1), int(x2), int(y2)))
                    vis_m4a_cache[(reg, iid, mode)] = (rgb, doc_vis, groups, hbs, boxes, m['linked_cuts'], m['eval_cuts'], m['edge_cross_fp'])

            rec_pct = 100.0 * linked_cuts / max(1, eval_cuts)
            prec_pct = 100.0 * edge_tp / max(1, edge_tp + edge_cross)
            ef1 = 2.0 * rec_pct * prec_pct / max(1e-9, rec_pct + prec_pct) if (edge_tp + edge_cross) else 0.0
            cwsr = 100.0 * edge_cross / max(1, edge_tp + edge_cross) if (edge_tp + edge_cross) else 0.0
            iq_agg = aggregate_instance_quality(iq_rows, include_dists=False)
            m4a_rows.append({
                'regime': reg, 'mode': mode,
                'eval_cuts': eval_cuts, 'linked_cuts': linked_cuts,
                'edge_recall_pct': round(rec_pct, 2),
                'edge_prec_pct': round(prec_pct, 2),
                'edge_f1_pct': round(ef1, 2),
                'link_tp': edge_tp, 'link_cross_fp': edge_cross,
                'link_cwsr_pct': round(cwsr, 2),
                'inst_f1_4': round(200.0 * inst_tp / max(1, inst_pred + inst_gt), 2),
                'complete_90': iq_agg['complete_90'],
                'split_wires': iq_agg['split_wires'],
                'cross_wire_inst': iq_agg['cross_wire_inst'],
                'cat_mean_px': round(float(np.mean(ce_all)), 3) if ce_all else float('nan'),
                'bez_mean_px': round(float(np.mean(be_all)), 3) if be_all else float('nan'),
                'lin_mean_px': round(float(np.mean(le_all)), 3) if le_all else float('nan'),
                'picp_90': round(100.0 * p_hit / p_tot, 1) if p_tot else float('nan'),
                'mean_sigma90_px': round(float(np.mean(sv_all)), 2) if sv_all else float('nan'),
            })
    df = pd.DataFrame(m4a_rows)
    df.to_csv(STEP2_DIR / 'm4a_2x2_summary.csv', index=False, encoding='utf-8-sig')
    print('\n=== M4A CONTROLLED OCCLUSION SUMMARY (Seed 0, 57 scenes) ===')
    print(df[['regime', 'mode', 'edge_recall_pct', 'edge_f1_pct', 'link_cwsr_pct', 'link_cross_fp', 'inst_f1_4', 'complete_90', 'cat_mean_px', 'picp_90']].to_string(index=False))
    return df, vis_m4a_cache


def render_step2_visuals(val_docs, rgbs_by_id, seg_maps_val, l4_maps_val, preds_by_mode, vis_m4a_cache):
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    PANELS_DIR.mkdir(parents=True, exist_ok=True)
    doc_by_id = {d['image_id']: d for d in val_docs}

    def _badge(lbl, iq, f1_2):
        if iq['has_gt'] == 0:
            return f"{lbl} | 空图 假={iq['n_pred_inst']} ({iq['empty_fp_arc']:.0f}px)"
        return f"{lbl} | 实例={iq['n_pred_inst']} 完整={iq['complete_90']}/{iq['n_eval_gt']} 分裂={iq['split_wires']} 串线={iq['cross_wire_inst']} F1@2={f1_2:.1f}%"

    # 1. Main 4x5 dense parallel showcase
    key_ids = [
        ('1854_20240520_050214_2_0_2_1', '1854 · 密集 33 根平行导线'),
        ('20240520_020214_2_0_2_1', '020214 · 密集多线与塔头跳线'),
        ('20240519_063014_2_0_2_1', '063014 · 复杂建筑背景干扰'),
        ('20240520_031501_2_0_2_1', '031501 · 低照度暗夜场景'),
    ]
    rows_4x5 = []
    for iid, title_tag in key_ids:
        rgb = rgbs_by_id[iid]
        d = doc_by_id[iid]
        gt_w = doc_to_gt_wires(d)
        cols = [draw_badge(render_multicolor_instances(rgb, [[w] for w in gt_w], line_w=2), f'GT | {len(gt_w)} 根', font_size=14)]
        for mk, sl in [('seg_raw', 'SegRaw'), ('seg_anchored', 'Seg+BV'), ('l4_raw', 'L4Raw'), ('l4_anchored', 'L4+BV')]:
            grps, hbs, iq, f1_2, _ = preds_by_mode[mk][iid]
            im = render_multicolor_instances(rgb, grps, line_w=2, hidden_bridges=hbs, bridge_colors=match_bridge_colors(grps, hbs) if hbs else None)
            cols.append(draw_badge(im, _badge(sl, iq, f1_2), font_size=13))
        rows_4x5.append((title_tag, cols))

    compose_grid(
        '监控确认版 val22 多色实例对比：SegFormer-B0 vs ThinLine-HRNet (L4_v2) × BV-PhysCat',
        ['真值实例 (GT)', 'SegFormer-B0 raw', 'SegFormer-B0 + BV-PhysCat', 'ThinLine-HRNet (L4_v2) raw', 'ThinLine-HRNet + BV-PhysCat'],
        rows_4x5,
        VIS_DIR / 'val22_dense_parallel_showcase.png',
        panel_w=420,
        subtitle='每根导线独立亮色；虚线为 BV-PhysCat 跨缺口连接。Seed 0，同份 train64 + B3 train1492 训练，关联器严格 train64 五折标定。',
    )

    # 2. Dedicated zoom-in on 1854 dense parallel bundle (heat + multi-color instances)
    iid_1854 = '1854_20240520_050214_2_0_2_1'
    rgb18 = rgbs_by_id[iid_1854]
    h, w = rgb18.shape[:2]
    # Auto-locate densest horizontal band of GT wires
    gt18 = doc_to_gt_wires(doc_by_id[iid_1854])
    all_pts = np.concatenate(gt18, axis=0)
    cx = int(np.median(all_pts[:, 0]))
    cy = int(np.median(all_pts[:, 1]))
    cw, ch = min(280, w), min(210, h)
    x1 = max(0, min(w - cw, cx - cw // 2))
    y1 = max(0, min(h - ch, cy - ch // 2))
    x2, y2 = x1 + cw, y1 + ch

    def _heat_vis(prob, box, lbl):
        crop = prob[box[1]:box[3], box[0]:box[2]]
        hm = cv2.applyColorMap(np.clip(crop * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
        return draw_badge(Image.fromarray(hm).resize((cw * 2, ch * 2), Image.Resampling.NEAREST), lbl, font_size=16)

    def _inst_crop(grps, hbs, box, lbl):
        full = render_multicolor_instances(rgb18, grps, line_w=2, dim=0.52, hidden_bridges=hbs, bridge_colors=match_bridge_colors(grps, hbs) if hbs else None)
        return draw_badge(full.crop(box).resize((cw * 2, ch * 2), Image.Resampling.NEAREST), lbl, font_size=16)

    box = (x1, y1, x2, y2)
    z_rows = [
        ('热力响应图（放大 2×）', [
            draw_badge(Image.fromarray(rgb18).crop(box).resize((cw * 2, ch * 2), Image.Resampling.BICUBIC), f'原图局部 [{x1}:{x2}, {y1}:{y2}]', font_size=16),
            _heat_vis(seg_maps_val[iid_1854]['heat'][0], box, 'SegFormer-B0 概率图 (1/4 上采样)'),
            _heat_vis(l4_maps_val[iid_1854]['heat'][0], box, 'ThinLine-HRNet (L4_v2) 概率图 (1/1 全分辨)'),
        ]),
        ('多色实例输出（放大 2×）', [
            _inst_crop([[ww] for ww in gt18], [], box, 'GT 平行导线真值'),
            _inst_crop(preds_by_mode['seg_anchored'][iid_1854][0], preds_by_mode['seg_anchored'][iid_1854][1], box, 'SegFormer-B0 + BV-PhysCat'),
            _inst_crop(preds_by_mode['l4_anchored'][iid_1854][0], preds_by_mode['l4_anchored'][iid_1854][1], box, 'ThinLine-HRNet + BV-PhysCat'),
        ]),
    ]
    compose_grid(
        '1854 密集平行导线局部分辨率放大对比（1/4 上采样粘连 vs 1/1 全分辨率分离）',
        ['原图 / 真值局部', 'SegFormer-B0（~3.7M，1/4 步长）', 'ThinLine-HRNet L4_v2（13.53M，1/1 步长）'],
        z_rows,
        VIS_DIR / 'val22_1854_zoom_adhesion.png',
        panel_w=520,
        subtitle='同一 280×210 密集束区域放大 2 倍。观察相邻平行子导线在热力响应谷值处的分离度及实例着色是否发生粘连/串线。',
    )

    # 3. M4A controlled occlusion recovery showcase
    m4a_rows = []
    for (reg, iid, title_tag) in [
        ('M4A-Spacer', '1854_20240520_050214_2_0_2_1', 'M4A-Spacer · 1854 间隔棒遮挡'),
        ('M4A-Spacer', '20240519_063014_2_0_2_1', 'M4A-Spacer · 063014 建筑+间隔棒'),
        ('M4A-Glare', '1854_20240520_050214_2_0_2_1', 'M4A-Glare · 1854 强光过曝断裂'),
        ('M4A-Glare', '20240520_020214_2_0_2_1', 'M4A-Glare · 020214 强光过曝断裂'),
    ]:
        if (reg, iid, 'seg_raw') not in vis_m4a_cache:
            continue
        rgb, doc_vis, _, _, boxes, _, _, _ = vis_m4a_cache[(reg, iid, 'seg_raw')]
        cols = [draw_badge(render_multicolor_instances(rgb, [[w] for w in doc_to_gt_wires(doc_vis)], line_w=2, occlusion_boxes=boxes), 'GT (黄框=遮挡区)', font_size=14)]
        for mk, lbl in [('seg_raw', 'SegRaw'), ('seg_anchored', 'Seg+BV'), ('l4_anchored', 'L4+BV')]:
            _, _, grps, hbs, boxes, lc, ec, xc = vis_m4a_cache[(reg, iid, mk)]
            im = render_multicolor_instances(
                rgb, grps, line_w=2, hidden_bridges=hbs,
                bridge_colors=match_bridge_colors(grps, hbs) if hbs else None,
                draw_band=(mk != 'seg_raw'),
                occlusion_boxes=boxes,
            )
            cols.append(draw_badge(im, f'{lbl} | 恢复={lc}/{ec} 误连={xc}', font_size=14))
        m4a_rows.append((title_tag, cols))

    if m4a_rows:
        compose_grid(
            'M4A 受控遮挡/过曝下同一导线恢复与不确定度带可视化（Seed 0）',
            ['遮挡后真值 (黄框=合成遮挡)', 'SegFormer-B0 raw (无恢复)', 'SegFormer-B0 + BV-PhysCat', 'ThinLine-HRNet + BV-PhysCat'],
            m4a_rows,
            VIS_DIR / 'm4a_occlusion_recovery_showcase.png',
            panel_w=460,
            subtitle='虚线 = 同色跨缺口预测桥；半透明阴影带 = 保形 90% 不确定度区间（PICP@90%）。',
        )

    # 4. Offline HTML gallery for all 22 val22 images
    items_js = []
    for d in val_docs:
        iid = d['image_id']
        rgb = rgbs_by_id[iid]
        gt_w = doc_to_gt_wires(d)
        cols = [draw_badge(render_multicolor_instances(rgb, [[w] for w in gt_w], line_w=2), f'GT | {len(gt_w)} 根', font_size=13)]
        for mk, sl in [('seg_raw', 'SegRaw'), ('seg_anchored', 'Seg+BV'), ('l4_anchored', 'L4+BV')]:
            grps, hbs, iq, f1_2, _ = preds_by_mode[mk][iid]
            im = render_multicolor_instances(rgb, grps, line_w=2, hidden_bridges=hbs, bridge_colors=match_bridge_colors(grps, hbs) if hbs else None)
            cols.append(draw_badge(im, _badge(sl, iq, f1_2), font_size=12))
        pw = 440
        ph = int(round(rgb.shape[0] * pw / rgb.shape[1]))
        strip = Image.new('RGB', (pw * 4 + 12, ph), (15, 23, 35))
        for ci, im in enumerate(cols):
            strip.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (ci * (pw + 4), 0))
        strip.save(PANELS_DIR / f'{iid}.jpg', quality=88)
        items_js.append({
            'id': iid,
            'gt_n': len(gt_w),
            'seg_raw_comp': preds_by_mode['seg_raw'][iid][2]['complete_90'],
            'seg_anc_comp': preds_by_mode['seg_anchored'][iid][2]['complete_90'],
            'l4_anc_comp': preds_by_mode['l4_anchored'][iid][2]['complete_90'],
            'seg_anc_cross': preds_by_mode['seg_anchored'][iid][2]['cross_wire_inst'],
            'l4_anc_cross': preds_by_mode['l4_anchored'][iid][2]['cross_wire_inst'],
        })

    html = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>监控确认版 val22 多色实例对比图册</title>
<style>
  body {{ font-family:"Microsoft YaHei",sans-serif; background:#0f1723; color:#e6eef8; margin:0; padding:18px; }}
  h1 {{ font-size:20px; margin:0 0 6px; }}
  .sub {{ color:#9eb3c9; font-size:13px; margin-bottom:14px; }}
  .card {{ background:#162233; border:1px solid #263952; border-radius:10px; padding:10px; margin-bottom:14px; }}
  .meta {{ display:flex; justify-content:space-between; font-size:13px; color:#c8d8ea; margin-bottom:8px; }}
  img {{ width:100%; height:auto; border-radius:6px; display:block; }}
</style></head>
<body>
<h1>监控确认版 val22 全部 22 图多色实例对比（SegFormer-B0 vs ThinLine-HRNet + BV-PhysCat）</h1>
<div class="sub">Seed 0 · 固定 train64 + B3 train1492 训练 · BV-PhysCat 仅在 train64 五折标定 · 14 张私有测试图全程封存。</div>
<div id="list"></div>
<script>
const ITEMS = {json.dumps(items_js, ensure_ascii=False)};
ITEMS.sort((a,b) => (b.l4_anc_comp - b.seg_raw_comp) - (a.l4_anc_comp - a.seg_raw_comp) || b.gt_n - a.gt_n);
document.getElementById('list').innerHTML = ITEMS.map(it => `
  <div class="card">
    <div class="meta"><b>${{it.id}} (GT=${{it.gt_n}})</b><span>SegRaw完整=${{it.seg_raw_comp}} | Seg+BV完整=${{it.seg_anc_comp}} 串线=${{it.seg_anc_cross}} | L4+BV完整=${{it.l4_anc_comp}} 串线=${{it.l4_anc_cross}}</span></div>
    <img loading="lazy" src="panels/${{it.id}}.jpg">
  </div>`).join('');
</script></body></html>"""
    (STEP2_DIR / 'index.html').write_text(html, encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['all', 'train', 'eval'], default='all')
    args = ap.parse_args()

    STEP2_DIR.mkdir(parents=True, exist_ok=True)
    verify_frozen_integrity()
    prot_before = protected_hashes()
    train_docs, val_docs, pool, weak_access, _ = verify_splits_and_load()

    seg_model, train_sum = train_segformer_monitor(train_docs, pool, weak_access)
    if args.phase == 'train':
        return

    seg_bundle = fit_segformer_bundle(seg_model, train_docs)

    # Load frozen ThinLine-HRNet L4_v2 Seed 0
    assert sha256_file(L4_CKPT) == L4_CKPT_SHA, 'L4_v2 checkpoint SHA mismatch!'
    assert sha256_file(L4_FIT) == L4_FIT_SHA, 'L4_v2 fit.pkl SHA mismatch!'
    set_seed(0)
    l4_model = ThinLineHRNetDetector(pretrained=False)
    l4_model.load_state_dict(torch.load(L4_CKPT, map_location='cpu', weights_only=True))
    l4_model = l4_model.cuda().eval()
    l4_bundle = p0_inputs.load(L4_FIT)
    bundles = {'seg': seg_bundle, 'l4': l4_bundle}

    # Efficiency benchmark
    measure_efficiency(seg_model, l4_model, val_docs, seg_bundle, l4_bundle)

    # Precompute val22 maps
    rgbs_by_id = {d['image_id']: np.array(Image.open(d['image_path']).convert('RGB')) for d in val_docs}
    seg_maps_val = {iid: prob_to_maps(predict_segformer_prob(seg_model, rgb)) for iid, rgb in rgbs_by_id.items()}
    l4_maps_val = {iid: predict_maps(l4_model, rgb) for iid, rgb in rgbs_by_id.items()}

    # Evaluate val22 2x2+A1+adaptive
    val_rows = []
    per_img_flat = []
    preds_by_mode = {}
    for mode in MODES:
        maps_dict = seg_maps_val if mode.startswith('seg_') else l4_maps_val
        row, pimg, pcache = _eval_mode_on_val(mode, val_docs, maps_dict, rgbs_by_id, bundles, return_preds=(mode in ('seg_raw', 'seg_anchored', 'l4_raw', 'l4_anchored')))
        val_rows.append(row)
        if pcache:
            preds_by_mode[mode] = pcache
        for iid, info in pimg.items():
            iq = info['iq']
            per_img_flat.append({
                'mode': mode, 'image_id': iid, 'n_gt_wires': iq['n_gt_wires'],
                'n_pred_inst': iq['n_pred_inst'], 'complete_90': iq['complete_90'],
                'split_wires': iq['split_wires'], 'cross_wire_inst': iq['cross_wire_inst'],
                'f1_2': info['f1_2'], 'f1_4': info['f1_4'], 'n_links': info['n_links'],
            })

    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(STEP2_DIR / 'val22_2x2_summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(per_img_flat).to_csv(STEP2_DIR / 'val22_per_image.csv', index=False, encoding='utf-8-sig')

    print('\n=== STEP 2: SURVEILLANCE val22 2x2 SUMMARY (Seed 0) ===')
    cols_v = ['mode', 'f1_1', 'f1_2', 'f1_4', 'short4', 'ig_complete', 'ig_multi', 'ig_gap', 'inst_f1_4', 'inst_complete_90', 'split_wires', 'cross_wire_inst', 'link_cwsr_pct', 'snow15_px']
    print(val_df[cols_v].to_string(index=False))

    # M4A evaluation (57 occlusion scenes)
    m4a_df, vis_m4a_cache = eval_m4a_all(seg_model, l4_model, val_docs, bundles)

    # Render showcase PNGs + HTML gallery
    render_step2_visuals(val_docs, rgbs_by_id, seg_maps_val, l4_maps_val, preds_by_mode, vis_m4a_cache)

    assert protected_hashes() == prot_before, 'Protected hashes changed!'
    verify_frozen_integrity()

    meta = {
        'train_summary': train_sum,
        'l4_ckpt_sha256': L4_CKPT_SHA,
        'l4_fit_sha256': L4_FIT_SHA,
        'seg_fit_sha256': sha256_file(SEG_DIR / 'train64_fit.pkl'),
        'seg_tau_link': float(seg_bundle['tau_link']),
        'seg_tau_vis': float(seg_bundle['tau_vis']),
        'protected_hashes_ok': True,
        'frozen_integrity_ok': True,
        'sealed_test14_accessed': False,
    }
    (STEP2_DIR / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Step 2 DONE] -> {STEP2_DIR}', flush=True)


if __name__ == '__main__':
    main()
