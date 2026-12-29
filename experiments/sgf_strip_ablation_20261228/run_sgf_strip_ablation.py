"""Task B: Same-backbone ConvNeXt-Tiny (L3) 2x2 factorial component ablation:
  L3_base       (SGF=False, Strip=False, 13.514M) — reuse frozen Seed 0
  L3_sgf_only   (SGF=True,  Strip=False, 13.520M, +5,832)  — train paired Seed 0
  L3_strip_only (SGF=False, Strip=True,  13.524M, +10,688) — train paired Seed 0
  L4_full       (SGF=True,  Strip=True,  13.530M, +16,520) — reuse frozen Seed 0

Exact same training protocol, crop plan (crops_512_seed0.json), LR schedule, and
evaluation metrics as light_hr_3seeds_run.py.
Never touches sealed test14 or TTPLA test220.
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'
CMP_DIR = EX / 'segformer_instance_compare_20261228'

for _p in reversed([
    str(CMP_DIR),
    str(P),
    str(SRC),
    str(TOOLS),
    str(EX / 'short_cross_20261226'),
    str(EX / 'c2f_corridor_img61_20261226'),
    str(EX / 'ext_val15_prep_20261226'),
    str(EX / 'ttpla_zeroshot_20261226'),
    str(P / 'ttcache' / 'vendor'),
]):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from b0_freeze import read, set_seed, state_digest
from bv_physcat_v3_run import eval_m4a_v3_single
from data import sha256
from detection_metrics import score_image as det_score_image
from dred_frontend_run import (
    AdaptiveManualStore,
    B3WeakPoolAccess,
    batch_tensors_v2,
    crop_patch_512,
    load_confirmed_splits,
    weak_loss,
)
from light_hr_frontend_run import (
    AnisotropicStripRefine,
    CONVNEXT_WEIGHTS,
    ConvNeXtTinyHRDetector,
    SemanticGatedFusion,
    ThinLineHRNetDetector,
    make_optimizer,
)
from local_data import sample_line
from local_graph import length, trace_maps
from local_model import local_loss, predict_maps
from local_run import dump
from reeval_b0_full import extra, ig, integrity_summary, score_image as local_score
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes

import inputs as p0_inputs
sys.path.insert(0, str(P))
import links
import paired_eval
assert Path(p0_inputs.__file__).resolve().parent == P
assert Path(paired_eval.__file__).resolve().parent == P
assert Path(links.__file__).resolve().parent == P

C01_3S_DIR = EX / 'c0_c1_3seeds_v1_20261225'
SEED0_DRED_DIR = EX / 'dred_frontend_v1_seed0_20261224'
SEED0_LHR_DIR = EX / 'light_hr_frontend_v1_seed0_20261225'
LHR_3S_DIR = EX / 'light_hr_3seeds_v1_20261225'
UPDATED_TARGETS_RO = SEED0_DRED_DIR / 'updated_targets'
MANUAL_CACHE_RO = SEED0_DRED_DIR / 'manual_cache'

CROP0_SHA = '6b51318ea10999868b1df9d850ba262a7dcca4f8277d842aaa6b583ecab9f5e6'
L3_BASE_CKPT = SEED0_LHR_DIR / 'L3_convnext_t_hr' / 'fine_phase2.pt'
L3_BASE_STATE_SHA = 'a001754e383d4275d8db03d9f43c388deb8a1db60f9991fdce7a9169dbb95ff2'
L4_FULL_CKPT = LHR_3S_DIR / 'seed0' / 'L4_thinline_hrnet' / 'fine_phase2.pt'
L4_FULL_STATE_SHA = '346fb5461e73fc24ac99e6117d4a1f1a6dcc4517ef54ceaf4aa09f166e38dcb7'

ARMS = ('L3_base', 'L3_sgf_only', 'L3_strip_only', 'L4_full')


# ==============================================================================
# 1. Exact 2x2 Single-Factor Variants of ConvNeXtTinyHRDetector
# ==============================================================================

class ConvNeXtTinySGFOnlyDetector(ConvNeXtTinyHRDetector):
    """Exact single-factor variant: adds ONLY SemanticGatedFusion at 1/2 and 1/1 (+5,832 params)."""
    def __init__(self, pretrained: bool = True):
        super().__init__(pretrained=pretrained)
        self.sgf_half = SemanticGatedFusion(sem_ch=96, hr_ch=48)
        self.sgf_full = SemanticGatedFusion(sem_ch=48, hr_ch=24)

    def forward(self, rgb: torch.Tensor, return_gates: bool = False):
        f1, f2, c2, c3, c4 = self._encode(rgb)
        z3 = self.u3(torch.cat([c3, F.interpolate(c4, size=c3.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z2 = self.u2(torch.cat([c2, F.interpolate(z3, size=c2.shape[-2:], mode='bilinear', align_corners=False)], 1))

        z2_up = F.interpolate(z2, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        h_in, g_half = self.sgf_half(f2, z2_up)
        z1_h = self.u1_half(h_in)

        z1h_up = F.interpolate(z1_h, size=f1.shape[-2:], mode='bilinear', align_corners=False)
        f_in, g_full = self.sgf_full(f1, z1h_up)
        z1 = self.u1_full(f_in)

        out = self.head(z1)
        res = {'heat': out[:, :1], 'direction': out[:, 1:3], 'offset': out[:, 3:5], 'embedding': out[:, 5:]}
        if return_gates:
            return res, (g_half, g_full)
        return res


class ConvNeXtTinyStripOnlyDetector(ConvNeXtTinyHRDetector):
    """Exact single-factor variant: adds ONLY AnisotropicStripRefine at 1/2 and 1/1 (+10,688 params)."""
    def __init__(self, pretrained: bool = True):
        super().__init__(pretrained=pretrained)
        self.strip_half = AnisotropicStripRefine(channels=48, mid=24, k_hv=9, k_diag=7, use_diag=True)
        self.strip_full = AnisotropicStripRefine(channels=32, mid=16, k_hv=9, use_diag=False)

    def forward(self, rgb: torch.Tensor):
        f1, f2, c2, c3, c4 = self._encode(rgb)
        z3 = self.u3(torch.cat([c3, F.interpolate(c4, size=c3.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z2 = self.u2(torch.cat([c2, F.interpolate(z3, size=c2.shape[-2:], mode='bilinear', align_corners=False)], 1))

        z1_h = self.strip_half(self.u1_half(torch.cat([f2, F.interpolate(z2, size=f2.shape[-2:], mode='bilinear', align_corners=False)], 1)))
        z1 = self.strip_full(self.u1_full(torch.cat([f1, F.interpolate(z1_h, size=f1.shape[-2:], mode='bilinear', align_corners=False)], 1)))

        out = self.head(z1)
        return {'heat': out[:, :1], 'direction': out[:, 1:3], 'offset': out[:, 3:5], 'embedding': out[:, 5:]}


def build_arm_model(arm: str, pretrained: bool = True) -> nn.Module:
    if arm == 'L3_base':
        return ConvNeXtTinyHRDetector(pretrained=pretrained)
    if arm == 'L3_sgf_only':
        return ConvNeXtTinySGFOnlyDetector(pretrained=pretrained)
    if arm == 'L3_strip_only':
        return ConvNeXtTinyStripOnlyDetector(pretrained=pretrained)
    if arm == 'L4_full':
        return ThinLineHRNetDetector(pretrained=pretrained)
    raise ValueError(f'Unknown arm: {arm}')


def self_test():
    """CPU-safe verification of exact architecture deltas, zero-init gates, and optimizer partitions."""
    torch.manual_seed(0)
    base = build_arm_model('L3_base', pretrained=False).eval()
    sgf = build_arm_model('L3_sgf_only', pretrained=False).eval()
    strip = build_arm_model('L3_strip_only', pretrained=False).eval()
    full = build_arm_model('L4_full', pretrained=False).eval()

    n_b = sum(p.numel() for p in base.parameters())
    n_g = sum(p.numel() for p in sgf.parameters())
    n_s = sum(p.numel() for p in strip.parameters())
    n_f = sum(p.numel() for p in full.parameters())
    assert n_g - n_b == 5832, f'Expected +5832 for SGF, got {n_g - n_b}'
    assert n_s - n_b == 10688, f'Expected +10688 for Strip, got {n_s - n_b}'
    assert n_f - n_b == 16520, f'Expected +16520 for Full, got {n_f - n_b}'
    print(f'[PASS] param counts: base={n_b:,} sgf=+{n_g-n_b:,} strip=+{n_s-n_b:,} full=+{n_f-n_b:,}')

    # Verify zero-init gate identity == 1.0 and forward shapes
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        o_g, (gh, gf) = sgf(x, return_gates=True)
        assert float((gh - 1.0).abs().max()) == 0.0 and float((gf - 1.0).abs().max()) == 0.0
        for name, m in [('L3_base', base), ('L3_sgf_only', sgf), ('L3_strip_only', strip), ('L4_full', full)]:
            o = m(x)
            assert o['heat'].shape == (1, 1, 128, 128)
            assert o['direction'].shape == (1, 2, 128, 128)
            assert o['offset'].shape == (1, 2, 128, 128)
            assert o['embedding'].shape == (1, 8, 128, 128)
            _, nbb, noth = make_optimizer(m)
            assert nbb > 0 and noth > 0
    print('[PASS] zero-init gate==1.0, output shapes, and make_optimizer partitions OK')

    # Verify reusable frozen checkpoints exist & match state_digest
    assert L3_BASE_CKPT.exists(), L3_BASE_CKPT
    assert L4_FULL_CKPT.exists(), L4_FULL_CKPT
    assert state_digest(torch.load(L3_BASE_CKPT, map_location='cpu', weights_only=True)) == L3_BASE_STATE_SHA
    assert state_digest(torch.load(L4_FULL_CKPT, map_location='cpu', weights_only=True)) == L4_FULL_STATE_SHA
    assert sha256(C01_3S_DIR / 'seed0' / 'crops_512_seed0.json') == CROP0_SHA
    print('[PASS] frozen L3_base, L4_full, and crops_512_seed0.json digests verified')


# ==============================================================================
# 2. Exact Paired Training Loop (faithful copy of light_hr_3seeds_run.py)
# ==============================================================================

def train_or_load_arm(arm: str, seed: int, train_docs_by_id, weak_access, std_store):
    if seed == 0 and arm == 'L3_base':
        m = build_arm_model(arm, pretrained=False)
        sd = torch.load(L3_BASE_CKPT, map_location='cpu', weights_only=True)
        assert state_digest(sd) == L3_BASE_STATE_SHA
        m.load_state_dict(sd, strict=True)
        info = read(L3_BASE_CKPT.parent / 'train_summary.json')
        return m.cuda().eval(), info
    if seed == 0 and arm == 'L4_full':
        m = build_arm_model(arm, pretrained=False)
        sd = torch.load(L4_FULL_CKPT, map_location='cpu', weights_only=True)
        assert state_digest(sd) == L4_FULL_STATE_SHA
        m.load_state_dict(sd, strict=True)
        info = read(L4_FULL_CKPT.parent / 'train_summary.json')
        return m.cuda().eval(), info

    dest = OUT / f'seed{seed}' / arm
    ckpt = dest / 'fine_phase2.pt'
    sum_p = dest / 'train_summary.json'
    if ckpt.exists() and sum_p.exists():
        info = read(sum_p)
        sd = torch.load(ckpt, map_location='cpu', weights_only=True)
        assert state_digest(sd) == info['final_state_sha256']
        assert info['pretrain_skips'] == 0 and info['fine_skips'] == 0
        m = build_arm_model(arm, pretrained=False)
        m.load_state_dict(sd, strict=True)
        print(f'[REUSE] {arm} s{seed} verified from {dest}', flush=True)
        return m.cuda().eval(), info

    crops_file = C01_3S_DIR / f'seed{seed}' / f'crops_512_seed{seed}.json'
    assert crops_file.exists(), f'Missing crop plan: {crops_file}'
    if seed == 0:
        assert sha256(crops_file) == CROP0_SHA
    plans = read(crops_file)
    dest.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model = build_arm_model(arm, pretrained=True).cuda()
    initial_sha = state_digest(model.state_dict())
    t0 = time.time()

    # Phase 0: 5 epochs B3 weak pretraining (935 updates)
    opt, _, _ = make_optimizer(model)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    pre_updates = pre_skips = 0
    with (dest / 'phase0.jsonl').open('w', encoding='utf-8') as log:
        for ep, specs in enumerate(plans['pretrain'], 1):
            factor = min(1, ep) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (ep - 1) / 4)))
            for pg, lr in zip(opt.param_groups, [5e-5, 5e-4]):
                pg['lr'] = lr * factor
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
                        raise FloatingPointError(f'{arm} s{seed} nonfinite pretrain loss')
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
            log.write(json.dumps({'epoch': ep, 'steps': ep_stats}) + '\n')
            log.flush()
            print(f'[{arm} s{seed}] PRE ep {ep}/5 loss={np.mean([s["loss"] for s in ep_stats]):.4f} skips={pre_skips} t={time.time()-t0:.0f}s', flush=True)
    torch.save(model.state_dict(), dest / 'pretrain.pt')
    pre_sec = time.time() - t0

    # Phase 1 & 2: 2 x 100 epochs dual-pool replay fine-tuning (1600 updates)
    fine_updates = fine_skips = 0
    weak_replay_weight = 0.3
    for phase_idx in (0, 1):
        phase_num = phase_idx + 1
        set_seed(seed)
        opt, _, _ = make_optimizer(model)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        with (dest / f'phase{phase_num}.jsonl').open('w', encoding='utf-8') as log:
            for ep, step_list in enumerate(plans['fine'][phase_idx], 1):
                factor = min(1, ep / 5) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, ep - 5) / 95)))
                for pg, lr in zip(opt.param_groups, [5e-5, 5e-4]):
                    pg['lr'] = lr * factor
                ep_stats = []
                for step_spec in step_list:
                    m_specs = step_spec['manual']
                    w_specs = step_spec['weak']
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    ml_val = 0.0
                    for m0 in (0, 4):
                        sub_m = m_specs[m0:m0 + 4]
                        ppm = [crop_patch_512(std_store.get(train_docs_by_id[s['image_id']]), s['crop'][0], s['crop'][1], size=512, is_weak=False) for s in sub_m]
                        xm, tm = batch_tensors_v2(ppm)
                        with torch.autocast('cuda', dtype=torch.float16):
                            om = model(xm)
                            lm, _ = local_loss(om, tm)
                            lm = lm * 0.5
                        if not torch.isfinite(lm):
                            raise FloatingPointError(f'{arm} s{seed} nonfinite manual loss')
                        scaler.scale(lm).backward()
                        ml_val += float(lm.detach())
                    ppw = [crop_patch_512(weak_access.get(s['image_id']), s['crop'][0], s['crop'][1], size=512, is_weak=True) for s in w_specs]
                    ww = [s['weight'] for s in w_specs]
                    xw, tw = batch_tensors_v2(ppw)
                    with torch.autocast('cuda', dtype=torch.float16):
                        ow = model(xw)
                        lw = weak_loss(ow, tw, ww) * weak_replay_weight
                    if not torch.isfinite(lw):
                        raise FloatingPointError(f'{arm} s{seed} nonfinite weak loss')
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
                    print(f'[{arm} s{seed}] FINE p{phase_num} ep={ep}/100 mloss={np.mean([s["mloss"] for s in ep_stats]):.4f} '
                          f'wloss={np.mean([s["wloss"] for s in ep_stats]):.4f} skips={fine_skips} t={time.time()-t0:.0f}s', flush=True)
        torch.save(model.state_dict(), dest / f'fine_phase{phase_num}.pt')

    assert pre_updates == 935 and fine_updates == 1600
    assert pre_skips == 0 and fine_skips == 0, f'{arm} s{seed} had skips: pre={pre_skips} fine={fine_skips}'
    total_sec = time.time() - t0
    info = dict(
        arm=arm, seed=seed, crop_size=512, lr_schedule='exact_B0_Full_aligned',
        adaptive_target=False, use_skel_loss=False, use_conv_loss=False,
        weak_replay_weight=0.3,
        params_M=round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        initial_state_sha256=initial_sha,
        pretrain_state_sha256=state_digest(torch.load(dest / 'pretrain.pt', map_location='cpu', weights_only=True)),
        final_state_sha256=state_digest(model.state_dict()),
        pretrain_updates=pre_updates, pretrain_skips=pre_skips,
        fine_updates=fine_updates, fine_skips=fine_skips,
        pretrain_seconds=round(pre_sec, 1), total_seconds=round(total_sec, 1),
        plan_sha256=sha256(crops_file),
    )
    dump(dest / 'train_summary.json', info)
    print(f'[{arm} s{seed}] TRAIN DONE in {total_sec/60:.1f} min, skips=0', flush=True)
    return model.eval(), info


# ==============================================================================
# 3. Module Activation Audit + Full val22/M4A Evaluation + 2x2 Decomposition
# ==============================================================================

def _audit_modules(arm: str, model: nn.Module, rgbs_val: list[np.ndarray]) -> dict:
    st = {'arm': arm, 'params': int(sum(p.numel() for p in model.parameters()))}
    if hasattr(model, 'sgf_half'):
        st['sgf_half_w_norm'] = round(float(model.sgf_half.gate_conv.weight.detach().norm()), 4)
        st['sgf_full_w_norm'] = round(float(model.sgf_full.gate_conv.weight.detach().norm()), 4)
        gh_m, gf_m = [], []
        model.eval()
        with torch.inference_mode():
            for rgb in rgbs_val[:6]:
                x = torch.from_numpy(rgb.copy()).cuda().permute(2, 0, 1)[None].float() / 255.0
                mu = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
                sd = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
                x = (x - mu) / sd
                h, w = x.shape[-2:]
                ph, pw = (-h) % 16, (-w) % 16
                if ph or pw:
                    x = F.pad(x, (0, pw, 0, ph), mode='reflect')
                _, (gh, gf) = model(x, return_gates=True)
                gh_m.append(float(gh.mean()))
                gf_m.append(float(gf.mean()))
        st['sgf_half_gate_mean'] = round(float(np.mean(gh_m)), 4)
        st['sgf_full_gate_mean'] = round(float(np.mean(gf_m)), 4)
    if hasattr(model, 'strip_half'):
        gh = model.strip_half.gamma.detach().abs()
        gf = model.strip_full.gamma.detach().abs()
        st['strip_half_gamma_mean'] = round(float(gh.mean()), 4)
        st['strip_half_gamma_max'] = round(float(gh.max()), 4)
        st['strip_full_gamma_mean'] = round(float(gf.mean()), 4)
        st['strip_full_gamma_max'] = round(float(gf.max()), 4)
    return st


def doc_to_gt_wires(doc):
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


def _eval_arm(arm: str, seed: int, model: nn.Module, train_docs, val_docs, rgbs_by_id):
    # Profile FLOPs@512
    dummy = torch.randn(1, 3, 512, 512, device='cuda')
    with torch.inference_mode(), FlopCounterMode(display=False) as fc:
        _ = model(dummy)
    gflops = float(fc.get_total_flops()) / 1e9
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    # Fit BV-PhysCat strictly on confirmed train64 5-fold (or reuse cached)
    fit_p = OUT / f'seed{seed}' / arm / 'train64_fit.pkl'
    fit_p.parent.mkdir(parents=True, exist_ok=True)
    if fit_p.exists():
        bundle = p0_inputs.load(fit_p)
    else:
        tr_maps = {d['image_id']: predict_maps(model, np.array(Image.open(d['image_path']).convert('RGB'))) for d in train_docs}
        bundle = p0_inputs.fit64(train_docs, tr_maps, seed)
        p0_inputs.save(fit_p, bundle)

    # Raw M0_formal + integrity + anchored instance eval on val22
    import common_eval as ce
    maps_val = {iid: predict_maps(model, rgb) for iid, rgb in rgbs_by_id.items()}

    raw_rows, iq_raw_rows, iq_anc_rows = [], [], []
    ig.fragments, ig.images, ig.endpoints, ig.branches = [], [], [], []
    anc_tp = anc_pred = anc_gt = 0
    link_same = link_cross = link_unk = 0
    raw_preds_vis = {}
    for d in val_docs:
        iid = d['image_id']
        m = maps_val[iid]
        rgb = rgbs_by_id[iid]
        ps, _ = trace_maps(m, 0.35, 12.0)
        q, _ = local_score(d, ps)
        q['arc'] = sum(float(length(p)) for p in ps)
        raw_rows.append(q)
        gt_w = doc_to_gt_wires(d)
        iq_raw_rows.append(ce.score_instance_quality([[p] for p in ps], gt_w, tol=4.0))
        if d['instances'] and '032001' not in iid:
            with patch.object(ig, 'pred', return_value=ps):
                ig.evaluate(d, 0)
        # BV-PhysCat anchored
        rec = paired_eval.official(m, rgb, bundle)
        grps = paired_eval.assemble(rec[0], rec[3], rec[-1])
        iq_anc_rows.append(ce.score_instance_quality(grps, gt_w, tol=4.0))
        if d['instances']:
            det = det_score_image(grps, p0_inputs.old.docs_to_truth(d), thresholds=(4,), width=d['width'], height=d['height'])['detection']['4']['instance']
            anc_tp += det['tp']; anc_pred += det['pred']; anc_gt += det['gt']
            own = [z[0] for z in paired_eval.g._assign_paths_to_gt(rec[0], d)]
            for e in rec[3]:
                cat = links.category(own, e)
                if cat == 'same': link_same += 1
                elif cat == 'cross': link_cross += 1
                else: link_unk += 1
        else:
            anc_pred += len(grps)
        if iid in ('1854_20240520_050214_2_0_2_1', '20240519_063014_2_0_2_1', '20240520_020214_2_0_2_1', 'snow_15_2_1'):
            raw_preds_vis[iid] = ([[p] for p in ps], iq_raw_rows[-1])

    a_ex = extra(raw_rows)
    b_ig = integrity_summary(0)
    iqr = ce.aggregate_instance_quality(iq_raw_rows, include_dists=True)
    iqa = ce.aggregate_instance_quality(iq_anc_rows, include_dists=False)
    empty_rows = [q for q in raw_rows if not q['gt_points']]
    empty_paths = sum(int(q['paths']) for q in empty_rows)
    empty_arc = round(sum(float(q['arc']) for q in empty_rows), 1)
    known = link_same + link_cross

    val_row = {
        'arm': arm, 'seed': seed,
        'params_M': round(params_m, 3), 'GFLOPs_512': round(gflops, 2),
        'f1_1': iqr['pt_f1_1'],
        'f1_2': round(100.0 * a_ex['f1_2'], 2),
        'f1_4': round(100.0 * a_ex['f1_4'], 2),
        'short4': round(100.0 * a_ex['short_recall4'], 2),
        'short_ex1854': round(100.0 * extra([x for x in raw_rows if '1854' not in x['image_id']])['short_recall4'], 2),
        'complete': int(b_ig['complete']),
        'multi': int(b_ig['multi']),
        'gap': int(b_ig['gap']),
        'dup': int(b_ig['dup']),
        'ep_hit': int(b_ig['hit']),
        'ep_med': round(float(b_ig['median']), 2),
        'ep_p90': round(float(b_ig['p90']), 2),
        'empty_paths': empty_paths,
        'empty_arc_px': empty_arc,
        'snow14_px': round(float(next(q['arc'] for q in empty_rows if 'snow_14' in q['image_id'])), 1),
        'snow15_px': round(float(next(q['arc'] for q in empty_rows if 'snow_15' in q['image_id'])), 1),
        'cov_1854': round(100.0 * next(q['gt_covered4'] / q['gt_points'] for q in raw_rows if '1854' in q['image_id']), 2),
        'cov_063014': round(100.0 * next(q['gt_covered4'] / q['gt_points'] for q in raw_rows if '063014' in q['image_id']), 2),
        'cov_020214': round(100.0 * next(q['gt_covered4'] / q['gt_points'] for q in raw_rows if '020214' in q['image_id']), 2),
        'cov_031501': round(100.0 * next(q['gt_covered4'] / q['gt_points'] for q in raw_rows if '031501' in q['image_id']), 2),
        'anc_inst_f1_4': round(200.0 * anc_tp / max(1, anc_pred + anc_gt), 2),
        'anc_comp90': iqa['complete_90'],
        'anc_split': iqa['split_wires'],
        'anc_cross': iqa['cross_wire_inst'],
        'anc_cwsr_pct': round(100.0 * link_cross / known, 2) if known else 0.0,
    }

    # M4A 57 occlusion scenes with BV-PhysCat anchored
    suite, _ = p0_inputs.old.build_m4a_suite(val_docs)
    m4a_rows = []
    for reg, part in suite.items():
        eval_c = linked_c = etp = ecross = p_hit = p_tot = 0
        ce_all = []
        for iid, (rgb, doc_vis, cuts) in part.items():
            m = predict_maps(model, rgb)
            rec = paired_eval.official(m, rgb, bundle)
            grps = paired_eval.assemble(rec[0], rec[3], rec[-1])
            info = {'base_paths': rec[0], 'links': [{'a': int(u), 'b': int(v), 'visible_bridge': bool(vis)} for (u, v), vis in rec[3].items()]}
            res = eval_m4a_v3_single(doc_vis, cuts, grps, info, conformal=bundle['conformal'])
            eval_c += res['eval_cuts']; linked_c += res['linked_cuts']
            etp += res['edge_tp']; ecross += res['edge_cross_fp']
            ce_all.extend(res['ce']); p_hit += res['p_hit']; p_tot += res['p_tot']
        rp = 100.0 * linked_c / max(1, eval_c)
        pp = 100.0 * etp / max(1, etp + ecross)
        ef1 = 2.0 * rp * pp / max(1e-9, rp + pp) if (etp + ecross) else 0.0
        cwsr = 100.0 * ecross / max(1, etp + ecross) if (etp + ecross) else 0.0
        m4a_rows.append({
            'arm': arm, 'seed': seed, 'regime': reg,
            'edge_recall_pct': round(rp, 2), 'edge_prec_pct': round(pp, 2),
            'edge_f1_pct': round(ef1, 2), 'link_cwsr_pct': round(cwsr, 2),
            'link_cross_fp': ecross,
            'cat_mean_px': round(float(np.mean(ce_all)), 3) if ce_all else float('nan'),
            'picp_90': round(100.0 * p_hit / p_tot, 1) if p_tot else float('nan'),
        })

    return val_row, m4a_rows, raw_preds_vis


def render_2x2_showcase(val_docs, rgbs_by_id, preds_by_arm):
    import common_eval as ce
    vis_dir = OUT / 'visuals'
    vis_dir.mkdir(parents=True, exist_ok=True)
    doc_by_id = {d['image_id']: d for d in val_docs}
    targets = [
        ('1854_20240520_050214_2_0_2_1', '1854 · 密集 33 根平行导线'),
        ('20240519_063014_2_0_2_1', '063014 · 复杂建筑背景'),
        ('20240520_020214_2_0_2_1', '020214 · 密集多线与塔头跳线'),
        ('snow_15_2_1', 'snow_15 · 强干扰空图误检抑制'),
    ]
    rows = []
    for iid, title_tag in targets:
        rgb = rgbs_by_id[iid]
        cols = []
        for arm, short in [('L3_base', 'L3_base'), ('L3_sgf_only', '+SGF only'), ('L3_strip_only', '+Strip only'), ('L4_full', 'L4_full (+Both)')]:
            grps, iq = preds_by_arm[arm][iid]
            im = ce.render_multicolor_instances(rgb, grps, line_w=2)
            if iq['has_gt'] == 0:
                badge = f"{short} | 假={iq['n_pred_inst']} ({iq['empty_fp_arc']:.0f}px)"
            else:
                badge = f"{short} | 完整={iq['complete_90']}/{iq['n_eval_gt']} 分裂={iq['split_wires']}"
            cols.append(ce.draw_badge(im, badge, font_size=14))
        rows.append((title_tag, cols))

    ce.compose_grid(
        '同骨干 ConvNeXt-Tiny (L3) SGF × Strip 2×2 单因子拆分消融（Seed 0, M0_formal）',
        ['L3_base (无门控无条带)', 'L3_sgf_only (+SGF, +5,832)', 'L3_strip_only (+Strip, +10,688)', 'L4_full (SGF+Strip, +16,520)'],
        rows,
        vis_dir / 'sgf_strip_2x2_showcase.png',
        panel_w=460,
        subtitle='完全相同的 ConvNeXt-Tiny 骨干、crops_512_seed0.json 裁块计划与对齐余弦学习率（skips=0）。',
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    verify_frozen_integrity()
    prot_before = protected_hashes()
    train_meta, train_docs, val_manifest, val_docs, pool = load_confirmed_splits()
    train_docs_by_id = {d['image_id']: d for d in train_docs}
    changed_ids = [r['image'] for r in csv.DictReader((UPDATED_TARGETS_RO / 'supervision.csv').open(encoding='utf-8-sig'))]
    weak_access = B3WeakPoolAccess(pool, changed_ids, UPDATED_TARGETS_RO)
    std_store = AdaptiveManualStore(train_docs, val_docs, MANUAL_CACHE_RO, adaptive=False)
    for d in train_docs:
        _ = std_store.get(d)
    rgbs_by_id = {d['image_id']: np.array(Image.open(d['image_path']).convert('RGB')) for d in val_docs}

    val_rows, m4a_rows, audit_rows, train_infos = [], [], [], {}
    preds_s0 = {}

    for seed in args.seeds:
        for arm in ARMS:
            model, info = train_or_load_arm(arm, seed, train_docs_by_id, weak_access, std_store)
            train_infos[f'{arm}_s{seed}'] = {
                'params_M': info.get('params_M'),
                'pretrain_skips': info.get('pretrain_skips', 0),
                'fine_skips': info.get('fine_skips', 0),
                'final_state_sha256': info.get('final_state_sha256'),
            }
            audit_rows.append({'seed': seed, **_audit_modules(arm, model, list(rgbs_by_id.values()))})
            vr, mr, vis_p = _eval_arm(arm, seed, model, train_docs, val_docs, rgbs_by_id)
            val_rows.append(vr)
            m4a_rows.extend(mr)
            if seed == 0:
                preds_s0[arm] = vis_p
            del model
            torch.cuda.empty_cache()

    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(OUT / 'val22_metrics.csv', index=False, encoding='utf-8-sig')
    m4a_df = pd.DataFrame(m4a_rows)
    m4a_df.to_csv(OUT / 'm4a_metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(audit_rows).to_csv(OUT / 'module_activation_audit.csv', index=False, encoding='utf-8-sig')

    # Verify historical anchors for Seed 0 reused arms
    anchors = {}
    if 0 in args.seeds:
        v0 = val_df[val_df['seed'] == 0].set_index('arm')
        anchors = {
            'L3_base_f1_4': {'got': float(v0.loc['L3_base', 'f1_4']), 'expected': 96.32, 'tol': 0.05},
            'L3_base_empty_arc': {'got': float(v0.loc['L3_base', 'empty_arc_px']), 'expected': 569.6, 'tol': 2.0},
            'L4_full_f1_4': {'got': float(v0.loc['L4_full', 'f1_4']), 'expected': 96.64, 'tol': 0.05},
            'L4_full_empty_arc': {'got': float(v0.loc['L4_full', 'empty_arc_px']), 'expected': 29.1, 'tol': 2.0},
        }
        for k, a in anchors.items():
            a['ok'] = abs(a['got'] - a['expected']) <= a['tol']
            print(f'[anchor] {k}: got={a["got"]} expected={a["expected"]} ok={a["ok"]}', flush=True)

        # 2x2 factorial effects table on Seed 0
        eff_cols = ['f1_1', 'f1_2', 'f1_4', 'short4', 'complete', 'multi', 'gap', 'ep_p90', 'empty_paths', 'empty_arc_px', 'cov_063014', 'cov_031501', 'anc_inst_f1_4', 'anc_comp90', 'anc_split', 'anc_cwsr_pct']
        eff_rows = []
        for name, fn in [
            ('Delta_SGF_only (L3_sgf - L3_base)', lambda df: df.loc['L3_sgf_only'] - df.loc['L3_base']),
            ('Delta_Strip_only (L3_strip - L3_base)', lambda df: df.loc['L3_strip_only'] - df.loc['L3_base']),
            ('Delta_Strip_on_SGF (L4 - L3_sgf)', lambda df: df.loc['L4_full'] - df.loc['L3_sgf_only']),
            ('Delta_SGF_on_Strip (L4 - L3_strip)', lambda df: df.loc['L4_full'] - df.loc['L3_strip_only']),
            ('Delta_Both (L4 - L3_base)', lambda df: df.loc['L4_full'] - df.loc['L3_base']),
            ('Interaction ((L4-L3_sgf)-(L3_strip-L3_base))', lambda df: (df.loc['L4_full'] - df.loc['L3_sgf_only']) - (df.loc['L3_strip_only'] - df.loc['L3_base'])),
        ]:
            dv = fn(v0[eff_cols])
            eff_rows.append({'effect': name, **{c: round(float(dv[c]), 3) for c in eff_cols}})
        eff_df = pd.DataFrame(eff_rows)
        eff_df.to_csv(OUT / 'factorial_effects.csv', index=False, encoding='utf-8-sig')
        render_2x2_showcase(val_docs, rgbs_by_id, preds_s0)

    print('\n=== TASK B: val22 2x2 SGF x STRIP ABLATION ===')
    print(val_df[['arm', 'seed', 'params_M', 'GFLOPs_512', 'f1_2', 'f1_4', 'short4', 'complete', 'multi', 'gap', 'empty_paths', 'empty_arc_px', 'anc_inst_f1_4', 'anc_comp90', 'anc_cwsr_pct']].to_string(index=False))
    print('\n=== TASK B: M4A 2x2 SGF x STRIP ===')
    print(m4a_df[['regime', 'arm', 'edge_recall_pct', 'edge_f1_pct', 'link_cwsr_pct', 'cat_mean_px', 'picp_90']].to_string(index=False))

    assert protected_hashes() == prot_before, 'Protected hashes changed!'
    verify_frozen_integrity()

    complete = {
        'experiment': 'sgf_strip_ablation_20261228',
        'status': 'COMPLETE',
        'seeds': args.seeds,
        'protected_files_checked': len(prot_before),
        'protected_hashes_ok': True,
        'frozen_integrity_ok': True,
        'sealed_test14_accessed': False,
        'ttpla_test220_accessed': False,
        'train_infos': train_infos,
        'anchors': anchors,
    }
    (OUT / 'complete.json').write_text(json.dumps(complete, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Task B DONE] -> {OUT}', flush=True)


if __name__ == '__main__':
    main()
