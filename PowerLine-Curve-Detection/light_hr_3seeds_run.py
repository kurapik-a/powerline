"""3-Seed (Seed 0, 1, 2) paired completion & end-to-end BV-PhysCat v3 evaluation
for lightweight modern high-resolution frontends:
- L2_hrnet_w18_hr   (9.72M / 50.9 GFLOPs — Reuse verified Seed 0, train Seed 1 & 2)
- L4_thinline_hrnet (13.53M / 74.6 GFLOPs — Reuse verified Seed 0, train Seed 1 & 2)
- L2_hrnet_w18_sgf  (Cross-backbone single-factor SGF test on HRNet-W18 — Seed 0 litmus gate first)

Strictly paired crop plans: experiments/c0_c1_3seeds_v1_20261225/seed{0,1,2}/crops_512_seed{0,1,2}.json.
Strictly read-only on all historical experiments, frozen sources, original annotations, and reviews.sqlite3.
Test split is NEVER loaded or read.
Outputs exclusively to: experiments/light_hr_3seeds_v1_20261225/
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import csv
import json
import math
import shutil
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
SRC = ROOT / 'PowerLine-Curve-Detection'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(SRC))

from b0_freeze import read, set_seed, state_digest
from data import sha256
from dred_frontend_run import (
    AdaptiveManualStore,
    B3WeakPoolAccess,
    VggUnetDetector,
    batch_tensors_v2,
    crop_patch_512,
    load_confirmed_splits,
    weak_loss,
)
from light_hr_frontend_run import (
    CONVNEXT_WEIGHTS,
    HRNetW18HRDetector,
    SemanticGatedFusion,
    ThinLineHRNetDetector,
    find_hrnet_weights,
    make_optimizer,
    profile_model,
    write_csv,
)
from local_ablation import extra_metrics
from local_focus import evaluate
from local_graph import length, trace_maps
from local_model import LocalDetector, local_loss, predict_maps
from local_relation import fit_relation, relation_examples
from local_run import dump
from trace_v2_eval import make_formal_tracer
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes

EX = ROOT / 'experiments'
VAL_DIR = EX / 'b0_full_reeval_20261224'
C01_3S_DIR = EX / 'c0_c1_3seeds_v1_20261225'
SEED0_DRED_DIR = EX / 'dred_frontend_v1_seed0_20261224'
SEED0_LHR_DIR = EX / 'light_hr_frontend_v1_seed0_20261225'
B0_DIR = EX / 'fullmask_reviewed_v1'
V3_FROZEN_DIR = EX / 'bv_physcat_assoc_v3_20261225'
OUT = EX / 'light_hr_3seeds_v1_20261225'

ALL_ARMS = ('L2_hrnet_w18_hr', 'L4_thinline_hrnet', 'L2_hrnet_w18_sgf')
CORE_ARMS = ('L2_hrnet_w18_hr', 'L4_thinline_hrnet')
SEEDS = (0, 1, 2)


def csv_rows(p: Path):
    with Path(p).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def mean_std(vals):
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not xs:
        return float('nan'), float('nan')
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def fmt_ms(m, s, digits=2):
    if not math.isfinite(m):
        return '—'
    return f'{m:.{digits}f}±{s:.{digits}f}'


class HRNetW18SGFDetector(HRNetW18HRDetector):
    """Single-factor cross-backbone SGF test on HRNet-W18-HR:
    Adds ONLY zero-init SemanticGatedFusion at 1/2 (sem=96, hr=64) and 1/1 (sem=48, hr=24).
    No DW-Strip, exact gate == 1.0 identity at step 0.
    """
    def __init__(self, pretrained: bool = True):
        super().__init__(pretrained=pretrained)
        self.sgf_half = SemanticGatedFusion(sem_ch=96, hr_ch=64)
        self.sgf_full = SemanticGatedFusion(sem_ch=48, hr_ch=24)

    def forward(self, rgb: torch.Tensor, return_gates: bool = False):
        f_hr = self.hr_stem(rgb)
        f_half, branches = self.forward_branches(rgb)
        ref_hw = branches[0].shape[-2:]
        fused_1_4 = torch.cat([
            branches[0],
            F.interpolate(branches[1], size=ref_hw, mode='bilinear', align_corners=False),
            F.interpolate(branches[2], size=ref_hw, mode='bilinear', align_corners=False),
            F.interpolate(branches[3], size=ref_hw, mode='bilinear', align_corners=False),
        ], dim=1)
        z2 = self.hr_proj(fused_1_4)
        z2_up = F.interpolate(z2, size=f_half.shape[-2:], mode='bilinear', align_corners=False)
        h_in, g_half = self.sgf_half(f_half, z2_up)
        z1_h = self.u1_half(h_in)

        z1h_up = F.interpolate(z1_h, size=f_hr.shape[-2:], mode='bilinear', align_corners=False)
        f_in, g_full = self.sgf_full(f_hr, z1h_up)
        z1 = self.u1_full(f_in)
        out = self.head(z1)
        res = {'heat': out[:, :1], 'direction': out[:, 1:3], 'offset': out[:, 3:5], 'embedding': out[:, 5:]}
        if return_gates:
            return res, (g_half, g_full)
        return res


def build_model_3s(arm: str, pretrained: bool = True) -> nn.Module:
    if arm == 'L2_hrnet_w18_hr':
        return HRNetW18HRDetector(pretrained=pretrained)
    if arm == 'L4_thinline_hrnet':
        return ThinLineHRNetDetector(pretrained=pretrained)
    if arm == 'L2_hrnet_w18_sgf':
        return HRNetW18SGFDetector(pretrained=pretrained)
    if arm in ('C0_vgg512_base', 'C1_ada_skel'):
        return VggUnetDetector(pretrained=pretrained)
    if arm == 'B0-Full':
        return LocalDetector(pretrained=pretrained)
    raise ValueError(f'Unknown arm: {arm}')


def get_crop_path(seed: int) -> Path:
    return C01_3S_DIR / f'seed{seed}' / f'crops_512_seed{seed}.json'


def get_ckpt_path(arm: str, seed: int) -> Path:
    if arm == 'B0-Full':
        return B0_DIR / f'seed{seed}/full_mask/fine_phase2.pt'
    if arm in ('C0_vgg512_base', 'C1_ada_skel'):
        return (SEED0_DRED_DIR / arm / 'fine_phase2.pt') if seed == 0 else (C01_3S_DIR / f'seed{seed}' / arm / 'fine_phase2.pt')
    return OUT / f'seed{seed}' / arm / 'fine_phase2.pt'


def reuse_seed0_arm(arm: str):
    assert arm in CORE_ARMS
    src_dir = SEED0_LHR_DIR / arm
    dest = OUT / 'seed0' / arm
    if (dest / 'fine_phase2.pt').exists() and (dest / 'train_summary.json').exists():
        info = read(dest / 'train_summary.json')
        w = torch.load(dest / 'fine_phase2.pt', map_location='cpu', weights_only=True)
        assert state_digest(w) == info['final_state_sha256']
        print(f'[REUSE OK] {arm} seed0 already verified at {dest}', flush=True)
        return info

    src_info = read(src_dir / 'train_summary.json')
    crop_sha = sha256(get_crop_path(0))
    assert src_info['plan_sha256'] == crop_sha, f'Seed 0 crop SHA mismatch for {arm}'
    dest.mkdir(parents=True, exist_ok=True)
    for fn in ('pretrain.pt', 'fine_phase1.pt', 'fine_phase2.pt', 'train_summary.json', 'final_summary.json'):
        shutil.copy2(src_dir / fn, dest / fn)
    w = torch.load(dest / 'fine_phase2.pt', map_location='cpu', weights_only=True)
    assert state_digest(w) == src_info['final_state_sha256'], f'State SHA mismatch on copied {arm} seed0'
    print(f'[REUSE COPIED] {arm} seed0 verified SHA={src_info["final_state_sha256"][:16]} crops={crop_sha[:16]}', flush=True)
    return src_info


def train_single_arm_seed(arm: str, seed: int, train_docs_by_id, val_docs, weak_access, std_store):
    dest = OUT / f'seed{seed}' / arm
    if (dest / 'fine_phase2.pt').exists() and (dest / 'train_summary.json').exists():
        print(f'[{arm} | seed={seed}] Already completed, skipping.', flush=True)
        return read(dest / 'train_summary.json')

    if seed == 0 and arm in CORE_ARMS:
        return reuse_seed0_arm(arm)

    crops_file = get_crop_path(seed)
    assert crops_file.exists(), f'Missing paired crop plan: {crops_file}'
    plans = read(crops_file)
    dest.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model = build_model_3s(arm, pretrained=True).cuda()
    initial_sha = state_digest(model.state_dict())
    t0 = time.time()

    # Phase 0: 5 epochs B3 weak pretraining (935 updates)
    opt, _, _ = make_optimizer(model)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    pre_updates = 0
    pre_skips = 0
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
            print(f'[{arm} s{seed}] PRE ep {ep}/5 loss={np.mean([s["loss"] for s in ep_stats]):.4f} skips={pre_skips} elapsed={time.time()-t0:.0f}s', flush=True)
    torch.save(model.state_dict(), dest / 'pretrain.pt')
    pre_sec = time.time() - t0

    # Phase 1 & 2: 2 x 100 epochs dual-pool replay fine-tuning (1600 updates)
    fine_updates = 0
    fine_skips = 0
    weak_replay_weight = 0.3
    for phase_idx in (0, 1):
        phase_num = phase_idx + 1
        set_seed(seed)
        opt, _, _ = make_optimizer(model)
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
                          f'wloss={np.mean([s["wloss"] for s in ep_stats]):.4f} skips={fine_skips} elapsed={time.time()-t0:.0f}s', flush=True)
        torch.save(model.state_dict(), dest / f'fine_phase{phase_num}.pt')

    assert pre_updates == 935 and fine_updates == 1600
    total_sec = time.time() - t0
    info = dict(
        arm=arm, seed=seed, crop_size=512, lr_schedule='exact_B0_Full_aligned',
        adaptive_target=False, use_skel_loss=False, use_conv_loss=False,
        weak_replay_weight=weak_replay_weight,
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
    result = evaluate(model, val_docs, std_store, dest / 'val')
    result['focused'] = extra_metrics(dest / 'val')
    dump(dest / 'final_summary.json', result)
    print(f'[{arm} s{seed}] COMPLETED in {total_sec:.1f}s ({total_sec/60:.1f} min) | skips={pre_skips+fine_skips} | '
          f'F1@4={100*result["f1_4"]:.2f}% | short4={100*result["short_recall4"]:.2f}% | '
          f'empty={result["empty_false_paths"]}/{result["focused"]["empty_arc_length_px"]:.1f}', flush=True)
    del model
    torch.cuda.empty_cache()
    return info


def run_probe():
    print('=== Light-HR 3-Seed & HRNet-W18-SGF Deterministic Probe ===', flush=True)
    verify_frozen_integrity()
    assert torch.cuda.is_available()
    assert CONVNEXT_WEIGHTS.exists()
    hr_w = find_hrnet_weights()
    print(f'HRNet-W18 cache: {hr_w}', flush=True)

    # Verify crop plans for seed 0/1/2
    for s in SEEDS:
        cp = get_crop_path(s)
        assert cp.exists(), f'Missing {cp}'
        print(f'Crop plan seed{s}: {sha256(cp)[:16]}', flush=True)
    assert sha256(get_crop_path(0)) == sha256(SEED0_DRED_DIR / 'crops_512_seed0.json')
    print('[OK] seed0 crop plan byte-identical to dred_frontend_v1_seed0_20261224', flush=True)

    # Verify reusable Seed 0 checkpoints
    for arm in CORE_ARMS:
        src = SEED0_LHR_DIR / arm
        info = read(src / 'train_summary.json')
        w = torch.load(src / 'fine_phase2.pt', map_location='cpu', weights_only=True)
        assert state_digest(w) == info['final_state_sha256']
        assert info['plan_sha256'] == sha256(get_crop_path(0))
        print(f'[OK] Reusable Seed 0 {arm}: SHA={info["final_state_sha256"][:16]} skips={info["pretrain_skips"]+info["fine_skips"]}', flush=True)

    # Verify HRNetW18SGFDetector exact 1.0 init & compute profile
    set_seed(0)
    m = HRNetW18SGFDetector(pretrained=True).cuda().eval()
    x_chk = torch.randn(1, 3, 256, 256, device='cuda')
    with torch.no_grad():
        _, (gh, gf) = m(x_chk, return_gates=True)
        assert float((gh - 1.0).abs().max()) == 0.0 and float((gf - 1.0).abs().max()) == 0.0
    print('[OK] L2_hrnet_w18_sgf SGF gates exact == 1.0 at step 0', flush=True)

    st = profile_model('L2_hrnet_w18_sgf', m)
    print(f'[PROF] L2_hrnet_w18_sgf | params={st["params_M"]:.3f}M (bb={st["backbone_params_M"]:.2f}M) '
          f'| @512: {st["gflops_512"]:.2f} GFLOPs {st["lat_fp16_ms_512"]:.2f}ms(fp16) '
          f'| @864x648: {st["gflops_864x648"]:.2f} GFLOPs {st["lat_fp16_ms_864x648"]:.2f}ms(fp16)', flush=True)

    # AMP backward probe
    _, train_docs, _, _, _ = load_confirmed_splits()
    sample_doc = next(d for d in train_docs if len(d['instances']) >= 5)
    std_store = AdaptiveManualStore(train_docs, [], SEED0_DRED_DIR / 'manual_cache', adaptive=False)
    t_sample = std_store.get(sample_doc)
    patches = [crop_patch_512(t_sample, 0, 0, size=512, is_weak=False) for _ in range(4)]
    x, tgt = batch_tensors_v2(patches)
    m.train()
    for mod in m.backbone.modules():
        if isinstance(mod, nn.BatchNorm2d):
            assert not mod.training
    opt, n_bb, n_ot = make_optimizer(m)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    torch.cuda.reset_peak_memory_stats()
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.float16):
        out = m(x)
        loss, parts = local_loss(out, tgt)
    assert torch.isfinite(loss)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
    assert math.isfinite(gn)
    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    pm = predict_maps(m, np.zeros((648, 864, 3), dtype=np.uint8))
    assert pm['heat'].shape == (1, 648, 864) and np.isfinite(pm['heat']).all()
    print(f'[PROBE OK] L2_hrnet_w18_sgf | opt=({n_bb} bb, {n_ot} new) | loss={parts["loss"]:.4f} | grad_norm={gn:.4f} | VRAM={vram_mb:.1f} MB | predict_maps OK', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'comparison').mkdir(exist_ok=True)
    write_csv(OUT / 'comparison/sgf_profile.csv', [st])
    print('=== PROBE PASSED ===', flush=True)


def eval_single_sgf_litmus():
    """Fast Seed 0 litmus gate evaluation for L2_hrnet_w18_sgf."""
    from bv_physcat_run import build_m4a_suite, load_confirmed_docs
    from bv_physcat_v3_graph import MAX_GAP_DEFAULT, fit_bv_physcat_v3_bundle
    from bv_physcat_v3_run import eval_arm_v3, eval_m4a_v3_single
    from reeval_b0_full import extra, ig, integrity_summary, score_image

    train_docs, val_docs = load_confirmed_docs()
    m4a_suite, _ = build_m4a_suite(val_docs)
    wp = get_ckpt_path('L2_hrnet_w18_sgf', 0)
    assert wp.exists()
    set_seed(0)
    model = HRNetW18SGFDetector(pretrained=False)
    model.load_state_dict(torch.load(str(wp), map_location='cpu', weights_only=True))
    model.cuda().eval()

    tr_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in train_docs}
    va_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}

    # Local M0_formal summary
    data, arc, regions = [], 0.0, {}
    ig.fragments, ig.images, ig.endpoints, ig.branches = [], [], [], []
    cur_preds = {}
    for d in val_docs:
        iid = d['image_id']
        ps, _ = trace_maps(va_m[iid])
        cur_preds[iid] = ps
        row, reg = score_image(d, ps)
        data.append(row); regions.update(reg)
        if not d['instances']:
            arc += sum(length(np.asarray(p)) for p in ps)
        elif '032001' not in iid:
            with patch.object(ig, 'pred', return_value=ps):
                ig.evaluate(d, 0)
    a = dict(**extra(data), empty_arc_length_px=arc, **regions)
    b = integrity_summary(0)

    # BV-PhysCat v3 M4A + val22
    bundle = fit_bv_physcat_v3_bundle(train_docs, tr_m, seed=0, max_gap=MAX_GAP_DEFAULT, n_folds=5)
    mv_a4, _ = eval_arm_v3('A4_bv_physcat_v3_full', val_docs, va_m, 0, bundle=bundle)
    m4a_res = {}
    for reg in ('M4A-Spacer', 'M4A-Glare', 'M4A-LowContrast'):
        dm = {iid: predict_maps(model, m4a_suite[reg][iid][0]) for iid in m4a_suite[reg]}
        vds = [m4a_suite[reg][iid][1] for iid in sorted(m4a_suite[reg])]
        _, pm = eval_arm_v3('A4_bv_physcat_v3_full', vds, dm, 0, bundle=bundle)
        te = tl = etp = efp = 0
        for iid in sorted(m4a_suite[reg]):
            _, vd, cuts = m4a_suite[reg][iid]; pi, inf = pm[iid]
            r = eval_m4a_v3_single(vd, cuts, pi, inf, conformal=bundle['conformal'])
            te += r['eval_cuts']; tl += r['linked_cuts']; etp += r['edge_tp']; efp += r['edge_cross_fp']
        lr = 100.0 * tl / max(te, 1)
        lp = 100.0 * etp / max(etp + efp, 1) if (etp + efp) > 0 else 0.0
        lf1 = 2 * lp * lr / max(lp + lr, 1e-12)
        cwsr = 100.0 * efp / max(etp + efp, 1) if (etp + efp) > 0 else 0.0
        m4a_res[reg] = {'edge_f1': round(lf1, 2), 'rec': round(lr, 2), 'prec': round(lp, 2), 'cwsr': round(cwsr, 2)}

    avg_m4a_f1 = float(np.mean([m4a_res[r]['edge_f1'] for r in m4a_res]))
    passed = (arc < 250.0) and (100.0 * a['f1_4'] >= 95.8) and (avg_m4a_f1 >= 80.0)
    gate = {
        'arm': 'L2_hrnet_w18_sgf', 'seed': 0,
        'f1_2px': round(100.0 * float(a['f1_2']), 2), 'f1_4px': round(100.0 * float(a['f1_4']), 2),
        'short_rec4': round(100.0 * float(a['short_recall4']), 2),
        'complete_218': int(b['complete']), 'multi_splits': int(b['multi']), 'internal_gaps': int(b['gap']),
        'ep_hit_446': int(b['hit']), 'ep_med_px': round(float(b['median']), 2),
        'empty_paths': int(a['empty_false_paths']), 'empty_arc_px': round(float(arc), 1),
        'snow14_arc': round(float(sum(length(np.asarray(p)) for p in cur_preds['snow_14_2_1'])), 1),
        'snow15_arc': round(float(sum(length(np.asarray(p)) for p in cur_preds['snow_15_2_1'])), 1),
        'bldg_063014_rec4': round(100 * float(regions['building_hit']) / max(1, int(regions['building_n'])), 2),
        'val22_a4_inst_f1_4': round(float(mv_a4['inst_f1_4']), 2),
        'val22_a4_complete_218': int(mv_a4['complete_218']),
        'val22_a4_gap_223': int(mv_a4['gap_223']),
        'm4a_a4': m4a_res,
        'm4a_mean_edge_f1': round(float(avg_m4a_f1), 2),
        'gate_criteria': {'empty_arc_lt_250': bool(arc < 250.0), 'f1_4_ge_95_8': bool(100.0 * a['f1_4'] >= 95.8), 'm4a_mean_ge_80': bool(avg_m4a_f1 >= 80.0)},
        'promote_to_3seeds': bool(passed),
    }
    dump(OUT / 'comparison/sgf_seed0_litmus_gate.json', gate)
    print('=== [L2_hrnet_w18_sgf SEED 0 LITMUS GATE] ===', flush=True)
    print(json.dumps(gate, indent=2, ensure_ascii=False), flush=True)
    del model
    torch.cuda.empty_cache()


def evaluate_local_3seeds():
    from reeval_b0_full import extra, ig, integrity_summary, score_image
    _, _, _, val_docs, _ = load_confirmed_splits()

    arms_present = ['B0-Full', 'C0_vgg512_base', 'C1_ada_skel']
    for a in ALL_ARMS:
        if all(get_ckpt_path(a, s).exists() for s in SEEDS):
            arms_present.append(a)
    print('Evaluating 3-seed local metrics for:', arms_present, flush=True)

    m2_tracer = make_formal_tracer('M2_high_stitch')
    rows = []
    for arm in arms_present:
        for seed in SEEDS:
            wp = get_ckpt_path(arm, seed)
            model = build_model_3s(arm, pretrained=False)
            model.load_state_dict(torch.load(str(wp), map_location='cpu', weights_only=True))
            model.cuda().eval()
            maps_by_id = {d['image_id']: predict_maps(model, np.array(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}
            for dec_name, tracer_fn in [('M0_formal', trace_maps), ('M2_high_stitch', m2_tracer)]:
                data, arc, regions = [], 0.0, {}
                ig.fragments, ig.images, ig.endpoints, ig.branches = [], [], [], []
                cur_preds = {}
                for d in val_docs:
                    iid = d['image_id']
                    ps, _ = tracer_fn(maps_by_id[iid])
                    cur_preds[iid] = ps
                    row, reg = score_image(d, ps)
                    data.append(row); regions.update(reg)
                    if not d['instances']:
                        arc += sum(length(np.asarray(p)) for p in ps)
                    elif '032001' not in iid:
                        with patch.object(ig, 'pred', return_value=ps):
                            ig.evaluate(d, 0)
                a = dict(**extra(data), empty_arc_length_px=arc, **regions)
                b = integrity_summary(0)
                sub_no1854 = extra([r for r in data if not r['image_id'].startswith('1854_')])
                d0630 = next(r for r in data if '063014' in r['image_id'])
                doc0630 = next(d for d in val_docs if '063014' in d['image_id'])
                id6_cov = next((f['covered4'] for f in d0630['fragments'] if doc0630['instances'][f['instance']]['instance_id'] == '6'), -1)
                d0202 = next(r for r in data if '020214' in r['image_id'])
                doc0202 = next(d for d in val_docs if '020214' in d['image_id'])
                id15_cov = next((f['covered4'] for f in d0202['fragments'] if doc0202['instances'][f['instance']]['instance_id'] == '15'), -1)
                d0315 = next(r for r in data if '031501' in r['image_id'])
                rec0315 = 100.0 * d0315['gt_covered4'] / max(1, d0315['gt_points'])
                s14_arc = sum(length(np.asarray(p)) for p in cur_preds['snow_14_2_1'])
                s15_arc = sum(length(np.asarray(p)) for p in cur_preds['snow_15_2_1'])
                rows.append(dict(
                    arm=arm, seed=seed, decoder=dec_name,
                    f1_2px=round(100 * a['f1_2'], 4), f1_4px=round(100 * a['f1_4'], 4),
                    short_rec4=round(100 * a['short_recall4'], 4),
                    short_no1854_rec4=round(100 * sub_no1854['short_recall4'], 4),
                    complete_218=int(b['complete']), whole_223=int(b['whole']),
                    multi_splits=int(b['multi']), internal_gaps=int(b['gap']),
                    dup_frags=int(b['dup']), pseudo_branches=int(b['branches']),
                    ep_hit_446=int(b['hit']), ep_med_px=round(float(b['median']), 4), ep_p90_px=round(float(b['p90']), 4),
                    empty_paths=int(a['empty_false_paths']), empty_arc_px=round(float(arc), 2),
                    snow14_arc=round(float(s14_arc), 2), snow15_arc=round(float(s15_arc), 2),
                    bldg_063014_rec4=round(100 * regions['building_hit'] / max(1, regions['building_n']), 4),
                    id6_063014_pts=int(id6_cov), id15_020214_pts=int(id15_cov),
                    night_031501_rec4=round(rec0315, 4),
                ))
            del model; torch.cuda.empty_cache()

    comp = OUT / 'comparison'; comp.mkdir(exist_ok=True)
    write_csv(comp / 'per_seed_local_metrics.csv', rows)

    mkeys = ['f1_2px', 'f1_4px', 'short_rec4', 'short_no1854_rec4', 'complete_218', 'multi_splits', 'internal_gaps',
             'dup_frags', 'pseudo_branches', 'ep_hit_446', 'ep_med_px', 'ep_p90_px',
             'empty_paths', 'empty_arc_px', 'snow14_arc', 'snow15_arc',
             'bldg_063014_rec4', 'id6_063014_pts', 'id15_020214_pts', 'night_031501_rec4']
    stat_rows = []
    for dec_name in ('M0_formal', 'M2_high_stitch'):
        for arm in arms_present:
            sub = [r for r in rows if r['arm'] == arm and r['decoder'] == dec_name]
            out_r = {'decoder': dec_name, 'kind': 'group_mean_std', 'label': arm}
            for k in mkeys:
                m, s = mean_std([x[k] for x in sub])
                out_r[f'{k}_mean'] = round(m, 4); out_r[f'{k}_std'] = round(s, 4)
            stat_rows.append(out_r)
        pairs = [('L2_hrnet_w18_hr', 'C0_vgg512_base'), ('L4_thinline_hrnet', 'C0_vgg512_base'),
                 ('L2_hrnet_w18_hr', 'B0-Full'), ('L4_thinline_hrnet', 'B0-Full'),
                 ('L4_thinline_hrnet', 'L2_hrnet_w18_hr')]
        if 'L2_hrnet_w18_sgf' in arms_present:
            pairs.extend([('L2_hrnet_w18_sgf', 'L2_hrnet_w18_hr'), ('L2_hrnet_w18_sgf', 'C0_vgg512_base')])
        for a_hi, a_lo in pairs:
            if a_hi not in arms_present or a_lo not in arms_present:
                continue
            out_r = {'decoder': dec_name, 'kind': 'paired_delta', 'label': f'{a_hi}_minus_{a_lo}'}
            for k in mkeys:
                ds = []
                for s in SEEDS:
                    va = next(r[k] for r in rows if r['arm'] == a_hi and r['seed'] == s and r['decoder'] == dec_name)
                    vb = next(r[k] for r in rows if r['arm'] == a_lo and r['seed'] == s and r['decoder'] == dec_name)
                    ds.append(va - vb)
                m, sd = mean_std(ds)
                out_r[f'{k}_mean'] = round(m, 4); out_r[f'{k}_std'] = round(sd, 4)
            stat_rows.append(out_r)
    write_csv(comp / 'three_seed_local_summary_and_deltas.csv', stat_rows)
    print('=== [LOCAL 3-SEED M0_formal SUMMARY] ===', flush=True)
    for r in stat_rows:
        if r['decoder'] == 'M0_formal' and r['kind'] == 'group_mean_std':
            print(f"  {r['label']:18s} | F1@4={fmt_ms(r['f1_4px_mean'], r['f1_4px_std'])}% | short4={fmt_ms(r['short_rec4_mean'], r['short_rec4_std'])}% | "
                  f"comp={fmt_ms(r['complete_218_mean'], r['complete_218_std'])} | splits={fmt_ms(r['multi_splits_mean'], r['multi_splits_std'])} | "
                  f"gaps={fmt_ms(r['internal_gaps_mean'], r['internal_gaps_std'])} | empty={fmt_ms(r['empty_paths_mean'], r['empty_paths_std'])}/{fmt_ms(r['empty_arc_px_mean'], r['empty_arc_px_std'], 1)}", flush=True)


def evaluate_bv_physcat_3seeds():
    from bv_physcat_run import build_m4a_suite, load_confirmed_docs
    from bv_physcat_v3_graph import MAX_GAP_DEFAULT, fit_bv_physcat_v3_bundle
    from bv_physcat_v3_run import eval_arm_v3, eval_m4a_v3_single

    verify_frozen_integrity()
    train_docs, val_docs = load_confirmed_docs()
    m4a_suite, _ = build_m4a_suite(val_docs)
    new_arms = [a for a in ALL_ARMS if all(get_ckpt_path(a, s).exists() for s in SEEDS)]
    v3_arms = ('A0_unconnected', 'A1_geom_legacy', 'A3_physcat_v3_energy', 'A4_bv_physcat_v3_full')

    val_rows, m4a_rows, w_rows, cv_rows = [], [], [], []
    for fe in new_arms:
        for seed in SEEDS:
            print(f'\n=== [BV-PhysCat v3 3-Seed] {fe} | Seed {seed} ===', flush=True)
            set_seed(seed)
            model = build_model_3s(fe, pretrained=False)
            model.load_state_dict(torch.load(str(get_ckpt_path(fe, seed)), map_location='cpu', weights_only=True))
            model.cuda().eval()
            tr_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in train_docs}
            va_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}
            leg_h, _ = fit_relation([relation_examples(d, tr_m[d['image_id']], seed=seed) for d in train_docs if d['instances']], seed=seed, steps=400)
            bundle = fit_bv_physcat_v3_bundle(train_docs, tr_m, seed=seed, max_gap=MAX_GAP_DEFAULT, n_folds=5)
            w_rows.append({'frontend': fe, 'seed': seed, **{k: round(v, 4) for k, v in bundle['weights'].items()}})
            cv_rows.append({'frontend': fe, 'seed': seed, **bundle['cv_metrics'], **bundle['train_stats']})

            for arm in v3_arms:
                m, _ = eval_arm_v3(arm, val_docs, va_m, seed, legacy_head=leg_h, bundle=bundle)
                val_rows.append({'frontend': fe, 'seed': seed, 'arm': arm, **m})
                if arm in ('A1_geom_legacy', 'A4_bv_physcat_v3_full'):
                    print(f'  [VAL22 {arm:22s}] F1@4={m["inst_f1_4"]:5.2f}% F1@8={m["inst_f1_8"]:5.2f}% Merges={m["merges_4"]} Comp={m["complete_218"]}/218 Gap={m["gap_223"]} MAE={m["count_mae"]:.2f}', flush=True)

            for reg in ('M4A-Spacer', 'M4A-Glare', 'M4A-LowContrast'):
                dm = {iid: predict_maps(model, m4a_suite[reg][iid][0]) for iid in m4a_suite[reg]}
                vds = [m4a_suite[reg][iid][1] for iid in sorted(m4a_suite[reg])]
                for arm in v3_arms:
                    mv, pm = eval_arm_v3(arm, vds, dm, seed, legacy_head=leg_h, bundle=bundle)
                    te = tl = etp = efp = ph = pt = 0
                    ce, be, le, sv = [], [], [], []
                    for iid in sorted(m4a_suite[reg]):
                        _, vd, cuts = m4a_suite[reg][iid]; pi, inf = pm[iid]
                        r = eval_m4a_v3_single(vd, cuts, pi, inf, conformal=bundle['conformal'] if 'physcat_v3' in arm else None)
                        te += r['eval_cuts']; tl += r['linked_cuts']; etp += r['edge_tp']; efp += r['edge_cross_fp']
                        ce += r['ce']; be += r['be']; le += r['le']; ph += r['p_hit']; pt += r['p_tot']; sv += r['sv']
                    lr = 100.0 * tl / max(te, 1)
                    lp = 100.0 * etp / max(etp + efp, 1) if (etp + efp) > 0 else 0.0
                    lf1 = 2 * lp * lr / max(lp + lr, 1e-12)
                    cwsr = 100.0 * efp / max(etp + efp, 1) if (etp + efp) > 0 else 0.0
                    m4a_rows.append({
                        'frontend': fe, 'seed': seed, 'regime': reg, 'arm': arm,
                        'eval_cuts': te, 'linked_cuts': tl, 'link_rec': round(lr, 4),
                        'link_edge_prec': round(lp, 4), 'link_edge_f1': round(lf1, 4),
                        'link_only_cwsr': round(cwsr, 4), 'link_cross_fp': efp,
                        'inst_f1_4': round(mv['inst_f1_4'], 4),
                        'cat_mean_px': round(float(np.mean(ce)), 4) if ce else float('nan'),
                        'bez_mean_px': round(float(np.mean(be)), 4) if be else float('nan'),
                        'lin_mean_px': round(float(np.mean(le)), 4) if le else float('nan'),
                        'picp_90': round(100.0 * ph / pt, 4) if pt > 0 else float('nan'),
                        'mean_sigma90_px': round(float(np.mean(sv)), 4) if sv else float('nan'),
                    })
                    if arm == 'A4_bv_physcat_v3_full':
                        print(f'  [{reg:15s} A4] EdgeF1={lf1:5.2f}% (R={lr:.1f}%, P={lp:.1f}%) CWSR={cwsr:5.2f}% Cat={np.mean(ce) if ce else float("nan"):.2f}px PICP90={(100*ph/pt) if pt else float("nan"):.1f}%', flush=True)
            del model; torch.cuda.empty_cache()

    comp = OUT / 'comparison'; comp.mkdir(exist_ok=True)
    write_csv(comp / 'bv_physcat_v3_val22_per_seed.csv', val_rows)
    write_csv(comp / 'bv_physcat_v3_m4a_per_seed.csv', m4a_rows)
    write_csv(comp / 'bv_physcat_v3_weights_per_seed.csv', w_rows)
    write_csv(comp / 'bv_physcat_v3_cv_per_seed.csv', cv_rows)

    vk = ['inst_f1_2', 'inst_f1_4', 'inst_f1_8', 'frag_f1_4', 'merges_4', 'splits_4', 'count_mae', 'empty_fp_inst', 'complete_218', 'gap_223', 'solve_ms_max']
    vs = []
    for fe in new_arms:
        for arm in v3_arms:
            sub = [r for r in val_rows if r['frontend'] == fe and r['arm'] == arm]
            row = {'frontend': fe, 'arm': arm}
            for k in vk:
                m, s = mean_std([x[k] for x in sub]); row[f'{k}_mean'], row[f'{k}_std'] = round(m, 4), round(s, 4)
            vs.append(row)
    # Append frozen C0/C1/B0 rows for single-table convenience
    frozen_val = csv_rows(V3_FROZEN_DIR / 'comparison/three_seed_val22_summary.csv')
    combined_vs = [r for r in frozen_val if r['arm'] in v3_arms] + vs
    write_csv(comp / 'bv_physcat_v3_val22_3seed_summary.csv', combined_vs)

    mk = ['link_rec', 'link_edge_prec', 'link_edge_f1', 'link_only_cwsr', 'link_cross_fp', 'inst_f1_4',
          'cat_mean_px', 'bez_mean_px', 'lin_mean_px', 'picp_90', 'mean_sigma90_px']
    ms = []
    for fe in new_arms:
        for reg in ('M4A-Spacer', 'M4A-Glare', 'M4A-LowContrast'):
            for arm in v3_arms:
                sub = [r for r in m4a_rows if r['frontend'] == fe and r['regime'] == reg and r['arm'] == arm]
                row = {'frontend': fe, 'regime': reg, 'arm': arm}
                for k in mk:
                    m, s = mean_std([x[k] for x in sub])
                    row[f'{k}_mean'] = round(m, 4) if math.isfinite(m) else ''
                    row[f'{k}_std'] = round(s, 4) if math.isfinite(s) else ''
                ms.append(row)
    frozen_m4a = csv_rows(V3_FROZEN_DIR / 'comparison/m4a_three_seed_summary.csv')
    keys_m = list(ms[0].keys()) if ms else []
    combined_ms = [{k: r.get(k, '') for k in keys_m} for r in frozen_m4a if r['arm'] in v3_arms] + ms
    write_csv(comp / 'bv_physcat_v3_m4a_3seed_summary.csv', combined_ms)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--run-sgf-litmus', action='store_true')
    parser.add_argument('--run-3seeds', action='store_true')
    parser.add_argument('--arms', nargs='+', choices=ALL_ARMS, default=list(CORE_ARMS))
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=[0, 1, 2])
    parser.add_argument('--eval-local', action='store_true')
    parser.add_argument('--eval-bv-physcat', action='store_true')
    args = parser.parse_args()

    if args.probe:
        run_probe(); return
    if args.eval_local:
        evaluate_local_3seeds(); return
    if args.eval_bv_physcat:
        evaluate_bv_physcat_3seeds(); return

    verify_frozen_integrity()
    prot_before = protected_hashes()
    _, train_docs, _, val_docs, pool = load_confirmed_splits()
    OUT.mkdir(parents=True, exist_ok=True)
    snap = OUT / 'source'; snap.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), snap / Path(__file__).name)
    if (OUT / '实验方案.md').exists():
        shutil.copy2(OUT / '实验方案.md', snap / '实验方案.md')

    changed = [r['image'] for r in csv_rows(SEED0_DRED_DIR / 'updated_targets/supervision.csv')] if (SEED0_DRED_DIR / 'updated_targets/supervision.csv').exists() else []
    weak_access = B3WeakPoolAccess(pool, changed, SEED0_DRED_DIR / 'updated_targets')
    std_store = AdaptiveManualStore(train_docs, val_docs, SEED0_DRED_DIR / 'manual_cache', adaptive=False)
    train_docs_by_id = {d['image_id']: d for d in train_docs}

    if args.run_sgf_litmus:
        train_single_arm_seed('L2_hrnet_w18_sgf', 0, train_docs_by_id, val_docs, weak_access, std_store)
        eval_single_sgf_litmus()
        prot_after = protected_hashes(); assert prot_before == prot_after; verify_frozen_integrity()
        return

    if args.run_3seeds:
        dump(OUT / 'plan.json', dict(
            experiment='light_hr_3seeds_v1_20261225', date='2026-12-25',
            arms=args.arms, seeds=args.seeds,
            crop_sha256={f'seed{s}': sha256(get_crop_path(s)) for s in SEEDS},
            hrnet_w18_sha256=sha256(find_hrnet_weights()),
            convnext_tiny_sha256=sha256(CONVNEXT_WEIGHTS),
            val_manifest_sha256=sha256(VAL_DIR / 'manifest.csv'),
            test_sealed=True,
        ))
        for seed in args.seeds:
            for arm in args.arms:
                train_single_arm_seed(arm, seed, train_docs_by_id, val_docs, weak_access, std_store)
        prot_after = protected_hashes(); assert prot_before == prot_after; verify_frozen_integrity()
        skips = {}
        for arm in args.arms:
            for seed in args.seeds:
                p = OUT / f'seed{seed}' / arm / 'train_summary.json'
                if p.exists():
                    d = read(p); skips[f'{arm}_s{seed}'] = d['pretrain_skips'] + d['fine_skips']
        dump(OUT / 'complete.json', dict(
            completed_at=time.strftime('%Y-%m-%dT%H:%M:%S+08:00'),
            arms=args.arms, seeds=args.seeds, skips=skips,
            protected_files_verified=len(prot_after), test_sealed=True,
        ))
        print('LIGHT-HR 3-SEED TRAINING COMPLETE & INTEGRITY VERIFIED!', flush=True)


if __name__ == '__main__':
    main()
