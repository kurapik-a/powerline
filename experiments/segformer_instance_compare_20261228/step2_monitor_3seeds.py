"""Task A: Complete SegFormer-B0 surveillance benchmark to 3 paired random seeds (0, 1, 2).

Reuses verified Seed 0 untouched (step2_monitor/segformer_b0/final.pt + train64_fit.pkl).
Trains Seed 1 & Seed 2 under step2_monitor/segformer_b0_s1/ and segformer_b0_s2/ using
the EXACT same recipe (3,145 steps, BF16, skips=0, rng=20261227+seed).
Evaluates all 3 seeds of SegFormer-B0 & frozen ThinLine-HRNet L4_v2 (from
frozen_manifest_pre_unseal.json) on confirmed val22 & M4A (57 occlusion scenes).

Never touches sealed test14 or TTPLA test220.
"""
from __future__ import annotations

import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_eval as ce
import step2_monitor_segformer as s2
from common_eval import (
    EX, OUT, P, build_segformer_b0, patch_segformer_tracing,
    predict_segformer_prob, prob_to_maps, sha256_file,
)
from b0_freeze import read, set_seed, state_digest
from light_hr_frontend_run import ThinLineHRNetDetector
from local_model import predict_maps
from run_l4_hn_ms import MANUAL_CACHE_RO, ScaledManualStore, crop_manual_patch, crop_weak_scaled, verify_splits_and_load
from run_public_baselines import _make_batch, _seg_heat_loss
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes
import inputs as p0_inputs

assert Path(p0_inputs.__file__).resolve().parent == P

STEP2_DIR = s2.STEP2_DIR
FROZEN_MANIFEST = EX / 'pre_unseal_benchmarks_20261227' / 'frozen_manifest_pre_unseal.json'


def _seg_dir(seed: int) -> Path:
    return STEP2_DIR / ('segformer_b0' if seed == 0 else f'segformer_b0_s{seed}')


def _load_frozen_l4_specs():
    fm = read(FROZEN_MANIFEST)
    specs = {}
    for row in fm['models']:
        if row['arm'] == 'L4_hn_ms_v2':
            specs[int(row['seed'])] = row
    assert set(specs.keys()) == {0, 1, 2}, specs.keys()
    return specs


def train_or_load_seg_seed(seed: int, train_docs, pool, weak_access):
    sdir = _seg_dir(seed)
    sdir.mkdir(parents=True, exist_ok=True)
    ckpt = sdir / 'final.pt'
    sum_p = sdir / 'train_summary.json'
    if ckpt.exists() and sum_p.exists():
        meta = read(sum_p)
        assert sha256_file(ckpt) == meta['weight_sha256'], f'SegFormer s{seed} weight SHA mismatch!'
        assert int(meta['skips']) == 0 and int(meta['steps']) == 3145
        print(f'[Task A s{seed}] Reusing verified SegFormer-B0 ({sdir.name})', flush=True)
        model = build_segformer_b0(pretrained_init=False, ckpt_path=ckpt).cuda().eval()
        return model, meta

    assert seed in (1, 2), f'Unexpected training request for seed {seed}'
    verify_frozen_integrity()
    prot_before = protected_hashes()
    ms_store = ScaledManualStore(MANUAL_CACHE_RO, EX / 'l4_hn_ms_seed0_20261226' / 'ms_cache')
    for d in train_docs:
        _ = ms_store.get(d, 1.0)

    set_seed(seed)
    model = build_segformer_b0(pretrained_init=True).cuda().train()
    bb_ids = {id(p) for p in model.segformer.parameters()}
    lr_bb, lr_hd = 5e-5, 5e-4
    opt = torch.optim.AdamW([
        {'params': list(model.segformer.parameters()), 'lr': lr_bb},
        {'params': [p for p in model.parameters() if id(p) not in bb_ids], 'lr': lr_hd},
    ], weight_decay=0.01)

    rng = np.random.default_rng(20261227 + seed)
    t0 = time.time()
    steps = skips = 0
    log_rows = []

    # Stage 1: weak pretraining (5 epochs, batch=4, 512x512, BF16)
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
            mu = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            sd = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            x01 = (x * sd + mu).clamp(0.0, 1.0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = ce.segformer_logits(model, x01)
            loss = _seg_heat_loss(z.float(), h, v, pos_w=15.0, dice_w=1.0)
            assert torch.isfinite(loss), f'Non-finite weak loss at s{seed} step {steps+1}'
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            steps += 1
            log_rows.append({'stage': 'weak', 'step': steps, 'loss': round(float(loss.detach()), 5), 'skip': False})
        print(f'[Task A s{seed}] weak ep {ep+1}/{n_pre_ep} steps={steps} loss={float(loss.detach()):.4f} t={time.time()-t0:.0f}s', flush=True)

    # Stage 2: manual train64 fine-tuning (80 epochs, batch=4 + 2 weak replay, BF16)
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
                zm = ce.segformer_logits(model, xm01)
                zw = ce.segformer_logits(model, xw01)
            lm = _seg_heat_loss(zm.float(), hm, vm, pos_w=15.0, dice_w=1.0)
            lw = _seg_heat_loss(zw.float(), hw, vw, pos_w=15.0, dice_w=1.0)
            loss = lm + 0.35 * lw
            assert torch.isfinite(loss), f'Non-finite fine loss at s{seed} step {steps+1}'
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            steps += 1
            ft_steps += 1
            log_rows.append({'stage': 'fine', 'step': steps, 'loss': round(float(loss.detach()), 5), 'skip': False})
        if (ep + 1) % 20 == 0 or ep == 0:
            print(f'[Task A s{seed}] fine ep {ep+1}/{n_ft_ep} loss={float(loss.detach()):.4f} t={time.time()-t0:.0f}s', flush=True)

    assert protected_hashes() == prot_before, 'Protected hashes changed!'
    verify_frozen_integrity()
    torch.save(model.state_dict(), ckpt)
    (sdir / 'train_log.jsonl').write_text('\n'.join(json.dumps(r) for r in log_rows) + '\n', encoding='utf-8')
    summary = {
        'arch': 'segformer_b0',
        'seed': seed,
        'rng_seed': 20261227 + seed,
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
    print(f'[Task A s{seed} DONE] steps={steps} skips={skips} time={summary["train_seconds"]}s', flush=True)
    return model.eval(), summary


def fit_or_load_seg_bundle(seed: int, seg_model, train_docs):
    sdir = _seg_dir(seed)
    fit_p = sdir / 'train64_fit.pkl'
    if fit_p.exists():
        print(f'[Task A s{seed}] Reusing {fit_p.name}', flush=True)
        return p0_inputs.load(fit_p)
    print(f'[Task A s{seed}] Fitting BV-PhysCat strictly on train64 5-fold...', flush=True)
    tr_maps = {}
    for d in train_docs:
        rgb = np.array(Image.open(d['image_path']).convert('RGB'))
        tr_maps[d['image_id']] = prob_to_maps(predict_segformer_prob(seg_model, rgb))
    with patch_segformer_tracing():
        bundle = p0_inputs.fit64(train_docs, tr_maps, seed)
    p0_inputs.save(fit_p, bundle)
    print(f'[Task A s{seed}] tau_link={float(bundle["tau_link"]):.4f} tau_vis={float(bundle["tau_vis"]):.4f}', flush=True)
    return bundle


def _agg_mean_std_deltas(df: pd.DataFrame, group_cols: list[str], mode_col: str, metrics: list[str], delta_pairs: list[tuple[str, str, str]]):
    out_rows = []
    # Group means and sample stds
    for keys, sub in df.groupby(group_cols + [mode_col], sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        r = {c: v for c, v in zip(group_cols + [mode_col], keys)}
        r['row_type'] = 'mode_stat'
        r['n_seeds'] = len(sub)
        for m in metrics:
            vals = sub[m].astype(float)
            r[f'{m}_mean'] = round(float(vals.mean()), 3)
            r[f'{m}_std'] = round(float(vals.std(ddof=1)), 3) if len(vals) > 1 else 0.0
        out_rows.append(r)

    # Paired deltas per seed
    if group_cols:
        outer_iter = df.groupby(group_cols, sort=False)
    else:
        outer_iter = [((), df)]
    for gkeys, gsub in outer_iter:
        if not isinstance(gkeys, tuple):
            gkeys = (gkeys,)
        for name, a_mode, b_mode in delta_pairs:
            da = gsub[gsub[mode_col] == a_mode].set_index('seed').sort_index()
            db = gsub[gsub[mode_col] == b_mode].set_index('seed').sort_index()
            assert list(da.index) == list(db.index) == [0, 1, 2]
            r = {c: v for c, v in zip(group_cols, gkeys)}
            r[mode_col] = name
            r['row_type'] = 'paired_delta'
            r['n_seeds'] = 3
            for m in metrics:
                dv = da[m].astype(float) - db[m].astype(float)
                r[f'{m}_mean'] = round(float(dv.mean()), 3)
                r[f'{m}_std'] = round(float(dv.std(ddof=1)), 3)
            out_rows.append(r)
    return pd.DataFrame(out_rows)


def main():
    t_all = time.time()
    verify_frozen_integrity()
    prot_before = protected_hashes()
    train_docs, val_docs, pool, weak_access, _ = verify_splits_and_load()
    l4_specs = _load_frozen_l4_specs()
    rgbs_by_id = {d['image_id']: np.array(Image.open(d['image_path']).convert('RGB')) for d in val_docs}

    val_per_seed = []
    m4a_per_seed = []
    seg_summaries = {}

    for seed in (0, 1, 2):
        seg_model, s_meta = train_or_load_seg_seed(seed, train_docs, pool, weak_access)
        seg_summaries[str(seed)] = s_meta
        seg_bundle = fit_or_load_seg_bundle(seed, seg_model, train_docs)

        # Load frozen L4_v2
        spec = l4_specs[seed]
        l4_ckpt = ce.ROOT / spec['ckpt_path']
        l4_fit = ce.ROOT / spec['calibrator_path']
        assert sha256_file(l4_ckpt) == spec['ckpt_sha256'], f'L4_v2 s{seed} ckpt SHA mismatch!'
        assert sha256_file(l4_fit) == spec['calibrator_sha256'], f'L4_v2 s{seed} fit SHA mismatch!'
        set_seed(seed)
        l4_model = ThinLineHRNetDetector(pretrained=False)
        l4_model.load_state_dict(torch.load(l4_ckpt, map_location='cpu', weights_only=True))
        l4_model = l4_model.cuda().eval()
        l4_bundle = p0_inputs.load(l4_fit)
        bundles = {'seg': seg_bundle, 'l4': l4_bundle}

        # val22 eval
        seg_maps_val = {iid: prob_to_maps(predict_segformer_prob(seg_model, rgb)) for iid, rgb in rgbs_by_id.items()}
        l4_maps_val = {iid: predict_maps(l4_model, rgb) for iid, rgb in rgbs_by_id.items()}
        for mode in s2.MODES:
            md = seg_maps_val if mode.startswith('seg_') else l4_maps_val
            row, _, _ = s2._eval_mode_on_val(mode, val_docs, md, rgbs_by_id, bundles, return_preds=False)
            row['seed'] = seed
            val_per_seed.append(row)

        # M4A 57 scenes eval (silence per-seed stdout clutter lightly)
        m4a_df, _ = s2.eval_m4a_all(seg_model, l4_model, val_docs, bundles)
        m4a_df['seed'] = seed
        m4a_per_seed.extend(m4a_df.to_dict(orient='records'))

        del seg_model, l4_model
        torch.cuda.empty_cache()
        print(f'[Task A] Finished evaluation for seed {seed} ({time.time()-t_all:.1f}s)', flush=True)

    # Save per-seed tables
    v_df = pd.DataFrame(val_per_seed)
    v_df.to_csv(STEP2_DIR / 'val22_3seeds_per_seed.csv', index=False, encoding='utf-8-sig')
    m_df = pd.DataFrame(m4a_per_seed)
    m_df.to_csv(STEP2_DIR / 'm4a_3seeds_per_seed.csv', index=False, encoding='utf-8-sig')

    # Verify Seed 0 exact consistency with prior val22_2x2_summary.csv
    prior_s0 = pd.read_csv(STEP2_DIR / 'val22_2x2_summary.csv').set_index('mode')
    cur_s0 = v_df[v_df['seed'] == 0].set_index('mode')
    for mode in s2.MODES:
        for col in ('f1_1', 'f1_2', 'f1_4', 'ig_complete', 'inst_f1_4', 'inst_complete_90', 'split_wires'):
            assert abs(float(prior_s0.loc[mode, col]) - float(cur_s0.loc[mode, col])) < 1e-6, (mode, col)
    print('[Task A] Verified Seed 0 100% matches prior val22_2x2_summary.csv!', flush=True)

    val_metrics = [
        'f1_1', 'f1_2', 'f1_4', 'short4', 'short_ex1854',
        'p2g_med', 'p2g_p90', 'g2p_med', 'g2p_p90',
        'ig_complete', 'ig_multi', 'ig_gap', 'ig_dup',
        'ep_hit', 'ep_med', 'ep_p90',
        'inst_f1_4', 'inst_f1_2', 'inst_complete_90', 'inst_complete_90_pct',
        'split_wires', 'split_rate_pct', 'cross_wire_inst', 'cross_wire_rate_pct',
        'missed_wires', 'link_cwsr_pct', 'snow14_px', 'snow15_px',
        'cov_1854', 'cov_063014', 'cov_020214', 'cov_031501',
    ]
    val_deltas = [
        ('l4_raw_minus_seg_raw', 'l4_raw', 'seg_raw'),
        ('l4_anc_minus_seg_anc', 'l4_anchored', 'seg_anchored'),
        ('seg_anc_minus_seg_raw', 'seg_anchored', 'seg_raw'),
        ('l4_anc_minus_l4_raw', 'l4_anchored', 'l4_raw'),
        ('l4_anc_minus_seg_raw', 'l4_anchored', 'seg_raw'),
    ]
    v_sum = _agg_mean_std_deltas(v_df, [], 'mode', val_metrics, val_deltas)
    v_sum.to_csv(STEP2_DIR / 'val22_3seeds_summary_and_deltas.csv', index=False, encoding='utf-8-sig')

    m4a_metrics = [
        'edge_recall_pct', 'edge_prec_pct', 'edge_f1_pct', 'link_cwsr_pct',
        'link_cross_fp', 'inst_f1_4', 'complete_90', 'split_wires',
        'cross_wire_inst', 'cat_mean_px', 'picp_90', 'mean_sigma90_px',
    ]
    m4a_deltas = [
        ('l4_anc_minus_seg_anc', 'l4_anchored', 'seg_anchored'),
        ('seg_anc_minus_seg_raw', 'seg_anchored', 'seg_raw'),
        ('l4_anc_minus_l4_a1', 'l4_anchored', 'l4_a1_geom'),
        ('l4_anc_minus_seg_raw', 'l4_anchored', 'seg_raw'),
    ]
    m_sum = _agg_mean_std_deltas(m_df, ['regime'], 'mode', m4a_metrics, m4a_deltas)
    m_sum.to_csv(STEP2_DIR / 'm4a_3seeds_summary_and_deltas.csv', index=False, encoding='utf-8-sig')

    assert protected_hashes() == prot_before, 'Protected hashes changed!'
    verify_frozen_integrity()

    meta = {
        'task': 'Task_A_SegFormer_B0_3seeds',
        'seeds': [0, 1, 2],
        'seg_summaries': {k: {'steps': v['steps'], 'skips': v['skips'], 'weight_sha256': v['weight_sha256'], 'state_sha256': v['state_sha256']} for k, v in seg_summaries.items()},
        'seg_fit_sha256': {str(s): sha256_file(_seg_dir(s) / 'train64_fit.pkl') for s in (0, 1, 2)},
        'l4_manifest_sha256': sha256_file(FROZEN_MANIFEST),
        'seed0_consistency_ok': True,
        'protected_hashes_ok': True,
        'frozen_integrity_ok': True,
        'sealed_test14_accessed': False,
        'elapsed_s': round(time.time() - t_all, 1),
    }
    (STEP2_DIR / 'meta_3seeds.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')

    print('\n=== TASK A: val22 3-SEED SUMMARY (mean ± std) ===')
    for _, r in v_sum.iterrows():
        print(
            f"  {r['mode']:24s} [{r['row_type']:12s}] "
            f"F1@1={r['f1_1_mean']:6.2f}±{r['f1_1_std']:4.2f} "
            f"F1@2={r['f1_2_mean']:6.2f}±{r['f1_2_std']:4.2f} "
            f"F1@4={r['f1_4_mean']:6.2f}±{r['f1_4_std']:4.2f} "
            f"comp={r['ig_complete_mean']:6.2f}±{r['ig_complete_std']:4.2f} "
            f"InstF1={r['inst_f1_4_mean']:6.2f}±{r['inst_f1_4_std']:4.2f} "
            f"split={r['split_wires_mean']:5.2f}±{r['split_wires_std']:4.2f} "
            f"CWSR={r['link_cwsr_pct_mean']:6.2f}±{r['link_cwsr_pct_std']:4.2f} "
            f"031501={r['cov_031501_mean']:6.2f}±{r['cov_031501_std']:4.2f}"
        )
    print(f'[Task A DONE] total={meta["elapsed_s"]}s', flush=True)


if __name__ == '__main__':
    main()
