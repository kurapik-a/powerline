"""Part 1A: Strict train64 5-fold out-of-fold risk calibrator (zero val leakage).

Fits a lightweight L2-regularized LogisticRegression on 12 inference-only geometric/physical
features of `anchored`-selected links collected strictly on held-out train64 folds
(both raw fold images and controlled M4A synthetic occlusion views built solely from
those held-out train64 annotations).

Compares `anchored` vs `adaptive` vs `oof_risk` on val22, M4A (57 scenes), and ext_val11
for frozen L4_v2 (seeds 0/1/2) and D1_long_anchor (seeds 0/1/2).
Also exposes reusable `fit_and_save_oof_risk(...)` & `decode_oof_risk(...)` for Part 2.
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import hashlib
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import minimize

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'
V2_DIR = EX / 'l4_hn_ms_v2_3seeds_20261226'
MD2_DIR = EX / 'mixed_domains_20261226'
MDV2_DIR = EX / 'mixed_domains_v2_20261226'
EXT_DIR = EX / 'ext_val15_prep_20261226'

sys.path[:0] = [
    str(OUT),
    str(P),
    str(SRC),
    str(TOOLS),
    str(EX / 'short_cross_20261226'),
    str(EX / 'c2f_corridor_img61_20261226'),
    str(EX / 'ext_val15_prep_20261226'),
]

import paired_eval
assert Path(paired_eval.__file__).resolve().parent == P
import adaptive
assert Path(adaptive.__file__).resolve().parent == P
import links
assert Path(links.__file__).resolve().parent == P
import fixed_external
assert Path(fixed_external.__file__).resolve().parent == P
import inputs as p0_inputs
assert Path(p0_inputs.__file__).resolve().parent == P

from b0_freeze import read, set_seed, state_digest
from light_hr_frontend_run import ThinLineHRNetDetector
from local_model import predict_maps
from detection_metrics import score_image as det_score_image
from run_c2f61 import COARSE_SIDE, FLOOR_WEIGHT, build_global_corridor
from eval_ext_val15 import point_f1 as ext_point_f1

old = p0_inputs.old
g = p0_inputs.g
fit64 = p0_inputs.fit64
save = p0_inputs.save
load = p0_inputs.load
assign = p0_inputs.assign
measure = p0_inputs.measure
sample_line = p0_inputs.sample_line
official = paired_eval.official
build_c2f = paired_eval.build
assemble = paired_eval.assemble
features_at = paired_eval.features_at
adaptive_options = adaptive.options
score_linked = fixed_external.score_linked
category = links.category
csvout = links.csvout

FEAT_NAMES = [
    'one_minus_prob', 'gap_div_80', 'one_minus_par', 'one_minus_cos',
    'lat_div_10', 'rms', 'step_div_4', 'inv_near', 'inv_far',
    'inv_lo_div_20', 'heat', 'short_crowded',
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _pct(x, y):
    return 100.0 * x / y if y else float('nan')


def _f1(tp, fp, fn):
    return _pct(2 * tp, 2 * tp + fp + fn)


def edge_risk_features(x: dict, scale: float = 1.0) -> np.ndarray:
    """12-dim inference-only risk vector. Distance-like terms normalized by `scale`."""
    s = max(float(scale), 1e-6)
    gap = float(x['gap']) / s
    lat = float(x['lat']) / s
    step = float(x['step']) / s
    near = float(x['near']) / s
    far = float(x['far']) / s
    lo = float(x['lo']) / s
    return np.array([
        1.0 - float(x['prob']),
        gap / 80.0,
        1.0 - float(x['par']),
        1.0 - float(x['cos']),
        lat / 10.0,
        float(x['rms']),
        step / 4.0,
        1.0 / (near + 1.0),
        1.0 / (far + 1.0),
        1.0 / (lo / 20.0 + 1.0),
        float(x['heat']),
        float(gap < 10.0 and near <= 5.0),
    ], dtype=np.float64)


def load_ckpt_model(arm: str, seed: int):
    set_seed(seed)
    model = ThinLineHRNetDetector(pretrained=False)
    if arm == 'L4_v2':
        ckpt = V2_DIR / f'seed{seed}/fine_final.pt'
        meta = read(V2_DIR / f'seed{seed}/train_summary.json')
    elif arm == 'D1_long_anchor':
        ckpt = MDV2_DIR / f'D1_long_anchor/seed{seed}/final.pt'
        meta = read(MDV2_DIR / f'D1_long_anchor/seed{seed}/train_summary.json')
    else:
        ckpt = OUT / arm / f'seed{seed}/final.pt'
        meta = read(OUT / arm / f'seed{seed}/train_summary.json')
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    assert state_digest(sd) == meta['final_state_sha256'], f'{arm} s{seed} digest mismatch!'
    model.load_state_dict(sd)
    return model.cuda().eval()


def get_train64_maps(arm: str, seed: int, tr_docs, model):
    cdir = OUT / 'cache' / 'tr64_maps' / f'{arm}_s{seed}'
    cdir.mkdir(parents=True, exist_ok=True)
    maps = {}
    for d in tr_docs:
        iid = d['image_id']
        f = cdir / f'{iid}.pkl'
        if f.exists():
            maps[iid] = load(f)
        else:
            m = predict_maps(model, np.array(Image.open(d['image_path']).convert('RGB')))
            save(f, m)
            maps[iid] = m
    return maps


def collect_oof_links(arm: str, seed: int, tr_docs, tr_maps, model, folds):
    """Collect anchored-selected links strictly on held-out train64 folds (raw + synthetic M4A)."""
    # Pre-verify fold partition matches p0_transfer exactly
    p0_meta = read(P / f'v2{seed}.json')
    assert folds == p0_meta['folds'], f'Fold mismatch seed {seed}!'

    tr_by_id = {d['image_id']: d for d in tr_docs}
    rows = []

    for fi, val_ids in enumerate(folds):
        val_set = set(val_ids)
        train_fold_docs = [d for d in tr_docs if d['image_id'] not in val_set]
        val_fold_docs = [tr_by_id[iid] for iid in val_ids]
        fold_maps = {d['image_id']: tr_maps[d['image_id']] for d in train_fold_docs}
        # Fit BV-PhysCat v3 strictly on the 4 training folds
        fold_bundle = fit64(train_fold_docs, fold_maps, seed * 10 + fi)

        # 1. Held-out raw train64 fold images
        for d in val_fold_docs:
            iid = d['image_id']
            rgb = np.array(Image.open(d['image_path']).convert('RGB'))
            m = tr_maps[iid]
            rec = official(m, rgb, fold_bundle)
            ps, n, base, sel, z, cache = rec
            owners = [q[0] for q in g._assign_paths_to_gt(ps, d)]
            for e, vis in sel.items():
                if e not in z:
                    continue
                lbl = category(owners, e)
                if lbl not in ('same', 'cross'):
                    continue
                x = dict(z[e])
                x['near'], x['far'] = features_at(ps, e)
                fv = edge_risk_features(x, scale=1.0)
                rows.append({
                    'fold': fi, 'image_id': iid, 'reg': 'train_raw',
                    'y': 1 if lbl == 'same' else 0, 'label': lbl, 'visible': int(vis),
                    **{nm: float(val) for nm, val in zip(FEAT_NAMES, fv)},
                })

        # 2. Held-out train64 fold controlled synthetic occlusion (M4A built ONLY from train64 fold GT)
        # Skip empty docs for M4A generator
        non_empty_fold = [d for d in val_fold_docs if d['instances']]
        if non_empty_fold:
            try:
                fold_m4a, _ = old.build_m4a_suite(non_empty_fold)
            except Exception as exc:
                print(f'  [warn] fold {fi} build_m4a_suite skipped: {exc}', flush=True)
                fold_m4a = {}
            for reg, part in fold_m4a.items():
                for iid, (rgb_s, d_s, cuts_s) in part.items():
                    m_s = predict_maps(model, rgb_s)
                    rec = official(m_s, rgb_s, fold_bundle)
                    ps, n, base, sel, z, cache = rec
                    owners = [q[0] for q in g._assign_paths_to_gt(ps, d_s)]
                    for e, vis in sel.items():
                        if e not in z:
                            continue
                        lbl = category(owners, e)
                        if lbl not in ('same', 'cross'):
                            continue
                        x = dict(z[e])
                        x['near'], x['far'] = features_at(ps, e)
                        fv = edge_risk_features(x, scale=1.0)
                        rows.append({
                            'fold': fi, 'image_id': iid, 'reg': f'train_{reg}',
                            'y': 1 if lbl == 'same' else 0, 'label': lbl, 'visible': int(vis),
                            **{nm: float(val) for nm, val in zip(FEAT_NAMES, fv)},
                        })
    return pd.DataFrame(rows)


def _fit_l2_logreg(X: np.ndarray, y: np.ndarray, C: float = 0.5):
    """Exact L2-regularized binary logistic regression via L-BFGS-B (no sklearn needed)."""
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    Z = (X - mu) / sd
    yf = y.astype(np.float64)
    lam = 1.0 / max(float(C), 1e-6)

    def obj_grad(params):
        b = params[0]
        w = params[1:]
        s = np.clip(b + Z @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-s))
        loss = float(np.sum(np.logaddexp(0.0, s) - yf * s) + 0.5 * lam * np.sum(w * w))
        diff = p - yf
        gb = float(np.sum(diff))
        gw = Z.T @ diff + lam * w
        return loss, np.r_[gb, gw]

    x0 = np.zeros(X.shape[1] + 1, dtype=np.float64)
    res = minimize(obj_grad, x0, jac=True, method='L-BFGS-B', options={'maxiter': 1000})
    return {'mu': mu, 'sd': sd, 'intercept': float(res.x[0]), 'coef': np.asarray(res.x[1:], dtype=np.float64)}


def _predict_l2_logreg(model: dict, X: np.ndarray) -> np.ndarray:
    Z = (X - model['mu']) / model['sd']
    s = np.clip(model['intercept'] + Z @ model['coef'], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-s))


def fit_oof_risk_model(df_oof: pd.DataFrame, seed: int, max_cwsr: float = 0.035, min_keep_frac: float = 0.60):
    """Nested 5-fold group CV over train64 images to pick tau_safe with ZERO external leakage."""
    X = df_oof[FEAT_NAMES].to_numpy(dtype=np.float64)
    y = df_oof['y'].to_numpy(dtype=np.int64)
    folds = df_oof['fold'].to_numpy(dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    assert n_pos >= 10, f'Too few same links in OOF: {n_pos}'
    assert n_neg >= 5, f'STOP_TOO_FEW_CROSS: only {n_neg} cross links in train64 OOF!'

    oof_p = np.zeros(len(df_oof), dtype=np.float64)
    for fi in sorted(np.unique(folds)):
        is_v = folds == fi
        is_t = ~is_v
        if y[is_t].min() == y[is_t].max():
            oof_p[is_v] = float(y[is_t].mean())
            continue
        m_fold = _fit_l2_logreg(X[is_t], y[is_t], C=0.5)
        oof_p[is_v] = _predict_l2_logreg(m_fold, X[is_v])

    # Select threshold purely on OOF predictions
    # Note: y=1 is `same` (safe), y=0 is `cross` (risk)
    # Keep edge iff p_safe >= tau_safe
    best_under_cap = None
    best_f05 = None
    grid_rows = []
    for tau in np.linspace(0.30, 0.90, 61):
        keep = oof_p >= tau
        kept_n = int(keep.sum())
        if kept_n == 0:
            continue
        tp = int((keep & (y == 1)).sum())
        fp = int((keep & (y == 0)).sum())
        fn = int(((~keep) & (y == 1)).sum())
        cwsr = fp / max(1, tp + fp)
        keep_frac = kept_n / max(1, len(y))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        # F0.5 puts 4x weight on precision (suppressing cross-wire)
        f05 = (1.25 * prec * rec) / max(1e-12, 0.25 * prec + rec)
        grid_rows.append({'tau': round(float(tau), 3), 'tp': tp, 'fp': fp, 'fn': fn, 'cwsr': round(cwsr, 4), 'keep_frac': round(keep_frac, 4), 'f05': round(f05, 4)})
        if cwsr <= max_cwsr and keep_frac >= min_keep_frac:
            cand = (tp, -cwsr, -float(tau))
            if best_under_cap is None or cand > best_under_cap[0]:
                best_under_cap = (cand, float(tau), {'rule': 'cwsr_cap', 'oof_tp': tp, 'oof_fp': fp, 'oof_fn': fn, 'oof_cwsr': cwsr, 'oof_keep_frac': keep_frac, 'oof_f05': f05})
        if keep_frac >= min_keep_frac:
            cand2 = (f05, tp, -cwsr)
            if best_f05 is None or cand2 > best_f05[0]:
                best_f05 = (cand2, float(tau), {'rule': 'f05_fallback', 'oof_tp': tp, 'oof_fp': fp, 'oof_fn': fn, 'oof_cwsr': cwsr, 'oof_keep_frac': keep_frac, 'oof_f05': f05})

    if best_under_cap is not None:
        tau_safe, stats = best_under_cap[1], best_under_cap[2]
    elif best_f05 is not None:
        tau_safe, stats = best_f05[1], best_f05[2]
    else:
        tau_safe = 0.50
        stats = {'rule': 'default_050', 'oof_tp': 0, 'oof_fp': 0, 'oof_fn': 0, 'oof_cwsr': float('nan'), 'oof_keep_frac': float('nan'), 'oof_f05': float('nan')}

    # Also record raw anchored OOF baseline CWSR
    base_cwsr = n_neg / max(1, n_pos + n_neg)
    lr_full = _fit_l2_logreg(X, y, C=0.5)

    return {
        'model': lr_full,
        'tau_safe': float(tau_safe),
        'feat_names': FEAT_NAMES,
        'n_oof_total': len(df_oof),
        'n_oof_same': n_pos,
        'n_oof_cross': n_neg,
        'base_oof_cwsr': float(base_cwsr),
        'n_raw_rows': int((df_oof.reg == 'train_raw').sum()),
        'n_m4a_rows': int((df_oof.reg != 'train_raw').sum()),
        'coefs': {nm: round(float(c), 4) for nm, c in zip(FEAT_NAMES, lr_full['coef'])},
        'intercept': round(float(lr_full['intercept']), 4),
        'oof_stats': stats,
    }


def apply_oof_risk_filter(rec, risk_obj: dict, scale: float = 1.0):
    ps, n, base, sel, z, cache = rec
    if not sel:
        return ps, {}
    lr_model = risk_obj['model']
    tau = risk_obj['tau_safe']
    kept = {}
    for e, vis in sel.items():
        if e not in z:
            kept[e] = vis
            continue
        x = dict(z[e])
        if 'near' not in x or 'far' not in x:
            x['near'], x['far'] = features_at(ps, e)
        fv = edge_risk_features(x, scale=scale)[None, :]
        p_safe = float(_predict_l2_logreg(lr_model, fv)[0])
        if p_safe >= tau:
            kept[e] = vis
    return ps, kept


def fit_and_save_oof_risk(arm: str, seed: int, tr_docs, model, force: bool = False):
    out_pkl = OUT / f'oof_risk_{arm}_s{seed}.pkl'
    out_csv = OUT / f'oof_risk_{arm}_s{seed}_links.csv'
    if out_pkl.exists() and not force:
        return load(out_pkl)
    folds = [list(t) for t in np.array_split(np.random.default_rng(seed).permutation(sorted(d['image_id'] for d in tr_docs)), 5)]
    tr_maps = get_train64_maps(arm, seed, tr_docs, model)
    df_oof = collect_oof_links(arm, seed, tr_docs, tr_maps, model, folds)
    df_oof.to_csv(out_csv, index=False, encoding='utf-8-sig')
    risk_obj = fit_oof_risk_model(df_oof, seed=seed)
    save(out_pkl, risk_obj)
    print(
        f'[OOF {arm} s{seed}] total={risk_obj["n_oof_total"]} (same={risk_obj["n_oof_same"]}, cross={risk_obj["n_oof_cross"]}, '
        f'raw={risk_obj["n_raw_rows"]}, m4a={risk_obj["n_m4a_rows"]}) base_cwsr={100*risk_obj["base_oof_cwsr"]:.2f}% -> '
        f'rule={risk_obj["oof_stats"]["rule"]} tau={risk_obj["tau_safe"]:.2f} '
        f'oof_cwsr={100*risk_obj["oof_stats"]["oof_cwsr"]:.2f}% keep={100*risk_obj["oof_stats"]["oof_keep_frac"]:.1f}%',
        flush=True,
    )
    return risk_obj


def eval_strategies_on_suites(arm: str, seed: int, model, bundle, risk_obj: dict, va_docs, m4a_suite, ext_items):
    rows = []

    def _rec_modes(rec, scale: float):
        ps, n, base, sel, z, cache = rec
        for e, x in z.items():
            x['near'], x['far'] = features_at(ps, e)
            x['guided'] = (scale > 1.0)
        _, ps_ada, sel_ada = next(adaptive_options(rec))
        ps_oof, sel_oof = apply_oof_risk_filter(rec, risk_obj, scale=scale)
        return [
            ('anchored', ps, sel, cache),
            ('adaptive', ps_ada, sel_ada, cache),
            ('oof_risk', ps_oof, sel_oof, cache),
        ]

    # 1. val22
    for d in va_docs:
        iid = d['image_id']
        rgb = np.array(Image.open(d['image_path']).convert('RGB'))
        m = predict_maps(model, rgb)
        rec = official(m, rgb, bundle)
        for mode, m_ps, m_sel, cache in _rec_modes(rec, 1.0):
            pi = assemble(m_ps, m_sel, cache)
            ins = det_score_image(pi, old.docs_to_truth(d), thresholds=(4,), width=d['width'], height=d['height'])['detection']['4']['instance']
            owners = [q[0] for q in g._assign_paths_to_gt(m_ps, d)]
            counts = Counter(category(owners, e) for e in m_sel)
            c, _, _ = measure([], [{'a': a, 'b': b} for a, b in m_sel], owners)
            rows.append({
                'arm': arm, 'seed': seed, 'mode': mode, 'reg': 'val', 'image': iid,
                'itp': ins['tp'], 'ifp': ins['fp'], 'ifn': ins['fn'],
                'same': counts['same'], 'cross': c['cross'], 'unknown': c['unknown'], 'links': c['links'],
                'tp': 0, 'fp': 0, 'fn': 0, 'cuts': 0, 'recovered': 0,
                'pt_tp_p': 0, 'pt_pred': 0, 'pt_tp_g': 0, 'pt_gt': 0,
                'cov_cross': 0, 'cov_same': 0,
            })

    # 2. M4A 57 scenes
    for reg, part in m4a_suite.items():
        for iid, (rgb, d, cuts) in part.items():
            m = predict_maps(model, rgb)
            rec = official(m, rgb, bundle)
            for mode, m_ps, m_sel, cache in _rec_modes(rec, 1.0):
                pi = assemble(m_ps, m_sel, cache)
                ins = det_score_image(pi, old.docs_to_truth(d), thresholds=(4,), width=d['width'], height=d['height'])['detection']['4']['instance']
                owners = [q[0] for q in g._assign_paths_to_gt(m_ps, d)]
                counts = Counter(category(owners, e) for e in m_sel)
                c, _, _ = measure(assign(cuts, m_ps, sample_line), [{'a': a, 'b': b} for a, b in m_sel], owners)
                rows.append({
                    'arm': arm, 'seed': seed, 'mode': mode, 'reg': reg, 'image': iid,
                    'itp': ins['tp'], 'ifp': ins['fp'], 'ifn': ins['fn'],
                    'same': counts['same'], 'cross': c['cross'], 'unknown': c['unknown'], 'links': c['links'],
                    'tp': c['tp'], 'fp': c['fp'], 'fn': c['fn'], 'cuts': c['cuts'], 'recovered': c['recovered'],
                    'pt_tp_p': 0, 'pt_pred': 0, 'pt_tp_g': 0, 'pt_gt': 0,
                    'cov_cross': 0, 'cov_same': 0,
                })

    # 3. ext_val11 (fixed_external.score_linked, eq4)
    for it in ext_items:
        iid = it['id']
        ann_p = ROOT / it['annotation_file']
        assert sha256_file(ann_p) == it['annotation_sha256']
        doc = read(ann_p)
        rgb = np.array(Image.open(ROOT / it['rgb_png']).convert('RGB'))
        h, w = rgb.shape[:2]
        m = predict_maps(model, rgb)
        scale = 1.0
        if max(w, h) > 1000:
            scale = max(w, h) / float(COARSE_SIDE)
            small = np.array(Image.fromarray(rgb).resize((round(w / scale), round(h / scale)), Image.Resampling.BICUBIC))
            corridor, _ = build_global_corridor(predict_maps(model, small)['heat'][0], (h, w))
            m['heat'] = (m['heat'] * (FLOOR_WEIGHT + (1.0 - FLOOR_WEIGHT) * corridor)[None]).astype(np.float32)
        rec = build_c2f(m, scale, rgb, bundle) if scale > 1.0 else official(m, rgb, bundle)
        st = float(it['scale_vs_864'])
        for mode, m_ps, m_sel, cache in _rec_modes(rec, scale):
            pi = assemble(m_ps, m_sel, cache)
            sc = score_linked(pi, doc, m_ps, m_sel, scale_tol=st)
            pp_e, pt_e, pg_e, gt_e = ext_point_f1(pi, doc, 4.0 * st)
            rows.append({
                'arm': arm, 'seed': seed, 'mode': mode, 'reg': 'ext_eq4', 'image': iid,
                'itp': sc['tp_eq4'], 'ifp': sc['fp_eq4'], 'ifn': sc['fn_eq4'],
                'same': sc['link_same_eq'], 'cross': sc['link_cross_eq'], 'unknown': sc['link_unk_eq'],
                'links': sc['link_same_eq'] + sc['link_cross_eq'] + sc['link_unk_eq'],
                'tp': 0, 'fp': 0, 'fn': 0, 'cuts': 0, 'recovered': 0,
                'pt_tp_p': pp_e, 'pt_pred': pt_e, 'pt_tp_g': pg_e, 'pt_gt': gt_e,
                'cov_cross': sc['coverage_link_cross_eq'], 'cov_same': sc['coverage_link_same_eq'],
            })
    return pd.DataFrame(rows)


def _agg_df(df: pd.DataFrame):
    out = []
    for (arm, seed, mode, reg), sub in df.groupby(['arm', 'seed', 'mode', 'reg']):
        itp, ifp, ifn = int(sub.itp.sum()), int(sub.ifp.sum()), int(sub['ifn'].sum())
        sm, cr, uk, ln = int(sub.same.sum()), int(sub.cross.sum()), int(sub.unknown.sum()), int(sub.links.sum())
        tp, fp, fn = int(sub.tp.sum()), int(sub.fp.sum()), int(sub.fn.sum())
        p_tp, p_n, r_tp, r_n = int(sub.pt_tp_p.sum()), int(sub.pt_pred.sum()), int(sub.pt_tp_g.sum()), int(sub.pt_gt.sum())
        c_cr, c_sm = int(sub.cov_cross.sum()), int(sub.cov_same.sum())
        pr = _pct(p_tp, p_n) if p_n else float('nan')
        rc = _pct(r_tp, r_n) if r_n else float('nan')
        ptf1 = 2 * pr * rc / max(1e-9, pr + rc) if (p_n and r_n) else float('nan')
        out.append({
            'arm': arm, 'seed': int(seed), 'mode': mode, 'reg': reg,
            'inf1': round(_f1(itp, ifp, ifn), 4),
            'same': sm, 'cross': cr, 'unknown': uk, 'links': ln,
            'unk_pct': round(_pct(uk, ln), 4) if ln else float('nan'),
            'cwsr': round(_pct(cr, sm + cr), 4) if (sm + cr) else float('nan'),
            'cov_cwsr': round(_pct(c_cr, c_sm + c_cr), 4) if (c_sm + c_cr) else float('nan'),
            'edge_f1': round(_f1(tp, fp, fn), 4) if (tp + fp + fn) else float('nan'),
            'pt_f1': round(ptf1, 4) if np.isfinite(ptf1) else float('nan'),
        })
    return pd.DataFrame(out)


def main():
    t0 = time.time()
    tr_docs, va_docs = old.load_confirmed_docs()
    m4a_suite, _ = old.build_m4a_suite(va_docs)
    ext_items = read(EXT_DIR / 'ext_val11_manifest.json')['items']

    all_detail = []
    meta_records = []
    for arm in ('L4_v2', 'D1_long_anchor'):
        for seed in (0, 1, 2):
            model = load_ckpt_model(arm, seed)
            if arm == 'L4_v2':
                bundle = load(P / f'cache/v2{seed}/fit.pkl')
            else:
                bundle = load(MDV2_DIR / f'D1_long_anchor/seed{seed}/refit_fit.pkl')
            risk_obj = fit_and_save_oof_risk(arm, seed, tr_docs, model)
            meta_records.append({
                'arm': arm, 'seed': seed, 'tau_safe': risk_obj['tau_safe'],
                'n_oof_total': risk_obj['n_oof_total'],
                'n_oof_same': risk_obj['n_oof_same'],
                'n_oof_cross': risk_obj['n_oof_cross'],
                'base_oof_cwsr': round(100.0 * risk_obj['base_oof_cwsr'], 2),
                'oof_rule': risk_obj['oof_stats']['rule'],
                'oof_cwsr': round(100.0 * risk_obj['oof_stats']['oof_cwsr'], 2),
                'oof_keep_frac': round(100.0 * risk_obj['oof_stats']['oof_keep_frac'], 2),
                'coefs': risk_obj['coefs'],
            })
            df_d = eval_strategies_on_suites(arm, seed, model, bundle, risk_obj, va_docs, m4a_suite, ext_items)
            all_detail.append(df_d)
            del model
            torch.cuda.empty_cache()

    detail_df = pd.concat(all_detail, ignore_index=True)
    detail_df.to_csv(OUT / 'oof_risk_detail.csv', index=False, encoding='utf-8-sig')
    per_seed_df = _agg_df(detail_df)
    per_seed_df.to_csv(OUT / 'oof_risk_per_seed.csv', index=False, encoding='utf-8-sig')

    sum_rows = []
    for (arm, mode, reg), sub in per_seed_df.groupby(['arm', 'mode', 'reg']):
        r = {'arm': arm, 'mode': mode, 'reg': reg}
        for col in ('inf1', 'cwsr', 'unk_pct', 'edge_f1', 'pt_f1', 'cov_cwsr', 'same', 'cross', 'unknown'):
            vals = sub[col].astype(float)
            r[f'{col}_mean'] = round(float(vals.mean()), 4) if vals.notna().any() else float('nan')
            r[f'{col}_std'] = round(float(vals.std(ddof=1)), 4) if vals.notna().sum() >= 2 else float('nan')
        sum_rows.append(r)
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT / 'oof_risk_summary.csv', index=False, encoding='utf-8-sig')
    (OUT / 'oof_risk_meta.json').write_text(json.dumps(meta_records, indent=2, ensure_ascii=False), encoding='utf-8')

    print('\n=== OOF RISK SUMMARY (3-SEED MEAN ± STD) ===')
    for reg in ('val', 'M4A-Spacer', 'M4A-Glare', 'M4A-LowContrast', 'ext_eq4'):
        print(f'\n--- {reg} ---')
        sub = sum_df[sum_df.reg == reg].sort_values(['arm', 'mode'])
        for r in sub.itertuples():
            print(f'  {r.arm:15s} {r.mode:9s}  InF1={r.inf1_mean:5.2f}±{r.inf1_std:4.2f}  CWSR={r.cwsr_mean:5.2f}±{r.cwsr_std:4.2f}  cross={r.cross_mean:4.1f}  unk={r.unk_pct_mean:4.1f}%  EF1={r.edge_f1_mean:5.2f}  PtF1={r.pt_f1_mean:5.2f}')
    print(f'\nDone in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
