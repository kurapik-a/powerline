"""Phase 1 & 2 evaluation script for mixed_domains_v2_20261226.

Supports:
  --mode val_only : Evaluates val22 M0 + 19-img integrity, fixed P0 & refit train64-5fold
                    (A4/anchored/adaptive) on val22 + M4A, ext_val11 (fixed_external.score_linked),
                    01-12 OSD corner false positives, and TTPLA val109 (NO test220!).
  --mode full     : Same as val_only plus ONE-TIME TTPLA test220 evaluation.
  --mode tt_only  : Evaluates TTPLA val109 & test220 only (used for frozen L4_v2 seed 1/2 baseline).

Strictly read-only on all historical directories and never touches sealed test14.
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import csv
import hashlib
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'
V2_DIR = EX / 'l4_hn_ms_v2_3seeds_20261226'
EXT_DIR = EX / 'ext_val15_prep_20261226'
INF_DIR = EX / 'img_inference_20261226'
C2F_BASE_DIR = EX / 'c2f_corridor_img61_20261226'
TT_CACHE_RO = P / 'ttcache'
TT_MANIFEST_RO = P / 'ttmanifest.json'

sys.path[:0] = [
    str(OUT),
    str(P),
    str(SRC),
    str(TOOLS),
    str(EX / 'short_cross_20261226'),
    str(EX / 'c2f_corridor_img61_20261226'),
    str(EX / 'ext_val15_prep_20261226'),
    str(EX / 'ttpla_zeroshot_20261226'),
    str(TT_CACHE_RO / 'vendor'),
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
from local_graph import length, trace_maps
from local_model import predict_maps
from reeval_b0_full import extra, ig, integrity_summary, score_image as local_score
from detection_metrics import score_image as det_score_image
from run_c2f61 import COARSE_SIDE, FLOOR_WEIGHT, build_global_corridor
from eval_ext_val15 import aggregate_rows
from eval_ttpla_zeroshot import _agg_run, _score_one
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as masklib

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
decode_adaptive = adaptive.decode_adaptive
score_linked = fixed_external.score_linked
category = links.category
csvout = links.csvout


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()


def _plain(x):
    if isinstance(x, np.generic):
        return x.item()
    return x


def _pct(x, y):
    return 100.0 * x / y if y else float('nan')


def _f1(tp, fp, fn):
    return _pct(2 * tp, 2 * tp + fp + fn)


def load_model(arm: str, seed: int):
    set_seed(seed)
    model = ThinLineHRNetDetector(pretrained=False)
    if arm == 'L4_v2':
        ckpt = V2_DIR / f'seed{seed}/fine_final.pt'
        meta = read(V2_DIR / f'seed{seed}/train_summary.json')
    else:
        ckpt = OUT / arm / f'seed{seed}/final.pt'
        meta = read(OUT / arm / f'seed{seed}/train_summary.json')
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    assert state_digest(sd) == meta['final_state_sha256'], f'{arm} s{seed} digest mismatch!'
    model.load_state_dict(sd)
    return model.cuda().eval()


def _rle(xs, ys):
    v = np.sort(xs * 2160 + ys)
    ends = np.flatnonzero(np.diff(v) != 1)
    lo = np.r_[v[0], v[ends + 1]]
    hi = np.r_[v[ends] + 1, v[-1] + 1]
    counts = np.r_[np.column_stack([lo - np.r_[0, hi[:-1]], hi - lo]).ravel(), 8294400 - hi[-1]]
    return masklib.frPyObjects({'counts': counts.tolist(), 'size': [2160, 3840]}, 2160, 3840)


def _proposals(m, ps, iid):
    if not ps:
        return []
    heat = m['heat'][0]
    pts = np.concatenate(ps)
    ids = np.repeat(np.arange(len(ps)), [len(p) for p in ps])
    y, x = np.nonzero(heat >= 0.5)
    if not len(y):
        return []
    dist, idx = cKDTree(pts).query(np.column_stack([x, y]))
    canvas = np.zeros_like(heat, dtype=np.int32)
    good = dist <= 3
    canvas[y[good], x[good]] = ids[idx[good]] + 1
    ymap = np.floor((np.arange(2160) + 0.5) * 0.225).astype(int)
    xmap = np.floor((np.arange(3840) + 0.5) * 0.225).astype(int)
    cy, cx = np.nonzero(canvas)
    if not len(cy):
        return []
    x0 = np.ceil(cx / 0.225 - 0.5).astype(int)
    y0 = np.ceil(cy / 0.225 - 0.5).astype(int)
    xx = x0[:, None] + np.tile(np.arange(5), 5)
    yy = y0[:, None] + np.repeat(np.arange(5), 5)
    valid = (xx < 3840) & (yy < 2160) & (xmap[xx.clip(0, 3839)] == cx[:, None]) & (ymap[yy.clip(0, 2159)] == cy[:, None])
    labels = np.broadcast_to(canvas[cy, cx, None], valid.shape)[valid]
    xx = xx[valid]
    yy = yy[valid]
    out = []
    for k in np.unique(labels):
        take = labels == k
        rm = _rle(xx[take], yy[take])
        assert int(masklib.area(rm)) == int(take.sum())
        path = np.rint(ps[k - 1]).astype(int)
        conf = heat[path[:, 1], path[:, 0]].mean() * min(1.0, len(path) / 80.0) ** 0.25
        rm['counts'] = rm['counts'].decode()
        out.append({'image_id': iid, 'category_id': 1, 'score': float(conf), 'segmentation': rm})
    return out


def eval_ttpla_split(model, arm: str, seed: int, split: str, out_dir: Path):
    assert split in ('val', 'test')
    jpath = out_dir / f'tt_{split}.json'
    cpath = out_dir / f'tt_{split}.csv'
    if jpath.exists() and cpath.exists():
        print(f'[{arm} s{seed}] TTPLA {split} cached, skipping.', flush=True)
        return read(jpath)

    # Load author manifest strictly
    tt_manifest = read(TT_MANIFEST_RO)
    rs_meta = tt_manifest[split]
    assert len(rs_meta) == (109 if split == 'val' else 220)
    # Build record lookup with annotations from _external_datasets
    tbl = {}
    for sp in ('train', 'val', 'test'):
        z = ROOT / '_external_datasets' / f'ttpla_{sp}'
        recs = json.loads((z / ('annotations.json' if sp == 'test' else 'records.json')).read_text(encoding='utf-8'))
        for rec in recs:
            key = Path(rec.get('orig_file_name', rec['file_name'])).stem
            tbl[key] = rec

    gt = COCO()
    images, anns, rows, preds = [], [], [], []
    t0 = time.time()
    for rm in rs_meta:
        key = rm['key']
        rec = tbl[key]
        iid = rec['image_id']
        images.append({'id': iid, 'width': 3840, 'height': 2160})
        for cat, poly in zip(rec['annotations']['category_id'], rec['annotations']['segmentation']):
            if cat != 1 or len(poly) < 6:
                continue
            rr = masklib.frPyObjects([poly], 2160, 3840)[0]
            anns.append({
                'id': len(anns) + 1, 'image_id': iid, 'category_id': 1,
                'segmentation': [poly], 'bbox': masklib.toBbox(rr).tolist(),
                'area': float(masklib.area(rr)), 'iscrowd': 0,
            })
        a = np.load(TT_CACHE_RO / f'{key}.npy')
        rgb = np.ascontiguousarray(a[:, :, :3])
        mask = a[:, :, 3]
        valid = a[:, :, 4] == 0
        sk = a[:, :, 5]
        m = predict_maps(model, rgb)
        paths, _ = trace_maps(m, 0.35, 12.0)
        row = _score_one(paths, mask, sk, np.zeros_like(mask), 1.0)
        row['id'] = iid
        row['key'] = key
        b = m['heat'][0] >= 0.5
        row['inter'] = int((b & (mask > 0) & valid).sum())
        row['union'] = int(((mask > 0) | b)[valid].sum())
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype('float32')
        dz = gray - cv2.blur(gray, (15, 15))
        y, x = np.nonzero((sk > 0) & valid)
        hit = (cKDTree(np.concatenate(paths)).query(np.column_stack([x, y]))[0] <= 4.0) if (paths and len(x)) else np.zeros(len(x), bool)
        for pol, sel in (('bright', dz[y, x] > 5), ('dark', dz[y, x] < -5)):
            row[pol] = int(sel.sum())
            row[pol + '_hits'] = int(hit[sel].sum())
        preds.extend(_proposals(m, paths, iid))
        rows.append(row)

    csvout(cpath, rows)
    gt.dataset = {'info': {}, 'images': images, 'annotations': anns, 'categories': [{'id': 1, 'name': 'cable'}]}
    gt.createIndex()
    stat = _agg_run(rows, f'tt_{split}_{arm}_s{seed}', arm, seed, '864')
    for k in ('tower_fp_arc_per_img', 'tower_fp_pt_pct'):
        stat.pop(k, None)
    if preds:
        dt = gt.loadRes(preds)
        for typ in ('segm', 'bbox'):
            ev = COCOeval(gt, dt, typ)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            for k, n in enumerate(('AP', 'AP50', 'AP75')):
                stat[typ + n] = float(100.0 * ev.stats[k])
    else:
        for typ in ('segm', 'bbox'):
            for n in ('AP', 'AP50', 'AP75'):
                stat[typ + n] = 0.0
    for pol in ('bright', 'dark'):
        tot_p = sum(r[pol] for r in rows)
        stat[pol] = float(100.0 * sum(r[pol + '_hits'] for r in rows) / max(1, tot_p))
    stat['IoU'] = float(100.0 * sum(r['inter'] for r in rows) / max(1, sum(r['union'] for r in rows)))
    stat['eval_seconds'] = round(time.time() - t0, 1)
    jpath.write_text(json.dumps(stat, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[{arm} s{seed}] TTPLA {split}: skel_f1_4={stat["skel_f1_4"]:.2f} mask_f1_4={stat["mask_f1_4"]:.2f} bright={stat["bright"]:.2f} dark={stat["dark"]:.2f} IoU={stat["IoU"]:.2f} empty={stat["empty_fp_paths"]}/{stat["empty_fp_arc_864"]:.1f}px ({stat["eval_seconds"]}s)', flush=True)
    return stat


def _score_rec_modes(rec, d, cuts, reg, iid, arm, seed, tag):
    """Score A4, anchored, adaptive on a single val22/M4A image record."""
    ps, n, base, sel, z, cache = rec
    for e, x in z.items():
        x['near'], x['far'] = features_at(ps, e)
        x['guided'] = False
    _, ps_ada, sel_ada = next(adaptive_options(rec))
    modes = [
        ('A4', ps[:n], base),
        ('anchored', ps, sel),
        ('adaptive', ps_ada, sel_ada),
    ]
    rows = []
    for mode, m_ps, m_sel in modes:
        pi = assemble(m_ps, m_sel, cache)
        ins = det_score_image(pi, old.docs_to_truth(d), thresholds=(4,), width=d['width'], height=d['height'])['detection']['4']['instance']
        owners = [q[0] for q in g._assign_paths_to_gt(m_ps, d)]
        counts = Counter(category(owners, e) for e in m_sel)
        c, _, _ = measure(assign(cuts, m_ps, sample_line) if cuts else [], [{'a': a, 'b': b} for a, b in m_sel], owners)
        assert (counts['cross'], counts['unknown']) == (c['cross'], c['unknown'])
        rows.append({
            'arm': arm, 'seed': seed, 'cal': tag, 'mode': mode, 'reg': reg, 'image': iid,
            'itp': ins['tp'], 'ifp': ins['fp'], 'ifn': ins['fn'],
            'same': counts['same'], **c,
        })
    return rows


def _agg_assoc(rows):
    out = []
    keys = sorted({(r['cal'], r['mode'], r['reg']) for r in rows})
    for cal, mode, reg in keys:
        sub = [r for r in rows if (r['cal'], r['mode'], r['reg']) == (cal, mode, reg)]
        itp = sum(r['itp'] for r in sub)
        ifp = sum(r['ifp'] for r in sub)
        ifn = sum(r['ifn'] for r in sub)
        same = sum(r['same'] for r in sub)
        cross = sum(r['cross'] for r in sub)
        unk = sum(r['unknown'] for r in sub)
        links_n = same + cross + unk
        tp = sum(r['tp'] for r in sub)
        fp = sum(r['fp'] for r in sub)
        fn = sum(r['fn'] for r in sub)
        rec = sum(r['recovered'] for r in sub)
        cuts = sum(r['cuts'] for r in sub)
        out.append({
            'cal': cal, 'mode': mode, 'reg': reg,
            'instance_f1': round(_f1(itp, ifp, ifn), 4),
            'itp': itp, 'ifp': ifp, 'ifn': ifn,
            'same': same, 'cross': cross, 'unknown': unk, 'links': links_n,
            'unknown_pct': round(_pct(unk, links_n), 4) if links_n else None,
            'cwsr': round(_pct(cross, same + cross), 4) if (same + cross) else None,
            'edge_f1': round(_f1(tp, fp, fn), 4) if (tp + fp + fn) else None,
            'recovery': round(_pct(rec, cuts), 4) if cuts else None,
        })
    return out


def eval_monitor_and_ext(model, arm: str, seed: int, out_dir: Path, tr_docs, va_docs, m4a_suite):
    summary_path = out_dir / 'eval_summary.json'
    if summary_path.exists():
        print(f'[{arm} s{seed}] monitor+ext cached, skipping.', flush=True)
        return read(summary_path)

    # 1. Calibrate on train64 using EXACT P0 seed-s 5-fold split
    p0_meta = read(P / f'v2{seed}.json')
    p0_bundle_path = P / f'cache/v2{seed}/fit.pkl'
    assert sha256_file(p0_bundle_path) == p0_meta['fit']
    p0_bundle = load(p0_bundle_path)

    expected_folds = [list(t) for t in np.array_split(np.random.default_rng(seed).permutation(sorted(d['image_id'] for d in tr_docs)), 5)]
    assert expected_folds == p0_meta['folds'], f'Fold mismatch for seed {seed}!'

    refit_path = out_dir / 'refit_fit.pkl'
    if refit_path.exists():
        refit_bundle = load(refit_path)
    else:
        print(f'[{arm} s{seed}] Fitting train64 5-fold calibrator (seed={seed})...', flush=True)
        tr_maps = {d['image_id']: predict_maps(model, np.array(Image.open(d['image_path']).convert('RGB'))) for d in tr_docs}
        refit_bundle = fit64(tr_docs, tr_maps, seed)
        del tr_maps
        save(refit_path, refit_bundle)

    # 2. val22 M0 local detection + 19-img integrity + fixed & refit assoc on val22 & M4A
    raw_rows, post_rows, region = [], [], {}
    assoc_rows = []
    ig.fragments, ig.images, ig.endpoints, ig.branches = [], [], [], []

    for d in va_docs:
        iid = d['image_id']
        rgb = np.array(Image.open(d['image_path']).convert('RGB'))
        m = predict_maps(model, rgb)
        ps, _ = trace_maps(m, 0.35, 12.0)

        # Fixed P0 calibrator (adaptive only for direct comparison with A/D)
        rec_p0 = official(m, rgb, p0_bundle)
        assoc_rows.extend(_score_rec_modes(rec_p0, d, [], 'val', iid, arm, seed, 'p0_fixed'))

        # Refit train64 5-fold calibrator
        rec_rf = official(m, rgb, refit_bundle)
        assoc_rows.extend(_score_rec_modes(rec_rf, d, [], 'val', iid, arm, seed, 'refit'))

        # post_f1_4 using refit adaptive
        for x in rec_rf[4].values():
            x['guided'] = False
        _, ps_rf, sel_rf = next(adaptive_options(rec_rf))
        pi_rf = assemble(ps_rf, sel_rf, rec_rf[-1])

        q, sub = local_score(d, ps)
        q['arc'] = sum(float(length(p)) for p in ps)
        raw_rows.append(q)
        post_rows.append(local_score(d, [x for grp in pi_rf for x in grp])[0])
        region.update(sub)
        if d['instances'] and '032001' not in iid:
            with patch.object(ig, 'pred', return_value=ps):
                ig.evaluate(d, 0)

    a_ex = extra(raw_rows)
    b_ig = integrity_summary(0)
    assert len(raw_rows) == 22 and b_ig['instances'] == 218 and b_ig['fragments'] == 223 and a_ex['short_fragments'] == 39

    mon_stats = {k: _plain(b_ig[k]) for k in ('complete', 'whole', 'multi', 'gap', 'dup', 'hit', 'median', 'p90', 'unmatched')}
    mon_stats.update({k: round(100.0 * a_ex[k], 4) for k in ('f1_2', 'f1_4', 'short_recall4')})
    mon_stats['short_ex1854'] = round(100.0 * extra([x for x in raw_rows if '1854' not in x['image_id']])['short_recall4'], 4)
    mon_stats['post_f1_4'] = round(100.0 * extra(post_rows)['f1_4'], 4)
    mon_stats['empty'] = {q['image_id']: [int(q['paths']), round(float(q['arc']), 2)] for q in raw_rows if not q['gt_points']}
    mon_stats['targets'] = {q['image_id']: round(100.0 * q['gt_covered4'] / q['gt_points'], 2) for q in raw_rows if any(t in q['image_id'] for t in ('1854', '031501', '063014', '020214'))}
    mon_stats['regions'] = {k: _plain(v) for k, v in region.items()}
    csvout(out_dir / 'val22_per_image.csv', [{k: v for k, v in q.items() if k not in ('fragments', 'instance_coverage4')} for q in raw_rows])

    # 3. M4A 57 synthetic scenes (fixed & refit)
    for reg, part in m4a_suite.items():
        for iid, (rgb, d, cuts) in part.items():
            m = predict_maps(model, rgb)
            rec_p0 = official(m, rgb, p0_bundle)
            assoc_rows.extend(_score_rec_modes(rec_p0, d, cuts, reg, iid, arm, seed, 'p0_fixed'))
            rec_rf = official(m, rgb, refit_bundle)
            assoc_rows.extend(_score_rec_modes(rec_rf, d, cuts, reg, iid, arm, seed, 'refit'))

    csvout(out_dir / 'assoc_detail.csv', assoc_rows)
    assoc_agg = _agg_assoc(assoc_rows)
    csvout(out_dir / 'assoc_summary.csv', assoc_agg)

    # 4. ext_val11 (fixed_external.score_linked) + 01-12 OSD corner audit using refit calibrator + C2F_A_scale
    from eval_ext_val15 import point_f1 as ext_point_f1
    ext_manifest = read(EXT_DIR / 'ext_val11_manifest.json')
    ext_items = ext_manifest['items']

    ext_rows = []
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
            scale = max(w, h) / COARSE_SIDE
            small = np.array(Image.fromarray(rgb).resize((round(w / scale), round(h / scale)), Image.Resampling.BICUBIC))
            corridor, _ = build_global_corridor(predict_maps(model, small)['heat'][0], (h, w))
            m['heat'] = (m['heat'] * (FLOOR_WEIGHT + (1.0 - FLOOR_WEIGHT) * corridor)[None]).astype(np.float32)

        # Score BOTH anchored and adaptive using raw pre-assembly endpoints
        rec_e = build_c2f(m, scale, rgb, refit_bundle) if scale > 1.0 else official(m, rgb, refit_bundle)
        for e, x in rec_e[4].items():
            x['near'], x['far'] = features_at(rec_e[0], e)
            x['guided'] = (scale > 1.0)
        ps_raw = rec_e[0]
        sel_anc = rec_e[3]
        _, ps_ada, sel_ada = next(adaptive_options(rec_e))
        st = float(it['scale_vs_864'])
        for mode, m_ps, m_sel in (('anchored', ps_raw, sel_anc), ('adaptive', ps_ada, sel_ada)):
            pi = assemble(m_ps, m_sel, rec_e[-1])
            sc_out = score_linked(pi, doc, m_ps, m_sel, scale_tol=st)
            pp_n, pt_n, pg_n, gt_n = ext_point_f1(pi, doc, 4.0)
            pp_e, pt_e, pg_e, gt_e = ext_point_f1(pi, doc, 4.0 * st)
            sc_out.update({
                'id': iid, 'cat': it.get('category', 'field' if max(w, h) > 1000 else 'closeup'),
                'scale_vs_864': st, 'mode': mode,
                'pt_tp_p_nat4': pp_n, 'pt_pred_nat4': pt_n, 'pt_tp_g_nat4': pg_n, 'pt_gt_nat4': gt_n,
                'pt_tp_p_eq4': pp_e, 'pt_pred_eq4': pt_e, 'pt_tp_g_eq4': pg_e, 'pt_gt_eq4': gt_e,
            })
            ext_rows.append(sc_out)

    # OSD 01-12 probe (EXACT same box & through_60 definition as run_l4_hn_ms_v2.py _probe)
    osd_rows = []
    totals = np.zeros(7, dtype=int)
    for i in range(1, 13):
        iid = f'{i:02d}'
        rgb = np.array(Image.open(INF_DIR / f'rgb/{iid}.png').convert('RGB'))
        h, w = rgb.shape[:2]
        m = predict_maps(model, rgb)
        scale = max(w, h) / float(COARSE_SIDE) if max(w, h) > 1000 else 1.0
        if scale > 1.0:
            small = np.array(Image.fromarray(rgb).resize((round(w / scale), round(h / scale)), Image.Resampling.BICUBIC))
            corridor, _ = build_global_corridor(predict_maps(model, small)['heat'][0], (h, w))
            m['heat'] = (m['heat'] * (FLOOR_WEIGHT + (1.0 - FLOOR_WEIGHT) * corridor)[None]).astype(np.float32)
        rec_o = build_c2f(m, scale, rgb, refit_bundle) if scale > 1.0 else official(m, rgb, refit_bundle)
        for e, x in rec_o[4].items():
            x['near'], x['far'] = features_at(rec_o[0], e)
            x['guided'] = (scale > 1.0)
        _, ps_o, sel_o = next(adaptive_options(rec_o))
        groups_raw = assemble(ps_o, sel_o, rec_o[-1])
        groups = [[((np.array(p, float) + 0.5) * [1920.0 / w, 1080.0 / h] - 0.5) for p in grp] for grp in groups_raw]
        def _hits(y, x0, x1):
            ids = set()
            for j, grp in enumerate(groups):
                for p in grp:
                    if len(p) < 2:
                        continue
                    a_p, b_p = p[:-1], p[1:]
                    use = (a_p[:, 1] > y) != (b_p[:, 1] > y)
                    a_p, b_p = a_p[use], b_p[use]
                    if len(a_p) == 0:
                        continue
                    x_hit = a_p[:, 0] + (b_p[:, 0] - a_p[:, 0]) * (y - a_p[:, 1]) / (b_p[:, 1] - a_p[:, 1])
                    if np.any((x_hit >= x0) & (x_hit < x1)):
                        ids.add(j)
            return ids
        text = int(any(np.any((p[:, 0] < 480) & (p[:, 1] < 125)) for grp in groups for p in grp if len(p)))
        la, lb = _hits(45, 700, 960), _hits(290, 700, 960)
        ra, rb = _hits(45, 960, 1280), _hits(290, 960, 1280)
        th = len(la & lb) + len(ra & rb)
        tr_ = len(la) + len(ra)
        totals += np.array([text, len(la), len(lb), len(la & lb), len(ra), len(rb), len(ra & rb)])
        osd_rows.append({'id': iid, 'w': w, 'h': h, 'text_hit': text, 'top_res': tr_, 'through': th})

    osd_hits = int(totals[0])
    osd_total = 12
    osd_top_res_96 = int(totals[1] + totals[4])
    osd_through_60 = int(totals[3] + totals[6])

    csvout(out_dir / 'ext_val11_per_image.csv', ext_rows)
    csvout(out_dir / 'osd_01_12.csv', osd_rows)

    def _safe_ext_agg(mode):
        sub = [r for r in ext_rows if r['mode'] == mode]
        out_m = {'mode': mode, 'n_images': len(sub)}
        for suf in ('nat', 'eq'):
            sm = sum(int(r[f'link_same_{suf}']) for r in sub)
            cr = sum(int(r[f'link_cross_{suf}']) for r in sub)
            uk = sum(int(r[f'link_unk_{suf}']) for r in sub)
            c_sm = sum(int(r[f'coverage_link_same_{suf}']) for r in sub)
            c_cr = sum(int(r[f'coverage_link_cross_{suf}']) for r in sub)
            c_uk = sum(int(r[f'coverage_link_unk_{suf}']) for r in sub)
            out_m[f'same_{suf}'] = sm
            out_m[f'cross_{suf}'] = cr
            out_m[f'unk_{suf}'] = uk
            out_m[f'cwsr_{suf}'] = round(_pct(cr, sm + cr), 4) if (sm + cr) else None
            out_m[f'unk_pct_{suf}'] = round(_pct(uk, sm + cr + uk), 4) if (sm + cr + uk) else None
            out_m[f'cov_cwsr_{suf}'] = round(_pct(c_cr, c_sm + c_cr), 4) if (c_sm + c_cr) else None
        for suf in ('nat4', 'eq4'):
            tp = sum(int(r[f'tp_{suf}']) for r in sub)
            fp = sum(int(r[f'fp_{suf}']) for r in sub)
            fn = sum(int(r[f'fn_{suf}']) for r in sub)
            out_m[f'inst_f1_{suf}'] = round(_f1(tp, fp, fn), 4)
            pp = sum(int(r[f'pt_tp_p_{suf}']) for r in sub)
            pt = sum(int(r[f'pt_pred_{suf}']) for r in sub)
            pg = sum(int(r[f'pt_tp_g_{suf}']) for r in sub)
            gt_ = sum(int(r[f'pt_gt_{suf}']) for r in sub)
            pr = _pct(pp, pt)
            rc = _pct(pg, gt_)
            out_m[f'pt_p_{suf}'] = round(pr, 4)
            out_m[f'pt_r_{suf}'] = round(rc, 4)
            out_m[f'pt_f1_{suf}'] = round(2 * pr * rc / max(1e-9, pr + rc), 4)
        return out_m

    ext_summary = {
        'anchored': _safe_ext_agg('anchored'),
        'adaptive': _safe_ext_agg('adaptive'),
    }

    summary = {
        'arm': arm,
        'seed': seed,
        'refit_tau_link': float(refit_bundle['tau_link']),
        'refit_tau_vis': float(refit_bundle['tau_vis']),
        'p0_tau_link': float(p0_bundle['tau_link']),
        'p0_tau_vis': float(p0_bundle['tau_vis']),
        'refit_folds_match_p0': True,
        'monitor': mon_stats,
        'assoc': assoc_agg,
        'ext_val11': ext_summary,
        'osd_01_12': {
            'text_hit_12': osd_hits, 'total': osd_total,
            'top_res_96': osd_top_res_96, 'through_60': osd_through_60,
            'rows': osd_rows,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    ea = ext_summary['adaptive']
    print(
        f'[{arm} s{seed}] val22 F1@4={mon_stats["f1_4"]:.2f} short4={mon_stats["short_recall4"]:.2f} '
        f'comp={mon_stats["complete"]}/218 empty={mon_stats["empty"]} '
        f'ext_PtF1@eq4={ea["pt_f1_eq4"]:.2f} ext_InF1@eq4={ea["inst_f1_eq4"]:.2f} ext_cwsr={ea["cwsr_eq"]} '
        f'osd={osd_hits}/12 (through={osd_through_60}/60) refit_tau={summary["refit_tau_link"]:.3f}',
        flush=True,
    )
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['D1_long_anchor', 'D2_empty_ohem', 'D3_tt_empty', 'L4_v2'], required=True)
    ap.add_argument('--seed', type=int, choices=[0, 1, 2], required=True)
    ap.add_argument('--mode', choices=['val_only', 'full', 'tt_only'], required=True)
    args = ap.parse_args()

    out_dir = OUT / args.arm / f'seed{args.seed}'
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.arm, args.seed)

    if args.mode in ('val_only', 'full'):
        tr_docs, va_docs = old.load_confirmed_docs()
        m4a_suite, _ = old.build_m4a_suite(va_docs)
        eval_monitor_and_ext(model, args.arm, args.seed, out_dir, tr_docs, va_docs, m4a_suite)
        eval_ttpla_split(model, args.arm, args.seed, 'val', out_dir)
    if args.mode == 'full':
        eval_ttpla_split(model, args.arm, args.seed, 'test', out_dir)
    if args.mode == 'tt_only':
        eval_ttpla_split(model, args.arm, args.seed, 'val', out_dir)
        eval_ttpla_split(model, args.arm, args.seed, 'test', out_dir)

    del model
    torch.cuda.empty_cache()
    print(f'[{args.arm} s{args.seed} mode={args.mode}] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
