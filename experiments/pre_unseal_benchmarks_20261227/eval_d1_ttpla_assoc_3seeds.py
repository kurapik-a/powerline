"""Phase 1: Evaluate D1_long_anchor (seeds 0/1/2) on TTPLA val109 & test220
with raw_trace vs zero-shot BV-PhysCat anchored (strictly reusing frozen weights & calibrators).
Exact same protocol as verify_d4b_3seeds.py so D1 vs D4b comparisons are 100% apples-to-apples.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
MDV2_DIR = EX / 'mixed_domains_v2_20261226'
MDV3_DIR = EX / 'mixed_domains_v3_20261227'
P = EX / 'p0_transfer_20261226'
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
TT_CACHE_RO = P / 'ttcache'
TT_MANIFEST_RO = P / 'ttmanifest.json'

sys.path[:0] = [
    str(OUT),
    str(MDV3_DIR),
    str(MDV2_DIR),
    str(P),
    str(SRC),
    str(TOOLS),
    str(EX / 'short_cross_20261226'),
    str(EX / 'c2f_corridor_img61_20261226'),
    str(EX / 'ext_val15_prep_20261226'),
    str(EX / 'ttpla_zeroshot_20261226'),
    str(TT_CACHE_RO / 'vendor'),
]

import diag_ext_and_ttpla_assoc as deta
assert Path(deta.__file__).resolve().parent == MDV3_DIR
import paired_eval
assert Path(paired_eval.__file__).resolve().parent == P
import inputs as p0_inputs
assert Path(p0_inputs.__file__).resolve().parent == P

from b0_freeze import read, set_seed, state_digest
from light_hr_frontend_run import ThinLineHRNetDetector
from local_graph import trace_maps
from local_model import predict_maps
from eval_ttpla_zeroshot import _agg_run
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as masklib


def _build_gt(split: str):
    tt_manifest = read(TT_MANIFEST_RO)
    rs_meta = tt_manifest[split]
    assert len(rs_meta) == (109 if split == 'val' else 220)
    tbl = {}
    for sp in ('train', 'val', 'test'):
        z = ROOT / '_external_datasets' / f'ttpla_{sp}'
        recs = json.loads((z / ('annotations.json' if sp == 'test' else 'records.json')).read_text(encoding='utf-8'))
        for rec in recs:
            tbl[Path(rec.get('orig_file_name', rec['file_name'])).stem] = rec
    gt = COCO()
    images, anns = [], []
    for rm in rs_meta:
        rec_gt = tbl[rm['key']]
        iid = rec_gt['image_id']
        images.append({'id': iid, 'width': 3840, 'height': 2160})
        for cat, poly in zip(rec_gt['annotations']['category_id'], rec_gt['annotations']['segmentation']):
            if cat != 1 or len(poly) < 6:
                continue
            rr = masklib.frPyObjects([poly], 2160, 3840)[0]
            anns.append({
                'id': len(anns) + 1, 'image_id': iid, 'category_id': 1,
                'segmentation': [poly], 'bbox': masklib.toBbox(rr).tolist(),
                'area': float(masklib.area(rr)), 'iscrowd': 0,
            })
    gt.dataset = {'info': {}, 'images': images, 'annotations': anns, 'categories': [{'id': 1, 'name': 'cable'}]}
    gt.createIndex()
    return rs_meta, tbl, gt


def _load_d1(seed: int):
    set_seed(seed)
    m = ThinLineHRNetDetector(pretrained=False)
    sdir = MDV2_DIR / f'D1_long_anchor/seed{seed}'
    meta = read(sdir / 'train_summary.json')
    sd = torch.load(sdir / 'final.pt', map_location='cpu', weights_only=True)
    assert state_digest(sd) == meta['final_state_sha256'], f'D1 s{seed} digest mismatch!'
    m.load_state_dict(sd)
    return m.cuda().eval(), p0_inputs.load(sdir / 'refit_fit.pkl')


def main():
    t_all = time.time()
    # Verify TTPLA splits disjoint
    tt = read(TT_MANIFEST_RO)
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        assert not ({r['sha'] for r in tt[a]} & {r['sha'] for r in tt[b]})

    gt_cache = {sp: _build_gt(sp) for sp in ('val', 'test')}
    rows = []
    for seed in (0, 1, 2):
        model, bundle = _load_d1(seed)
        for split in ('val', 'test'):
            t0 = time.time()
            rs_meta, tbl, gt = gt_cache[split]
            preds = {'raw_trace': [], 'anchored': []}
            seg_counts = {'raw_trace': [], 'anchored': []}
            skel_rows = {'raw_trace': [], 'anchored': []}
            for rm in rs_meta:
                key = rm['key']
                iid = tbl[key]['image_id']
                a = np.load(TT_CACHE_RO / f'{key}.npy')
                rgb = np.ascontiguousarray(a[:, :, :3])
                mask = a[:, :, 3]
                sk = a[:, :, 5]
                m = predict_maps(model, rgb)
                ps_raw, _ = trace_maps(m, 0.35, 12.0)
                raw_groups = [[p] for p in ps_raw]
                rec_a = paired_eval.official(m, rgb, bundle)
                anc_groups = paired_eval.assemble(rec_a[0], rec_a[3], rec_a[-1])
                for mn, grps in (('raw_trace', raw_groups), ('anchored', anc_groups)):
                    preds[mn].extend(deta._group_proposals(m, grps, iid))
                    seg_counts[mn].append(len(grps))
                    flat_ps = [np.asarray(p) for grp in grps for p in grp]
                    skel_rows[mn].append(deta._score_one(flat_ps, mask, sk, np.zeros_like(mask), 1.0))
            for mn in ('raw_trace', 'anchored'):
                dt = gt.loadRes(preds[mn])
                sk_stat = _agg_run(skel_rows[mn], f'tt_{split}_d1_s{seed}_{mn}', 'D1_long_anchor', seed, '864')
                r = {
                    'arm': 'D1_long_anchor', 'split': split, 'seed': seed, 'mode': mn,
                    'mean_instances_per_img': round(float(np.mean(seg_counts[mn])), 2),
                    'total_instances': int(sum(seg_counts[mn])),
                    'skel_f1_4': round(sk_stat['skel_f1_4'], 4),
                }
                for typ in ('segm', 'bbox'):
                    ev = COCOeval(gt, dt, typ)
                    ev.evaluate(); ev.accumulate(); ev.summarize()
                    r[f'{typ}AP'] = round(100.0 * float(ev.stats[0]), 4)
                    r[f'{typ}AP50'] = round(100.0 * float(ev.stats[1]), 4)
                    r[f'{typ}AP75'] = round(100.0 * float(ev.stats[2]), 4)
                rows.append(r)
            print(f'[D1 s{seed} {split}] done in {time.time()-t0:.1f}s', flush=True)
        del model
        torch.cuda.empty_cache()

    df_d1 = pd.DataFrame(rows)
    df_d1.to_csv(OUT / 'd1_ttpla_assoc_per_seed.csv', index=False, encoding='utf-8-sig')

    # Merge with existing D4b test220 assoc for unified table
    d4b_path = MDV3_DIR / 'd4b_ttpla_test220_assoc.csv'
    d4b_df = pd.read_csv(d4b_path)
    d4b_df['split'] = 'test'
    all_df = pd.concat([df_d1, d4b_df[df_d1.columns]], ignore_index=True)

    sum_rows = []
    cols = ['mean_instances_per_img', 'skel_f1_4', 'segmAP', 'segmAP50', 'segmAP75', 'bboxAP', 'bboxAP50', 'bboxAP75']
    for (arm, split, mode), sub in all_df.groupby(['arm', 'split', 'mode']):
        r = {'arm': arm, 'split': split, 'mode': mode}
        for c in cols:
            vals = sub[c].astype(float)
            r[f'{c}_mean'] = round(float(vals.mean()), 4)
            r[f'{c}_std'] = round(float(vals.std(ddof=1)), 4)
        sum_rows.append(r)
    # Add paired delta rows (anchored - raw_trace)
    for (arm, split), sub in all_df.groupby(['arm', 'split']):
        a = sub[sub['mode'] == 'anchored'].set_index('seed').sort_index()
        b = sub[sub['mode'] == 'raw_trace'].set_index('seed').sort_index()
        r = {'arm': arm, 'split': split, 'mode': 'delta_anc_minus_raw'}
        for c in cols:
            dv = a[c].astype(float) - b[c].astype(float)
            r[f'{c}_mean'] = round(float(dv.mean()), 4)
            r[f'{c}_std'] = round(float(dv.std(ddof=1)), 4)
        sum_rows.append(r)

    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT / 'd1_vs_d4b_ttpla_assoc_summary.csv', index=False, encoding='utf-8-sig')

    print(f'\n=== D1 vs D4b TTPLA ASSOC SUMMARY ({time.time()-t_all:.1f}s) ===')
    for r in sum_df.sort_values(['split', 'arm', 'mode']).itertuples():
        print(
            f'  {r.arm:20s} {r.split:4s} {r.mode:20s}  '
            f'inst={r.mean_instances_per_img_mean:5.2f}±{r.mean_instances_per_img_std:4.2f}  '
            f'skel={r.skel_f1_4_mean:5.2f}  '
            f'segmAP={r.segmAP_mean:5.2f}±{r.segmAP_std:4.2f}  AP50={r.segmAP50_mean:5.2f}  '
            f'bboxAP={r.bboxAP_mean:5.2f}±{r.bboxAP_std:4.2f}  AP50={r.bboxAP50_mean:5.2f}'
        )


if __name__ == '__main__':
    main()
