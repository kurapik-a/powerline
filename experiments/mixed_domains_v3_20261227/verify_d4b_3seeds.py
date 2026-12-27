"""Step 3: Full 3-seed verification, paired delta tables (D4b - L4_v2 & D4b - D1_long_anchor),
val22 cross-wire audit, and TTPLA test220 BV-PhysCat anchored AP evaluation for D4b_tt_empty_ohem001.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
MDV2_DIR = EX / 'mixed_domains_v2_20261226'
P = EX / 'p0_transfer_20261226'
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
TT_CACHE_RO = P / 'ttcache'
TT_MANIFEST_RO = P / 'ttmanifest.json'

sys.path[:0] = [
    str(OUT),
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

import oof_risk_calibrator as orc
assert Path(orc.__file__).resolve().parent == OUT
import diag_ext_and_ttpla_assoc as deta
assert Path(deta.__file__).resolve().parent == OUT
import paired_eval
assert Path(paired_eval.__file__).resolve().parent == P
import adaptive
assert Path(adaptive.__file__).resolve().parent == P
import links
assert Path(links.__file__).resolve().parent == P
import inputs as p0_inputs
assert Path(p0_inputs.__file__).resolve().parent == P

from b0_freeze import read, set_seed, state_digest
from light_hr_frontend_run import ThinLineHRNetDetector
from local_graph import trace_maps
from local_model import predict_maps
from eval_ttpla_zeroshot import _agg_run, _score_one
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as masklib
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes

ARM = 'D4b_tt_empty_ohem001'


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_d4b(seed: int):
    set_seed(seed)
    m = ThinLineHRNetDetector(pretrained=False)
    sdir = OUT / ARM / f'seed{seed}'
    meta = read(sdir / 'train_summary.json')
    sd = torch.load(sdir / 'final.pt', map_location='cpu', weights_only=True)
    assert state_digest(sd) == meta['final_state_sha256']
    m.load_state_dict(sd)
    return m.cuda().eval()


def audit_val22_cross():
    _, va = p0_inputs.old.load_confirmed_docs()
    out = {}
    for s in (0, 1, 2):
        sdir = OUT / ARM / f'seed{s}'
        bundle = p0_inputs.load(sdir / 'refit_fit.pkl')
        model = load_d4b(s)
        seed_res = {}
        for mode_name in ('anchored', 'adaptive'):
            counts = Counter()
            cross_list = []
            for d in va:
                iid = d['image_id']
                rgb = np.array(Image.open(d['image_path']).convert('RGB'))
                m = predict_maps(model, rgb)
                rec = paired_eval.official(m, rgb, bundle)
                for e, x in rec[4].items():
                    x['near'], x['far'] = paired_eval.features_at(rec[0], e)
                    x['guided'] = False
                if mode_name == 'anchored':
                    ps, sel = rec[0], rec[3]
                else:
                    _, ps, sel = next(adaptive.options(rec))
                owners = [q[0] for q in p0_inputs.g._assign_paths_to_gt(ps, d)]
                for (a, b), vis in sel.items():
                    oa, ob = int(owners[a // 2]), int(owners[b // 2])
                    lbl = links.category(owners, (a, b))
                    counts[lbl] += 1
                    if lbl == 'cross':
                        f = rec[4].get((a, b), {})
                        cross_list.append({
                            'image': iid, 'a': int(a), 'b': int(b), 'visible': bool(vis),
                            'ownerA': oa, 'ownerB': ob,
                            'gap': round(float(f.get('gap', -1)), 2),
                            'par': round(float(f.get('par', -1)), 4),
                            'near': round(float(f.get('near', -1)), 2),
                        })
            seed_res[mode_name] = {'counts': dict(counts), 'cross': cross_list}
        out[f'seed{s}'] = seed_res
        del model
        torch.cuda.empty_cache()
    (OUT / 'd4b_val22_cross_audit.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    return out


def eval_ttpla_test_assoc():
    """Evaluate D4b 3-seed on TTPLA test220: raw_trace vs BV-PhysCat anchored AP & instances/img."""
    tt_manifest = read(TT_MANIFEST_RO)
    rs_meta = tt_manifest['test']
    assert len(rs_meta) == 220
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

    rows = []
    for s in (0, 1, 2):
        t0 = time.time()
        model = load_d4b(s)
        bundle = p0_inputs.load(OUT / ARM / f'seed{s}/refit_fit.pkl')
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
            sk_stat = _agg_run(skel_rows[mn], f'tt_test_d4b_s{s}_{mn}', ARM, s, '864')
            r = {
                'arm': ARM, 'seed': s, 'mode': mn,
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
        print(f'[TTPLA test220 assoc s{s}] done in {time.time()-t0:.1f}s', flush=True)
        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'd4b_ttpla_test220_assoc.csv', index=False, encoding='utf-8-sig')
    return df


def build_d4b_row(seed: int):
    adir = OUT / ARM / f'seed{seed}'
    ev = read(adir / 'eval_summary.json')
    t_val = read(adir / 'tt_val.json')
    t_test = read(adir / 'tt_test.json')
    mon = ev['monitor']
    ar = {(r['cal'], r['mode'], r['reg']): r for r in ev['assoc']}
    ea = ev['ext_val11']['adaptive']
    ec = ev['ext_val11']['anchored']
    oof_df = pd.read_csv(adir / 'oof_risk_eval.csv')
    oof_val = oof_df[(oof_df['mode'] == 'oof_risk') & (oof_df['reg'] == 'val')].iloc[0]
    oof_sp = oof_df[(oof_df['mode'] == 'oof_risk') & (oof_df['reg'] == 'M4A-Spacer')].iloc[0]
    oof_gl = oof_df[(oof_df['mode'] == 'oof_risk') & (oof_df['reg'] == 'M4A-Glare')].iloc[0]
    oof_lc = oof_df[(oof_df['mode'] == 'oof_risk') & (oof_df['reg'] == 'M4A-LowContrast')].iloc[0]
    oof_ext = oof_df[(oof_df['mode'] == 'oof_risk') & (oof_df['reg'] == 'ext_eq4')].iloc[0]
    return {
        'arm': ARM, 'seed': seed, 'refit_tau': ev['refit_tau_link'],
        'val_f1_2': mon['f1_2'], 'val_f1_4': mon['f1_4'],
        'val_short4': mon['short_recall4'], 'val_short_ex1854': mon['short_ex1854'],
        'val_complete': mon['complete'], 'val_multi': mon['multi'], 'val_gap': mon['gap'],
        'val_ep_hit': mon['hit'], 'val_ep_med': round(mon['median'], 3), 'val_ep_p90': round(mon['p90'], 3),
        'snow14_paths': mon['empty']['snow_14_2_1'][0], 'snow14_px': mon['empty']['snow_14_2_1'][1],
        'snow15_paths': mon['empty']['snow_15_2_1'][0], 'snow15_px': mon['empty']['snow_15_2_1'][1],
        'cov_1854': mon['targets'].get('1854_20240520_050214_2_0_2_1'),
        'cov_063014': mon['targets'].get('20240519_063014_2_0_2_1'),
        'cov_020214': mon['targets'].get('20240520_020214_2_0_2_1'),
        'cov_031501': mon['targets'].get('20240520_031501_2_0_2_1'),
        'rf_ada_val_inf1': ar[('refit', 'adaptive', 'val')]['instance_f1'],
        'rf_ada_val_same': ar[('refit', 'adaptive', 'val')]['same'],
        'rf_ada_val_cross': ar[('refit', 'adaptive', 'val')]['cross'],
        'rf_ada_val_unk': ar[('refit', 'adaptive', 'val')]['unknown'],
        'rf_ada_val_cwsr': ar[('refit', 'adaptive', 'val')]['cwsr'],
        'rf_ada_sp_ef1': ar[('refit', 'adaptive', 'M4A-Spacer')]['edge_f1'],
        'rf_ada_sp_cwsr': ar[('refit', 'adaptive', 'M4A-Spacer')]['cwsr'],
        'rf_ada_gl_ef1': ar[('refit', 'adaptive', 'M4A-Glare')]['edge_f1'],
        'rf_ada_gl_cwsr': ar[('refit', 'adaptive', 'M4A-Glare')]['cwsr'],
        'rf_ada_lc_ef1': ar[('refit', 'adaptive', 'M4A-LowContrast')]['edge_f1'],
        'rf_ada_lc_cwsr': ar[('refit', 'adaptive', 'M4A-LowContrast')]['cwsr'],
        'rf_anc_val_inf1': ar[('refit', 'anchored', 'val')]['instance_f1'],
        'rf_anc_val_cwsr': ar[('refit', 'anchored', 'val')]['cwsr'],
        'rf_anc_sp_cwsr': ar[('refit', 'anchored', 'M4A-Spacer')]['cwsr'],
        'rf_anc_lc_cwsr': ar[('refit', 'anchored', 'M4A-LowContrast')]['cwsr'],
        'oof_val_inf1': float(oof_val['inf1']), 'oof_val_cwsr': float(oof_val['cwsr']),
        'oof_sp_ef1': float(oof_sp['edge_f1']), 'oof_sp_cwsr': float(oof_sp['cwsr']),
        'oof_gl_ef1': float(oof_gl['edge_f1']), 'oof_gl_cwsr': float(oof_gl['cwsr']),
        'oof_lc_ef1': float(oof_lc['edge_f1']), 'oof_lc_cwsr': float(oof_lc['cwsr']),
        'oof_ext_ptf1': float(oof_ext['pt_f1']), 'oof_ext_inf1': float(oof_ext['inf1']), 'oof_ext_cwsr': float(oof_ext['cwsr']),
        'ext_ada_ptf1_eq4': ea['pt_f1_eq4'], 'ext_ada_inf1_eq4': ea['inst_f1_eq4'],
        'ext_ada_ptf1_nat4': ea['pt_f1_nat4'], 'ext_ada_inf1_nat4': ea['inst_f1_nat4'],
        'ext_ada_cwsr_eq': ea['cwsr_eq'], 'ext_ada_cov_cwsr_eq': ea['cov_cwsr_eq'],
        'ext_ada_unk_eq': ea['unk_eq'], 'ext_anc_cwsr_eq': ec['cwsr_eq'],
        'osd_text_hit_12': ev['osd_01_12']['text_hit_12'], 'osd_through_60': ev['osd_01_12']['through_60'],
        'ttv_skel_f1_4': round(t_val['skel_f1_4'], 4), 'ttv_mask_f1_4': round(t_val['mask_f1_4'], 4),
        'ttv_bright': round(t_val['bright'], 4), 'ttv_dark': round(t_val['dark'], 4),
        'ttv_iou': round(t_val['IoU'], 4), 'ttv_segm_ap': round(t_val['segmAP'], 4), 'ttv_bbox_ap': round(t_val['bboxAP'], 4),
        'ttv_empty_paths': int(t_val['empty_fp_paths']), 'ttv_empty_px': round(t_val['empty_fp_arc_864'], 2),
        'ttt_skel_f1_4': round(t_test['skel_f1_4'], 4), 'ttt_mask_f1_4': round(t_test['mask_f1_4'], 4),
        'ttt_bright': round(t_test['bright'], 4), 'ttt_dark': round(t_test['dark'], 4),
        'ttt_iou': round(t_test['IoU'], 4), 'ttt_segm_ap': round(t_test['segmAP'], 4), 'ttt_bbox_ap': round(t_test['bboxAP'], 4),
        'ttt_empty_paths': int(t_test['empty_fp_paths']), 'ttt_empty_px': round(t_test['empty_fp_arc_864'], 2),
    }


def main():
    verify_frozen_integrity()
    prot_count = len(protected_hashes())
    tt = read(TT_MANIFEST_RO)
    assert [len(tt[s]) for s in ('train', 'val', 'test')] == [905, 109, 220]
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        assert not ({r['sha'] for r in tt[a]} & {r['sha'] for r in tt[b]})

    # Verify all 3 D4b seeds + D4 seed0 logs & weights & fold alignment
    runs_verified = []
    for arm, seeds in ((ARM, (0, 1, 2)), ('D4_tt_empty_no_ohem', (0,))):
        for s in seeds:
            adir = OUT / arm / f'seed{s}'
            meta = read(adir / 'train_summary.json')
            logs = [json.loads(line) for line in (adir / 'train_log.jsonl').read_text(encoding='utf-8').splitlines()]
            assert len(logs) == 724 and [r['step'] for r in logs] == list(range(1, 725)) and not any(r['skip'] for r in logs)
            assert meta['skips'] == 0 and meta['protected_hashes_unchanged'] is True and meta['test_sealed_disjoint'] is True
            assert sha256_file(adir / 'final.pt') == meta['final_weight_sha256']
            ev = read(adir / 'eval_summary.json')
            assert ev['refit_folds_match_p0'] is True
            runs_verified.append({'arm': arm, 'seed': s, 'steps': 724, 'skips': 0})

    cw = audit_val22_cross()
    tt_assoc_df = eval_ttpla_test_assoc()

    d4b_df = pd.DataFrame([build_d4b_row(s) for s in (0, 1, 2)])
    d4b_df.to_csv(OUT / 'd4b_per_seed_metrics.csv', index=False, encoding='utf-8-sig')

    # Load L4_v2 & D1_long_anchor 3-seed baselines from mixed_domains_v2_20261226
    prev_df = pd.read_csv(MDV2_DIR / 'per_seed_metrics.csv')
    l4_df = prev_df[prev_df.arm == 'L4_v2'].set_index('seed').sort_index()
    d1_df = prev_df[prev_df.arm == 'D1_long_anchor'].set_index('seed').sort_index()
    d4b_idx = d4b_df.set_index('seed').sort_index()

    metrics = [
        'val_f1_2', 'val_f1_4', 'val_short4', 'val_short_ex1854',
        'val_complete', 'val_multi', 'val_gap', 'val_ep_hit',
        'snow15_paths', 'snow15_px',
        'rf_ada_val_inf1', 'rf_ada_val_cross', 'rf_ada_val_cwsr',
        'rf_ada_sp_ef1', 'rf_ada_sp_cwsr', 'rf_ada_gl_ef1', 'rf_ada_gl_cwsr',
        'rf_ada_lc_ef1', 'rf_ada_lc_cwsr', 'rf_anc_val_cwsr',
        'ext_ada_ptf1_eq4', 'ext_ada_inf1_eq4', 'ext_ada_cwsr_eq',
        'ttv_skel_f1_4', 'ttv_bright', 'ttv_dark', 'ttv_empty_paths', 'ttv_empty_px',
        'ttt_skel_f1_4', 'ttt_mask_f1_4', 'ttt_bright', 'ttt_dark', 'ttt_iou',
        'ttt_segm_ap', 'ttt_bbox_ap', 'ttt_empty_paths', 'ttt_empty_px',
    ]
    sum_rows = []
    for m in metrics:
        wv = d4b_idx[m].astype(float)
        row = {
            'metric': m,
            'd4b_mean': round(float(wv.mean()), 4), 'd4b_std': round(float(wv.std(ddof=1)), 4),
        }
        for tag, ref_df in (('l4_v2', l4_df), ('d1', d1_df)):
            if m in ref_df.columns and ref_df[m].notna().all():
                bv = ref_df[m].astype(float)
                dv = wv - bv
                row[f'{tag}_mean'] = round(float(bv.mean()), 4)
                row[f'{tag}_std'] = round(float(bv.std(ddof=1)), 4)
                row[f'd_vs_{tag}_mean'] = round(float(dv.mean()), 4)
                row[f'd_vs_{tag}_std'] = round(float(dv.std(ddof=1)), 4)
                row[f'd_vs_{tag}_s0'] = round(float(dv.loc[0]), 4)
                row[f'd_vs_{tag}_s1'] = round(float(dv.loc[1]), 4)
                row[f'd_vs_{tag}_s2'] = round(float(dv.loc[2]), 4)
        sum_rows.append(row)
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(OUT / 'd4b_three_seed_summary_and_paired_deltas.csv', index=False, encoding='utf-8-sig')

    # Refresh checksums & complete.json
    track_files = sorted(
        p for p in OUT.rglob('*')
        if p.is_file() and p.suffix in ('.py', '.md', '.csv', '.json', '.jsonl', '.png') and p.name not in ('checksums.json', 'complete.json')
    )
    checksums = {str(p.relative_to(ROOT)).replace('\\', '/'): sha256_file(p) for p in track_files}
    (OUT / 'checksums.json').write_text(json.dumps(checksums, indent=2, ensure_ascii=False), encoding='utf-8')
    complete = {
        'commit': 'a6ac76d', 'date': '2026-12-27',
        'part1a_oof_models': 6,
        'd4b_3seeds_completed': True,
        'runs_verified': len(runs_verified),
        'total_new_steps': 724 * len(runs_verified),
        'total_skips': 0,
        'private_test14': 'sealed',
        'protected_files_verified': prot_count,
        'frozen_sources_verified': True,
        'ttpla_disjoint': True,
        'checksums_count': len(checksums),
        'checksums_sha256': sha256_file(OUT / 'checksums.json'),
    }
    (OUT / 'complete.json').write_text(json.dumps(complete, indent=2, ensure_ascii=False), encoding='utf-8')

    print('\n=== D4b 3-SEED SUMMARY (vs D1 & L4_v2) ===')
    for r in sum_rows:
        if r['metric'] in ('val_f1_4','val_short4','val_complete','snow15_px','rf_ada_val_inf1','rf_ada_val_cwsr','rf_anc_val_cwsr','rf_ada_sp_ef1','rf_ada_gl_ef1','ext_ada_ptf1_eq4','ext_ada_inf1_eq4','ext_ada_cwsr_eq','ttv_skel_f1_4','ttv_empty_px','ttt_skel_f1_4','ttt_bright','ttt_dark','ttt_iou','ttt_segm_ap','ttt_bbox_ap','ttt_empty_paths','ttt_empty_px'):
            d1s = f"{r.get('d1_mean', float('nan')):7.2f}" if 'd1_mean' in r else '    nan'
            dv1 = f"{r.get('d_vs_d1_mean', float('nan')):+7.2f}" if 'd_vs_d1_mean' in r else '    nan'
            print(f"  {r['metric']:18s}  D4b={r['d4b_mean']:7.2f}±{r['d4b_std']:5.2f}  D1={d1s}  D4b-D1={dv1}  L4_v2={r.get('l4_v2_mean', float('nan')):7.2f}")

    print('\n=== D4b TTPLA test220 ASSOC (3-SEED MEAN ± STD) ===')
    for mn, sub in tt_assoc_df.groupby('mode'):
        print(f"  {mn:10s}  inst/img={sub.mean_instances_per_img.mean():.2f}±{sub.mean_instances_per_img.std():.2f}  skelF1={sub.skel_f1_4.mean():.2f}  segmAP={sub.segmAP.mean():.2f}±{sub.segmAP.std():.2f}  segmAP50={sub.segmAP50.mean():.2f}  bboxAP={sub.bboxAP.mean():.2f}±{sub.bboxAP.std():.2f}  bboxAP50={sub.bboxAP50.mean():.2f}")

    print('\n=== D4b val22 CROSS-WIRE AUDIT ===')
    for k, v in cw.items():
        print(f"  {k}: anchored={v['anchored']['counts']}  adaptive={v['adaptive']['counts']}")
    print('\nVERIFICATION COMPLETE:', json.dumps(complete, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
