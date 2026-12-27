"""Integrity verification, cross-wire audit for WINNER 3-seed, CSV aggregation,
and checksums/complete.json writer for mixed_domains_v2_20261226.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'
MD = EX / 'mixed_domains_20261226'
V2_DIR = EX / 'l4_hn_ms_v2_3seeds_20261226'
TT_MANIFEST_RO = P / 'ttmanifest.json'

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
import inputs as p0_inputs
assert Path(p0_inputs.__file__).resolve().parent == P

from b0_freeze import read, set_seed, state_digest
from light_hr_frontend_run import ThinLineHRNetDetector
from local_model import predict_maps
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes

WINNER = 'D1_long_anchor'
PHASE1_ARMS = ('D1_long_anchor', 'D2_empty_ohem', 'D3_tt_empty')


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def audit_winner_cross_wires():
    """Inspect WINNER's val22 refit adaptive cross-wire & unknown links across seeds 0/1/2."""
    _, va = p0_inputs.old.load_confirmed_docs()
    details = {}
    for s in (0, 1, 2):
        sdir = OUT / WINNER / f'seed{s}'
        bundle = p0_inputs.load(sdir / 'refit_fit.pkl')
        set_seed(s)
        model = ThinLineHRNetDetector(pretrained=False)
        sd = torch.load(sdir / 'final.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(sd)
        model.cuda().eval()

        counts = Counter()
        cross_list = []
        unk_list = []
        for d in va:
            iid = d['image_id']
            rgb = np.array(Image.open(d['image_path']).convert('RGB'))
            m = predict_maps(model, rgb)
            rec = paired_eval.official(m, rgb, bundle)
            for e, x in rec[4].items():
                x['near'], x['far'] = paired_eval.features_at(rec[0], e)
                x['guided'] = False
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
                elif lbl == 'unknown':
                    unk_list.append({
                        'image': iid, 'a': int(a), 'b': int(b),
                        'ownerA': oa, 'ownerB': ob,
                    })
        del model
        torch.cuda.empty_cache()
        details[f'seed{s}'] = {
            'counts': dict(counts),
            'cross': cross_list,
            'unknown_count': len(unk_list),
            'has_020214_cross': any('020214' in c['image'] for c in cross_list),
            'has_snow110_cross': any('snow_110' in c['image'] for c in cross_list),
            'unknown': unk_list,
        }
    (OUT / 'winner_val22_cross_audit.json').write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding='utf-8')
    return details


def _row_from_summary(arm: str, seed: int, ev: dict, tt_val: dict, tt_test: dict | None):
    mon = ev['monitor']
    ar = {(r['cal'], r['mode'], r['reg']): r for r in ev['assoc']}
    def _g(cal, mode, reg, key):
        return ar[(cal, mode, reg)][key]
    ea = ev['ext_val11']['adaptive']
    ec = ev['ext_val11']['anchored']
    row = {
        'arm': arm, 'seed': seed,
        'refit_tau': ev['refit_tau_link'],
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
        # refit adaptive
        'rf_ada_val_inf1': _g('refit', 'adaptive', 'val', 'instance_f1'),
        'rf_ada_val_same': _g('refit', 'adaptive', 'val', 'same'),
        'rf_ada_val_cross': _g('refit', 'adaptive', 'val', 'cross'),
        'rf_ada_val_unk': _g('refit', 'adaptive', 'val', 'unknown'),
        'rf_ada_val_cwsr': _g('refit', 'adaptive', 'val', 'cwsr'),
        'rf_ada_sp_ef1': _g('refit', 'adaptive', 'M4A-Spacer', 'edge_f1'),
        'rf_ada_sp_cwsr': _g('refit', 'adaptive', 'M4A-Spacer', 'cwsr'),
        'rf_ada_gl_ef1': _g('refit', 'adaptive', 'M4A-Glare', 'edge_f1'),
        'rf_ada_gl_cwsr': _g('refit', 'adaptive', 'M4A-Glare', 'cwsr'),
        'rf_ada_lc_ef1': _g('refit', 'adaptive', 'M4A-LowContrast', 'edge_f1'),
        'rf_ada_lc_cwsr': _g('refit', 'adaptive', 'M4A-LowContrast', 'cwsr'),
        # refit anchored
        'rf_anc_val_inf1': _g('refit', 'anchored', 'val', 'instance_f1'),
        'rf_anc_val_cwsr': _g('refit', 'anchored', 'val', 'cwsr'),
        # p0_fixed adaptive
        'p0_ada_val_inf1': _g('p0_fixed', 'adaptive', 'val', 'instance_f1'),
        'p0_ada_val_cwsr': _g('p0_fixed', 'adaptive', 'val', 'cwsr'),
        # ext_val11 & OSD
        'ext_ada_ptf1_eq4': ea['pt_f1_eq4'], 'ext_ada_inf1_eq4': ea['inst_f1_eq4'],
        'ext_ada_ptf1_nat4': ea['pt_f1_nat4'], 'ext_ada_inf1_nat4': ea['inst_f1_nat4'],
        'ext_ada_cwsr_eq': ea['cwsr_eq'], 'ext_ada_cov_cwsr_eq': ea['cov_cwsr_eq'],
        'ext_ada_unk_eq': ea['unk_eq'], 'ext_ada_unk_pct_eq': ea['unk_pct_eq'],
        'ext_anc_ptf1_eq4': ec['pt_f1_eq4'], 'ext_anc_inf1_eq4': ec['inst_f1_eq4'],
        'ext_anc_cwsr_eq': ec['cwsr_eq'],
        'osd_text_hit_12': ev['osd_01_12']['text_hit_12'],
        'osd_through_60': ev['osd_01_12']['through_60'],
        # TTPLA val
        'ttv_skel_f1_4': round(tt_val['skel_f1_4'], 4),
        'ttv_mask_f1_4': round(tt_val['mask_f1_4'], 4),
        'ttv_bright': round(tt_val['bright'], 4),
        'ttv_dark': round(tt_val['dark'], 4),
        'ttv_iou': round(tt_val['IoU'], 4),
        'ttv_segm_ap': round(tt_val['segmAP'], 4),
        'ttv_bbox_ap': round(tt_val['bboxAP'], 4),
        'ttv_empty_paths': int(tt_val['empty_fp_paths']),
        'ttv_empty_px': round(tt_val['empty_fp_arc_864'], 2),
    }
    if tt_test is not None:
        row.update({
            'ttt_skel_f1_4': round(tt_test['skel_f1_4'], 4),
            'ttt_mask_f1_4': round(tt_test['mask_f1_4'], 4),
            'ttt_bright': round(tt_test['bright'], 4),
            'ttt_dark': round(tt_test['dark'], 4),
            'ttt_iou': round(tt_test['IoU'], 4),
            'ttt_segm_ap': round(tt_test['segmAP'], 4),
            'ttt_bbox_ap': round(tt_test['bboxAP'], 4),
            'ttt_empty_paths': int(tt_test['empty_fp_paths']),
            'ttt_empty_px': round(tt_test['empty_fp_arc_864'], 2),
        })
    return row


def _l4_v2_row(seed: int):
    """Build baseline L4_v2 row from read-only P0 + v2_3seeds + tt_only outputs."""
    v2_val_df = pd.read_csv(V2_DIR / 'val22_per_seed.csv')
    # Filter to v2 rows
    vr = v2_val_df[v2_val_df.seed == seed]
    if 'arm' in vr.columns:
        vr = vr[vr.arm.str.contains('v2', case=False)]
    vr = vr.iloc[0]

    p0_res = pd.read_csv(P / f'ada_v2{seed}_result.csv')
    def _agg_p0(reg, unit='nat'):
        sub = p0_res[(p0_res.reg == reg) & (p0_res.unit == unit)]
        itp, ifp, ifn = sub.itp.sum(), sub.ifp.sum(), sub['ifn'].sum()
        sm, cr, uk = sub.same.sum(), sub.cross.sum(), sub.unknown.sum()
        tp, fp, fn = sub.tp.sum(), sub.fp.sum(), sub.fn.sum()
        p_tp, p_n, r_tp, r_n = sub.p.sum(), sub.npred.sum(), sub.r.sum(), sub.ngt.sum()
        inf1 = 200.0 * itp / max(1, 2 * itp + ifp + ifn)
        cwsr = 100.0 * cr / (sm + cr) if (sm + cr) else float('nan')
        ef1 = 200.0 * tp / max(1, 2 * tp + fp + fn) if (tp + fp + fn) else float('nan')
        pr = 100.0 * p_tp / max(1, p_n)
        rc = 100.0 * r_tp / max(1, r_n)
        ptf1 = 2 * pr * rc / max(1e-9, pr + rc) if (p_n and r_n) else float('nan')
        return dict(inf1=round(inf1, 4), same=int(sm), cross=int(cr), unk=int(uk), cwsr=round(cwsr, 4), ef1=round(ef1, 4), ptf1=round(ptf1, 4))

    p0_val = _agg_p0('val')
    p0_sp = _agg_p0('M4A-Spacer')
    p0_gl = _agg_p0('M4A-Glare')
    p0_lc = _agg_p0('M4A-LowContrast')
    p0_ext_eq = _agg_p0('ext', 'eq')
    p0_ext_nat = _agg_p0('ext', 'nat')
    p0_meta = read(P / f'v2{seed}.json')

    if seed == 0:
        tt_val = read(P / 'tt_val_init.json')
        tt_test = read(P / 'tt_test_init.json')
    else:
        tt_val = read(OUT / 'L4_v2' / f'seed{seed}/tt_val.json')
        tt_test = read(OUT / 'L4_v2' / f'seed{seed}/tt_test.json')

    # Read val22 monitor json or csv columns flexibly
    def _col(names, default=float('nan')):
        for n in names:
            if n in vr.index:
                return float(vr[n])
        return default

    # Empty image info from MD/A_monitor.json for seed 0 or v2 csv
    md_a_mon = read(MD / 'A_monitor.json') if seed == 0 else None
    row = {
        'arm': 'L4_v2', 'seed': seed,
        'refit_tau': round(float(p0_meta['tau']), 4),
        'val_f1_2': _col(['f1_2', 'm0_f1_2']),
        'val_f1_4': _col(['f1_4', 'm0_f1_4']),
        'val_short4': _col(['short_recall4', 'm0_short4', 'short4']),
        'val_short_ex1854': _col(['short_ex1854', 'm0_short_ex1854']),
        'val_complete': _col(['complete', 'm0_complete']),
        'val_multi': _col(['multi', 'm0_multi']),
        'val_gap': _col(['gap', 'm0_gap']),
        'val_ep_hit': _col(['hit', 'ep_hit', 'm0_hit']),
        'val_ep_med': _col(['median', 'ep_med']),
        'val_ep_p90': _col(['p90', 'ep_p90']),
        'snow14_paths': 0.0 if seed == 0 else _col(['snow14_paths', 'empty_paths'], float('nan')),
        'snow14_px': 0.0 if seed == 0 else float('nan'),
        'snow15_paths': float(md_a_mon['empty']['snow_15_2_1'][0]) if md_a_mon else float('nan'),
        'snow15_px': float(md_a_mon['empty']['snow_15_2_1'][1]) if md_a_mon else float('nan'),
        'rf_ada_val_inf1': p0_val['inf1'],
        'rf_ada_val_same': p0_val['same'],
        'rf_ada_val_cross': p0_val['cross'],
        'rf_ada_val_unk': p0_val['unk'],
        'rf_ada_val_cwsr': p0_val['cwsr'],
        'rf_ada_sp_ef1': p0_sp['ef1'], 'rf_ada_sp_cwsr': p0_sp['cwsr'],
        'rf_ada_gl_ef1': p0_gl['ef1'], 'rf_ada_gl_cwsr': p0_gl['cwsr'],
        'rf_ada_lc_ef1': p0_lc['ef1'], 'rf_ada_lc_cwsr': p0_lc['cwsr'],
        'ext_ada_ptf1_eq4': p0_ext_eq['ptf1'], 'ext_ada_inf1_eq4': p0_ext_eq['inf1'],
        'ext_ada_ptf1_nat4': p0_ext_nat['ptf1'], 'ext_ada_inf1_nat4': p0_ext_nat['inf1'],
        'ext_ada_cwsr_eq': p0_ext_eq['cwsr'],
        'ext_ada_unk_eq': p0_ext_eq['unk'],
        'osd_text_hit_12': 0,
        'ttv_skel_f1_4': round(tt_val['skel_f1_4'], 4),
        'ttv_mask_f1_4': round(tt_val['mask_f1_4'], 4),
        'ttv_bright': round(tt_val['bright'], 4),
        'ttv_dark': round(tt_val['dark'], 4),
        'ttv_iou': round(tt_val['IoU'], 4),
        'ttv_segm_ap': round(tt_val['segmAP'], 4),
        'ttv_bbox_ap': round(tt_val['bboxAP'], 4),
        'ttv_empty_paths': int(tt_val['empty_fp_paths']),
        'ttv_empty_px': round(tt_val['empty_fp_arc_864'], 2),
        'ttt_skel_f1_4': round(tt_test['skel_f1_4'], 4),
        'ttt_mask_f1_4': round(tt_test['mask_f1_4'], 4),
        'ttt_bright': round(tt_test['bright'], 4),
        'ttt_dark': round(tt_test['dark'], 4),
        'ttt_iou': round(tt_test['IoU'], 4),
        'ttt_segm_ap': round(tt_test['segmAP'], 4),
        'ttt_bbox_ap': round(tt_test['bboxAP'], 4),
        'ttt_empty_paths': int(tt_test['empty_fp_paths']),
        'ttt_empty_px': round(tt_test['empty_fp_arc_864'], 2),
    }
    return row


def main():
    # 1. Verify frozen source & protected hashes
    verify_frozen_integrity()
    prot_count = len(protected_hashes())

    # 2. Verify TTPLA disjointness
    tt = read(TT_MANIFEST_RO)
    assert [len(tt[s]) for s in ('train', 'val', 'test')] == [905, 109, 220]
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        assert not ({r['sha'] for r in tt[a]} & {r['sha'] for r in tt[b]})

    # 3. Verify training logs (724 steps, 0 skips) & weight digests
    run_checks = []
    for arm, seeds in (
        ('D1_long_anchor', (0, 1, 2)),
        ('D2_empty_ohem', (0,)),
        ('D3_tt_empty', (0,)),
    ):
        for s in seeds:
            adir = OUT / arm / f'seed{s}'
            meta = read(adir / 'train_summary.json')
            logs = [json.loads(line) for line in (adir / 'train_log.jsonl').read_text(encoding='utf-8').splitlines()]
            assert len(logs) == 724
            assert [r['step'] for r in logs] == list(range(1, 725))
            assert not any(r['skip'] for r in logs)
            assert meta['skips'] == 0
            assert meta['protected_hashes_unchanged'] is True
            assert meta['test_sealed_disjoint'] is True
            assert sha256_file(adir / 'final.pt') == meta['final_weight_sha256']
            ev = read(adir / 'eval_summary.json')
            assert ev['refit_folds_match_p0'] is True
            run_checks.append({'arm': arm, 'seed': s, 'steps': len(logs), 'skips': 0, 'weight_sha256': meta['final_weight_sha256']})

    # 4. Cross-wire audit on WINNER 3 seeds
    cw_audit = audit_winner_cross_wires()

    # 5. Build per_seed_metrics.csv (WINNER 0/1/2 + L4_v2 0/1/2 + Phase1 D2/D3 s0)
    rows = []
    for s in (0, 1, 2):
        rows.append(_l4_v2_row(s))
    for arm, seeds in (
        ('D1_long_anchor', (0, 1, 2)),
        ('D2_empty_ohem', (0,)),
        ('D3_tt_empty', (0,)),
    ):
        for s in seeds:
            adir = OUT / arm / f'seed{s}'
            ev = read(adir / 'eval_summary.json')
            tt_val = read(adir / 'tt_val.json')
            tt_test = read(adir / 'tt_test.json') if (adir / 'tt_test.json').exists() else None
            rows.append(_row_from_summary(arm, s, ev, tt_val, tt_test))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'per_seed_metrics.csv', index=False, encoding='utf-8-sig')

    # 6. Build three_seed_summary_and_paired_deltas.csv (WINNER vs L4_v2)
    win_df = df[df.arm == WINNER].set_index('seed').sort_index()
    base_df = df[df.arm == 'L4_v2'].set_index('seed').sort_index()
    assert list(win_df.index) == [0, 1, 2] and list(base_df.index) == [0, 1, 2]

    metrics = [
        'val_f1_2', 'val_f1_4', 'val_short4', 'val_short_ex1854',
        'val_complete', 'val_multi', 'val_gap', 'val_ep_hit', 'val_ep_med', 'val_ep_p90',
        'rf_ada_val_inf1', 'rf_ada_val_cross', 'rf_ada_val_cwsr', 'rf_ada_val_unk',
        'rf_ada_sp_ef1', 'rf_ada_sp_cwsr', 'rf_ada_gl_ef1', 'rf_ada_gl_cwsr',
        'rf_ada_lc_ef1', 'rf_ada_lc_cwsr',
        'ext_ada_ptf1_eq4', 'ext_ada_inf1_eq4', 'ext_ada_ptf1_nat4', 'ext_ada_inf1_nat4',
        'ext_ada_cwsr_eq', 'ext_ada_unk_eq',
        'ttv_skel_f1_4', 'ttv_mask_f1_4', 'ttv_bright', 'ttv_dark', 'ttv_iou',
        'ttv_segm_ap', 'ttv_bbox_ap', 'ttv_empty_paths', 'ttv_empty_px',
        'ttt_skel_f1_4', 'ttt_mask_f1_4', 'ttt_bright', 'ttt_dark', 'ttt_iou',
        'ttt_segm_ap', 'ttt_bbox_ap', 'ttt_empty_paths', 'ttt_empty_px',
    ]
    summary_rows = []
    for m in metrics:
        bv = base_df[m].astype(float)
        wv = win_df[m].astype(float)
        dv = wv - bv
        summary_rows.append({
            'metric': m,
            'l4_v2_mean': round(float(bv.mean()), 4), 'l4_v2_std': round(float(bv.std(ddof=1)), 4),
            'winner_mean': round(float(wv.mean()), 4), 'winner_std': round(float(wv.std(ddof=1)), 4),
            'delta_mean': round(float(dv.mean()), 4), 'delta_std': round(float(dv.std(ddof=1)), 4),
            'delta_s0': round(float(dv.loc[0]), 4), 'delta_s1': round(float(dv.loc[1]), 4), 'delta_s2': round(float(dv.loc[2]), 4),
        })
    # Add WINNER-only empty metrics (snow14/15) & osd
    for m in ('snow14_paths', 'snow14_px', 'snow15_paths', 'snow15_px', 'osd_text_hit_12', 'osd_through_60', 'ext_ada_cov_cwsr_eq'):
        wv = win_df[m].astype(float)
        summary_rows.append({
            'metric': m,
            'l4_v2_mean': float('nan'), 'l4_v2_std': float('nan'),
            'winner_mean': round(float(wv.mean()), 4), 'winner_std': round(float(wv.std(ddof=1)), 4),
            'delta_mean': float('nan'), 'delta_std': float('nan'),
            'delta_s0': float('nan'), 'delta_s1': float('nan'), 'delta_s2': float('nan'),
        })
    pd.DataFrame(summary_rows).to_csv(OUT / 'three_seed_summary_and_paired_deltas.csv', index=False, encoding='utf-8-sig')

    # 7. Write checksums.json & complete.json
    track_files = []
    for p in OUT.rglob('*'):
        if p.is_file() and p.suffix in ('.py', '.md', '.csv', '.json', '.jsonl') and p.name not in ('checksums.json', 'complete.json'):
            track_files.append(p)
    track_files.sort()
    checksums = {str(p.relative_to(ROOT)).replace('\\', '/'): sha256_file(p) for p in track_files}
    (OUT / 'checksums.json').write_text(json.dumps(checksums, indent=2, ensure_ascii=False), encoding='utf-8')
    complete = {
        'commit': 'a6ac76d',
        'date': '2026-12-26',
        'winner': WINNER,
        'phase1_seed0_arms': list(PHASE1_ARMS),
        'phase2_seeds': [0, 1, 2],
        'protected_files_verified': prot_count,
        'frozen_sources_verified': True,
        'private_test14': 'sealed',
        'ttpla_splits': [905, 109, 220],
        'ttpla_disjoint': True,
        'runs_verified': len(run_checks),
        'total_new_steps': 724 * len(run_checks),
        'total_skips': 0,
        'winner_cross_wires': {k: {'counts': v['counts'], 'cross': len(v['cross']), 'has_020214': v['has_020214_cross'], 'has_snow110': v['has_snow110_cross']} for k, v in cw_audit.items()},
        'checksums_count': len(checksums),
        'checksums_sha256': sha256_file(OUT / 'checksums.json'),
    }
    (OUT / 'complete.json').write_text(json.dumps(complete, indent=2, ensure_ascii=False), encoding='utf-8')
    print('VERIFICATION COMPLETE:', json.dumps(complete, indent=2, ensure_ascii=False))
    print('\n=== THREE-SEED SUMMARY (WINNER - L4_v2) ===')
    for r in summary_rows:
        if r['metric'] in ('val_f1_4','val_short4','val_complete','rf_ada_val_inf1','rf_ada_val_cwsr','rf_ada_sp_ef1','rf_ada_gl_ef1','ext_ada_ptf1_eq4','ext_ada_inf1_eq4','ext_ada_cwsr_eq','ttv_skel_f1_4','ttt_skel_f1_4','ttt_bright','ttt_dark','ttt_iou','ttt_segm_ap','ttt_bbox_ap','ttt_empty_px','snow15_paths','snow15_px'):
            print(f"  {r['metric']:18s}  L4_v2={r['l4_v2_mean']:7.2f}±{r['l4_v2_std']:5.2f}  {WINNER}={r['winner_mean']:7.2f}±{r['winner_std']:5.2f}  delta={r['delta_mean']:+7.2f}±{r['delta_std']:5.2f}  [{r['delta_s0']:+.2f}, {r['delta_s1']:+.2f}, {r['delta_s2']:+.2f}]")


if __name__ == '__main__':
    main()
