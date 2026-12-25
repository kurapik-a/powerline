"""Formal read-only paired 3-seed offline verification of trace_maps_v2 on frozen B0-Full.

Frozen inputs (verified by SHA-256 / state digest):
- experiments/fullmask_reviewed_v1/seed{0,1,2}/full_mask/fine_phase2.pt
- experiments/fullmask_reviewed_v1/source/{local_graph,local_model,local_data,local_focus}.py
- 398 protected dataset/label files (train/val manual labels; test is NEVER read)

Outputs saved exclusively to:
- experiments/b0full_trace_v2_offline_20261218/
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.font_manager import FontProperties
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from b0_freeze import read, set_seed, state_digest
from data import ROOT, sha256
from local_data import load_documents, sample_line
from local_graph import length, trace_maps
from local_model import LocalDetector, predict_maps
from train import protected_hashes
from trace_v2_verify import evaluate_all_metrics, gt_fragments, load_b0full_model, verify_frozen_integrity
from trace_v2_train_dev import (
    _apply_offset_and_filter,
    _build_skeleton_graph,
    _clean_skeleton_chains,
    _outgoing_tangent,
)

BASE = ROOT / 'experiments/fullmask_reviewed_v1'
OUT = ROOT / 'experiments/b0full_trace_v2_offline_20261218'


def _stitch_micro_gaps(chains, heat, max_gap=8.0, min_bridge_heat=0.35, min_cos=0.85, max_lat=2.0, allow_lap=True):
    """Bridge tiny collinear NMS/raster gaps or lapped 1-3 px side-steps supported by heatmap."""
    if len(chains) < 2:
        return chains
    active = {i: c.copy() for i, c in enumerate(chains)}
    changed = True
    while changed and len(active) >= 2:
        changed = False
        cids = sorted(active.keys())
        endpoints = []
        for cid in cids:
            c = active[cid]
            L = length(c)
            if L < 2.0:
                continue
            for side in (0, 1):
                xy = c[0] if side == 0 else c[-1]
                in_tan = _outgoing_tangent(c, from_start=(side == 0), span=10)
                out_tan = -in_tan
                endpoints.append((cid, side, xy.astype(np.float64), out_tan, L))
        if len(endpoints) < 2:
            break
        coords = np.stack([e[2] for e in endpoints])
        tree = cKDTree(coords)
        best = None
        for i, j in sorted(tree.query_pairs(max_gap)):
            ci, si, pi, vi, Li = endpoints[i]
            cj, sj, pj, vj, Lj = endpoints[j]
            if ci == cj:
                continue
            if max(Li, Lj) < 8.0:
                continue
            delta = pj - pi
            dist = float(np.linalg.norm(delta))
            parallel = float(np.dot(vi, -vj))
            if parallel < min_cos:
                continue
            lat = max(abs(float(vi[0] * delta[1] - vi[1] * delta[0])),
                      abs(float(vj[0] * delta[1] - vj[1] * delta[0])))
            if lat > max_lat:
                continue
            if dist > 1e-6:
                unit = delta / dist
                ca = float(np.dot(vi, unit))
                cb = float(np.dot(vj, -unit))
            else:
                ca = cb = 1.0
            forward_ok = (dist <= 2.0) or (ca >= min_cos and cb >= min_cos)
            lap_ok = allow_lap and (dist <= 3.5) and (parallel >= 0.90) and (lat <= 2.0)
            if not (forward_ok or lap_ok):
                continue
            n_steps = max(3, int(math.ceil(dist * 2)) + 1)
            t = np.linspace(0.0, 1.0, n_steps)
            q = pi[None] + t[:, None] * delta[None]
            vals = map_coordinates(heat, [q[:, 1], q[:, 0]], order=1, mode='nearest')
            if float(vals.min()) < min_bridge_heat:
                continue
            score = parallel - 0.1 * dist + 0.3 * float(vals.mean())
            if best is None or score > best[0]:
                best = (score, ci, si, cj, sj, not forward_ok)
        if best is not None:
            _, ci, si, cj, sj, is_lap = best
            a = active.pop(ci)
            b = active.pop(cj)
            a_seq = a[::-1] if si == 0 else a
            b_seq = b if sj == 0 else b[::-1]
            if is_lap and len(a_seq) > 3 and len(b_seq) > 3:
                vi = _outgoing_tangent(a_seq, from_start=False, span=10)
                out_a = -vi
                proj = (b_seq - a_seq[-1]) @ out_a
                keep = np.flatnonzero(proj > 0.5)
                if len(keep) >= 2:
                    b_seq = b_seq[keep[0]:]
            if np.allclose(a_seq[-1], b_seq[0]):
                merged = np.concatenate([a_seq, b_seq[1:]], axis=0)
            else:
                merged = np.concatenate([a_seq, b_seq], axis=0)
            active[max(active.keys(), default=-1) + 1] = merged
            changed = True
    return list(active.values())


def make_formal_tracer(mode):
    def tracer(maps):
        if mode == 'M0_base':
            return trace_maps(maps, threshold=0.35, min_length=12.0)
        p = maps['heat'][0]
        d = maps['direction']
        theta = 0.5 * np.arctan2(d[1], d[0])
        yy, xx = np.mgrid[:p.shape[0], :p.shape[1]]
        nx_, ny_ = -np.sin(theta), np.cos(theta)
        plus = map_coordinates(p, [yy + ny_, xx + nx_], order=1, mode='nearest')
        minus = map_coordinates(p, [yy - ny_, xx - nx_], order=1, mode='nearest')
        ridge = (p >= 0.35) & (p >= plus) & (p >= minus)

        pixels, adj = _build_skeleton_graph(ridge)
        chains = _clean_skeleton_chains(pixels, adj, spur_len=12.0, junction_cos=0.80, bridge_max_len=4.0)

        if mode == 'M1_spur_junc':
            pass
        elif mode == 'M2_high_stitch':
            chains = _stitch_micro_gaps(chains, p, max_gap=8.0, min_bridge_heat=0.35, min_cos=0.85, max_lat=2.0, allow_lap=True)
        elif mode == 'M3_hyst_stitch':
            chains = _stitch_micro_gaps(chains, p, max_gap=8.0, min_bridge_heat=0.20, min_cos=0.85, max_lat=2.0, allow_lap=True)
        else:
            raise ValueError(mode)

        paths, short = _apply_offset_and_filter(chains, maps, min_length=12.0)
        return paths, {'ridge_pixels': len(pixels), 'paths_after_min_length': len(paths), 'short_paths_removed': short}
    return tracer


def render_before_after(docs_val, preds_by_mode_seed, out_dir):
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    cases = [
        ('01_building', '01 建筑背景（063014 · Seed 0）', '063014', (170, 292, 470, 626), 0, [(291, 507, 29)]),
        ('02_end', '02 末端偏离（063014 · Seed 0）', '063014', (115, 385, 234, 493), 0, [(195, 455, 19)]),
        ('03_branch', '03 疑似伪分支（063014 · Seed 2）', '063014', (39, 435, 128, 530), 2, [(82, 486, 15)]),
        ('04_overlap', '04 重复与断段（183215 · Seed 0）', '183215', (418, 0, 592, 179), 0, [(513, 45, 29), (504, 100, 12)]),
        ('05_split', '05 覆盖连续但路径拆分（063014 · Seed 1）', '063014', (0, 350, 222, 575), 1, [(52, 455, 10), (84, 499, 10)]),
    ]
    palette = ['#00cffa', '#f54679', '#6f50fa', '#47ef98', '#ff902e']
    fig_dir = out_dir / 'visual_compare'
    fig_dir.mkdir(exist_ok=True)
    for cname, title, key, box, seed, marks in cases:
        d = next(x for x in docs_val if key in x['image_id'])
        rgb = np.asarray(Image.open(d['image_path']).convert('RGB'))
        a, b, c, e = box
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.45 * (e - b) / (c - a) + 1.2), facecolor='#101c2d')
        fig.subplots_adjust(0.018, 0.35 / fig.get_figheight(), 0.982, 1 - 0.72 / fig.get_figheight(), 0.035, 0)
        fig.text(0.02, 1 - 0.28 / fig.get_figheight(), title + '  |  B0-Full 离线后处理对照', fontproperties=font, color='white', fontsize=15)
        panels = [
            ('人工标注 · 黄', None),
            ('M0 基线 · 分色', preds_by_mode_seed['M0_base'][seed][d['image_id']]),
            ('M2 高热值接续 · 分色', preds_by_mode_seed['M2_high_stitch'][seed][d['image_id']]),
            ('M3 迟滞微缺口接续 · 分色', preds_by_mode_seed['M3_hyst_stitch'][seed][d['image_id']]),
        ]
        for k, (ax, (ptitle, pths)) in enumerate(zip(axes, panels)):
            ax.set_title(ptitle, fontproperties=font, color='#dbe7ff', fontsize=11.5)
            ax.imshow(rgb)
            if k == 0:
                for _, _, g in gt_fragments(d):
                    ax.plot(*g.T, color='#ffdc32', lw=1.8, path_effects=[pe.withStroke(linewidth=2.8, foreground='#15182999')])
                    ax.scatter(*g[[0, -1]].T, s=18, c='#ffdc32', edgecolors='#141d29', linewidths=0.7, zorder=4)
            else:
                for j, p in enumerate(pths):
                    col = palette[j % len(palette)]
                    arr = np.asarray(p)
                    ax.plot(*arr.T, color=col, lw=1.6, path_effects=[pe.withStroke(linewidth=2.6, foreground='#15182999')])
                    ax.scatter(*arr[[0, -1]].T, s=18, c=col, edgecolors='#141d29', linewidths=0.7, zorder=4)
                for x, y, r in marks:
                    ax.add_patch(plt.Circle((x, y), r, fill=False, color='#fa3662', lw=1.4, linestyle='--'))
            ax.set(xlim=(a, c), ylim=(e, b))
            ax.axis('off')
        fig.savefig(fig_dir / f'{cname}_compare.png', dpi=125)
        plt.close(fig)


def main():
    verify_frozen_integrity()
    OUT.mkdir(parents=True, exist_ok=True)
    prot_before = protected_hashes()
    docs, _ = load_documents()

    ref_scores = read(BASE / 'scores.json')['full_mask']
    ref_integ_rows = list(csv.DictReader((ROOT / '输电线检测_同事讨论/指标与依据/summary.csv').open(encoding='utf-8-sig')))

    modes = ['M0_base', 'M1_spur_junc', 'M2_high_stitch', 'M3_hyst_stitch']
    val_rows = []
    empty_detail = []
    preds_cache = {m: {} for m in modes}
    frags_cache = {m: {} for m in modes}

    for s in range(3):
        model = load_b0full_model(s)
        val_maps = {d['image_id']: predict_maps(model, np.array(Image.open(d['image_path']).convert('RGB'))) for d in docs['val']}
        del model
        torch.cuda.empty_cache()

        for m in modes:
            det, integ, preds, frags = evaluate_all_metrics(docs['val'], val_maps, make_formal_tracer(m), s, exclude_032001=True)
            preds_cache[m][s] = preds
            frags_cache[m][s] = frags

            if m == 'M0_base':
                rs = ref_scores[s]
                ri = ref_integ_rows[s]
                assert abs(det['precision4'] - rs['precision4']) < 1e-12
                assert abs(det['recall4'] - rs['recall4']) < 1e-12
                assert abs(det['short_recall4'] - rs['short_recall4']) < 1e-12
                assert det['near_total_misses'] == rs['near_total_misses']
                assert det['empty_false_paths'] == rs['empty_false_paths']
                assert abs(det['empty_arc_length_px'] - rs['empty_arc_length_px']) < 1e-9
                for k in ['instances', 'complete', 'paths', 'assigned', 'junctions', 'branches', 'whole', 'multi', 'gap', 'dup', 'hit', 'matched']:
                    assert integ[k] == int(ri[k]), (s, k, integ[k], ri[k])

            # Per-empty-image detail
            for d in docs['val']:
                if not d['instances']:
                    ps = preds[d['image_id']]
                    empty_detail.append(dict(
                        mode=m, seed=s, image_id=d['image_id'],
                        paths=len(ps),
                        arc_px=round(sum(length(np.asarray(p, dtype=np.float64)) for p in ps), 3),
                    ))

            val_rows.append(dict(
                mode=m, seed=s,
                # 19 wired val integrity metrics
                complete=integ['complete'], instances=integ['instances'],
                whole=integ['whole'], union90=integ['union90'], fragments=integ['fragments'],
                multi=integ['multi'], multi_no_gap=integ['multi_no_gap'], multi_and_gap=integ['multi_and_gap'],
                gap=integ['gap'], dup=integ['dup'],
                branches=integ['branches'], paths=integ['paths'], assigned=integ['assigned'], junctions=integ['junctions'],
                ep_hit=integ['hit'], ep_matched=integ['matched'], ep_total=integ['total_endpoints'],
                ep_median=round(integ['median'], 4), ep_p90=round(integ['p90'], 4),
                # 22 val detection + empty metrics
                precision4=round(det['precision4'], 6),
                recall4=round(det['recall4'], 6),
                short_recall4=round(det['short_recall4'], 6),
                near_total_misses=det['near_total_misses'],
                empty_false_paths=det['empty_false_paths'],
                empty_arc_length_px=round(det['empty_arc_length_px'], 3),
            ))
        print(f'Completed val seed {s}', flush=True)

    # Save per-seed CSV
    with (OUT / 'val_per_seed.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(val_rows[0]))
        w.writeheader()
        w.writerows(val_rows)

    with (OUT / 'val_empty_detail.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(empty_detail[0]))
        w.writeheader()
        w.writerows(empty_detail)

    # Check the specific case 05_split (063014, seed 1) and 04_overlap (183215, seed 0)
    case_check = {}
    for m in modes:
        f0630 = [r for r in frags_cache[m][1] if '063014' in r['image'] and r['i'] == 2 and r['j'] == 0]
        f0630_all = [r for r in frags_cache[m][1] if '063014' in r['image']]
        f1832 = [r for r in frags_cache[m][0] if '183215' in r['image']]
        case_check[m] = {
            '063014_seed1_frags': [{k: r[k] for k in ['i', 'j', 'n', 'best', 'union', 'multi', 'gap', 'duplicate']} for r in f0630_all],
            '183215_seed0_frags': [{k: r[k] for k in ['i', 'j', 'n', 'best', 'union', 'multi', 'gap', 'duplicate']} for r in f1832],
        }
    (OUT / 'case_check.json').write_text(json.dumps(case_check, indent=2, ensure_ascii=False), encoding='utf-8')

    # Render before/after visual comparisons for all 5 discussion crops
    render_before_after(docs['val'], preds_cache, OUT)

    # Print summary table
    print('\n=== VAL PAIRED 3-SEED RESULTS (19 wired integrity + 22 overall/empty) ===')
    hdr = f"{'Mode':15s} | {'Comp%':6s} | {'Whole%':6s} | {'U90%':6s} | {'Multi':5s} | {'NoGap':5s} | {'Gap':4s} | {'Hit%':6s} | {'Med':5s} | {'P90':5s} | {'Dup':4s} | {'Br':4s} | {'Prec4':6s} | {'Rec4':6s} | {'ShRec':6s} | {'EmpP':5s} | {'EmpArc':7s}"
    print(hdr)
    print('-' * len(hdr))
    summary_dict = {}
    for m in modes:
        rs = [r for r in val_rows if r['mode'] == m]
        comp_pct = 100 * sum(r['complete'] for r in rs) / sum(r['instances'] for r in rs)
        whole_pct = 100 * sum(r['whole'] for r in rs) / sum(r['fragments'] for r in rs)
        u90_pct = 100 * sum(r['union90'] for r in rs) / sum(r['fragments'] for r in rs)
        multi_sum = sum(r['multi'] for r in rs)
        nogap_sum = sum(r['multi_no_gap'] for r in rs)
        gap_sum = sum(r['gap'] for r in rs)
        hit_pct = 100 * sum(r['ep_hit'] for r in rs) / sum(r['ep_total'] for r in rs)
        med = np.mean([r['ep_median'] for r in rs])
        p90 = np.mean([r['ep_p90'] for r in rs])
        dup_sum = sum(r['dup'] for r in rs)
        br_sum = sum(r['branches'] for r in rs)
        prec4 = 100 * np.mean([r['precision4'] for r in rs])
        rec4 = 100 * np.mean([r['recall4'] for r in rs])
        shrec = 100 * np.mean([r['short_recall4'] for r in rs])
        emp_p = np.mean([r['empty_false_paths'] for r in rs])
        emp_a = np.mean([r['empty_arc_length_px'] for r in rs])
        print(f"{m:15s} | {comp_pct:5.2f}% | {whole_pct:5.2f}% | {u90_pct:5.2f}% | {multi_sum:5d} | {nogap_sum:5d} | {gap_sum:4d} | {hit_pct:5.2f}% | {med:5.2f} | {p90:5.2f} | {dup_sum:4d} | {br_sum:4d} | {prec4:5.2f}% | {rec4:5.2f}% | {shrec:5.2f}% | {emp_p:5.2f} | {emp_a:7.1f}")
        summary_dict[m] = dict(
            complete_sum=sum(r['complete'] for r in rs), complete_pct=round(comp_pct, 2),
            whole_sum=sum(r['whole'] for r in rs), whole_pct=round(whole_pct, 2),
            union90_sum=sum(r['union90'] for r in rs), union90_pct=round(u90_pct, 2),
            multi_sum=multi_sum, multi_pct=round(100 * multi_sum / 681, 2),
            multi_no_gap_sum=nogap_sum, multi_and_gap_sum=sum(r['multi_and_gap'] for r in rs),
            gap_sum=gap_sum, gap_pct=round(100 * gap_sum / 681, 2),
            ep_hit_sum=sum(r['ep_hit'] for r in rs), ep_hit_pct=round(hit_pct, 2),
            ep_median_mean=round(float(med), 2), ep_p90_mean=round(float(p90), 2),
            dup_sum=dup_sum, branches_sum=br_sum, paths_sum=sum(r['paths'] for r in rs),
            precision4_mean=round(float(prec4), 2), recall4_mean=round(float(rec4), 2),
            short_recall4_mean=round(float(shrec), 2),
            short_recall4_std=round(float(100 * np.std([r['short_recall4'] for r in rs], ddof=1)), 2),
            empty_paths_mean=round(float(emp_p), 2),
            empty_arc_mean=round(float(emp_a), 1),
            per_seed=rs,
        )

    print('\n=== PER-SEED DETAIL ===')
    for r in val_rows:
        print(f"{r['mode']:15s} s{r['seed']} | comp={r['complete']:3d}/217 whole={r['whole']:3d}/227 multi={r['multi']:2d}(ng={r['multi_no_gap']:2d}) gap={r['gap']:2d} hit={r['ep_hit']:3d} med={r['ep_median']:.2f} p90={r['ep_p90']:.2f} dup={r['dup']:2d} br={r['branches']:2d} | prec={100*r['precision4']:.2f}% rec={100*r['recall4']:.2f}% sh={100*r['short_recall4']:.2f}% emp={r['empty_false_paths']:2d}/{r['empty_arc_length_px']:.1f}")

    # Verify protected hashes unchanged
    prot_after = protected_hashes()
    assert prot_before == prot_after
    verify_frozen_integrity()
    summary_dict['audit'] = {
        'protected_files_verified': len(prot_after),
        'protected_hashes_unchanged': True,
        'frozen_source_unchanged': True,
        'test_split_read': False,
        'baseline_exact_reproduction': True,
    }
    (OUT / 'summary.json').write_text(json.dumps(summary_dict, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nAUDIT PASSED! Protected files unchanged:', len(prot_after))


if __name__ == '__main__':
    main()
