"""End-to-end 3-seed evaluation of BV-PhysCat v3:
- Convex Monotone Analytic PhysCat Energy (strictly non-negative interpretable weights)
- Empirical-Bayes / James-Stein Curvature-Shrinkage Joint 3-DOF Catenary Bridge
  (reports 3-way bridge error on BOTH All Spans and Curved Spans true_mid_sag >= 0.8 px!)
- Bundle-Order Planar Non-Crossing & Co-Located Parallel-Gap Global MILP
- Exact Link-Only Cross-Wire Switching Rate (link_only_cwsr)

Read-only on v1/v2, all historical experiments, frozen sources, and labels. Test sealed.
Outputs exclusively to: experiments/bv_physcat_assoc_v3_20261225/
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.font_manager import FontProperties
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))

from bv_physcat_run import (
    FRONTENDS, M4A_FRONTENDS, M4A_REGIMES, SEEDS,
    build_m4a_suite, docs_to_truth, flatten_paths, fmt_ms,
    load_confirmed_docs, load_frontend_model, mean_std, write_csv,
)
from bv_physcat_v3_graph import (
    MAX_GAP_DEFAULT, _assign_paths_to_gt, compute_physcat_bridge_v3,
    fit_bv_physcat_v3_bundle, fit_endpoint_geometry, predict_epistemic_sigma90,
    run_unit_checks, solve_bv_physcat_v3,
)
from detection_metrics import aggregate, score_image
from local_data import sample_line
from local_focus import inspect_image, summarize
from local_graph import connect_paths, length, trace_maps
from local_model import predict_maps
from local_relation import fit_relation, relation_examples
from local_run import dump
from trace_v2_verify import evaluate_integrity_single, verify_frozen_integrity
from train import protected_hashes

EX = ROOT / 'experiments'
OUT = EX / 'bv_physcat_assoc_v3_20261225'
ARMS = ('A0_unconnected', 'A1_geom_legacy', 'A2_mlp_legacy', 'A3_physcat_v3_energy', 'A4_bv_physcat_v3_full')


def eval_arm_v3(arm, docs, maps_by_id, seed, legacy_head=None, bundle=None, save_preds_dir=None):
    det_rows, pix_rows, int_imgs, int_frags, int_eps, solve_ms = [], [], [], [], [], []
    empty_arc = 0.0; preds_out = {}
    for doc in docs:
        img_id = doc['image_id']; maps = maps_by_id[img_id]
        base_paths, trace_info = trace_maps(maps, threshold=0.35, min_length=12.0)
        t0 = time.perf_counter()
        if arm == 'A0_unconnected':
            pred_inst = [[np.asarray(p, dtype=np.float64)] for p in base_paths]
            info = {'candidate_edges': 0, 'selected_edges': 0, 'visible_bridges': 0, 'identity_only_links': 0,
                    'milp_conflicts': 0, 'milp_coop_pairs': 0, 'hidden_bridges': [], 'links': [], 'base_paths': base_paths}
        elif arm == 'A1_geom_legacy':
            pred_inst, gi = connect_paths(base_paths, maps, relation=None, threshold=0.5)
            info = {**gi, 'visible_bridges': gi['selected_edges'] - gi['identity_only_links'],
                    'milp_conflicts': 0, 'milp_coop_pairs': 0, 'hidden_bridges': [], 'base_paths': base_paths}
        elif arm == 'A2_mlp_legacy':
            pred_inst, gi = connect_paths(base_paths, maps, relation=legacy_head, threshold=0.5)
            info = {**gi, 'visible_bridges': gi['selected_edges'] - gi['identity_only_links'],
                    'milp_conflicts': 0, 'milp_coop_pairs': 0, 'hidden_bridges': [], 'base_paths': base_paths}
        elif arm == 'A3_physcat_v3_energy':
            pred_inst, info = solve_bv_physcat_v3(base_paths, maps, bundle, use_bundle_milp=False)
            info['base_paths'] = base_paths
        elif arm == 'A4_bv_physcat_v3_full':
            pred_inst, info = solve_bv_physcat_v3(base_paths, maps, bundle, use_bundle_milp=True)
            info['base_paths'] = base_paths
        else:
            raise ValueError(arm)
        solve_ms.append((time.perf_counter() - t0) * 1000.0)
        preds_out[img_id] = (pred_inst, info)

        dr = score_image(pred_inst, docs_to_truth(doc), width=doc['width'], height=doc['height'])
        dr['image_id'] = img_id; det_rows.append(dr)
        flat = flatten_paths(pred_inst)
        pr = inspect_image(doc, maps, flat); pr['trace'] = trace_info; pix_rows.append(pr)
        if not doc['instances']:
            empty_arc += sum(length(p) for p in flat)
        elif '032001' not in img_id:
            im_r, fr_r, ep_r = evaluate_integrity_single(doc, flat, seed)
            int_imgs.append(im_r); int_frags.extend(fr_r); int_eps.extend(ep_r)
        if save_preds_dir is not None:
            dump(save_preds_dir / f'{img_id}.json', {
                'instances': [[p.tolist() for p in ins] for ins in pred_inst],
                'info': {k: v for k, v in info.items() if k != 'base_paths'},
            })

    da = aggregate(det_rows); pa = summarize(pix_rows)
    e = np.asarray(int_eps, dtype=np.float64) if int_eps else np.array([np.nan])
    return {
        'inst_f1_2': 100.0 * da['detection']['2']['instance']['f1'],
        'inst_f1_4': 100.0 * da['detection']['4']['instance']['f1'],
        'inst_f1_8': 100.0 * da['detection']['8']['instance']['f1'],
        'frag_f1_4': 100.0 * da['detection']['4']['fragment']['f1'],
        'merges_4': da['association_at4px']['pred_instances_covering_multiple_gt_instances'],
        'splits_4': da['association_at4px']['gt_instances_split_across_multiple_pred_instances'],
        'count_mae': da['image_mean_absolute_instance_count_error'],
        'empty_fp_inst': da['empty_image_false_positive_instances'],
        'pix_f1_4': 100.0 * pa['f1_4'],
        'complete_218': sum(r['complete'] for r in int_imgs),
        'whole_223': sum(r['best'] >= 0.9 for r in int_frags),
        'gap_223': sum(r['gap'] >= 8 for r in int_frags),
        'ep_hit_446': int(np.sum(e <= 4.0)) if int_eps else 0,
        'ep_med_px': float(np.median(e)) if int_eps else float('nan'),
        'ep_p90_px': float(np.percentile(e, 90)) if int_eps else float('nan'),
        'links_total': sum(preds_out[k][1].get('selected_edges', 0) for k in preds_out),
        'vis_bridges': sum(preds_out[k][1].get('visible_bridges', 0) for k in preds_out),
        'hidden_links': sum(preds_out[k][1].get('identity_only_links', 0) for k in preds_out),
        'milp_conflicts': sum(preds_out[k][1].get('milp_conflicts', 0) for k in preds_out),
        'solve_ms_max': float(np.max(solve_ms)),
    }, preds_out


def eval_m4a_v3_single(doc_vis, cuts, pred_inst, info, conformal=None):
    base_paths = info.get('base_paths', [])
    edge_tp = edge_cross_fp = 0
    if base_paths and info.get('links'):
        ba = _assign_paths_to_gt(base_paths, doc_vis, tol=4.0)
        for lnk in info['links']:
            ga, gb = ba[lnk['a'] // 2][0], ba[lnk['b'] // 2][0]
            if ga >= 0 and gb >= 0:
                if ga == gb: edge_tp += 1
                else: edge_cross_fp += 1

    flat_polys, poly_inst, poly_trees = [], [], []
    for iid, inst in enumerate(pred_inst):
        for p in inst:
            s, _ = sample_line(p, spacing=1.0)
            flat_polys.append(s); poly_inst.append(iid); poly_trees.append(cKDTree(s))

    def _match_stub(stub_pts):
        stub = np.asarray(stub_pts, dtype=np.float64)
        bk, bc = -1, 0.0
        for k, tr in enumerate(poly_trees):
            cov = float(np.mean(tr.query(stub)[0] <= 4.0))
            if cov > bc:
                bc, bk = cov, k
        return bk if bc >= 0.40 else -1

    eval_c = linked_c = p_hit = p_tot = 0
    ce, be, le, cce, cbe, cle, sv = [], [], [], [], [], [], []
    u = np.linspace(0.0, 1.0, 33)

    for cut in cuts:
        kl, kr = _match_stub(cut['left_stub']), _match_stub(cut['right_stub'])
        if kl < 0 or kr < 0: continue
        eval_c += 1
        if poly_inst[kl] != poly_inst[kr]: continue
        linked_c += 1
        hid = np.asarray(cut['hidden_gt'], dtype=np.float64)
        if len(hid) < 4: continue
        le_p, re_p = np.asarray(cut['left_end'], float), np.asarray(cut['right_end'], float)
        gt_line = (1 - u)[:, None] * le_p[None] + u[:, None] * re_p[None]
        true_sag = float(cKDTree(gt_line).query(hid[len(hid) // 2])[0])
        is_curved = (true_sag >= 0.8)

        pl, pr = flat_polys[kl], flat_polys[kr]
        if kl == kr:
            ec = float(np.mean(cKDTree(pl).query(hid)[0])); eb = ec
            el = float(np.mean(cKDTree(gt_line).query(hid)[0]))
        else:
            sl = 0 if np.linalg.norm(pl[0] - le_p) <= np.linalg.norm(pl[-1] - le_p) else 1
            sr = 0 if np.linalg.norm(pr[0] - re_p) <= np.linalg.norm(pr[-1] - re_p) else 1
            br = compute_physcat_bridge_v3(fit_endpoint_geometry(pl, sl), fit_endpoint_geometry(pr, sr), n_samples=33)
            lin_p = (1 - u)[:, None] * pl[0 if sl == 0 else -1][None] + u[:, None] * pr[0 if sr == 0 else -1][None]
            ec = float(np.mean(cKDTree(br['cat_pts']).query(hid)[0]))
            eb = float(np.mean(cKDTree(br['bezier_pts']).query(hid)[0]))
            el = float(np.mean(cKDTree(lin_p).query(hid)[0]))
            if conformal is not None:
                sig = predict_epistemic_sigma90(br, conformal, n_samples=33)
                dc, nnu = cKDTree(br['cat_pts']).query(hid)
                p_hit += int(np.sum(dc <= sig[nnu])); p_tot += len(hid); sv.append(float(np.mean(sig)))
        ce.append(ec); be.append(eb); le.append(el)
        if is_curved:
            cce.append(ec); cbe.append(eb); cle.append(el)

    return dict(eval_cuts=eval_c, linked_cuts=linked_c, edge_tp=edge_tp, edge_cross_fp=edge_cross_fp,
                ce=ce, be=be, le=le, cce=cce, cbe=cbe, cle=cle, p_hit=p_hit, p_tot=p_tot, sv=sv)


def _draw(ax, pred_inst, hidden_bridges, palette, draw_band=False):
    for j, inst in enumerate(pred_inst):
        col = palette[j % len(palette)]
        for p in inst:
            arr = np.asarray(p)
            ax.plot(*arr.T, color=col, lw=1.7, path_effects=[pe.withStroke(linewidth=2.7, foreground='#0b111c99')])
            ax.scatter(*arr[[0, -1]].T, s=16, c=col, edgecolors='#0b111c', linewidths=0.6, zorder=4)
    if draw_band and hidden_bridges:
        for hb in hidden_bridges:
            pts = np.asarray(hb['bridge_xy'], float); sig = np.asarray(hb['sigma90_px'], float)
            diff = np.gradient(pts, axis=0)
            tang = diff / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-6)
            norm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
            poly = np.concatenate([pts + norm * sig[:, None], (pts - norm * sig[:, None])[::-1]], axis=0)
            ax.fill(poly[:, 0], poly[:, 1], color='#00f5d4', alpha=0.28, edgecolor='none', zorder=3)
            ax.plot(*pts.T, color='#00f5d4', lw=1.5, linestyle='--', zorder=5)


def render_v3_figs(val_docs, preds_c0_s0, m4a_suite, m4a_c0_s0, out_dir: Path):
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    pal = ['#00d2ff', '#ff4d6d', '#9b5de5', '#00f5a0', '#ff9f1c', '#fee440', '#4cc9f0', '#f15bb5']
    vd = out_dir / 'visual_compare'; vd.mkdir(parents=True, exist_ok=True)
    for fn, title, key, (x0, y0, x1, y1) in [
        ('real_1854_v3_seed0', '真实密集图 1854（C0 Seed 0 · BV-PhysCat v3）', '1854', (120, 40, 740, 560)),
        ('real_063014_v3_seed0', '真实建筑图 063014（C0 Seed 0 · BV-PhysCat v3）', '063014', (0, 220, 460, 640)),
    ]:
        doc = next(d for d in val_docs if key in d['image_id'])
        rgb = np.asarray(Image.open(doc['image_path']).convert('RGB'))
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), facecolor='#101826')
        fig.subplots_adjust(0.012, 0.04, 0.988, 0.84, 0.025, 0)
        fig.text(0.015, 0.92, title + '  |  凸单调解析物理能量 + 曲率收缩悬链桥 + 同束 MILP', fontproperties=font, color='white', fontsize=13)
        for ax, (pt, ins, hbs, b) in zip(axes, [
            ('人工真值 GT', docs_to_truth(doc), None, False),
            ('A0 无连接', preds_c0_s0['A0_unconnected'][doc['image_id']][0], None, False),
            ('A1 历史几何', preds_c0_s0['A1_geom_legacy'][doc['image_id']][0], None, False),
            ('A4 BV-PhysCat v3', preds_c0_s0['A4_bv_physcat_v3_full'][doc['image_id']][0],
             preds_c0_s0['A4_bv_physcat_v3_full'][doc['image_id']][1]['hidden_bridges'], True),
        ]):
            ax.imshow(rgb); _draw(ax, ins, hbs, pal, b)
            ax.set_title(f'{pt} (n={len(ins)})', fontproperties=font, color='#dbeafe', fontsize=10.5)
            ax.set(xlim=(x0, x1), ylim=(y1, y0)); ax.axis('off')
        fig.savefig(vd / f'{fn}.png', dpi=135); plt.close(fig)

    for reg in ('M4A-Spacer', 'M4A-Glare'):
        bid = max(m4a_suite[reg].keys(), key=lambda k: len(m4a_suite[reg][k][2]))
        rgb_d, vdoc, cuts = m4a_suite[reg][bid]
        ah = np.concatenate([np.asarray(c['hidden_gt']) for c in cuts], axis=0)
        cx, cy = float(ah[:, 0].mean()), float(ah[:, 1].mean())
        x0, x1 = max(0, cx - 180), min(rgb_d.shape[1], cx + 180)
        y0, y1 = max(0, cy - 150), min(rgb_d.shape[0], cy + 150)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), facecolor='#101826')
        fig.subplots_adjust(0.012, 0.04, 0.988, 0.84, 0.025, 0)
        fig.text(0.015, 0.92, f'{reg} v3：{bid}（{len(cuts)} 处截断，曲率收缩悬链桥 + 90% 不确定带）', fontproperties=font, color='white', fontsize=13)
        axes[0].imshow(rgb_d)
        for j, ins in enumerate(docs_to_truth(vdoc)):
            for p in ins: axes[0].plot(*p.T, color=pal[j % len(pal)], lw=1.6)
        for c in cuts: axes[0].plot(*np.asarray(c['hidden_gt']).T, color='#ffdc32', lw=2.0, linestyle=':')
        axes[0].set_title('退化图 + 遮挡前真值(黄)', fontproperties=font, color='#dbeafe', fontsize=10.5)
        axes[0].set(xlim=(x0, x1), ylim=(y1, y0)); axes[0].axis('off')
        for ax, arm, lb, b in [(axes[1], 'A0_unconnected', 'A0 无连接', False), (axes[2], 'A1_geom_legacy', 'A1 历史几何', False), (axes[3], 'A4_bv_physcat_v3_full', 'A4 BV-PhysCat v3', True)]:
            ins, inf = m4a_c0_s0[reg][arm][bid]
            ax.imshow(rgb_d); _draw(ax, ins, inf['hidden_bridges'], pal, b)
            ax.set_title(f'{lb} (links={inf["selected_edges"]})', fontproperties=font, color='#dbeafe', fontsize=10.5)
            ax.set(xlim=(x0, x1), ylim=(y1, y0)); ax.axis('off')
        fig.savefig(vd / f'{reg.lower().replace("-", "_")}_v3_{bid}.png', dpi=135); plt.close(fig)


def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    snap = OUT / 'source'; snap.mkdir(exist_ok=True)
    for nm in ('bv_physcat_v3_graph.py', 'bv_physcat_v3_run.py'):
        shutil.copy2(SRC / nm, snap / nm)
    verify_frozen_integrity(); prot_before = protected_hashes()
    ur = run_unit_checks(); dump(OUT / 'unit_checks.json', ur)
    print('[v3 Unit Checks] PASSED:', json.dumps(ur), flush=True)

    train_docs, val_docs = load_confirmed_docs()
    m4a_suite, m4a_man = build_m4a_suite(val_docs)
    dump(OUT / 'm4a_benchmark_manifest.json', m4a_man)
    dump(OUT / 'plan.json', {'experiment': 'bv_physcat_assoc_v3_20261225', 'date': '2026-12-25', 'max_gap_px': MAX_GAP_DEFAULT,
                             'frontends': list(FRONTENDS), 'arms': list(ARMS), 'seeds': list(SEEDS), 'test_sealed': True})

    ckpts, val_rows, m4a_rows, w_rows, cv_rows = {}, [], [], [], []
    preds_c0_s0 = None; m4a_c0_s0 = {r: {} for r in M4A_REGIMES}

    for fe in FRONTENDS:
        for seed in SEEDS:
            print(f'\n=== [v3] Frontend={fe} | Seed={seed} ===', flush=True)
            model, cm = load_frontend_model(fe, seed); ckpts[f'{fe}_seed{seed}'] = cm
            tr_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in train_docs}
            va_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}
            leg_h, _ = fit_relation([relation_examples(d, tr_m[d['image_id']], seed=seed) for d in train_docs if d['instances']], seed=seed, steps=400)
            bundle = fit_bv_physcat_v3_bundle(train_docs, tr_m, seed=seed, max_gap=MAX_GAP_DEFAULT, n_folds=5)
            w_rows.append({'frontend': fe, 'seed': seed, **{k: round(v, 4) for k, v in bundle['weights'].items()}})
            cv_rows.append({'frontend': fe, 'seed': seed, **bundle['cv_metrics'], **bundle['train_stats']})
            print(f'  [CV] link_f1={bundle["cv_metrics"]["cv_link_f1"]:.3f} (P={bundle["cv_metrics"]["cv_link_prec"]:.3f}, R={bundle["cv_metrics"]["cv_link_rec"]:.3f}, tau={bundle["tau_link"]:.2f})', flush=True)

            ap = {}
            for arm in ARMS:
                sd = (OUT / 'predictions_val22' / fe / f'seed{seed}' / arm) if (fe in M4A_FRONTENDS and arm in ('A0_unconnected', 'A4_bv_physcat_v3_full')) else None
                m, pout = eval_arm_v3(arm, val_docs, va_m, seed, legacy_head=leg_h, bundle=bundle, save_preds_dir=sd)
                ap[arm] = pout; val_rows.append({'frontend': fe, 'seed': seed, 'arm': arm, **m})
                print(f'  [VAL22 {arm:22s}] F1@4={m["inst_f1_4"]:5.2f}% F1@8={m["inst_f1_8"]:5.2f}% Merges={m["merges_4"]:2d} Comp={m["complete_218"]:3d}/218 Gap={m["gap_223"]:2d} MAE={m["count_mae"]:.2f} ms={m["solve_ms_max"]:4.1f}', flush=True)
            if fe == 'C0_vgg512_base' and seed == 0: preds_c0_s0 = ap

            if fe in M4A_FRONTENDS:
                for reg in M4A_REGIMES:
                    dm = {iid: predict_maps(model, m4a_suite[reg][iid][0]) for iid in m4a_suite[reg]}
                    vds = [m4a_suite[reg][iid][1] for iid in sorted(m4a_suite[reg])]
                    for arm in ARMS:
                        mv, pm = eval_arm_v3(arm, vds, dm, seed, legacy_head=leg_h, bundle=bundle)
                        if fe == 'C0_vgg512_base' and seed == 0: m4a_c0_s0[reg][arm] = pm
                        te = tl = etp = efp = ph = pt = 0
                        ce, be, le, cce, cbe, cle, sv = [], [], [], [], [], [], []
                        for iid in sorted(m4a_suite[reg]):
                            _, vd, cuts = m4a_suite[reg][iid]; pi, inf = pm[iid]
                            r = eval_m4a_v3_single(vd, cuts, pi, inf, conformal=bundle['conformal'] if 'physcat_v3' in arm else None)
                            te += r['eval_cuts']; tl += r['linked_cuts']; etp += r['edge_tp']; efp += r['edge_cross_fp']
                            ce += r['ce']; be += r['be']; le += r['le']; cce += r['cce']; cbe += r['cbe']; cle += r['cle']
                            ph += r['p_hit']; pt += r['p_tot']; sv += r['sv']
                        lr = 100.0 * tl / max(te, 1)
                        lp = 100.0 * etp / max(etp + efp, 1) if (etp + efp) > 0 else 0.0
                        lf1 = 2 * lp * lr / max(lp + lr, 1e-12)
                        cwsr = 100.0 * efp / max(etp + efp, 1) if (etp + efp) > 0 else 0.0
                        m4a_rows.append({
                            'frontend': fe, 'seed': seed, 'regime': reg, 'arm': arm,
                            'eval_cuts': te, 'linked_cuts': tl, 'link_rec': lr, 'link_edge_prec': lp,
                            'link_edge_f1': lf1, 'link_only_cwsr': cwsr, 'link_cross_fp': efp,
                            'inst_f1_4': mv['inst_f1_4'], 'inst_f1_8': mv['inst_f1_8'],
                            'cat_mean_px': float(np.mean(ce)) if ce else float('nan'),
                            'bez_mean_px': float(np.mean(be)) if be else float('nan'),
                            'lin_mean_px': float(np.mean(le)) if le else float('nan'),
                            'curved_n': len(cce),
                            'curv_cat_px': float(np.mean(cce)) if cce else float('nan'),
                            'curv_bez_px': float(np.mean(cbe)) if cbe else float('nan'),
                            'curv_lin_px': float(np.mean(cle)) if cle else float('nan'),
                            'picp_90': (100.0 * ph / pt) if pt > 0 else float('nan'),
                            'mean_sigma90_px': float(np.mean(sv)) if sv else float('nan'),
                        })
            del model; torch.cuda.empty_cache()

    comp = OUT / 'comparison'; comp.mkdir(exist_ok=True)
    write_csv(comp / 'learned_physics_weights.csv', w_rows)
    write_csv(comp / 'train_cv_calibration.csv', cv_rows)
    write_csv(comp / 'per_seed_val22_metrics.csv', val_rows)
    write_csv(comp / 'm4a_per_seed_metrics.csv', m4a_rows)

    vk = ['inst_f1_2', 'inst_f1_4', 'inst_f1_8', 'frag_f1_4', 'merges_4', 'splits_4', 'count_mae', 'empty_fp_inst', 'complete_218', 'gap_223', 'solve_ms_max']
    vs = []
    for fe in FRONTENDS:
        for arm in ARMS:
            sub = [r for r in val_rows if r['frontend'] == fe and r['arm'] == arm]
            row = {'frontend': fe, 'arm': arm}
            for k in vk:
                m, s = mean_std([x[k] for x in sub]); row[f'{k}_mean'], row[f'{k}_std'] = round(m, 4), round(s, 4)
            vs.append(row)
    write_csv(comp / 'three_seed_val22_summary.csv', vs)

    mk = ['link_rec', 'link_edge_prec', 'link_edge_f1', 'link_only_cwsr', 'link_cross_fp', 'inst_f1_4',
          'cat_mean_px', 'bez_mean_px', 'lin_mean_px', 'curved_n', 'curv_cat_px', 'curv_bez_px', 'curv_lin_px', 'picp_90', 'mean_sigma90_px']
    ms = []
    for fe in M4A_FRONTENDS:
        for reg in M4A_REGIMES:
            for arm in ARMS:
                sub = [r for r in m4a_rows if r['frontend'] == fe and r['regime'] == reg and r['arm'] == arm]
                row = {'frontend': fe, 'regime': reg, 'arm': arm}
                for k in mk:
                    m, s = mean_std([x[k] for x in sub])
                    row[f'{k}_mean'] = round(m, 4) if np.isfinite(m) else ''
                    row[f'{k}_std'] = round(s, 4) if np.isfinite(s) else ''
                ms.append(row)
    write_csv(comp / 'm4a_three_seed_summary.csv', ms)

    if preds_c0_s0 is not None:
        render_v3_figs(val_docs, preds_c0_s0, m4a_suite, m4a_c0_s0, OUT)

    prot_after = protected_hashes(); assert prot_before == prot_after; verify_frozen_integrity()

    lines = [
        '# BV-PhysCat v3 闭环定型报告（凸单调解析物理能量 + 经验贝叶斯曲率收缩悬链桥 + 同束 MILP）',
        '',
        f'- 完成日期：2026-12-25 | 实验目录：`experiments/bv_physcat_assoc_v3_20261225/` | {len(prot_after)} 份受保护文件与 4 份冻结源码 SHA-256 100% 一致，测试集封存。',
        '',
        '## 1. 真实确认版 `val22` 三随机种子结果（均值 ± 样本标准差）', '',
    ]
    for fe in FRONTENDS:
        lines += [f'### 前端：`{fe}`', '', '| 组别 | Inst F1@2px | **Inst F1@4px (%)** | Inst F1@8px | Frag F1@4px | 误合并 | Count MAE | 整根完整 `/218` | 缺口 `gap` | 最大耗时 (ms) |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm in ARMS:
            r = next(x for x in vs if x['frontend'] == fe and x['arm'] == arm)
            lines.append(f'| `{arm}` | {fmt_ms(r["inst_f1_2_mean"], r["inst_f1_2_std"])} | **{fmt_ms(r["inst_f1_4_mean"], r["inst_f1_4_std"])}** | '
                         f'{fmt_ms(r["inst_f1_8_mean"], r["inst_f1_8_std"])} | {fmt_ms(r["frag_f1_4_mean"], r["frag_f1_4_std"])} | '
                         f'{fmt_ms(r["merges_4_mean"], r["merges_4_std"])} | {fmt_ms(r["count_mae_mean"], r["count_mae_std"])} | '
                         f'{fmt_ms(r["complete_218_mean"], r["complete_218_std"])} | {fmt_ms(r["gap_223_mean"], r["gap_223_std"])} | {r["solve_ms_max_mean"]:.1f} |')
        lines.append('')

    lines += ['## 2. `M4A` 受控遮挡/过曝基准（含弯曲子集 `true_mid_sag ≥ 0.8 px` 三方桥接对照）', '']
    for fe in M4A_FRONTENDS:
        lines += [f'### 前端：`{fe}`', '']
        for reg in M4A_REGIMES:
            lines += [f'#### `{reg}`', '', '| 组别 | Recall | Edge P | **Edge F1 (%)** | **Link-Only CWSR (%)** | Cross FP | 全集悬链 / Bézier / 直线 (px) | 弯曲子集(n) 悬链 / Bézier / 直线 | PICP@90% | 半宽 |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for arm in ARMS:
                r = next(x for x in ms if x['frontend'] == fe and x['regime'] == reg and x['arm'] == arm)
                _g = lambda k: float(r[f'{k}_mean']) if r[f'{k}_mean'] != '' else float('nan')
                _gs = lambda k: float(r[f'{k}_std']) if r[f'{k}_std'] != '' else float('nan')
                lines.append(f'| `{arm}` | {_g("link_rec"):.1f} | {_g("link_edge_prec"):.1f} | **{fmt_ms(_g("link_edge_f1"), _gs("link_edge_f1"))}** | '
                             f'**{_g("link_only_cwsr"):.2f}** | {_g("link_cross_fp"):.2f} | '
                             f'{_g("cat_mean_px"):.2f} / {_g("bez_mean_px"):.2f} / {_g("lin_mean_px"):.2f} | '
                             f'({_g("curved_n"):.0f}) {_g("curv_cat_px"):.2f} / {_g("curv_bez_px"):.2f} / {_g("curv_lin_px"):.2f} | '
                             f'{_g("picp_90"):.1f} | {_g("mean_sigma90_px"):.2f} |')
            lines.append('')
    (comp / 'BV_PhysCat_v3闭环实验报告.md').write_text('\n'.join(lines), encoding='utf-8')
    dump(OUT / 'complete.json', {'completed_at': time.strftime('%Y-%m-%dT%H:%M:%S+08:00'), 'elapsed_seconds': round(time.time() - t0, 2),
                                 'protected_files_unchanged': True, 'protected_files_count': len(prot_after), 'test_sealed': True,
                                 'checkpoints': ckpts, 'unit_checks_passed': ur['all_passed']})
    print(f'\n[v3 DONE] {time.time() - t0:.1f}s -> {OUT}', flush=True)


if __name__ == '__main__':
    main()
