"""End-to-end 3-seed evaluation of BV-PhysCat v2:
- Decoupled pure-geometry + PhysCat physics identity scorer (21 dims)
- Joint 3-DOF Projective Catenary Least-Squares Bridge (3-way M4A bridge ablation:
  Joint Catenary vs Endpoint-Tangent Cubic Bezier vs Straight Line)
- Exact Link-Only Cross-Wire Switching Rate (link_only_cwsr) alongside wrong_wire_merges.

Strictly read-only on v1, all historical experiments, frozen sources, and original labels.
Test set is NEVER read. Outputs exclusively to: experiments/bv_physcat_assoc_v2_20261225/
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import csv
import json
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List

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

from b0_freeze import set_seed
from bv_physcat_run import (
    FRONTENDS,
    M4A_FRONTENDS,
    M4A_REGIMES,
    SEEDS,
    build_m4a_suite,
    docs_to_truth,
    flatten_paths,
    fmt_ms,
    load_confirmed_docs,
    load_frontend_model,
    mean_std,
    write_csv,
)
from bv_physcat_v2_graph import (
    MAX_GAP_DEFAULT,
    _assign_paths_to_gt,
    compute_physcat_bridge_v2,
    fit_bv_physcat_v2_bundle,
    fit_endpoint_geometry,
    predict_epistemic_sigma90,
    run_unit_checks,
    solve_bv_physcat_v2,
)
from detection_metrics import aggregate, score_image
from local_data import sample_line
from local_focus import inspect_image, summarize
from local_graph import connect_paths, length, trace_maps
from local_model import predict_maps
from local_relation import fit_relation, relation_examples
from local_run import dump
from trace_v2_verify import evaluate_integrity_single, gt_fragments, verify_frozen_integrity
from train import protected_hashes

EX = ROOT / 'experiments'
OUT = EX / 'bv_physcat_assoc_v2_20261225'
ARMS = ('A0_unconnected', 'A1_geom_legacy', 'A2_mlp_legacy', 'A3_physcat_v2_pairwise', 'A4_bv_physcat_v2_full')


def eval_arm_v2(arm, docs, maps_by_id, seed, legacy_head=None, bundle=None, save_preds_dir=None):
    det_rows, pix_rows, int_imgs, int_frags, int_eps, solve_ms = [], [], [], [], [], []
    empty_arc = 0.0
    preds_out = {}

    for doc in docs:
        img_id = doc['image_id']
        maps = maps_by_id[img_id]
        base_paths, trace_info = trace_maps(maps, threshold=0.35, min_length=12.0)

        t0 = time.perf_counter()
        if arm == 'A0_unconnected':
            pred_inst = [[np.asarray(p, dtype=np.float64)] for p in base_paths]
            info = {'candidate_edges': 0, 'selected_edges': 0, 'visible_bridges': 0, 'identity_only_links': 0,
                    'milp_conflicts': 0, 'milp_coop_pairs': 0, 'hidden_bridges': [], 'links': [], 'base_paths': base_paths}
        elif arm == 'A1_geom_legacy':
            pred_inst, ginfo = connect_paths(base_paths, maps, relation=None, threshold=0.5)
            info = {**ginfo, 'visible_bridges': ginfo['selected_edges'] - ginfo['identity_only_links'],
                    'milp_conflicts': 0, 'milp_coop_pairs': 0, 'hidden_bridges': [], 'base_paths': base_paths}
        elif arm == 'A2_mlp_legacy':
            pred_inst, ginfo = connect_paths(base_paths, maps, relation=legacy_head, threshold=0.5)
            info = {**ginfo, 'visible_bridges': ginfo['selected_edges'] - ginfo['identity_only_links'],
                    'milp_conflicts': 0, 'milp_coop_pairs': 0, 'hidden_bridges': [], 'base_paths': base_paths}
        elif arm == 'A3_physcat_v2_pairwise':
            pred_inst, info = solve_bv_physcat_v2(base_paths, maps, bundle, use_bundle_milp=False)
            info['base_paths'] = base_paths
        elif arm == 'A4_bv_physcat_v2_full':
            pred_inst, info = solve_bv_physcat_v2(base_paths, maps, bundle, use_bundle_milp=True)
            info['base_paths'] = base_paths
        else:
            raise ValueError(arm)
        solve_ms.append((time.perf_counter() - t0) * 1000.0)

        preds_out[img_id] = (pred_inst, info)
        drow = score_image(pred_inst, docs_to_truth(doc), width=doc['width'], height=doc['height'])
        drow['image_id'] = img_id
        det_rows.append(drow)

        flat = flatten_paths(pred_inst)
        prow = inspect_image(doc, maps, flat)
        prow['trace'] = trace_info
        pix_rows.append(prow)

        if not doc['instances']:
            empty_arc += sum(length(p) for p in flat)
        elif '032001' not in img_id:
            im_r, fr_r, ep_r = evaluate_integrity_single(doc, flat, seed)
            int_imgs.append(im_r); int_frags.extend(fr_r); int_eps.extend(ep_r)

        if save_preds_dir is not None:
            info_ser = {k: v for k, v in info.items() if k != 'base_paths'}
            dump(save_preds_dir / f'{img_id}.json', {
                'instances': [[p.tolist() for p in ins] for ins in pred_inst],
                'info': info_ser,
            })

    det_agg = aggregate(det_rows)
    pix_agg = summarize(pix_rows)
    e = np.asarray(int_eps, dtype=np.float64) if int_eps else np.array([np.nan])
    metrics = {
        'inst_f1_2': 100.0 * det_agg['detection']['2']['instance']['f1'],
        'inst_f1_4': 100.0 * det_agg['detection']['4']['instance']['f1'],
        'inst_p_4': 100.0 * det_agg['detection']['4']['instance']['precision'],
        'inst_r_4': 100.0 * det_agg['detection']['4']['instance']['recall'],
        'inst_f1_8': 100.0 * det_agg['detection']['8']['instance']['f1'],
        'frag_f1_4': 100.0 * det_agg['detection']['4']['fragment']['f1'],
        'merges_4': det_agg['association_at4px']['pred_instances_covering_multiple_gt_instances'],
        'splits_4': det_agg['association_at4px']['gt_instances_split_across_multiple_pred_instances'],
        'count_mae': det_agg['image_mean_absolute_instance_count_error'],
        'empty_fp_inst': det_agg['empty_image_false_positive_instances'],
        'pix_f1_2': 100.0 * pix_agg['f1_2'],
        'pix_f1_4': 100.0 * pix_agg['f1_4'],
        'short_recall4': 100.0 * pix_agg['short_recall4'],
        'empty_arc_px': float(empty_arc),
        'complete_218': sum(r['complete'] for r in int_imgs),
        'whole_223': sum(r['best'] >= 0.9 for r in int_frags),
        'multi_223': sum(r['multi'] >= 2 for r in int_frags),
        'gap_223': sum(r['gap'] >= 8 for r in int_frags),
        'ep_hit_446': int(np.sum(e <= 4.0)) if int_eps else 0,
        'ep_med_px': float(np.median(e)) if int_eps else float('nan'),
        'ep_p90_px': float(np.percentile(e, 90)) if int_eps else float('nan'),
        'links_total': sum(preds_out[k][1].get('selected_edges', 0) for k in preds_out),
        'vis_bridges': sum(preds_out[k][1].get('visible_bridges', 0) for k in preds_out),
        'hidden_links': sum(preds_out[k][1].get('identity_only_links', 0) for k in preds_out),
        'milp_conflicts': sum(preds_out[k][1].get('milp_conflicts', 0) for k in preds_out),
        'solve_ms_mean': float(np.mean(solve_ms)),
        'solve_ms_max': float(np.max(solve_ms)),
    }
    return metrics, preds_out


def eval_m4a_v2_single(doc_vis, cuts, pred_inst, info, conformal=None):
    """Exact cut-link metrics + LINK-ONLY cross-wire switching rate + 3-way hidden-span bridge comparison."""
    base_paths = info.get('base_paths', [])
    # Exact per-selected-edge cross-wire switch count (strictly 0 for A0!)
    edge_tp = edge_cross_fp = 0
    if base_paths and info.get('links'):
        base_assigns = _assign_paths_to_gt(base_paths, doc_vis, tol=4.0)
        for lnk in info['links']:
            ia, ib = lnk['a'] // 2, lnk['b'] // 2
            ga, gb = base_assigns[ia][0], base_assigns[ib][0]
            if ga >= 0 and gb >= 0:
                if ga == gb:
                    edge_tp += 1
                else:
                    edge_cross_fp += 1

    if not pred_inst:
        return dict(eval_cuts=0, linked_cuts=0, wrong_wire_merges=0, edge_tp=edge_tp, edge_cross_fp=edge_cross_fp,
                    cat_errs=[], bez_errs=[], lin_errs=[], cat_mids=[], bez_mids=[], lin_mids=[],
                    picp_hits=0, picp_total=0, sigma_vals=[])

    gt_frags = gt_fragments(doc_vis)
    gt_pts = np.concatenate([g for _, _, g in gt_frags], axis=0) if gt_frags else np.empty((0, 2))
    gt_inst_id = np.repeat([i for i, _, _ in gt_frags], [len(g) for _, _, g in gt_frags]) if gt_frags else np.empty(0, dtype=int)
    gt_tree = cKDTree(gt_pts) if len(gt_pts) else None

    flat_polys, poly_inst, poly_trees = [], [], []
    for iid, inst in enumerate(pred_inst):
        for p in inst:
            s, _ = sample_line(p, spacing=1.0)
            flat_polys.append(s); poly_inst.append(iid); poly_trees.append(cKDTree(s))

    inst_gt_votes: Dict[int, set] = {}
    if gt_tree is not None:
        for iid, s in zip(poly_inst, flat_polys):
            d, nn_i = gt_tree.query(s)
            ok = d <= 4.0
            if ok.sum() >= 10:
                for g_i in np.unique(gt_inst_id[nn_i[ok]]):
                    if int((gt_inst_id[nn_i[ok]] == g_i).sum()) >= 10:
                        inst_gt_votes.setdefault(iid, set()).add(int(g_i))
    wrong_wire_merges = sum(1 for gs in inst_gt_votes.values() if len(gs) >= 2)

    def _match_stub(stub_pts):
        stub = np.asarray(stub_pts, dtype=np.float64)
        best_k, best_cov = -1, 0.0
        for k, tr in enumerate(poly_trees):
            cov = float(np.mean(tr.query(stub)[0] <= 4.0))
            if cov > best_cov:
                best_cov, best_k = cov, k
        return best_k if best_cov >= 0.40 else -1

    eval_cuts = linked_cuts = picp_hits = picp_total = 0
    cat_errs, bez_errs, lin_errs, cat_mids, bez_mids, lin_mids, sigma_vals = [], [], [], [], [], [], []
    u = np.linspace(0.0, 1.0, 33)

    for cut in cuts:
        kl = _match_stub(cut['left_stub'])
        kr = _match_stub(cut['right_stub'])
        if kl < 0 or kr < 0:
            continue
        eval_cuts += 1
        if poly_inst[kl] != poly_inst[kr]:
            continue
        linked_cuts += 1
        hid = np.asarray(cut['hidden_gt'], dtype=np.float64)
        if len(hid) < 4:
            continue
        mid_gt = hid[len(hid) // 2]
        pl, pr = flat_polys[kl], flat_polys[kr]
        le, re = np.asarray(cut['left_end'], dtype=np.float64), np.asarray(cut['right_end'], dtype=np.float64)

        if kl == kr:
            # Already visibly merged polyline: measure directly vs straight line between cut ends
            d_c = cKDTree(pl).query(hid)[0]
            lin_pts = (1.0 - u)[:, None] * le[None] + u[:, None] * re[None]
            d_l = cKDTree(lin_pts).query(hid)[0]
            cat_errs.append(float(np.mean(d_c))); bez_errs.append(float(np.mean(d_c))); lin_errs.append(float(np.mean(d_l)))
            cat_mids.append(float(cKDTree(pl).query(mid_gt)[0])); bez_mids.append(float(cKDTree(pl).query(mid_gt)[0]))
            lin_mids.append(float(cKDTree(lin_pts).query(mid_gt)[0]))
        else:
            sl = 0 if np.linalg.norm(pl[0] - le) <= np.linalg.norm(pl[-1] - le) else 1
            sr = 0 if np.linalg.norm(pr[0] - re) <= np.linalg.norm(pr[-1] - re) else 1
            da = fit_endpoint_geometry(pl, side=sl)
            db = fit_endpoint_geometry(pr, side=sr)
            br = compute_physcat_bridge_v2(da, db, n_samples=33)
            lin_pts = (1.0 - u)[:, None] * da['pos'][None] + u[:, None] * db['pos'][None]

            cat_errs.append(float(np.mean(cKDTree(br['cat_pts']).query(hid)[0])))
            bez_errs.append(float(np.mean(cKDTree(br['bezier_pts']).query(hid)[0])))
            lin_errs.append(float(np.mean(cKDTree(lin_pts).query(hid)[0])))
            cat_mids.append(float(cKDTree(br['cat_pts']).query(mid_gt)[0]))
            bez_mids.append(float(cKDTree(br['bezier_pts']).query(mid_gt)[0]))
            lin_mids.append(float(cKDTree(lin_pts).query(mid_gt)[0]))

            if conformal is not None:
                sig = predict_epistemic_sigma90(br, conformal, n_samples=33)
                dc, nn_u = cKDTree(br['cat_pts']).query(hid)
                picp_hits += int(np.sum(dc <= sig[nn_u]))
                picp_total += len(hid)
                sigma_vals.append(float(np.mean(sig)))

    return dict(eval_cuts=eval_cuts, linked_cuts=linked_cuts, wrong_wire_merges=wrong_wire_merges,
                edge_tp=edge_tp, edge_cross_fp=edge_cross_fp,
                cat_errs=cat_errs, bez_errs=bez_errs, lin_errs=lin_errs,
                cat_mids=cat_mids, bez_mids=bez_mids, lin_mids=lin_mids,
                picp_hits=picp_hits, picp_total=picp_total, sigma_vals=sigma_vals)


def _draw_insts(ax, pred_inst, hidden_bridges, palette, draw_band=False):
    for j, inst in enumerate(pred_inst):
        col = palette[j % len(palette)]
        for p in inst:
            arr = np.asarray(p)
            ax.plot(*arr.T, color=col, lw=1.7, path_effects=[pe.withStroke(linewidth=2.7, foreground='#0b111c99')])
            ax.scatter(*arr[[0, -1]].T, s=16, c=col, edgecolors='#0b111c', linewidths=0.6, zorder=4)
    if draw_band and hidden_bridges:
        for hb in hidden_bridges:
            pts = np.asarray(hb['bridge_xy'], dtype=np.float64)
            sig = np.asarray(hb['sigma90_px'], dtype=np.float64)
            diff = np.gradient(pts, axis=0)
            tang = diff / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-6)
            norm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
            poly = np.concatenate([pts + norm * sig[:, None], (pts - norm * sig[:, None])[::-1]], axis=0)
            ax.fill(poly[:, 0], poly[:, 1], color='#00f5d4', alpha=0.28, edgecolor='none', zorder=3)
            ax.plot(*pts.T, color='#00f5d4', lw=1.5, linestyle='--', zorder=5)


def render_v2_figures(val_docs, preds_c0_s0, m4a_suite, m4a_preds_c0_s0, out_dir: Path):
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    palette = ['#00d2ff', '#ff4d6d', '#9b5de5', '#00f5a0', '#ff9f1c', '#fee440', '#4cc9f0', '#f15bb5']
    vdir = out_dir / 'visual_compare'
    vdir.mkdir(parents=True, exist_ok=True)

    for fname, title, key, (x0, y0, x1, y1) in [
        ('real_1854_v2_seed0', '真实密集图 1854（C0 Seed 0 · BV-PhysCat v2）', '1854', (120, 40, 740, 560)),
        ('real_063014_v2_seed0', '真实建筑遮挡图 063014（C0 Seed 0 · BV-PhysCat v2）', '063014', (0, 220, 460, 640)),
        ('real_183215_v2_seed0', '真实紧贴双股束 183215（C0 Seed 0 · BV-PhysCat v2）', '183215', (250, 0, 750, 420)),
    ]:
        doc = next(d for d in val_docs if key in d['image_id'])
        rgb = np.asarray(Image.open(doc['image_path']).convert('RGB'))
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), facecolor='#101826')
        fig.subplots_adjust(0.012, 0.04, 0.988, 0.84, 0.025, 0)
        fig.text(0.015, 0.92, title + '  |  解耦纯几何/物理关联 + 联合 3-DOF 悬链桥', fontproperties=font, color='white', fontsize=13)
        for ax, (pt, insts, hbs, band) in zip(axes, [
            ('人工真值 GT', docs_to_truth(doc), None, False),
            ('A0 无连接', preds_c0_s0['A0_unconnected'][doc['image_id']][0], None, False),
            ('A1 历史几何', preds_c0_s0['A1_geom_legacy'][doc['image_id']][0], None, False),
            ('A4 BV-PhysCat v2', preds_c0_s0['A4_bv_physcat_v2_full'][doc['image_id']][0],
             preds_c0_s0['A4_bv_physcat_v2_full'][doc['image_id']][1]['hidden_bridges'], True),
        ]):
            ax.imshow(rgb); _draw_insts(ax, insts, hbs, palette, draw_band=band)
            ax.set_title(f'{pt} (n={len(insts)})', fontproperties=font, color='#dbeafe', fontsize=10.5)
            ax.set(xlim=(x0, x1), ylim=(y1, y0)); ax.axis('off')
        fig.savefig(vdir / f'{fname}.png', dpi=135); plt.close(fig)

    for reg in M4A_REGIMES:
        best_id = max(m4a_suite[reg].keys(), key=lambda k: len(m4a_suite[reg][k][2]))
        rgb_deg, vis_doc, cuts = m4a_suite[reg][best_id]
        all_h = np.concatenate([np.asarray(c['hidden_gt']) for c in cuts], axis=0)
        cx, cy = float(all_h[:, 0].mean()), float(all_h[:, 1].mean())
        x0, x1 = max(0, cx - 180), min(rgb_deg.shape[1], cx + 180)
        y0, y1 = max(0, cy - 150), min(rgb_deg.shape[0], cy + 150)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), facecolor='#101826')
        fig.subplots_adjust(0.012, 0.04, 0.988, 0.84, 0.025, 0)
        fig.text(0.015, 0.92, f'{reg} v2：{best_id}（{len(cuts)} 处截断，联合悬链桥 + 90% 不确定带）', fontproperties=font, color='white', fontsize=13)
        axes[0].imshow(rgb_deg)
        for j, ins in enumerate(docs_to_truth(vis_doc)):
            for p in ins:
                axes[0].plot(*p.T, color=palette[j % len(palette)], lw=1.6)
        for c in cuts:
            axes[0].plot(*np.asarray(c['hidden_gt']).T, color='#ffdc32', lw=2.0, linestyle=':')
        axes[0].set_title('退化图 + 遮挡前真值(黄)', fontproperties=font, color='#dbeafe', fontsize=10.5)
        axes[0].set(xlim=(x0, x1), ylim=(y1, y0)); axes[0].axis('off')
        for ax, arm, label, band in [
            (axes[1], 'A0_unconnected', 'A0 无连接', False),
            (axes[2], 'A1_geom_legacy', 'A1 历史几何', False),
            (axes[3], 'A4_bv_physcat_v2_full', 'A4 BV-PhysCat v2', True),
        ]:
            insts, info = m4a_preds_c0_s0[reg][arm][best_id]
            ax.imshow(rgb_deg); _draw_insts(ax, insts, info['hidden_bridges'], palette, draw_band=band)
            ax.set_title(f'{label} (links={info["selected_edges"]})', fontproperties=font, color='#dbeafe', fontsize=10.5)
            ax.set(xlim=(x0, x1), ylim=(y1, y0)); ax.axis('off')
        fig.savefig(vdir / f'{reg.lower().replace("-", "_")}_v2_{best_id}.png', dpi=135); plt.close(fig)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    snap = OUT / 'source'; snap.mkdir(exist_ok=True)
    for nm in ('bv_physcat_v2_graph.py', 'bv_physcat_v2_run.py'):
        shutil.copy2(SRC / nm, snap / nm)

    verify_frozen_integrity()
    prot_before = protected_hashes()
    unit_res = run_unit_checks()
    dump(OUT / 'unit_checks.json', unit_res)
    print('[v2 Unit Checks] PASSED:', json.dumps(unit_res), flush=True)

    train_docs, val_docs = load_confirmed_docs()
    m4a_suite, m4a_manifest = build_m4a_suite(val_docs)
    dump(OUT / 'm4a_benchmark_manifest.json', m4a_manifest)
    dump(OUT / 'plan.json', {'experiment': 'bv_physcat_assoc_v2_20261225', 'date': '2026-12-25', 'max_gap_px': MAX_GAP_DEFAULT,
                             'frontends': list(FRONTENDS), 'arms': list(ARMS), 'seeds': list(SEEDS), 'test_sealed': True})

    ckpt_reg, val_rows, m4a_rows, cv_rows = {}, [], [], []
    preds_c0_s0 = None
    m4a_c0_s0 = {r: {} for r in M4A_REGIMES}

    for fe in FRONTENDS:
        for seed in SEEDS:
            print(f'\n=== [v2] Frontend={fe} | Seed={seed} ===', flush=True)
            model, ckpt_meta = load_frontend_model(fe, seed)
            ckpt_reg[f'{fe}_seed{seed}'] = ckpt_meta
            tr_maps = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in train_docs}
            va_maps = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}

            leg_head, _ = fit_relation([relation_examples(d, tr_maps[d['image_id']], seed=seed) for d in train_docs if d['instances']], seed=seed, steps=400)
            bundle = fit_bv_physcat_v2_bundle(train_docs, tr_maps, seed=seed, max_gap=MAX_GAP_DEFAULT, n_folds=5, device='cpu')
            cv_rows.append({'frontend': fe, 'seed': seed, **bundle['cv_metrics'], **bundle['train_stats'],
                            'conformal_n': bundle['conformal']['n_records'], 'q_short': bundle['conformal']['q_short'],
                            'q_med': bundle['conformal']['q_med'], 'q_long': bundle['conformal']['q_long']})
            print(f'  [CV] link_f1={bundle["cv_metrics"]["cv_link_f1"]:.3f} (P={bundle["cv_metrics"]["cv_link_prec"]:.3f}, '
                  f'R={bundle["cv_metrics"]["cv_link_rec"]:.3f}, tau={bundle["tau_link"]:.2f}, vis_f1={bundle["cv_metrics"]["cv_vis_f1"]:.3f})', flush=True)

            arm_preds = {}
            for arm in ARMS:
                sdir = (OUT / 'predictions_val22' / fe / f'seed{seed}' / arm) if (fe in M4A_FRONTENDS and arm in ('A0_unconnected', 'A4_bv_physcat_v2_full')) else None
                m, pout = eval_arm_v2(arm, val_docs, va_maps, seed, legacy_head=leg_head, bundle=bundle, save_preds_dir=sdir)
                arm_preds[arm] = pout
                val_rows.append({'frontend': fe, 'seed': seed, 'arm': arm, **m})
                print(f'  [VAL22 {arm:24s}] F1@4={m["inst_f1_4"]:5.2f}% F1@8={m["inst_f1_8"]:5.2f}% Merges={m["merges_4"]:2d} '
                      f'Splits={m["splits_4"]:2d} Comp={m["complete_218"]:3d}/218 Gap={m["gap_223"]:2d} MAE={m["count_mae"]:.2f} ms={m["solve_ms_max"]:4.1f}', flush=True)
            if fe == 'C0_vgg512_base' and seed == 0:
                preds_c0_s0 = arm_preds

            if fe in M4A_FRONTENDS:
                for reg in M4A_REGIMES:
                    deg_maps = {img_id: predict_maps(model, m4a_suite[reg][img_id][0]) for img_id in m4a_suite[reg]}
                    vis_docs = [m4a_suite[reg][img_id][1] for img_id in sorted(m4a_suite[reg])]
                    for arm in ARMS:
                        mv, pout_m = eval_arm_v2(arm, vis_docs, deg_maps, seed, legacy_head=leg_head, bundle=bundle)
                        if fe == 'C0_vgg512_base' and seed == 0:
                            m4a_c0_s0[reg][arm] = pout_m
                        tot_ev = tot_lk = tot_wm = tot_etp = tot_ecfp = p_hit = p_tot = 0
                        ce, be, le, cm_l, bm_l, lm_l, sv = [], [], [], [], [], [], []
                        for img_id in sorted(m4a_suite[reg]):
                            _, vd, cuts = m4a_suite[reg][img_id]
                            pi, inf = pout_m[img_id]
                            r = eval_m4a_v2_single(vd, cuts, pi, inf, conformal=bundle['conformal'] if 'physcat_v2' in arm else None)
                            tot_ev += r['eval_cuts']; tot_lk += r['linked_cuts']; tot_wm += r['wrong_wire_merges']
                            tot_etp += r['edge_tp']; tot_ecfp += r['edge_cross_fp']
                            ce += r['cat_errs']; be += r['bez_errs']; le += r['lin_errs']
                            cm_l += r['cat_mids']; bm_l += r['bez_mids']; lm_l += r['lin_mids']
                            p_hit += r['picp_hits']; p_tot += r['picp_total']; sv += r['sigma_vals']
                        l_rec = 100.0 * tot_lk / max(tot_ev, 1)
                        # True link precision using exact edge-level switches (strictly 100% if no cross-wire links)
                        l_prec = 100.0 * tot_etp / max(tot_etp + tot_ecfp, 1) if (tot_etp + tot_ecfp) > 0 else 0.0
                        l_f1 = 2 * l_prec * l_rec / max(l_prec + l_rec, 1e-12)
                        link_cwsr = 100.0 * tot_ecfp / max(tot_etp + tot_ecfp, 1) if (tot_etp + tot_ecfp) > 0 else 0.0
                        m4a_rows.append({
                            'frontend': fe, 'seed': seed, 'regime': reg, 'arm': arm,
                            'eval_cuts': tot_ev, 'linked_cuts': tot_lk, 'link_rec': l_rec,
                            'link_edge_tp': tot_etp, 'link_cross_fp': tot_ecfp, 'link_edge_prec': l_prec,
                            'link_edge_f1': l_f1, 'link_only_cwsr': link_cwsr, 'wrong_wire_merges': tot_wm,
                            'inst_f1_4': mv['inst_f1_4'], 'inst_f1_8': mv['inst_f1_8'],
                            'cat_mean_px': float(np.mean(ce)) if ce else float('nan'),
                            'bez_mean_px': float(np.mean(be)) if be else float('nan'),
                            'lin_mean_px': float(np.mean(le)) if le else float('nan'),
                            'cat_mid_sag_px': float(np.mean(cm_l)) if cm_l else float('nan'),
                            'bez_mid_sag_px': float(np.mean(bm_l)) if bm_l else float('nan'),
                            'lin_mid_sag_px': float(np.mean(lm_l)) if lm_l else float('nan'),
                            'picp_90': (100.0 * p_hit / p_tot) if p_tot > 0 else float('nan'),
                            'mean_sigma90_px': float(np.mean(sv)) if sv else float('nan'),
                        })
            del model; torch.cuda.empty_cache()

    comp = OUT / 'comparison'; comp.mkdir(exist_ok=True)
    write_csv(comp / 'train_cv_calibration.csv', cv_rows)
    write_csv(comp / 'per_seed_val22_metrics.csv', val_rows)
    write_csv(comp / 'm4a_per_seed_metrics.csv', m4a_rows)

    v_keys = ['inst_f1_2', 'inst_f1_4', 'inst_f1_8', 'frag_f1_4', 'merges_4', 'splits_4', 'count_mae',
              'empty_fp_inst', 'complete_218', 'whole_223', 'multi_223', 'gap_223', 'ep_hit_446',
              'ep_med_px', 'ep_p90_px', 'links_total', 'vis_bridges', 'hidden_links', 'milp_conflicts', 'solve_ms_max']
    v_sum = []
    for fe in FRONTENDS:
        for arm in ARMS:
            sub = [r for r in val_rows if r['frontend'] == fe and r['arm'] == arm]
            row = {'frontend': fe, 'arm': arm}
            for k in v_keys:
                m, s = mean_std([x[k] for x in sub])
                row[f'{k}_mean'], row[f'{k}_std'] = round(m, 4), round(s, 4)
            v_sum.append(row)
    write_csv(comp / 'three_seed_val22_summary.csv', v_sum)

    m_keys = ['eval_cuts', 'linked_cuts', 'link_rec', 'link_edge_tp', 'link_cross_fp', 'link_edge_prec',
              'link_edge_f1', 'link_only_cwsr', 'wrong_wire_merges', 'inst_f1_4', 'inst_f1_8',
              'cat_mean_px', 'bez_mean_px', 'lin_mean_px', 'cat_mid_sag_px', 'bez_mid_sag_px', 'lin_mid_sag_px',
              'picp_90', 'mean_sigma90_px']
    m_sum = []
    for fe in M4A_FRONTENDS:
        for reg in M4A_REGIMES:
            for arm in ARMS:
                sub = [r for r in m4a_rows if r['frontend'] == fe and r['regime'] == reg and r['arm'] == arm]
                row = {'frontend': fe, 'regime': reg, 'arm': arm}
                for k in m_keys:
                    m, s = mean_std([x[k] for x in sub])
                    row[f'{k}_mean'] = round(m, 4) if np.isfinite(m) else ''
                    row[f'{k}_std'] = round(s, 4) if np.isfinite(s) else ''
                m_sum.append(row)
    write_csv(comp / 'm4a_three_seed_summary.csv', m_sum)

    if preds_c0_s0 is not None:
        render_v2_figures(val_docs, preds_c0_s0, m4a_suite, m4a_c0_s0, OUT)

    prot_after = protected_hashes()
    assert prot_before == prot_after
    verify_frozen_integrity()

    lines = [
        '# BV-PhysCat v2 闭环验证报告（解耦纯几何/物理打分 + 联合 3-DOF 悬链桥 + 纯新增边串号率）',
        '',
        f'- 完成日期：2026-12-25 | 实验目录：`experiments/bv_physcat_assoc_v2_20261225/` | 受保护文件 {len(prot_after)} 份与 4 份冻结源码 SHA-256 100% 一致，测试集封存。',
        '',
        '## 1. 真实确认版 `val22` 三随机种子配对结果（均值 ± 样本标准差）',
        '',
    ]
    for fe in FRONTENDS:
        lines += [f'### 前端：`{fe}`', '',
                  '| 组别 | Inst F1@2px | **Inst F1@4px (%)** | Inst F1@8px | Frag F1@4px | 误合并 | 误拆分 | Count MAE | 整根完整 `/218` | 缺口 `gap` | 空图假实例 | 最大耗时 (ms) |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm in ARMS:
            r = next(x for x in v_sum if x['frontend'] == fe and x['arm'] == arm)
            lines.append(f'| `{arm}` | {fmt_ms(r["inst_f1_2_mean"], r["inst_f1_2_std"])} | **{fmt_ms(r["inst_f1_4_mean"], r["inst_f1_4_std"])}** | '
                         f'{fmt_ms(r["inst_f1_8_mean"], r["inst_f1_8_std"])} | {fmt_ms(r["frag_f1_4_mean"], r["frag_f1_4_std"])} | '
                         f'{fmt_ms(r["merges_4_mean"], r["merges_4_std"])} | {fmt_ms(r["splits_4_mean"], r["splits_4_std"])} | '
                         f'{fmt_ms(r["count_mae_mean"], r["count_mae_std"])} | {fmt_ms(r["complete_218_mean"], r["complete_218_std"])} | '
                         f'{fmt_ms(r["gap_223_mean"], r["gap_223_std"])} | {fmt_ms(r["empty_fp_inst_mean"], r["empty_fp_inst_std"])} | {r["solve_ms_max_mean"]:.1f} |')
        lines.append('')

    lines += ['## 2. `M4A` 受控遮挡/过曝基准（`Link-Only CWSR` + 三方桥接误差对照）', '']
    for fe in M4A_FRONTENDS:
        lines += [f'### 前端：`{fe}`', '']
        for reg in M4A_REGIMES:
            lines += [f'#### `{reg}`', '',
                      '| 组别 | Cut Recall (%) | Edge P (%) | **Edge F1 (%)** | **Link-Only CWSR (%)** | Cross FP | 悬链桥 (px) | Bézier桥 (px) | 直线桥 (px) | 悬链中点 | Bézier中点 | 直线中点 | PICP@90% | 半宽 (px) |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for arm in ARMS:
                r = next(x for x in m_sum if x['frontend'] == fe and x['regime'] == reg and x['arm'] == arm)
                _g = lambda k: float(r[f'{k}_mean']) if r[f'{k}_mean'] != '' else float('nan')
                _gs = lambda k: float(r[f'{k}_std']) if r[f'{k}_std'] != '' else float('nan')
                lines.append(f'| `{arm}` | {_g("link_rec"):.1f} | {_g("link_edge_prec"):.1f} | **{fmt_ms(_g("link_edge_f1"), _gs("link_edge_f1"))}** | '
                             f'**{_g("link_only_cwsr"):.2f}** | {_g("link_cross_fp"):.2f} | {_g("cat_mean_px"):.2f} | {_g("bez_mean_px"):.2f} | {_g("lin_mean_px"):.2f} | '
                             f'{_g("cat_mid_sag_px"):.2f} | {_g("bez_mid_sag_px"):.2f} | {_g("lin_mid_sag_px"):.2f} | {_g("picp_90"):.1f} | {_g("mean_sigma90_px"):.2f} |')
            lines.append('')
    (comp / 'BV_PhysCat_v2闭环实验报告.md').write_text('\n'.join(lines), encoding='utf-8')
    dump(OUT / 'complete.json', {'completed_at': time.strftime('%Y-%m-%dT%H:%M:%S+08:00'), 'elapsed_seconds': round(time.time() - t0, 2),
                                 'protected_files_unchanged': True, 'protected_files_count': len(prot_after), 'test_sealed': True,
                                 'checkpoints': ckpt_reg, 'unit_checks_passed': unit_res['all_passed']})
    print(f'\n[v2 DONE] {time.time() - t0:.1f}s -> {OUT}', flush=True)


if __name__ == '__main__':
    main()
