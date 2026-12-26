"""Ready-to-run evaluator for the independent 15-viewpoint cross-scene validation set (ext_val15).

Supports dual tolerance evaluation:
  1) native_4px:     fixed 4.0 px in original image coordinates
  2) equiv_864_4px:  4.0 * (max(W, H) / 864.0) px (resolution-normalized tolerance)

Also reports: strict instance F1, fragment F1, CWSR (when >= 2 GT instances matched),
unattributed edge ratio, and negative-object false positive counts/arc lengths.

Run `--self-test` to verify metric math on synthetic fixtures before real annotations arrive.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
sys.path.insert(0, str(ROOT / 'PowerLine-Curve-Detection'))
sys.path.insert(0, str(ROOT / 'tools'))

from local_data import sample_line
from local_graph import length


def _poly_pts(poly: np.ndarray, spacing: float = 1.0) -> np.ndarray:
    p = np.asarray(poly, dtype=np.float64)
    if len(p) < 2:
        return p
    return sample_line(p, spacing=spacing)[0]


def _match_instances_at_tol(
    pred_inst: List[List[np.ndarray]],
    gt_inst: List[List[np.ndarray]],
    tol_px: float,
    cov_thr: float = 0.70,
):
    """Strict 1-to-1 instance matching: matching fragment count AND mutual point coverage >= cov_thr."""
    n_p, n_g = len(pred_inst), len(gt_inst)
    if n_p == 0 or n_g == 0:
        return 0, n_p, n_g

    p_sets = [[_poly_pts(f, 1.0) for f in ins] for ins in pred_inst]
    g_sets = [[_poly_pts(f, 1.0) for f in ins] for ins in gt_inst]
    p_all = [np.concatenate(fs, axis=0) for fs in p_sets]
    g_all = [np.concatenate(fs, axis=0) for fs in g_sets]
    p_trees = [cKDTree(a) for a in p_all]
    g_trees = [cKDTree(a) for a in g_all]

    pairs = []
    for pi in range(n_p):
        for gi in range(n_g):
            if len(p_sets[pi]) != len(g_sets[gi]):
                continue
            rp = float(np.mean(p_trees[pi].query(g_all[gi])[0] <= tol_px))
            pr = float(np.mean(g_trees[gi].query(p_all[pi])[0] <= tol_px))
            if rp >= cov_thr and pr >= cov_thr:
                pairs.append((0.5 * (rp + pr), pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for _, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        tp += 1
    return tp, n_p - tp, n_g - tp


def _edge_cwsr(
    pred_inst: List[List[np.ndarray]],
    links: List,
    gt_inst: List[List[np.ndarray]],
    tol_px: float,
):
    """Attribute each link's two endpoint paths to GT instances (70% within tol_px)."""
    if not links:
        return 0, 0, 0
    g_trees = [cKDTree(np.concatenate([_poly_pts(f, 1.0) for f in ins], axis=0)) for ins in gt_inst]
    flat_paths = [np.asarray(p, dtype=np.float64) for ins in pred_inst for p in ins]
    if not flat_paths or not g_trees:
        return 0, 0, len(links)
    ep_xy = np.concatenate([[p[0], p[-1]] for p in flat_paths], axis=0)
    ep_tree = cKDTree(ep_xy)

    def _attr_path(end_xy: np.ndarray) -> int:
        d, idx = ep_tree.query(end_xy)
        if d > max(2.0, tol_px * 0.5):
            return -1
        pts = _poly_pts(flat_paths[int(idx) // 2], 1.0)
        best_g, best_cov = -1, 0.0
        for gi, tr in enumerate(g_trees):
            cov = float(np.mean(tr.query(pts)[0] <= tol_px))
            if cov > best_cov:
                best_cov, best_g = cov, gi
        return best_g if best_cov >= 0.70 else -1

    same = cross = unknown = 0
    for lnk in links:
        ga = _attr_path(np.asarray(lnk[0], dtype=np.float64))
        gb = _attr_path(np.asarray(lnk[1], dtype=np.float64))
        if ga < 0 or gb < 0:
            unknown += 1
        elif ga == gb:
            same += 1
        else:
            cross += 1
    return same, cross, unknown


def score_predictions(pred_groups: List[List[np.ndarray]], gt_doc: Dict, links: List = (), scale_tol: float = 1.0) -> Dict:
    gt_inst = [[np.asarray(f['polyline_xy'], dtype=np.float64) for f in ins['fragments']] for ins in gt_doc['instances']]
    tol_nat = 4.0
    tol_eq = 4.0 * scale_tol

    tp_n, fp_n, fn_n = _match_instances_at_tol(pred_groups, gt_inst, tol_nat)
    tp_e, fp_e, fn_e = _match_instances_at_tol(pred_groups, gt_inst, tol_eq)
    same_n, cross_n, unk_n = _edge_cwsr(pred_groups, links, gt_inst, tol_nat)
    same_e, cross_e, unk_e = _edge_cwsr(pred_groups, links, gt_inst, tol_eq)

    total_arc = float(sum(length(np.asarray(p, dtype=np.float64)) for ins in pred_groups for p in ins))
    f1_n = (2 * tp_n / max(2 * tp_n + fp_n + fn_n, 1))
    f1_e = (2 * tp_e / max(2 * tp_e + fp_e + fn_e, 1))
    return {
        'n_pred': len(pred_groups), 'n_gt': len(gt_inst), 'total_arc_px': round(total_arc, 1),
        'tp_nat4': tp_n, 'fp_nat4': fp_n, 'fn_nat4': fn_n, 'f1_nat4': round(100 * f1_n, 2),
        'tp_eq4': tp_e, 'fp_eq4': fp_e, 'fn_eq4': fn_e, 'f1_eq4': round(100 * f1_e, 2),
        'link_same_nat': same_n, 'link_cross_nat': cross_n, 'link_unk_nat': unk_n,
        'link_same_eq': same_e, 'link_cross_eq': cross_e, 'link_unk_eq': unk_e,
    }


def run_self_test():
    gt = {
        'instances': [
            {'instance_id': '1', 'fragments': [{'polyline_xy': [[0, 10], [100, 10]]}]},
            {'instance_id': '2', 'fragments': [{'polyline_xy': [[0, 40], [40, 40]]}, {'polyline_xy': [[60, 40], [100, 40]]}]},
        ]
    }
    # Case 1: exact match at native 4px
    pred_ok = [
        [np.array([[0.0, 11.0], [100.0, 11.0]])],
        [np.array([[0.0, 41.0], [40.0, 41.0]]), np.array([[60.0, 41.0], [100.0, 41.0]])],
    ]
    r1 = score_predictions(pred_ok, gt, links=[[[40.0, 41.0], [60.0, 41.0], False]], scale_tol=2.222)
    assert r1['tp_nat4'] == 2 and r1['fp_nat4'] == 0 and r1['fn_nat4'] == 0 and r1['f1_nat4'] == 100.0
    assert r1['link_same_nat'] == 1 and r1['link_cross_nat'] == 0

    # Case 2: cross-wire link + 6px shift (fails native 4px, passes equiv 8.9px)
    pred_shift = [
        [np.array([[0.0, 16.0], [100.0, 16.0]])],
        [np.array([[0.0, 40.0], [40.0, 40.0]]), np.array([[60.0, 40.0], [100.0, 40.0]])],
    ]
    r2 = score_predictions(pred_shift, gt, links=[[[40.0, 40.0], [100.0, 16.0], False]], scale_tol=2.222)
    assert r2['tp_nat4'] == 1 and r2['tp_eq4'] == 2 and r2['link_cross_eq'] == 1

    # Case 3: negative-only image (0 GT)
    gt_empty = {'instances': []}
    r3 = score_predictions([pred_ok[0]], gt_empty, scale_tol=2.0)
    assert r3['tp_nat4'] == 0 and r3['fp_nat4'] == 1 and r3['total_arc_px'] == 100.0
    print('[SELF-TEST PASSED]', {'exact': r1, 'shift_cross': r2, 'empty_fp': r3})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--gt-dir', type=Path, default=OUT / 'annotations')
    parser.add_argument('--pred-dir', type=Path, default=EX / 'img_inference_20261226/pred')
    parser.add_argument('--tag', choices=('native', '864'), default='native')
    parser.add_argument('--model', default='A')
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    manifest = json.loads((OUT / 'selected_15_manifest.json').read_text(encoding='utf-8'))
    rows = []
    for item in manifest:
        iid = item['id']
        gt_path = args.gt_dir / f'{iid}.json'
        if not gt_path.exists():
            print(f'[SKIP] Missing human annotation: {gt_path}')
            continue
        gt_doc = json.loads(gt_path.read_text(encoding='utf-8'))
        if gt_doc.get('annotation_status') == 'pending_human_annotation':
            print(f'[SKIP] {iid} still pending_human_annotation')
            continue
        src_name = 'L4' if args.model == 'A' else args.model
        pred_path = args.pred_dir / f'{iid}_{args.tag}_{src_name}.json'
        assert pred_path.exists(), f'Missing prediction: {pred_path}'
        rec = json.loads(pred_path.read_text(encoding='utf-8'))
        pw, ph = rec['size']
        sx, sy = item['width'] / pw, item['height'] / ph
        groups = [[((np.asarray(p, float) + 0.5) * [sx, sy] - 0.5) for p in g] for g in rec[args.model]['groups']]
        links = [[((np.asarray(l[0], float) + 0.5) * [sx, sy] - 0.5),
                  ((np.asarray(l[1], float) + 0.5) * [sx, sy] - 0.5), l[2]]
                 for l in rec[args.model].get('links', [])]
        sc = score_predictions(groups, gt_doc, links=links, scale_tol=float(item['scale_vs_864']))
        rows.append({'id': iid, 'vp': item['viewpoint_group'], 'cat': item['category'], **sc})

    if not rows:
        print('No confirmed annotations found yet. Place human-annotated JSONs in', args.gt_dir)
        return
    tot_tp_n = sum(r['tp_nat4'] for r in rows)
    tot_fp_n = sum(r['fp_nat4'] for r in rows)
    tot_fn_n = sum(r['fn_nat4'] for r in rows)
    tot_tp_e = sum(r['tp_eq4'] for r in rows)
    tot_fp_e = sum(r['fp_eq4'] for r in rows)
    tot_fn_e = sum(r['fn_eq4'] for r in rows)
    print(f'Evaluated {len(rows)}/15 images | F1@nat4={100*2*tot_tp_n/max(2*tot_tp_n+tot_fp_n+tot_fn_n,1):.2f}% '
          f'| F1@eq4={100*2*tot_tp_e/max(2*tot_tp_e+tot_fp_e+tot_fn_e,1):.2f}%')


if __name__ == '__main__':
    main()
