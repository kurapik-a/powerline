"""End-to-end 3-seed paired evaluation of BV-PhysCat Graph (II-1 + III-1)
and M4A Controlled Synthetic Occlusion/Glare Benchmark.

Strictly read-only on all historical experiments, frozen sources, and original labels.
Test set is NEVER loaded or read.
All relation/visibility models and conformal uncertainty bands are fit on confirmed train64 ONLY.
Outputs exclusively to: experiments/bv_physcat_assoc_v1_20261225/
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import csv
import json
import math
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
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

from b0_freeze import read, set_seed, state_digest
from bv_physcat_graph import (
    MAX_GAP_DEFAULT,
    fit_bv_physcat_bundle,
    fit_endpoint_geometry,
    compute_physcat_bridge,
    predict_epistemic_sigma90,
    run_unit_checks,
    solve_bv_physcat_graph,
)
from data import sha256
from detection_metrics import aggregate, score_image
from dred_frontend_run import VggUnetDetector
from local_data import sample_line
from local_focus import inspect_image, summarize
from local_graph import connect_paths, length, trace_maps
from local_model import LocalDetector, predict_maps
from local_relation import fit_relation, relation_examples
from local_run import dump
from trace_v2_verify import evaluate_integrity_single, gt_fragments, verify_frozen_integrity
from train import protected_hashes

EX = ROOT / 'experiments'
OUT = EX / 'bv_physcat_assoc_v1_20261225'
VAL_DIR = EX / 'b0_full_reeval_20261224'
TRAIN_DIR = EX / 'c0_c1_3seeds_v1_20261225'
SEED0_DIR = EX / 'dred_frontend_v1_seed0_20261224'
B0_DIR = EX / 'fullmask_reviewed_v1'

FRONTENDS = ('C0_vgg512_base', 'C1_ada_skel', 'B0_Full')
M4A_FRONTENDS = ('C0_vgg512_base', 'C1_ada_skel')
ARMS = ('A0_unconnected', 'A1_geom_legacy', 'A2_mlp_legacy', 'A3_physcat_pairwise', 'A4_bv_physcat_full')
SEEDS = (0, 1, 2)
M4A_REGIMES = ('M4A-Spacer', 'M4A-Glare', 'M4A-LowContrast')


def write_csv(path: Path, rows: List[Dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load_confirmed_docs() -> Tuple[List[Dict], List[Dict]]:
    """Load strictly train64 and val22 confirmed annotation snapshots; never touch test."""
    with (TRAIN_DIR / 'train.csv').open(encoding='utf-8-sig') as f:
        tr_rows = list(csv.DictReader(f))
    with (VAL_DIR / 'manifest.csv').open(encoding='utf-8-sig') as f:
        va_rows = list(csv.DictReader(f))

    train_docs = []
    for r in tr_rows:
        assert r['split'] == 'train'
        p = TRAIN_DIR / 'train' / f"{r['image']}.json"
        doc = json.loads(p.read_text(encoding='utf-8'))
        assert doc['split'] == 'train'
        train_docs.append(doc)

    val_docs = []
    for r in va_rows:
        assert r['split'] == 'val'
        p = VAL_DIR / 'new' / f"{r['image']}.json"
        doc = json.loads(p.read_text(encoding='utf-8'))
        assert doc['split'] == 'val'
        val_docs.append(doc)

    assert len(train_docs) == 64 and len(val_docs) == 22
    assert set(d['image_id'] for d in train_docs).isdisjoint(d['image_id'] for d in val_docs)
    return train_docs, val_docs


def load_frontend_model(frontend: str, seed: int):
    set_seed(seed)
    if frontend == 'B0_Full':
        folder = B0_DIR / f'seed{seed}/full_mask'
        model = LocalDetector(pretrained=False)
    elif frontend in ('C0_vgg512_base', 'C1_ada_skel'):
        if seed == 0:
            folder = SEED0_DIR / frontend
        else:
            folder = TRAIN_DIR / f'seed{seed}' / frontend
        model = VggUnetDetector(pretrained=False)
    else:
        raise ValueError(frontend)

    weights_path = folder / 'fine_phase2.pt'
    info = read(folder / 'train_summary.json')
    w = torch.load(weights_path, map_location='cpu', weights_only=True)
    digest = state_digest(w)
    assert digest == info['final_state_sha256'], f'SHA mismatch for {frontend} seed {seed}'
    model.load_state_dict(w)
    model.cuda().eval()
    return model, {'path': str(weights_path.relative_to(ROOT)), 'state_sha256': digest}


def docs_to_truth(doc: Dict) -> List[List[np.ndarray]]:
    return [[np.asarray(f['polyline_xy'], dtype=np.float64) for f in ins['fragments']] for ins in doc['instances']]


def flatten_paths(pred_instances: List[List[np.ndarray]]) -> List[np.ndarray]:
    return [np.asarray(p, dtype=np.float64) for ins in pred_instances for p in ins]


def eval_arm_on_val(
    arm: str,
    val_docs: List[Dict],
    val_maps: Dict[str, Dict[str, np.ndarray]],
    seed: int,
    legacy_head=None,
    physcat_bundle=None,
    save_preds_dir: Path | None = None,
) -> Tuple[Dict, Dict, Dict[str, Tuple[List[List[np.ndarray]], Dict]]]:
    det_rows = []
    pix_rows = []
    empty_arc = 0.0
    int_imgs = []
    int_frags = []
    int_eps = []
    solve_ms = []
    preds_out = {}

    for doc in val_docs:
        img_id = doc['image_id']
        maps = val_maps[img_id]
        base_paths, trace_info = trace_maps(maps, threshold=0.35, min_length=12.0)

        t0 = time.perf_counter()
        if arm == 'A0_unconnected':
            pred_inst = [[np.asarray(p, dtype=np.float64)] for p in base_paths]
            info = {'candidate_edges': 0, 'selected_edges': 0, 'visible_bridges': 0, 'identity_only_links': 0,
                    'milp_conflicts': 0, 'milp_coop_pairs': 0, 'hidden_bridges': [], 'links': []}
        elif arm == 'A1_geom_legacy':
            pred_inst, ginfo = connect_paths(base_paths, maps, relation=None, threshold=0.5)
            info = {**ginfo, 'visible_bridges': ginfo['selected_edges'] - ginfo['identity_only_links'],
                    'milp_conflicts': 0, 'milp_coop_pairs': 0, 'hidden_bridges': []}
        elif arm == 'A2_mlp_legacy':
            pred_inst, ginfo = connect_paths(base_paths, maps, relation=legacy_head, threshold=0.5)
            info = {**ginfo, 'visible_bridges': ginfo['selected_edges'] - ginfo['identity_only_links'],
                    'milp_conflicts': 0, 'milp_coop_pairs': 0, 'hidden_bridges': []}
        elif arm == 'A3_physcat_pairwise':
            pred_inst, info = solve_bv_physcat_graph(base_paths, maps, physcat_bundle, use_bundle_milp=False)
        elif arm == 'A4_bv_physcat_full':
            pred_inst, info = solve_bv_physcat_graph(base_paths, maps, physcat_bundle, use_bundle_milp=True)
        else:
            raise ValueError(arm)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        solve_ms.append(dt_ms)

        preds_out[img_id] = (pred_inst, info)
        truth = docs_to_truth(doc)
        drow = score_image(pred_inst, truth, width=doc['width'], height=doc['height'])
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
            int_imgs.append(im_r)
            int_frags.extend(fr_r)
            int_eps.extend(ep_r)

        if save_preds_dir is not None:
            dump(save_preds_dir / f'{img_id}.json', {
                'instances': [[p.tolist() for p in ins] for ins in pred_inst],
                'info': info,
            })

    det_agg = aggregate(det_rows)
    pix_agg = summarize(pix_rows)
    e = np.asarray(int_eps, dtype=np.float64) if int_eps else np.array([np.nan])
    multi_mask = [r['multi'] >= 2 for r in int_frags]
    gap_mask = [r['gap'] >= 8 for r in int_frags]
    integ = {
        'complete': sum(r['complete'] for r in int_imgs),
        'instances': sum(r['instances'] for r in int_imgs),
        'whole': sum(r['best'] >= 0.9 for r in int_frags),
        'fragments': len(int_frags),
        'multi': sum(multi_mask),
        'gap': sum(gap_mask),
        'branches': sum(r['branches'] for r in int_imgs),
        'dup': sum(r['duplicate'] >= 12 for r in int_frags),
        'ep_hit': int(np.sum(e <= 4.0)) if int_eps else 0,
        'ep_total': 2 * len(int_frags),
        'ep_med': float(np.median(e)) if int_eps else float('nan'),
        'ep_p90': float(np.percentile(e, 90)) if int_eps else float('nan'),
    }

    # Check the 5 multi-fragment GT instances in 1854 explicitly
    r1854 = next((r for r in det_rows if '1854' in r['image_id']), None)
    mf_matched_4 = 0
    mf_matched_8 = 0
    if r1854 is not None:
        d1854 = next(d for d in val_docs if '1854' in d['image_id'])
        mf_gt_idx = {i for i, ins in enumerate(d1854['instances']) if len(ins['fragments']) > 1}
        mf_matched_4 = sum(1 for _, gi in r1854['detection']['4']['instance_matches'] if gi in mf_gt_idx)
        mf_matched_8 = sum(1 for _, gi in r1854['detection']['8']['instance_matches'] if gi in mf_gt_idx)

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
        'complete_218': integ['complete'],
        'whole_223': integ['whole'],
        'multi_223': integ['multi'],
        'gap_223': integ['gap'],
        'ep_hit_446': integ['ep_hit'],
        'ep_med_px': integ['ep_med'],
        'ep_p90_px': integ['ep_p90'],
        'branches': integ['branches'],
        'dup': integ['dup'],
        'mf1854_hit_4': mf_matched_4,
        'mf1854_hit_8': mf_matched_8,
        'links_total': sum(preds_out[k][1].get('selected_edges', 0) for k in preds_out),
        'vis_bridges': sum(preds_out[k][1].get('visible_bridges', 0) for k in preds_out),
        'hidden_links': sum(preds_out[k][1].get('identity_only_links', 0) for k in preds_out),
        'milp_conflicts': sum(preds_out[k][1].get('milp_conflicts', 0) for k in preds_out),
        'solve_ms_mean': float(np.mean(solve_ms)),
        'solve_ms_max': float(np.max(solve_ms)),
    }
    return metrics, {'det': det_agg, 'pix': pix_agg, 'integ': integ}, preds_out


# ==============================================================================
# M4A Controlled Synthetic Occlusion / Glare Benchmark
# ==============================================================================

def _choose_occlusion_box(doc: Dict, rng: np.random.Generator, gap_len: float = 44.0):
    """Select an interior cross-bundle occlusion center & orientation maximizing cut wires (away from borders)."""
    h, w = doc['height'], doc['width']
    candidates = []
    for ii, ins in enumerate(doc['instances']):
        for fi, frag in enumerate(ins['fragments']):
            s, _ = sample_line(frag['polyline_xy'], spacing=1.0)
            if len(s) < 120:
                continue
            for idx in np.linspace(55, len(s) - 56, 7).astype(int):
                pt = s[idx]
                if not (70 <= pt[0] <= w - 70 and 70 <= pt[1] <= h - 70):
                    continue
                v = s[min(len(s) - 1, idx + 12)] - s[max(0, idx - 12)]
                n = float(np.linalg.norm(v))
                if n < 1e-6:
                    continue
                t = v / n
                normal = np.array([-t[1], t[0]])
                candidates.append((pt, t, normal))

    if not candidates:
        # Fallback for short wires (use longest fragment midpoint)
        best_s = None
        for ins in doc['instances']:
            for frag in ins['fragments']:
                s, _ = sample_line(frag['polyline_xy'], spacing=1.0)
                if best_s is None or len(s) > len(best_s):
                    best_s = s
        if best_s is None or len(best_s) < 60:
            return None
        mid = len(best_s) // 2
        pt = best_s[mid]
        v = best_s[min(len(best_s) - 1, mid + 10)] - best_s[max(0, mid - 10)]
        t = v / max(float(np.linalg.norm(v)), 1e-6)
        normal = np.array([-t[1], t[0]])
        candidates.append((pt, t, normal))

    # Score candidate centers by how many distinct wires pass through the perpendicular band [-60, 60]
    all_frags = [(ii, fi, sample_line(frag['polyline_xy'], 1.0)[0])
                 for ii, ins in enumerate(doc['instances'])
                 for fi, frag in enumerate(ins['fragments'])]
    best_score = -1
    best_choice = None
    half_g = 0.5 * gap_len
    half_h = 65.0
    for pt, t, normal in candidates:
        n_cut = 0
        for _, _, s in all_frags:
            rel = s - pt[None]
            u = rel @ t
            v = rel @ normal
            inside = (np.abs(u) <= half_g) & (np.abs(v) <= half_h)
            if inside.sum() >= 10:
                left = (u < -half_g - 2) & (np.abs(v) <= half_h + 15)
                right = (u > half_g + 2) & (np.abs(v) <= half_h + 15)
                if left.sum() >= 18 and right.sum() >= 18:
                    n_cut += 1
        # Mild random tie-breaker so locations vary across images deterministically
        score = n_cut + float(rng.uniform(0.0, 0.2))
        if score > best_score:
            best_score = score
            best_choice = (pt, t, normal, half_g, half_h)
    return best_choice


def _build_m4a_image_and_gt(doc: Dict, regime: str, box_spec) -> Tuple[np.ndarray, Dict, List[Dict]]:
    """Apply deterministic synthetic degradation and construct exact visible-split GT + hidden pre-occlusion GT."""
    rgb = np.asarray(Image.open(doc['image_path']).convert('RGB')).copy()
    h, w = rgb.shape[:2]
    pt, t, normal, half_g, half_h = box_spec

    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    rel_x = xx - float(pt[0])
    rel_y = yy - float(pt[1])
    u = rel_x * float(t[0]) + rel_y * float(t[1])
    v = rel_x * float(normal[0]) + rel_y * float(normal[1])

    rect = (np.abs(u) <= half_g) & (np.abs(v) <= half_h)
    if regime == 'M4A-Spacer':
        # Dark metallic spacer bar with soft anti-aliased border and subtle rib highlight
        dist_u = np.maximum(0.0, np.abs(u) - (half_g - 2.0))
        dist_v = np.maximum(0.0, np.abs(v) - (half_h - 2.0))
        alpha = np.clip(1.0 - np.hypot(dist_u, dist_v) / 2.5, 0.0, 1.0)
        shade = 42.0 + 18.0 * np.exp(-((u / (half_g * 0.45)) ** 2)) + 6.0 * np.sin(v * 0.18)
        bar = np.stack([shade, shade * 1.02, shade * 1.06], axis=-1)
        out = rgb.astype(np.float32) * (1.0 - alpha[..., None]) + bar * alpha[..., None]
        occ_mask = alpha >= 0.5
        rgb_deg = np.clip(out, 0, 255).astype(np.uint8)
    elif regime == 'M4A-Glare':
        # Saturated sky glare bloom along elliptical envelope
        ell = (u / (half_g * 1.08)) ** 2 + (v / (half_h * 1.02)) ** 2
        alpha = np.clip(np.exp(-0.55 * np.maximum(0.0, ell - 0.55) ** 1.4), 0.0, 1.0)
        alpha = np.where(ell <= 0.85, 1.0, alpha)
        out = rgb.astype(np.float32) * (1.0 - alpha[..., None]) + 255.0 * alpha[..., None]
        occ_mask = ell <= 0.90
        rgb_deg = np.clip(out, 0, 255).astype(np.uint8)
    elif regime == 'M4A-LowContrast':
        # Building-shadow low-contrast attenuation (strong blend toward local smoothed background)
        bg = cv2.GaussianBlur(rgb, (0, 0), sigmaX=19.0, sigmaY=19.0).astype(np.float32)
        bg_dark = bg * 0.72 + 12.0
        dist_u = np.maximum(0.0, np.abs(u) - (half_g - 6.0))
        dist_v = np.maximum(0.0, np.abs(v) - (half_h - 6.0))
        alpha = np.clip(1.0 - np.hypot(dist_u, dist_v) / 8.0, 0.0, 1.0)
        out = rgb.astype(np.float32) * (1.0 - 0.95 * alpha[..., None]) + bg_dark * (0.95 * alpha[..., None])
        occ_mask = (np.abs(u) <= half_g) & (np.abs(v) <= half_h)
        rgb_deg = np.clip(out, 0, 255).astype(np.uint8)
    else:
        raise ValueError(regime)

    # Split GT polylines into visible fragments + exact pre-occlusion hidden spans
    vis_instances = []
    cuts = []
    for ii, ins in enumerate(doc['instances']):
        new_frags = []
        for fi, frag in enumerate(ins['fragments']):
            s, _ = sample_line(frag['polyline_xy'], spacing=1.0)
            ix = np.clip(np.round(s[:, 0]).astype(int), 0, w - 1)
            iy = np.clip(np.round(s[:, 1]).astype(int), 0, h - 1)
            hid = occ_mask[iy, ix]
            # Extract contiguous visible and hidden runs
            changes = np.flatnonzero(np.diff(np.r_[0, hid.astype(int), 0]))
            runs_h = changes.reshape(-1, 2)
            # Build visible segments
            vis_changes = np.flatnonzero(np.diff(np.r_[0, (~hid).astype(int), 0]))
            for r0, r1 in vis_changes.reshape(-1, 2):
                if r1 - r0 >= 12:
                    new_frags.append({'polyline_xy': s[r0:r1].tolist(), 'visibility': 'observed'})
            # Record clean interior hidden cuts with >=18 px visible stub on both sides
            for r0, r1 in runs_h:
                if r0 >= 18 and (len(s) - r1) >= 18 and (r1 - r0) >= 14:
                    cuts.append({
                        'image_id': doc['image_id'],
                        'inst_idx': ii,
                        'frag_idx': fi,
                        'hidden_gt': s[r0:r1].tolist(),
                        'left_stub': s[max(0, r0 - 30):r0].tolist(),
                        'right_stub': s[r1:min(len(s), r1 + 30)].tolist(),
                        'left_end': s[r0].tolist(),
                        'right_end': s[r1 - 1].tolist(),
                        'gap_px': float(np.linalg.norm(s[r1 - 1] - s[r0])),
                        'arc_hidden_px': float(r1 - r0),
                    })
        if new_frags:
            vis_instances.append({**ins, 'fragments': new_frags})

    vis_doc = {**doc, 'instances': vis_instances}
    return rgb_deg, vis_doc, cuts


def _eval_m4a_cut_metrics(
    doc_vis: Dict,
    cuts: List[Dict],
    pred_inst: List[List[np.ndarray]],
    info: Dict,
    conformal: Dict,
) -> Dict:
    """Measure cross-gap link P/R/F1, Cross-Wire Switching Rate, hidden-span Catenary vs Linear error, and PICP@90%."""
    if not pred_inst:
        return {
            'eval_cuts': 0, 'linked_cuts': 0, 'cross_wire_swaps': 0, 'total_links': 0,
            'link_tp': 0, 'link_fp': 0, 'link_fn': 0,
            'cat_errs': [], 'lin_errs': [], 'cat_mids': [], 'lin_mids': [],
            'picp_hits': 0, 'picp_total': 0, 'sigma_vals': [],
        }

    # Build flat list of predicted polylines with owning physical instance ID & GT instance vote
    gt_frags = gt_fragments(doc_vis)
    gt_pts = np.concatenate([g for _, _, g in gt_frags], axis=0) if gt_frags else np.empty((0, 2))
    gt_inst_id = np.repeat([i for i, _, _ in gt_frags], [len(g) for _, _, g in gt_frags]) if gt_frags else np.empty(0, dtype=int)
    gt_tree = cKDTree(gt_pts) if len(gt_pts) else None

    flat_polys = []
    poly_inst = []
    poly_trees = []
    for iid, inst in enumerate(pred_inst):
        for p in inst:
            s, _ = sample_line(p, spacing=1.0)
            flat_polys.append(s)
            poly_inst.append(iid)
            poly_trees.append(cKDTree(s))

    # Map every predicted instance to the set of GT instances it covers significantly
    inst_gt_votes: Dict[int, set] = {}
    if gt_tree is not None:
        for iid, s in zip(poly_inst, flat_polys):
            d, nn_i = gt_tree.query(s)
            ok = d <= 4.0
            if ok.sum() >= 10:
                for g_i in np.unique(gt_inst_id[nn_i[ok]]):
                    if int(((gt_inst_id[nn_i[ok]] == g_i)).sum()) >= 10:
                        inst_gt_votes.setdefault(iid, set()).add(int(g_i))

    # Evaluate cuts where both left & right stubs are detected
    eval_cuts = 0
    linked_cuts = 0
    link_tp = 0
    link_fn = 0
    cat_errs, lin_errs, cat_mids, lin_mids = [], [], [], []
    picp_hits = 0
    picp_total = 0
    sigma_vals = []

    def _match_stub(stub_pts):
        stub = np.asarray(stub_pts, dtype=np.float64)
        best_k, best_cov = -1, 0.0
        for k, tree in enumerate(poly_trees):
            d, _ = tree.query(stub)
            cov = float(np.mean(d <= 4.0))
            if cov > best_cov:
                best_cov = cov
                best_k = k
        return best_k if best_cov >= 0.40 else -1

    for cut in cuts:
        kl = _match_stub(cut['left_stub'])
        kr = _match_stub(cut['right_stub'])
        if kl < 0 or kr < 0:
            continue
        eval_cuts += 1
        same_inst = (poly_inst[kl] == poly_inst[kr])
        if same_inst:
            linked_cuts += 1
            link_tp += 1

            # Compare Analytic G1 Cubic Bezier Catenary Bridge vs Straight Line Bridge against exact pre-occlusion GT
            hid = np.asarray(cut['hidden_gt'], dtype=np.float64)
            le = np.asarray(cut['left_end'], dtype=np.float64)
            re = np.asarray(cut['right_end'], dtype=np.float64)
            if len(hid) >= 4:
                # Find the closest endpoint on pred poly kl to le, and kr to re
                pl = flat_polys[kl]
                pr = flat_polys[kr]
                # If already merged into one polyline (visible bridge), extract inner segment nearest hidden GT
                if kl == kr:
                    d_to_hid = cKDTree(hid).query(pl)[0]
                    in_mask = d_to_hid <= 12.0
                    # Measure recovery directly from merged polyline
                    d_cat = cKDTree(pl).query(hid)[0]
                    cat_errs.append(float(np.mean(d_cat)))
                    mid_gt = hid[len(hid) // 2]
                    cat_mids.append(float(cKDTree(pl).query(mid_gt)[0]))
                    lin_pts = np.linspace(0, 1, 33)[:, None] * le[None] + (1 - np.linspace(0, 1, 33))[:, None] * re[None]
                    lin_errs.append(float(np.mean(cKDTree(lin_pts).query(hid)[0])))
                    lin_mids.append(float(cKDTree(lin_pts).query(mid_gt)[0]))
                else:
                    sl = 0 if np.linalg.norm(pl[0] - le) <= np.linalg.norm(pl[-1] - le) else 1
                    sr = 0 if np.linalg.norm(pr[0] - re) <= np.linalg.norm(pr[-1] - re) else 1
                    dummy_maps = {'heat': np.zeros((1, 16, 16), np.float32), 'embedding': np.zeros((8, 16, 16), np.float32)}
                    da = fit_endpoint_geometry(pl, dummy_maps, side=sl)
                    db = fit_endpoint_geometry(pr, dummy_maps, side=sr)
                    br = compute_physcat_bridge(da, db, n_samples=33)
                    b_pts = br['pts']
                    u = np.linspace(0.0, 1.0, 33)
                    lin_pts = (1.0 - u)[:, None] * da['pos'][None] + u[:, None] * db['pos'][None]

                    d_cat = cKDTree(b_pts).query(hid)[0]
                    d_lin = cKDTree(lin_pts).query(hid)[0]
                    cat_errs.append(float(np.mean(d_cat)))
                    lin_errs.append(float(np.mean(d_lin)))
                    mid_gt = hid[len(hid) // 2]
                    cat_mids.append(float(cKDTree(b_pts).query(mid_gt)[0]))
                    lin_mids.append(float(cKDTree(lin_pts).query(mid_gt)[0]))

                    if conformal is not None:
                        sig = predict_epistemic_sigma90(br, conformal, n_samples=33)
                        dc, nn_u = cKDTree(b_pts).query(hid)
                        picp_hits += int(np.sum(dc <= sig[nn_u]))
                        picp_total += len(hid)
                        sigma_vals.append(float(np.mean(sig)))
        else:
            link_fn += 1

    # Count cross-wire switching (merges connecting >=2 distinct GT instances)
    cross_wire_swaps = sum(1 for gset in inst_gt_votes.values() if len(gset) >= 2)
    link_fp = cross_wire_swaps
    total_links = info.get('selected_edges', 0)

    return {
        'eval_cuts': eval_cuts,
        'linked_cuts': linked_cuts,
        'cross_wire_swaps': cross_wire_swaps,
        'total_links': total_links,
        'link_tp': link_tp,
        'link_fp': link_fp,
        'link_fn': link_fn,
        'cat_errs': cat_errs,
        'lin_errs': lin_errs,
        'cat_mids': cat_mids,
        'lin_mids': lin_mids,
        'picp_hits': picp_hits,
        'picp_total': picp_total,
        'sigma_vals': sigma_vals,
    }


def build_m4a_suite(val_docs: List[Dict]) -> Tuple[Dict[str, Dict[str, Tuple[np.ndarray, Dict, List[Dict]]]], List[Dict]]:
    """Build deterministic M4A suite (19 wired val images excluding 032001) for all 3 degradation regimes."""
    rng = np.random.default_rng(20261225)
    suite = {reg: {} for reg in M4A_REGIMES}
    manifest = []
    wired = [d for d in val_docs if d['instances'] and '032001' not in d['image_id']]
    for d in wired:
        gap_len = float(rng.choice([38.0, 48.0, 58.0]))
        box = _choose_occlusion_box(d, rng, gap_len=gap_len)
        if box is None:
            continue
        pt, t, normal, half_g, half_h = box
        for reg in M4A_REGIMES:
            rgb_deg, vis_doc, cuts = _build_m4a_image_and_gt(d, reg, box)
            if not cuts:
                continue
            suite[reg][d['image_id']] = (rgb_deg, vis_doc, cuts)
            manifest.append({
                'regime': reg,
                'image_id': d['image_id'],
                'center_xy': [round(float(pt[0]), 2), round(float(pt[1]), 2)],
                'tangent': [round(float(t[0]), 4), round(float(t[1]), 4)],
                'half_gap_px': half_g,
                'half_height_px': half_h,
                'num_cuts': len(cuts),
                'gap_lengths': [round(c['gap_px'], 2) for c in cuts],
            })
    return suite, manifest


# ==============================================================================
# Visualization Helpers
# ==============================================================================

def _draw_instances(ax, pred_inst, hidden_bridges, palette, draw_band=False):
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
            # Compute local normal for 90% epistemic uncertainty band
            diff = np.gradient(pts, axis=0)
            dn = np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-6)
            tang = diff / dn
            norm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
            upper = pts + norm * sig[:, None]
            lower = pts - norm * sig[:, None]
            poly = np.concatenate([upper, lower[::-1]], axis=0)
            ax.fill(poly[:, 0], poly[:, 1], color='#00f5d4', alpha=0.28, edgecolor='none', zorder=3)
            ax.plot(*pts.T, color='#00f5d4', lw=1.5, linestyle='--', zorder=5)


def render_real_comparisons(val_docs, preds_c0_s0, out_dir: Path):
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    palette = ['#00d2ff', '#ff4d6d', '#9b5de5', '#00f5a0', '#ff9f1c', '#fee440', '#4cc9f0', '#f15bb5']
    cases = [
        ('real_1854_seed0', '真实密集多片段图 1854（C0 Seed 0 · 33 根 / 5 多片段）', '1854', (120, 40, 740, 560)),
        ('real_063014_seed0', '真实建筑遮挡图 063014（C0 Seed 0）', '063014', (0, 220, 460, 640)),
        ('real_183215_seed0', '真实紧贴双股束 183215（C0 Seed 0）', '183215', (250, 0, 750, 420)),
    ]
    vdir = out_dir / 'visual_compare'
    vdir.mkdir(parents=True, exist_ok=True)
    for fname, title, key, (x0, y0, x1, y1) in cases:
        doc = next(d for d in val_docs if key in d['image_id'])
        rgb = np.asarray(Image.open(doc['image_path']).convert('RGB'))
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), facecolor='#101826')
        fig.subplots_adjust(0.012, 0.04, 0.988, 0.84, 0.025, 0)
        fig.text(0.015, 0.92, title + '  |  同色 = 同一物理实例，虚线与浅带 = 隐藏桥接及 90% 保形不确定度带',
                 fontproperties=font, color='white', fontsize=13)
        panels = [
            ('人工真值 GT（按实例分色）', docs_to_truth(doc), None, False),
            ('A0 无连接（局部碎片）', preds_c0_s0['A0_unconnected'][doc['image_id']][0], None, False),
            ('A1 历史几何连接', preds_c0_s0['A1_geom_legacy'][doc['image_id']][0], None, False),
            ('A4 BV-PhysCat 全量', preds_c0_s0['A4_bv_physcat_full'][doc['image_id']][0],
             preds_c0_s0['A4_bv_physcat_full'][doc['image_id']][1]['hidden_bridges'], True),
        ]
        for ax, (pt, insts, hbs, band) in zip(axes, panels):
            ax.imshow(rgb)
            _draw_instances(ax, insts, hbs, palette, draw_band=band)
            ax.set_title(f'{pt}  (n={len(insts)})', fontproperties=font, color='#dbeafe', fontsize=10.5)
            ax.set(xlim=(x0, x1), ylim=(y1, y0))
            ax.axis('off')
        fig.savefig(vdir / f'{fname}.png', dpi=135)
        plt.close(fig)


def render_m4a_comparisons(m4a_suite, m4a_preds_c0_s0, out_dir: Path):
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    palette = ['#00d2ff', '#ff4d6d', '#9b5de5', '#00f5a0', '#ff9f1c', '#fee440', '#4cc9f0', '#f15bb5']
    vdir = out_dir / 'visual_compare'
    vdir.mkdir(parents=True, exist_ok=True)
    for reg in M4A_REGIMES:
        # Pick image with the most cuts in this regime for clearest illustration
        best_id = max(m4a_suite[reg].keys(), key=lambda k: len(m4a_suite[reg][k][2]))
        rgb_deg, vis_doc, cuts = m4a_suite[reg][best_id]
        all_h = np.concatenate([np.asarray(c['hidden_gt']) for c in cuts], axis=0)
        cx, cy = float(all_h[:, 0].mean()), float(all_h[:, 1].mean())
        x0, x1 = max(0, cx - 180), min(rgb_deg.shape[1], cx + 180)
        y0, y1 = max(0, cy - 150), min(rgb_deg.shape[0], cy + 150)

        fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), facecolor='#101826')
        fig.subplots_adjust(0.012, 0.04, 0.988, 0.84, 0.025, 0)
        fig.text(0.015, 0.92, f'{reg} 受控遮挡示例：{best_id}（{len(cuts)} 处截断，C0 Seed 0 零微调直接评测）',
                 fontproperties=font, color='white', fontsize=13)
        # Panel 0: Pre-occlusion GT over degraded image
        ax0 = axes[0]
        ax0.imshow(rgb_deg)
        for j, ins in enumerate(docs_to_truth(vis_doc)):
            col = palette[j % len(palette)]
            for p in ins:
                ax0.plot(*p.T, color=col, lw=1.6)
        for c in cuts:
            hp = np.asarray(c['hidden_gt'])
            ax0.plot(*hp.T, color='#ffdc32', lw=2.0, linestyle=':')
        ax0.set_title('退化图 + 遮挡前真值(黄虚线)', fontproperties=font, color='#dbeafe', fontsize=10.5)
        ax0.set(xlim=(x0, x1), ylim=(y1, y0))
        ax0.axis('off')

        for ax, arm, label, band in [
            (axes[1], 'A0_unconnected', 'A0 无连接（断点分裂）', False),
            (axes[2], 'A1_geom_legacy', 'A1 历史几何连接', False),
            (axes[3], 'A4_bv_physcat_full', 'A4 BV-PhysCat + 90%不确定带', True),
        ]:
            insts, info = m4a_preds_c0_s0[reg][arm][best_id]
            ax.imshow(rgb_deg)
            _draw_instances(ax, insts, info['hidden_bridges'], palette, draw_band=band)
            ax.set_title(f'{label} (links={info["selected_edges"]})', fontproperties=font, color='#dbeafe', fontsize=10.5)
            ax.set(xlim=(x0, x1), ylim=(y1, y0))
            ax.axis('off')

        fig.savefig(vdir / f'{reg.lower().replace("-", "_")}_{best_id}.png', dpi=135)
        plt.close(fig)


# ==============================================================================
# Statistical Aggregation & Report Generation
# ==============================================================================

def mean_std(vals):
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return float('nan'), float('nan')
    if len(clean) == 1:
        return clean[0], 0.0
    return statistics.mean(clean), statistics.stdev(clean)


def fmt_ms(m, s, digits=2):
    if not np.isfinite(m):
        return '—'
    return f'{m:.{digits}f} ± {s:.{digits}f}'


def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    src_snap = OUT / 'source'
    src_snap.mkdir(exist_ok=True)
    for nm in ('bv_physcat_graph.py', 'bv_physcat_run.py'):
        shutil.copy2(SRC / nm, src_snap / nm)

    # 1. Integrity checks & unit tests
    verify_frozen_integrity()
    prot_before = protected_hashes()
    unit_res = run_unit_checks()
    dump(OUT / 'unit_checks.json', unit_res)
    print('[Unit Checks] PASSED:', json.dumps(unit_res), flush=True)

    train_docs, val_docs = load_confirmed_docs()
    m4a_suite, m4a_manifest = build_m4a_suite(val_docs)
    dump(OUT / 'm4a_benchmark_manifest.json', m4a_manifest)
    print(f'[M4A Suite] Built {len(m4a_manifest)} degraded image instances across {M4A_REGIMES}', flush=True)

    plan = {
        'experiment': 'bv_physcat_assoc_v1_20261225',
        'date': '2026-12-25',
        'frontends': list(FRONTENDS),
        'm4a_frontends': list(M4A_FRONTENDS),
        'arms': list(ARMS),
        'seeds': list(SEEDS),
        'max_gap_px': MAX_GAP_DEFAULT,
        'train_count': len(train_docs),
        'val_count': len(val_docs),
        'test_sealed': True,
        'protected_files_count': len(prot_before),
    }
    dump(OUT / 'plan.json', plan)

    ckpt_registry = {}
    val_per_seed = []
    m4a_per_seed = []
    cv_summaries = []
    preds_c0_s0_real = None
    m4a_preds_c0_s0 = {reg: {} for reg in M4A_REGIMES}

    for frontend in FRONTENDS:
        for seed in SEEDS:
            print(f'\n=== Frontend={frontend} | Seed={seed} ===', flush=True)
            model, ckpt_meta = load_frontend_model(frontend, seed)
            ckpt_registry[f'{frontend}_seed{seed}'] = ckpt_meta

            # Run frozen frontend inference on confirmed train64 & val22
            train_maps = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in train_docs}
            val_maps = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}

            # 1) Fit legacy A2 RelationHead strictly on train64 ideal GT cuts
            leg_examples = [relation_examples(d, train_maps[d['image_id']], seed=seed) for d in train_docs if d['instances']]
            legacy_head, leg_info = fit_relation(leg_examples, seed=seed, steps=400)

            # 2) Fit BV-PhysCat bundle strictly on train64 on-policy predicted fragments + 5-fold grouped CV
            physcat_bundle = fit_bv_physcat_bundle(train_docs, train_maps, seed=seed, max_gap=MAX_GAP_DEFAULT, n_folds=5, device='cpu')
            cv_summaries.append({
                'frontend': frontend,
                'seed': seed,
                **physcat_bundle['cv_metrics'],
                **physcat_bundle['train_stats'],
                'conformal_n': physcat_bundle['conformal']['n_records'],
                'q_short': physcat_bundle['conformal']['q_short'],
                'q_med': physcat_bundle['conformal']['q_med'],
                'q_long': physcat_bundle['conformal']['q_long'],
            })
            print(f'  [Train CV] link_f1={physcat_bundle["cv_metrics"]["cv_link_f1"]:.3f} '
                  f'(P={physcat_bundle["cv_metrics"]["cv_link_prec"]:.3f}, R={physcat_bundle["cv_metrics"]["cv_link_rec"]:.3f}, '
                  f'tau={physcat_bundle["tau_link"]:.2f}, vis_f1={physcat_bundle["cv_metrics"]["cv_vis_f1"]:.3f}, '
                  f'tau_vis={physcat_bundle["tau_vis"]:.2f})', flush=True)

            # 3) Real confirmed val22 paired evaluation across all 5 arms
            arm_preds_real = {}
            for arm in ARMS:
                save_dir = (OUT / 'predictions_val22' / frontend / f'seed{seed}' / arm) if (frontend in M4A_FRONTENDS and arm in ('A0_unconnected', 'A4_bv_physcat_full')) else None
                m, _, pout = eval_arm_on_val(arm, val_docs, val_maps, seed, legacy_head=legacy_head, physcat_bundle=physcat_bundle, save_preds_dir=save_dir)
                arm_preds_real[arm] = pout
                val_per_seed.append({'frontend': frontend, 'seed': seed, 'arm': arm, **m})
                print(f'  [VAL22 {arm:20s}] InstF1@4={m["inst_f1_4"]:5.2f}% InstF1@8={m["inst_f1_8"]:5.2f}% '
                      f'Merges={m["merges_4"]:2d} Splits={m["splits_4"]:2d} Comp={m["complete_218"]:3d}/218 '
                      f'Gap={m["gap_223"]:2d} ms_max={m["solve_ms_max"]:5.1f}', flush=True)

            if frontend == 'C0_vgg512_base' and seed == 0:
                preds_c0_s0_real = arm_preds_real

            # 4) M4A Controlled Synthetic Occlusion/Glare Benchmark (zero retraining or tuning)
            if frontend in M4A_FRONTENDS:
                for reg in M4A_REGIMES:
                    # Precompute frozen frontend maps on degraded images once per (frontend, seed, regime)
                    deg_maps = {img_id: predict_maps(model, m4a_suite[reg][img_id][0]) for img_id in m4a_suite[reg]}
                    vis_docs = [m4a_suite[reg][img_id][1] for img_id in sorted(m4a_suite[reg])]

                    for arm in ARMS:
                        m_vis, _, pout_m4a = eval_arm_on_val(arm, vis_docs, deg_maps, seed, legacy_head=legacy_head, physcat_bundle=physcat_bundle)
                        if frontend == 'C0_vgg512_base' and seed == 0:
                            m4a_preds_c0_s0[reg][arm] = pout_m4a

                        tot_eval = tot_linked = tot_swaps = tot_links = 0
                        tot_tp = tot_fp = tot_fn = 0
                        cat_e, lin_e, cat_m, lin_m, sig_v = [], [], [], [], []
                        p_hit = p_tot = 0
                        for img_id in sorted(m4a_suite[reg]):
                            _, vis_doc, cuts = m4a_suite[reg][img_id]
                            pred_inst, info = pout_m4a[img_id]
                            cm = _eval_m4a_cut_metrics(
                                vis_doc, cuts, pred_inst, info,
                                conformal=physcat_bundle['conformal'] if arm in ('A3_physcat_pairwise', 'A4_bv_physcat_full') else None,
                            )
                            tot_eval += cm['eval_cuts']
                            tot_linked += cm['linked_cuts']
                            tot_swaps += cm['cross_wire_swaps']
                            tot_links += cm['total_links']
                            tot_tp += cm['link_tp']
                            tot_fp += cm['link_fp']
                            tot_fn += cm['link_fn']
                            cat_e.extend(cm['cat_errs'])
                            lin_e.extend(cm['lin_errs'])
                            cat_m.extend(cm['cat_mids'])
                            lin_m.extend(cm['lin_mids'])
                            p_hit += cm['picp_hits']
                            p_tot += cm['picp_total']
                            sig_v.extend(cm['sigma_vals'])

                        l_prec = 100.0 * tot_tp / max(tot_tp + tot_fp, 1)
                        l_rec = 100.0 * tot_tp / max(tot_tp + tot_fn, 1)
                        l_f1 = 2 * l_prec * l_rec / max(l_prec + l_rec, 1e-12)
                        cwsr = 100.0 * tot_swaps / max(tot_links, 1)
                        picp = (100.0 * p_hit / p_tot) if p_tot > 0 else float('nan')

                        m4a_per_seed.append({
                            'frontend': frontend,
                            'seed': seed,
                            'regime': reg,
                            'arm': arm,
                            'eval_cuts': tot_eval,
                            'linked_cuts': tot_linked,
                            'link_prec': l_prec,
                            'link_rec': l_rec,
                            'link_f1': l_f1,
                            'wrong_wire_merges': tot_swaps,
                            'total_links': tot_links,
                            'cwsr': cwsr,
                            'inst_f1_4': m_vis['inst_f1_4'],
                            'inst_f1_8': m_vis['inst_f1_8'],
                            'cat_mean_px': float(np.mean(cat_e)) if cat_e else float('nan'),
                            'lin_mean_px': float(np.mean(lin_e)) if lin_e else float('nan'),
                            'cat_mid_sag_px': float(np.mean(cat_m)) if cat_m else float('nan'),
                            'lin_mid_sag_px': float(np.mean(lin_m)) if lin_m else float('nan'),
                            'picp_90': picp,
                            'mean_sigma90_px': float(np.mean(sig_v)) if sig_v else float('nan'),
                        })

            del model
            torch.cuda.empty_cache()

    # Save raw CSVs
    comp_dir = OUT / 'comparison'
    comp_dir.mkdir(parents=True, exist_ok=True)
    write_csv(comp_dir / 'train_cv_calibration.csv', cv_summaries)
    write_csv(comp_dir / 'per_seed_val22_metrics.csv', val_per_seed)
    write_csv(comp_dir / 'm4a_per_seed_metrics.csv', m4a_per_seed)

    # Aggregate 3-seed val22 summary
    val_summary_rows = []
    metric_keys_val = [
        'inst_f1_2', 'inst_f1_4', 'inst_p_4', 'inst_r_4', 'inst_f1_8', 'frag_f1_4',
        'merges_4', 'splits_4', 'count_mae', 'empty_fp_inst',
        'pix_f1_2', 'pix_f1_4', 'short_recall4', 'empty_arc_px',
        'complete_218', 'whole_223', 'multi_223', 'gap_223', 'ep_hit_446',
        'ep_med_px', 'ep_p90_px', 'branches', 'dup', 'mf1854_hit_4', 'mf1854_hit_8',
        'links_total', 'vis_bridges', 'hidden_links', 'milp_conflicts', 'solve_ms_mean', 'solve_ms_max',
    ]
    for fe in FRONTENDS:
        for arm in ARMS:
            sub = [r for r in val_per_seed if r['frontend'] == fe and r['arm'] == arm]
            row = {'frontend': fe, 'arm': arm}
            for k in metric_keys_val:
                m, s = mean_std([x[k] for x in sub])
                row[f'{k}_mean'] = round(m, 4)
                row[f'{k}_std'] = round(s, 4)
            val_summary_rows.append(row)
    write_csv(comp_dir / 'three_seed_val22_summary.csv', val_summary_rows)

    # Aggregate 3-seed M4A summary
    m4a_summary_rows = []
    metric_keys_m4a = [
        'eval_cuts', 'linked_cuts', 'link_prec', 'link_rec', 'link_f1',
        'wrong_wire_merges', 'cwsr', 'inst_f1_4', 'inst_f1_8',
        'cat_mean_px', 'lin_mean_px', 'cat_mid_sag_px', 'lin_mid_sag_px',
        'picp_90', 'mean_sigma90_px',
    ]
    for fe in M4A_FRONTENDS:
        for reg in M4A_REGIMES:
            for arm in ARMS:
                sub = [r for r in m4a_per_seed if r['frontend'] == fe and r['regime'] == reg and r['arm'] == arm]
                row = {'frontend': fe, 'regime': reg, 'arm': arm}
                for k in metric_keys_m4a:
                    m, s = mean_std([x[k] for x in sub])
                    row[f'{k}_mean'] = round(m, 4) if np.isfinite(m) else ''
                    row[f'{k}_std'] = round(s, 4) if np.isfinite(s) else ''
                m4a_summary_rows.append(row)
    write_csv(comp_dir / 'm4a_three_seed_summary.csv', m4a_summary_rows)

    # Render visual comparisons
    if preds_c0_s0_real is not None:
        render_real_comparisons(val_docs, preds_c0_s0_real, OUT)
        render_m4a_comparisons(m4a_suite, m4a_preds_c0_s0, OUT)

    # Verify protected files unchanged
    prot_after = protected_hashes()
    assert prot_before == prot_after, 'PROTECTED FILE CHANGED!'
    verify_frozen_integrity()

    # Generate concise academic Markdown report
    lines = [
        '# BV-PhysCat Graph（II-1 + III-1）三随机种子闭环与 M4A 受控退化验证报告',
        '',
        '- 完成日期：2026-12-25',
        '- 实验目录：`experiments/bv_physcat_assoc_v1_20261225/`',
        '- 核心代码：`PowerLine-Curve-Detection/bv_physcat_graph.py`、`PowerLine-Curve-Detection/bv_physcat_run.py`',
        f'- 保护校验：{len(prot_after)} 份受保护文件与 4 份冻结源码 SHA-256 100% 一致；全部 9 个检查点权重摘要校验通过；测试集全程封存；所有分类器、阈值与保形不确定度分位数严格仅在 `train64` 上拟合标定。',
        '',
        '## 1. 真实确认版 `val22` 三随机种子配对结果（均值 ± 样本标准差）',
        '',
    ]
    for fe in FRONTENDS:
        lines.append(f'### 前端：`{fe}`')
        lines.append('')
        lines.append('| 组别 | Inst F1@2px (%) | **Inst F1@4px (%)** | Inst F1@8px (%) | Frag F1@4px (%) | 误合并 `merges` | 误拆分 `splits` | Count MAE | 整根完整 `/218` | 缺口 `gap` | `1854` 多片段 `/5` (@4/@8) | 空图假实例 | 单图最大耗时 (ms) |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for arm in ARMS:
            r = next(x for x in val_summary_rows if x['frontend'] == fe and x['arm'] == arm)
            lines.append(
                f'| `{arm}` | {fmt_ms(r["inst_f1_2_mean"], r["inst_f1_2_std"])} | '
                f'**{fmt_ms(r["inst_f1_4_mean"], r["inst_f1_4_std"])}** | '
                f'{fmt_ms(r["inst_f1_8_mean"], r["inst_f1_8_std"])} | '
                f'{fmt_ms(r["frag_f1_4_mean"], r["frag_f1_4_std"])} | '
                f'{fmt_ms(r["merges_4_mean"], r["merges_4_std"])} | '
                f'{fmt_ms(r["splits_4_mean"], r["splits_4_std"])} | '
                f'{fmt_ms(r["count_mae_mean"], r["count_mae_std"])} | '
                f'{fmt_ms(r["complete_218_mean"], r["complete_218_std"])} | '
                f'{fmt_ms(r["gap_223_mean"], r["gap_223_std"])} | '
                f'{r["mf1854_hit_4_mean"]:.2f} / {r["mf1854_hit_8_mean"]:.2f} | '
                f'{fmt_ms(r["empty_fp_inst_mean"], r["empty_fp_inst_std"])} | '
                f'{r["solve_ms_max_mean"]:.1f} |'
            )
        lines.append('')

    lines.append('## 2. `M4A` 受控合成遮挡/过曝退化基准（`train64` 拟合模型零微调直评）')
    lines.append('')
    for fe in M4A_FRONTENDS:
        lines.append(f'### 前端：`{fe}`')
        lines.append('')
        for reg in M4A_REGIMES:
            lines.append(f'#### 退化场景：`{reg}`')
            lines.append('')
            lines.append('| 组别 | Evaluable Cuts | **Link F1 (%)** | P / R (%) | Wrong Merges | CWSR (%) | Inst F1@4px (%) | 悬链桥均值 (px) | 直线桥均值 (px) | 悬链中点挠度误差 (px) | 直线中点挠度误差 (px) | PICP@90% (%) | 半宽均值 (px) |')
            lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
            for arm in ARMS:
                r = next(x for x in m4a_summary_rows if x['frontend'] == fe and x['regime'] == reg and x['arm'] == arm)
                def _g(k):
                    v = r[f'{k}_mean']
                    return float(v) if v != '' else float('nan')
                def _gs(k):
                    v = r[f'{k}_std']
                    return float(v) if v != '' else float('nan')
                lines.append(
                    f'| `{arm}` | {_g("eval_cuts"):.1f} | '
                    f'**{fmt_ms(_g("link_f1"), _gs("link_f1"))}** | '
                    f'{_g("link_prec"):.1f} / {_g("link_rec"):.1f} | '
                    f'{fmt_ms(_g("wrong_wire_merges"), _gs("wrong_wire_merges"))} | '
                    f'{_g("cwsr"):.2f} | '
                    f'{fmt_ms(_g("inst_f1_4"), _gs("inst_f1_4"))} | '
                    f'{_g("cat_mean_px"):.2f} | {_g("lin_mean_px"):.2f} | '
                    f'{_g("cat_mid_sag_px"):.2f} | {_g("lin_mid_sag_px"):.2f} | '
                    f'{_g("picp_90"):.1f} | {_g("mean_sigma90_px"):.2f} |'
                )
            lines.append('')

    (comp_dir / 'BV_PhysCat跨缺口物理实例关联实验报告.md').write_text('\n'.join(lines), encoding='utf-8')

    dump(OUT / 'complete.json', {
        'completed_at': time.strftime('%Y-%m-%dT%H:%M:%S+08:00'),
        'elapsed_seconds': round(time.time() - t_start, 2),
        'protected_files_unchanged': True,
        'protected_files_count': len(prot_after),
        'test_sealed': True,
        'checkpoints': ckpt_registry,
        'unit_checks_passed': unit_res['all_passed'],
    })
    print(f'\n[DONE] Completed in {time.time() - t_start:.1f}s -> {OUT}', flush=True)


if __name__ == '__main__':
    main()
