"""Shared SegFormer-B0 adapter, unified instance-level quality metrics, and
high-contrast multi-color visualization utilities for:
  experiments/segformer_instance_compare_20261228/

Never accesses the 14 sealed private test images.
"""
from __future__ import annotations

import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'
TT_EXTRA = EX / 'ttpla_extra_20261227'
TT_LONG = EX / 'ttpla_long_20261228'
TT_CACHE_RO = P / 'ttcache'
TT_MANIFEST_RO = P / 'ttmanifest.json'
SEG_WEIGHTS_DIR = TT_EXTRA / 'weights'

# Prepend carefully so p0_transfer_20261226 modules are never shadowed.
for _p in reversed([
    str(TT_EXTRA / 'vendor'),
    str(P),
    str(SRC),
    str(TOOLS),
    str(EX / 'short_cross_20261226'),
    str(EX / 'c2f_corridor_img61_20261226'),
    str(EX / 'ext_val15_prep_20261226'),
    str(EX / 'ttpla_zeroshot_20261226'),
    str(TT_CACHE_RO / 'vendor'),
]):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bv_physcat_v3_graph as g
import inputs as p0_inputs
# Re-ensure p0_transfer_20261226 stays ahead of short_cross_20261226 after inputs.py modifies sys.path
sys.path.insert(0, str(P))
import links
import paired_eval
from local_data import sample_line
from local_graph import length

# Assert exact module origins to prevent silent shadowing bugs.
assert Path(p0_inputs.__file__).resolve().parent == P, p0_inputs.__file__
assert Path(paired_eval.__file__).resolve().parent == P, paired_eval.__file__
assert Path(links.__file__).resolve().parent == P, links.__file__


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# SegFormer-B0 loader & probability-to-maps adapter
# ---------------------------------------------------------------------------
def build_segformer_b0(pretrained_init: bool = True, ckpt_path: Optional[Path] = None) -> nn.Module:
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
    cfg = SegformerConfig.from_json_file(str(SEG_WEIGHTS_DIR / 'config.json'))
    model = SegformerForSemanticSegmentation(cfg)
    if ckpt_path is not None:
        model.decode_head.classifier = nn.Conv2d(256, 1, 1)
        sd = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model.load_state_dict(sd, strict=True)
        return model
    if pretrained_init:
        sd = torch.load(SEG_WEIGHTS_DIR / 'seg.bin', map_location='cpu', weights_only=True)
        err = model.load_state_dict(sd, strict=False)
        assert not err.missing_keys and not err.unexpected_keys, err
    model.decode_head.classifier = nn.Conv2d(256, 1, 1)
    if pretrained_init:
        nn.init.normal_(model.decode_head.classifier.weight, std=0.01)
        nn.init.constant_(model.decode_head.classifier.bias, -2.0)
    return model


def segformer_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    mu = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    sd = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    z = model((x - mu) / sd).logits
    return F.interpolate(z, x.shape[-2:], mode='bilinear', align_corners=False)


@torch.inference_mode()
def predict_segformer_prob(model: nn.Module, rgb: np.ndarray, pad_mult: int = 32) -> np.ndarray:
    h, w = rgb.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(rgb)).cuda().permute(2, 0, 1)[None].float() / 255.0
    ph, pw = (-h) % pad_mult, (-w) % pad_mult
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
    model.eval()
    prob = segformer_logits(model, x)[0, 0, :h, :w].float().sigmoid().cpu().numpy()
    assert np.isfinite(prob).all(), 'Non-finite SegFormer probability output'
    return prob


def prob_to_maps(prob: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert a scalar foreground probability map (H, W) into a bv_physcat_v3_graph
    compatible dict using structure-tensor dominant wire tangent for `direction`
    (double-angle encoding (cos 2θ, sin 2θ)). Offset and embedding are zeroed.
    """
    p = np.asarray(prob, dtype=np.float32)
    h, w = p.shape
    s = cv2.GaussianBlur(p, (0, 0), 1.5)
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 1.5)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 1.5)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 1.5)
    # Gradient points along minor eigenvector? No: largest eigenvalue is across the line (gradient),
    # smallest eigenvalue is along the line (tangent). If gradient angle is φ,
    # (cos 2φ, sin 2φ) = ((jxx - jyy)/denom, 2*jxy/denom); tangent θ = φ + π/2 => (cos 2θ, sin 2θ) = -(cos 2φ, sin 2φ).
    denom = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) + 1e-6
    d0 = (-(jxx - jyy) / denom).astype(np.float32)
    d1 = (-2.0 * jxy / denom).astype(np.float32)
    direction = np.stack([d0, d1], axis=0)
    return {
        'heat': p[None].astype(np.float32),
        'direction': direction,
        'offset': np.zeros((2, h, w), dtype=np.float32),
        'embedding': np.zeros((8, h, w), dtype=np.float32),
    }


def trace_prob_skeleton(prob: np.ndarray, threshold: float = 0.35, min_length: float = 12.0) -> List[np.ndarray]:
    """Exact same morphological skeletonization + degree-walk used in run_public_baselines.py
    and ttpla_extra_20261227/metrics.py (no direction/offset heads).
    """
    sk = skeletonize(prob >= threshold)
    ys, xs = np.nonzero(sk)
    pixels = set(zip(xs.tolist(), ys.tolist()))
    adj = {}
    for x, y in pixels:
        nb = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = (x + dx, y + dy)
                if (dx == 0 and dy == 0) or q not in pixels:
                    continue
                if dx and dy and ((x + dx, y) in pixels or (x, y + dy) in pixels):
                    continue
                nb.append(q)
        adj[(x, y)] = sorted(nb)
    visited = set()
    paths = []
    starts = sorted(k for k, v in adj.items() if len(v) != 2)

    def walk(a, b):
        res = [a]
        prev, cur = a, b
        while True:
            visited.add(tuple(sorted((prev, cur))))
            res.append(cur)
            if len(adj[cur]) != 2:
                break
            nxt = adj[cur][0] if adj[cur][1] == prev else adj[cur][1]
            if tuple(sorted((cur, nxt))) in visited:
                break
            prev, cur = cur, nxt
        return res

    for a in starts + sorted(pixels):
        for b in adj[a]:
            if tuple(sorted((a, b))) in visited:
                continue
            q = np.asarray(walk(a, b), np.float32)
            if length(q) < min_length:
                continue
            paths.append(q)
    return paths


def make_seg_trace_wrapper(main_thresh: Optional[float] = None):
    def _wrap(maps, threshold: float = 0.35, min_length: float = 12.0):
        th = threshold
        if main_thresh is not None and abs(float(threshold) - 0.35) < 1e-6:
            th = float(main_thresh)
        paths = trace_prob_skeleton(maps['heat'][0], threshold=th, min_length=min_length)
        return paths, {
            'ridge_pixels': 0,
            'paths_after_min_length': len(paths),
            'short_paths_removed': 0,
        }
    return _wrap


@contextmanager
def patch_segformer_tracing(main_thresh: Optional[float] = None):
    """Patch BOTH bv_physcat_v3_graph.trace_maps AND links.trace_maps cleanly."""
    wrapper = make_seg_trace_wrapper(main_thresh=main_thresh)
    old_g = g.trace_maps
    old_l = links.trace_maps
    g.trace_maps = wrapper
    links.trace_maps = wrapper
    try:
        yield
    finally:
        g.trace_maps = old_g
        links.trace_maps = old_l


# ---------------------------------------------------------------------------
# Unified Instance-Level Quality Metrics
# ---------------------------------------------------------------------------
def _sample_poly_safe(poly: np.ndarray, spacing: float = 1.0) -> np.ndarray:
    a = np.asarray(poly, dtype=np.float64)
    if len(a) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(a) == 1:
        return a
    diffs = np.linalg.norm(np.diff(a, axis=0), axis=1)
    if float(diffs.sum()) <= 1e-8:
        return a[:1]
    return sample_line(a, spacing=spacing)[0].astype(np.float64)


def _sample_group(grp: Sequence[np.ndarray], spacing: float = 1.0) -> np.ndarray:
    parts = [_sample_poly_safe(p, spacing=spacing) for p in grp]
    parts = [p for p in parts if len(p) > 0]
    return np.concatenate(parts, axis=0) if parts else np.zeros((0, 2), dtype=np.float64)


def score_instance_quality(
    pred_groups: Sequence[Sequence[np.ndarray]],
    gt_wires_pts: Sequence[np.ndarray],
    tol: float = 4.0,
    min_gt_pts: int = 12,
    pure_frac: float = 0.70,
    piece_min_pts: int = 12,
    piece_min_frac: float = 0.15,
    gt_non_ambig_masks: Optional[Sequence[np.ndarray]] = None,
    ambig_margin_px: float = 1.0,
) -> Dict:
    """Evaluate per-image instance separation, fragmentation, adhesion/cross-wire merging,
    and fine centerline localization accuracy.

    `gt_wires_pts`: list of (M_j, 2) float arrays, one per GT wire (sampled ~1 px).
    `gt_non_ambig_masks`: optional boolean masks aligned with each GT wire indicating
        non-crossing pixels (e.g., TTPLA polygon overlap == 1). If None, derived via
        distance margin: d(p, j) + ambig_margin_px < d(p, second_nearest_wire).
        This excludes ONLY true crossing intersections while keeping dense parallel
        wires fully testable!
    """
    gt_wires = [np.asarray(w, dtype=np.float64) for w in gt_wires_pts if len(w) > 0]
    n_gt = len(gt_wires)
    pred_pts_list = [_sample_group(grp, spacing=1.0) for grp in pred_groups]
    pred_pts_list = [p for p in pred_pts_list if len(p) > 0]
    n_pred = len(pred_pts_list)

    if n_gt == 0:
        tot_arc = float(sum(length(np.asarray(p, float)) for grp in pred_groups for p in grp if len(p) >= 2))
        return {
            'has_gt': 0,
            'n_gt_wires': 0,
            'n_eval_gt': 0,
            'n_pred_inst': n_pred,
            'n_matched_inst': 0,
            'complete_90': 0,
            'complete_80': 0,
            'split_wires': 0,
            'missed_wires': 0,
            'detected_gt': 0,
            'total_frags_on_det': 0,
            'cross_wire_inst': 0,
            'empty_fp_inst': n_pred,
            'empty_fp_arc': tot_arc,
            'n_pred_pts': int(sum(len(p) for p in pred_pts_list)),
            'n_gt_pts': 0,
            'p_hit_1': 0, 'g_hit_1': 0,
            'p_hit_2': 0, 'g_hit_2': 0,
            'p_hit_4': 0, 'g_hit_4': 0,
            'p2g_dists': np.zeros(0, dtype=np.float32),
            'g2p_dists': np.zeros(0, dtype=np.float32),
        }

    gt_trees = [cKDTree(w) for w in gt_wires]
    all_gt_pts = np.concatenate(gt_wires, axis=0)
    all_gt_labels = np.repeat(np.arange(n_gt, dtype=np.int32), [len(w) for w in gt_wires])
    all_gt_tree = cKDTree(all_gt_pts)

    # Build non-ambiguous mask per GT wire (excludes true crossing zones, keeps parallel wires!).
    if gt_non_ambig_masks is not None:
        non_ambig = [np.asarray(m, dtype=bool) for m, w in zip(gt_non_ambig_masks, gt_wires_pts) if len(w) > 0]
    else:
        non_ambig = []
        for j, w in enumerate(gt_wires):
            if n_gt == 1:
                non_ambig.append(np.ones(len(w), dtype=bool))
                continue
            # Distance from each point of wire j to nearest OTHER wire.
            d_other = np.full(len(w), np.inf, dtype=np.float64)
            for j2, tr2 in enumerate(gt_trees):
                if j2 == j:
                    continue
                d_other = np.minimum(d_other, tr2.query(w)[0])
            # Non-ambiguous if other wire is > ambig_margin_px away from this GT point.
            # (Wait: for parallel wires spaced 4-6 px apart, d_other >= 4.0 > 1.0, so 100% kept!
            #  For crossing wires near intersection, d_other <= 1.0-2.0, so crossing core excluded!)
            non_ambig.append(d_other > max(ambig_margin_px, 2.0))

    if n_pred == 0:
        eval_gt = sum(1 for w in gt_wires if len(w) >= min_gt_pts)
        return {
            'has_gt': 1,
            'n_gt_wires': n_gt,
            'n_eval_gt': eval_gt,
            'n_pred_inst': 0,
            'n_matched_inst': 0,
            'complete_90': 0,
            'complete_80': 0,
            'split_wires': 0,
            'missed_wires': eval_gt,
            'detected_gt': 0,
            'total_frags_on_det': 0,
            'cross_wire_inst': 0,
            'empty_fp_inst': 0,
            'empty_fp_arc': 0.0,
            'n_pred_pts': 0,
            'n_gt_pts': int(len(all_gt_pts)),
            'p_hit_1': 0, 'g_hit_1': 0,
            'p_hit_2': 0, 'g_hit_2': 0,
            'p_hit_4': 0, 'g_hit_4': 0,
            'p2g_dists': np.zeros(0, dtype=np.float32),
            'g2p_dists': np.zeros(0, dtype=np.float32),
        }

    all_pred_pts = np.concatenate(pred_pts_list, axis=0)
    pred_trees = [cKDTree(p) for p in pred_pts_list]
    all_pred_tree = cKDTree(all_pred_pts)

    # Point-level fine localization distances
    p2g_d, p2g_i = all_gt_tree.query(all_pred_pts)
    g2p_d, _ = all_pred_tree.query(all_gt_pts)

    # 1. Pure ownership of each predicted instance
    owners = np.full(n_pred, -1, dtype=np.int32)
    pt_offsets = np.cumsum([0] + [len(p) for p in pred_pts_list])
    for i in range(n_pred):
        sl = slice(pt_offsets[i], pt_offsets[i + 1])
        d_i = p2g_d[sl]
        l_i = all_gt_labels[p2g_i[sl]]
        good = d_i <= tol
        if not good.any():
            continue
        votes = np.bincount(l_i[good], minlength=n_gt)
        top_j = int(votes.argmax())
        if votes[top_j] >= pure_frac * len(d_i):
            owners[i] = top_j

    # 2. Cross-wire adhesion / merge detection per predicted instance:
    # A predicted instance i is a cross-wire merge if it covers >= piece_min_pts
    # non-ambiguous points AND >= piece_min_frac of each of >= 2 distinct GT wires.
    cross_wire_inst = 0
    matched_inst = 0
    # Precompute matrix of coverage: cov_na[i, j] = count of non-ambig pts of wire j within tol of pred i
    # and d_gt_to_pred[j, i] for exclusive nearest-instance assignment.
    for i, tr_i in enumerate(pred_trees):
        if owners[i] >= 0:
            matched_inst += 1
        wires_hit = 0
        any_hit = False
        for j, w in enumerate(gt_wires):
            na = non_ambig[j]
            if not na.any():
                continue
            d_ij = tr_i.query(w[na])[0]
            cnt = int((d_ij <= tol).sum())
            denom = int(na.sum())
            req_pts = min(piece_min_pts, max(4, int(np.ceil(0.35 * denom))))
            if cnt >= req_pts and cnt >= piece_min_frac * denom:
                wires_hit += 1
                any_hit = True
        if any_hit and owners[i] < 0:
            matched_inst += 1
        if wires_hit >= 2:
            cross_wire_inst += 1

    # 3. Per-GT-wire completeness, fragmentation/splits, missed count
    complete_90 = 0
    complete_80 = 0
    split_wires = 0
    missed_wires = 0
    detected_gt = 0
    total_frags_on_det = 0
    eval_gt = 0

    for j, w in enumerate(gt_wires):
        m = len(w)
        if m < min_gt_pts:
            continue
        eval_gt += 1
        # Total coverage by any pred
        total_cov = float((all_pred_tree.query(w)[0] <= tol).mean())
        if total_cov < 0.20:
            missed_wires += 1
            continue
        detected_gt += 1

        # Best single PURE predicted instance coverage
        best_pure_cov = 0.0
        for i in np.flatnonzero(owners == j):
            cov_ij = float((pred_trees[i].query(w)[0] <= tol).mean())
            if cov_ij > best_pure_cov:
                best_pure_cov = cov_ij
        is_c90 = best_pure_cov >= 0.90
        is_c80 = best_pure_cov >= 0.80
        complete_90 += int(is_c90)
        complete_80 += int(is_c80)

        # Exclusive nearest-instance assignment along wire j
        dists_all = np.stack([tr.query(w)[0] for tr in pred_trees], axis=1)  # (m, n_pred)
        nn_idx = dists_all.argmin(axis=1)
        nn_d = dists_all[np.arange(m), nn_idx]
        ok = nn_d <= tol
        if ok.any():
            counts = np.bincount(nn_idx[ok], minlength=n_pred)
            big = int(np.sum((counts >= piece_min_pts) | (counts >= piece_min_frac * m)))
            # Note: even if every piece has >=12 pts, count at least 1 for detected wire
            total_frags_on_det += max(1, big)
            if (not is_c90) and big >= 2:
                split_wires += 1
        else:
            total_frags_on_det += 1

    return {
        'has_gt': 1,
        'n_gt_wires': n_gt,
        'n_eval_gt': eval_gt,
        'n_pred_inst': n_pred,
        'n_matched_inst': matched_inst,
        'complete_90': complete_90,
        'complete_80': complete_80,
        'split_wires': split_wires,
        'missed_wires': missed_wires,
        'detected_gt': detected_gt,
        'total_frags_on_det': total_frags_on_det,
        'cross_wire_inst': cross_wire_inst,
        'empty_fp_inst': 0,
        'empty_fp_arc': 0.0,
        'n_pred_pts': int(len(all_pred_pts)),
        'n_gt_pts': int(len(all_gt_pts)),
        'p_hit_1': int((p2g_d <= 1.0).sum()), 'g_hit_1': int((g2p_d <= 1.0).sum()),
        'p_hit_2': int((p2g_d <= 2.0).sum()), 'g_hit_2': int((g2p_d <= 2.0).sum()),
        'p_hit_4': int((p2g_d <= 4.0).sum()), 'g_hit_4': int((g2p_d <= 4.0).sum()),
        'p2g_dists': p2g_d.astype(np.float32),
        'g2p_dists': g2p_d.astype(np.float32),
    }


def aggregate_instance_quality(rows: Sequence[Dict], include_dists: bool = True) -> Dict:
    cab = [r for r in rows if r['has_gt'] == 1]
    emp = [r for r in rows if r['has_gt'] == 0]
    n_imgs = max(1, len(cab))
    n_eval = max(1, sum(r['n_eval_gt'] for r in cab))
    n_gt_all = sum(r['n_gt_wires'] for r in cab)
    n_pred_all = sum(r['n_pred_inst'] for r in cab)
    n_matched = max(1, sum(r['n_matched_inst'] for r in cab))
    n_det = max(1, sum(r['detected_gt'] for r in cab))
    tot_p = max(1, sum(r['n_pred_pts'] for r in cab))
    tot_g = max(1, sum(r['n_gt_pts'] for r in cab))

    def _f1(ph, gh):
        p = 100.0 * ph / tot_p
        rc = 100.0 * gh / tot_g
        return round(2.0 * p * rc / max(p + rc, 1e-9), 2)

    out = {
        'n_images_gt': len(cab),
        'n_images_empty': len(emp),
        'total_gt_wires': int(n_gt_all),
        'total_eval_gt': int(sum(r['n_eval_gt'] for r in cab)),
        'mean_gt_inst': round(n_gt_all / n_imgs, 2),
        'mean_pred_inst': round(n_pred_all / n_imgs, 2),
        'inst_ratio': round(n_pred_all / max(1, n_gt_all), 2),
        'complete_90': int(sum(r['complete_90'] for r in cab)),
        'complete_90_pct': round(100.0 * sum(r['complete_90'] for r in cab) / n_eval, 2),
        'complete_80': int(sum(r['complete_80'] for r in cab)),
        'complete_80_pct': round(100.0 * sum(r['complete_80'] for r in cab) / n_eval, 2),
        'split_wires': int(sum(r['split_wires'] for r in cab)),
        'split_rate_pct': round(100.0 * sum(r['split_wires'] for r in cab) / n_eval, 2),
        'mean_frags_per_det': round(sum(r['total_frags_on_det'] for r in cab) / n_det, 2),
        'missed_wires': int(sum(r['missed_wires'] for r in cab)),
        'cross_wire_inst': int(sum(r['cross_wire_inst'] for r in cab)),
        'cross_wire_rate_pct': round(100.0 * sum(r['cross_wire_inst'] for r in cab) / n_matched, 2),
        'pt_f1_1': _f1(sum(r['p_hit_1'] for r in cab), sum(r['g_hit_1'] for r in cab)),
        'pt_f1_2': _f1(sum(r['p_hit_2'] for r in cab), sum(r['g_hit_2'] for r in cab)),
        'pt_f1_4': _f1(sum(r['p_hit_4'] for r in cab), sum(r['g_hit_4'] for r in cab)),
        'empty_fp_inst': int(sum(r['empty_fp_inst'] for r in emp)),
        'empty_fp_arc': round(sum(r['empty_fp_arc'] for r in emp), 1),
    }
    if include_dists:
        p2g = np.concatenate([r['p2g_dists'] for r in cab if len(r['p2g_dists'])]) if cab else np.zeros(0)
        g2p = np.concatenate([r['g2p_dists'] for r in cab if len(r['g2p_dists'])]) if cab else np.zeros(0)
        out.update({
            'p2g_med': round(float(np.median(p2g)), 3) if len(p2g) else float('nan'),
            'p2g_p90': round(float(np.quantile(p2g, 0.90)), 3) if len(p2g) else float('nan'),
            'g2p_med': round(float(np.median(g2p)), 3) if len(g2p) else float('nan'),
            'g2p_p90': round(float(np.quantile(g2p, 0.90)), 3) if len(g2p) else float('nan'),
        })
    return out


# ---------------------------------------------------------------------------
# Multi-color instance rendering utilities
# ---------------------------------------------------------------------------
# 24 high-contrast maximally distinguishable categorical RGB colors
PALETTE_24 = [
    (255, 89, 94),   (255, 202, 58),  (138, 201, 38),  (25, 130, 196),
    (180, 100, 255), (255, 146, 76),  (50, 235, 210),  (255, 110, 199),
    (190, 245, 70),  (110, 195, 255), (255, 175, 204), (165, 255, 190),
    (255, 230, 128), (160, 140, 255), (75, 225, 130),  (255, 120, 120),
    (90, 240, 255),  (255, 180, 90),  (210, 130, 255), (140, 215, 110),
    (100, 160, 255), (245, 100, 150), (220, 220, 90),  (120, 255, 230),
]

FONT_REG = Path(r'C:\Windows\Fonts\msyh.ttc')
FONT_BOLD = Path(r'C:\Windows\Fonts\msyhbd.ttc')


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    fp = FONT_BOLD if (bold and FONT_BOLD.exists()) else FONT_REG
    return ImageFont.truetype(str(fp), size=size)


def sort_groups_spatially(groups: Sequence[Sequence[np.ndarray]]) -> List[Sequence[np.ndarray]]:
    def _key(grp):
        pts = [np.asarray(p, float) for p in grp if len(p) > 0]
        if not pts:
            return (1e9, 1e9)
        cat = np.concatenate(pts, axis=0)
        return (float(np.median(cat[:, 1])), float(np.median(cat[:, 0])))
    return sorted([g for g in groups if any(len(p) > 0 for p in g)], key=_key)


def _draw_dashed_polyline(dr: ImageDraw.ImageDraw, pts: np.ndarray, color: Tuple[int, int, int], width: int = 2, dash: float = 7.0, gap: float = 5.0):
    if len(pts) < 2:
        return
    sp, _ = sample_line(pts, spacing=1.0)
    step = dash + gap
    for i in range(len(sp) - 1):
        if (i % step) < dash:
            dr.line([(float(sp[i, 0]), float(sp[i, 1])), (float(sp[i + 1, 0]), float(sp[i + 1, 1]))], fill=color, width=width)


def render_multicolor_instances(
    rgb: np.ndarray,
    groups: Sequence[Sequence[np.ndarray]],
    line_w: int = 3,
    dim: float = 0.60,
    hidden_bridges: Optional[Sequence[Dict]] = None,
    bridge_colors: Optional[Dict[int, Tuple[int, int, int]]] = None,
    draw_endpoints: bool = False,
    draw_band: bool = False,
    occlusion_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
) -> Image.Image:
    """Render each wire instance in a distinct bright color on a darkened RGB background."""
    base = np.clip(rgb.astype(np.float32) * dim, 0, 255).astype(np.uint8)
    img = Image.fromarray(base).convert('RGBA')

    sorted_grps = sort_groups_spatially(groups)

    # Optional translucent 90% conformal uncertainty bands underneath solid/dashed lines
    if draw_band and hidden_bridges:
        ov = Image.new('RGBA', img.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for bi, hb in enumerate(hidden_bridges):
            pts = np.asarray(hb.get('bridge_xy', hb.get('cat_pts', [])), dtype=np.float32)
            sig = np.asarray(hb.get('sigma90_px', []), dtype=np.float32)
            if len(pts) < 2 or len(sig) != len(pts):
                continue
            tang = np.gradient(pts, axis=0)
            nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
            upper = pts + nrm * sig[:, None]
            lower = (pts - nrm * sig[:, None])[::-1]
            poly = [(float(x), float(y)) for x, y in np.concatenate([upper, lower], axis=0)]
            col = bridge_colors.get(bi, (255, 220, 80)) if bridge_colors else (255, 220, 80)
            od.polygon(poly, fill=(*col, 72))
        img = Image.alpha_composite(img, ov)

    dr = ImageDraw.Draw(img)

    # Optional occlusion highlight rectangles (subtle yellow outline)
    if occlusion_boxes:
        for (x1, y1, x2, y2) in occlusion_boxes:
            dr.rectangle([x1, y1, x2, y2], outline=(255, 225, 90, 200), width=2)

    # Draw solid visible segments (with dark halo for crispness on bright clouds/towers)
    for gi, grp in enumerate(sorted_grps):
        col = PALETTE_24[gi % len(PALETTE_24)]
        for p in grp:
            pts = np.asarray(p, dtype=np.float32)
            if len(pts) < 2:
                continue
            xy = [(float(x), float(y)) for x, y in pts]
            dr.line(xy, fill=(8, 12, 18, 190), width=line_w + 2, joint='curve')
            dr.line(xy, fill=(*col, 255), width=line_w, joint='curve')
            if draw_endpoints:
                r = max(2, line_w)
                for ex, ey in (xy[0], xy[-1]):
                    dr.ellipse([ex - r, ey - r, ex + r, ey + r], fill=(*col, 255), outline=(10, 14, 22, 255), width=1)

    # Draw hidden/occluded bridges in dashed lines of the matching instance color
    if hidden_bridges:
        for bi, hb in enumerate(hidden_bridges):
            pts = np.asarray(hb.get('bridge_xy', hb.get('cat_pts', [])), dtype=np.float32)
            if len(pts) < 2:
                continue
            col = bridge_colors.get(bi, (255, 235, 110)) if bridge_colors else (255, 235, 110)
            _draw_dashed_polyline(dr, pts, (*col, 255), width=max(2, line_w), dash=6.0, gap=4.0)

    return img.convert('RGB')


def match_bridge_colors(groups: Sequence[Sequence[np.ndarray]], hidden_bridges: Sequence[Dict]) -> Dict[int, Tuple[int, int, int]]:
    """Assign each hidden bridge the exact RGB color of its spatially sorted instance."""
    sorted_grps = sort_groups_spatially(groups)
    trees = []
    for grp in sorted_grps:
        pts = _sample_group(grp, spacing=2.0)
        trees.append(cKDTree(pts) if len(pts) else None)
    out = {}
    for bi, hb in enumerate(hidden_bridges):
        pts = np.asarray(hb.get('bridge_xy', hb.get('cat_pts', [])), dtype=np.float32)
        if len(pts) < 2:
            continue
        ends = np.stack([pts[0], pts[-1]], axis=0)
        best_gi, best_d = 0, 1e9
        for gi, tr in enumerate(trees):
            if tr is None:
                continue
            d = float(tr.query(ends)[0].mean())
            if d < best_d:
                best_d, best_gi = d, gi
        out[bi] = PALETTE_24[best_gi % len(PALETTE_24)]
    return out


def draw_badge(img: Image.Image, text: str, pos: Tuple[int, int] = (8, 8), font_size: int = 15, text_color=(245, 250, 255, 255)) -> Image.Image:
    font = get_font(font_size, bold=True)
    ov = Image.new('RGBA', img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    x, y = pos
    d.rounded_rectangle([x - 4, y - 3, x + tw + 10, y + th + 7], radius=5, fill=(8, 14, 22, 212))
    d.text((x + 3, y), text, font=font, fill=text_color)
    return Image.alpha_composite(img.convert('RGBA'), ov).convert('RGB')


def compose_grid(
    title: str,
    headers: Sequence[str],
    rows: Sequence[Tuple[str, Sequence[Image.Image]]],
    out_path: Path,
    panel_w: int = 440,
    subtitle: str = '',
    pad: int = 10,
    bg_color=(15, 23, 35),
):
    ft = get_font(24, bold=True)
    fs = get_font(15, bold=False)
    fh = get_font(17, bold=True)
    fr = get_font(16, bold=True)

    ncols = len(headers)
    norm_rows = []
    for lbl, ims in rows:
        rs = []
        for im in ims:
            ow, oh = im.size
            rs.append(im.resize((panel_w, int(round(oh * panel_w / ow))), Image.Resampling.LANCZOS))
        norm_rows.append((lbl, rs))

    title_h = 46 + (24 if subtitle else 0)
    header_h = 34
    row_lbl_h = 28
    tw = pad + ncols * (panel_w + pad)
    th = title_h + header_h + sum(row_lbl_h + max(im.height for im in ims) + pad for _, ims in norm_rows) + pad
    canvas = Image.new('RGB', (tw, th), bg_color)
    dr = ImageDraw.Draw(canvas)
    dr.text((pad + 4, 10), title, font=ft, fill=(240, 247, 255))
    if subtitle:
        dr.text((pad + 4, 42), subtitle, font=fs, fill=(175, 198, 220))

    y = title_h
    for ci, h in enumerate(headers):
        dr.text((pad + ci * (panel_w + pad) + 6, y + 4), h, font=fh, fill=(92, 230, 212))
    y += header_h

    for lbl, ims in norm_rows:
        dr.text((pad + 4, y + 3), lbl, font=fr, fill=(224, 235, 246))
        y += row_lbl_h
        for ci, im in enumerate(ims):
            canvas.paste(im, (pad + ci * (panel_w + pad), y))
        y += max(im.height for im in ims) + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f'[grid] saved {out_path} ({canvas.size[0]}x{canvas.size[1]})', flush=True)


# ---------------------------------------------------------------------------
# Deterministic self-tests
# ---------------------------------------------------------------------------
def self_test():
    # 1. Structure-tensor tangent direction on horizontal, vertical, and 45-deg lines
    for name, p1, p2, exp_d0, exp_d1 in [
        ('horiz', (10, 50), (90, 50), 1.0, 0.0),
        ('vert', (50, 10), (50, 90), -1.0, 0.0),
        ('diag45', (15, 15), (85, 85), 0.0, 1.0),
    ]:
        canvas = np.zeros((100, 100), dtype=np.float32)
        cv2.line(canvas, p1, p2, 1.0, 2)
        maps = prob_to_maps(canvas)
        d0 = float(maps['direction'][0, 50, 50])
        d1 = float(maps['direction'][1, 50, 50])
        assert abs(d0 - exp_d0) < 0.08 and abs(d1 - exp_d1) < 0.08, (name, d0, d1, exp_d0, exp_d1)
    print('[PASS] structure-tensor orientation test (horiz/vert/diag45)')

    # 2. Perfect 1-to-1 parallel wires spaced 5 px apart
    w1 = sample_line(np.array([[10, 40], [110, 40]], float), 1.0)[0]
    w2 = sample_line(np.array([[10, 45], [110, 45]], float), 1.0)[0]
    r1 = score_instance_quality([[w1], [w2]], [w1, w2], tol=4.0)
    assert r1['complete_90'] == 2 and r1['split_wires'] == 0 and r1['cross_wire_inst'] == 0, r1
    print('[PASS] parallel wires 5px apart clean separation')

    # 3. One wire split into two halves
    h1 = sample_line(np.array([[10, 40], [55, 40]], float), 1.0)[0]
    h2 = sample_line(np.array([[65, 40], [110, 40]], float), 1.0)[0]
    r2 = score_instance_quality([[h1], [h2]], [w1], tol=4.0)
    assert r2['complete_90'] == 0 and r2['split_wires'] == 1 and r2['cross_wire_inst'] == 0, r2
    print('[PASS] single wire split into 2 fragments')

    # 4. Two parallel wires merged into a single U-turn/zigzag path
    zig = np.concatenate([w1[:70], w2[70:][::-1]], axis=0)
    r3 = score_instance_quality([[zig]], [w1, w2], tol=4.0)
    assert r3['cross_wire_inst'] == 1 and r3['complete_90'] == 0, r3
    print('[PASS] parallel wires merged into single cross-wire path')

    # 5. Two crossing wires (X-shape) cleanly predicted as 2 separate lines
    x1 = sample_line(np.array([[10, 10], [110, 110]], float), 1.0)[0]
    x2 = sample_line(np.array([[10, 110], [110, 10]], float), 1.0)[0]
    r4 = score_instance_quality([[x1], [x2]], [x1, x2], tol=4.0)
    assert r4['complete_90'] == 2 and r4['split_wires'] == 0 and r4['cross_wire_inst'] == 0, r4
    print('[PASS] crossing X-shape cleanly separated (0 cross-wire FP)')

    # 6. SegFormer-B0 loader check
    m = build_segformer_b0(pretrained_init=True)
    n_params = sum(p.numel() for p in m.parameters())
    assert 3.5e6 < n_params < 4.0e6, n_params
    print(f'[PASS] SegFormer-B0 loaded cleanly ({n_params/1e6:.3f}M params)')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        self_test()
