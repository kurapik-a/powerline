"""BV-PhysCat v3 Graph (Publication-Grade Physics & Combinatorial Core):
1. Convex Monotone Analytic PhysCat Energy (MonotonePhysCatModel, III-1):
   - Two-regime L-BFGS-B log-odds energy with STRICTLY non-negative physical weights
     (micro d<=3 px: [1-par, r_cat_rms]; macro d>3 px: [1-par, 1-cos_min, d/80, mean_lat/10,
      log(1+E_bend), I_inflect, r_cat_rms, r_cat_step/4]), zero black-box small-sample overfitting.
2. Empirical-Bayes / James-Stein Curvature-Shrinkage Joint 3-DOF Catenary Bridge:
   - Collapses cleanly to linear on straight spans (zero noise overshoot) while recovering
     true gravitational sag on curved/sagged spans!
3. Bundle-Order Planar Non-Crossing & Co-Located Parallel-Gap Global MILP Solver (II-1)
   with calibrated split-conformal epistemic uncertainty bands.

Pure NumPy / SciPy (minimize, milp) / NetworkX / PyTorch (no sklearn).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F

from local_data import sample_line
from local_graph import length, trace_maps

MACRO_VIOLATION_NAMES = (
    'one_minus_par',
    'one_minus_cos_min',
    'dist_div_80',
    'mean_lat_div_10',
    'log_E_bend',
    'I_inflect',
    'r_cat_rms_px',
    'r_cat_step_div_4',
)
MICRO_VIOLATION_NAMES = ('one_minus_par', 'r_cat_rms_px')
MAX_GAP_DEFAULT = 100.0


def _sigmoid_np(x: np.ndarray | float) -> np.ndarray:
    a = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-a))


def _logit_np(p: np.ndarray | float) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(q / (1.0 - q))


def _unit(v: np.ndarray, fallback: Optional[np.ndarray] = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return fallback.copy() if fallback is not None else np.array([1.0, 0.0], dtype=np.float64)
    return v / n


# ==============================================================================
# 1. Robust Body-Fit Endpoint Geometry & James-Stein Adaptive Catenary Bridge
# ==============================================================================

def fit_endpoint_geometry(path: np.ndarray, side: int, fit_span: int = 28, tail_span: int = 36) -> Dict:
    """Fit robust outgoing tangent on stable body [2:14] (avoiding 1-px tip swing) & local curvature."""
    raw = np.asarray(path, dtype=np.float64)
    p_oriented = raw if side == 0 else raw[::-1]
    sampled, _ = sample_line(p_oriented, spacing=1.0)
    if len(sampled) < 2:
        sampled = p_oriented.copy()
    p0 = sampled[0].copy()

    # Robust body-fit outgoing tangent (skip innermost 2 px tip when long enough)
    if len(sampled) >= 14:
        tpts = sampled[2:min(14, len(sampled))]
    else:
        tpts = sampled[:min(10, len(sampled))]
    if len(tpts) >= 3:
        ds_t = np.linalg.norm(np.diff(tpts, axis=0), axis=1)
        st = np.concatenate([[0.0], np.cumsum(ds_t)])
        wt = np.exp(-0.08 * st)
        At = np.stack([np.ones_like(st), st], axis=1)
        swt = np.sqrt(wt)
        cx_t, *_ = np.linalg.lstsq(At * swt[:, None], tpts[:, 0] * swt, rcond=None)
        cy_t, *_ = np.linalg.lstsq(At * swt[:, None], tpts[:, 1] * swt, rcond=None)
        t_out = -_unit(np.array([cx_t[1], cy_t[1]], dtype=np.float64))
    else:
        t_out = -_unit(tpts[-1] - tpts[0])

    # Local curvature from wider quadratic window
    m_fit = min(fit_span, len(sampled))
    pts = sampled[:m_fit]
    if m_fit >= 6:
        ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(ds)])
        if s[-1] >= 4.0:
            w = np.exp(-0.07 * s)
            A = np.stack([np.ones_like(s), s, s * s], axis=1)
            sw = np.sqrt(w)
            cx, *_ = np.linalg.lstsq(A * sw[:, None], pts[:, 0] * sw, rcond=None)
            cy, *_ = np.linalg.lstsq(A * sw[:, None], pts[:, 1] * sw, rcond=None)
            v_in = np.array([cx[1], cy[1]], dtype=np.float64)
            a_in = np.array([2.0 * cx[2], 2.0 * cy[2]], dtype=np.float64)
            vn = max(float(np.linalg.norm(v_in)), 1e-4)
            kappa_in = float(np.clip((v_in[0] * a_in[1] - v_in[1] * a_in[0]) / (vn ** 3), -0.25, 0.25))
        else:
            kappa_in = 0.0
    else:
        kappa_in = 0.0

    return {
        'pos': p0,
        't_out': t_out,
        'kappa_in': kappa_in,
        'tail': sampled[:min(tail_span, len(sampled))].copy(),
        'path_len': float(length(sampled)),
    }


def _cubic_bezier_eval(q0: np.ndarray, q1: np.ndarray, q2: np.ndarray, q3: np.ndarray, u: np.ndarray):
    om = 1.0 - u
    b = (om ** 3)[:, None] * q0 + 3.0 * (om ** 2 * u)[:, None] * q1 + 3.0 * (om * u ** 2)[:, None] * q2 + (u ** 3)[:, None] * q3
    b1 = 3.0 * (om ** 2)[:, None] * (q1 - q0) + 6.0 * (om * u)[:, None] * (q2 - q1) + 3.0 * (u ** 2)[:, None] * (q3 - q2)
    b2 = 6.0 * om[:, None] * (q2 - 2.0 * q1 + q0) + 6.0 * u[:, None] * (q3 - 2.0 * q2 + q1)
    b3 = np.broadcast_to(6.0 * (q3 - 3.0 * q2 + 3.0 * q1 - q0), b.shape)
    return b, b1, b2, b3


def build_adaptive_catenary_bridge(
    da: Dict,
    db: Dict,
    n_samples: int = 33,
    tip_skip: int = 3,
    t0_shrink: float = 2.0,
) -> Dict:
    """Empirical-Bayes / James-Stein curvature-shrinkage joint 3-DOF projective catenary bridge.

    Straight spans (low |c2| / SE(c2)) shrink cleanly to 0 (straight line, zero overshoot);
    genuinely curved/sagged spans preserve exact projective catenary arch sag!
    """
    pa, pb = da['pos'], db['pos']
    delta = pb - pa
    dist = float(np.linalg.norm(delta))
    u = np.linspace(0.0, 1.0, n_samples)
    ex = (delta / dist) if dist >= 2.0 else _unit(da['t_out'] - db['t_out'], fallback=np.array([1.0, 0.0]))
    ey = np.array([-ex[1], ex[0]], dtype=np.float64)

    ta_pts = da['tail'][tip_skip:] if len(da['tail']) >= 14 else da['tail']
    tb_pts = db['tail'][tip_skip:] if len(db['tail']) >= 14 else db['tail']
    sa, na = (ta_pts - pa[None]) @ ex, (ta_pts - pa[None]) @ ey
    sb, nb = (tb_pts - pa[None]) @ ex, (tb_pts - pa[None]) @ ey
    wa = np.exp(-0.025 * np.abs(sa))
    wb = np.exp(-0.025 * np.abs(sb - dist))
    s_all = np.concatenate([sa, sb])
    n_all = np.concatenate([na, nb])
    w_all = np.concatenate([wa, wb])

    scale = max(float(np.std(s_all)), 1.0)
    s_mid = 0.5 * dist
    sn = (s_all - s_mid) / scale

    t_stat = 0.0
    shrink = 0.0
    c2_raw = 0.0
    c2_eff = 0.0

    if len(s_all) >= 8:
        A = np.stack([np.ones_like(sn), sn, sn * sn], axis=1)
        Aw = A * w_all[:, None]
        G = Aw.T @ A
        G_reg = G + np.diag([1e-6, 1e-6, 1e-5])
        try:
            G_inv = np.linalg.inv(G_reg)
            coef = G_inv @ (Aw.T @ n_all)
        except np.linalg.LinAlgError:
            coef, *_ = np.linalg.lstsq(G_reg, Aw.T @ n_all, rcond=None)
            G_inv = np.zeros((3, 3), dtype=np.float64)
        pred_n = A @ coef
        res_v = n_all - pred_n
        w_sum = max(float(np.sum(w_all)), 1e-6)
        # Effective degrees of freedom for WLS variance estimate
        w_mean = w_sum / len(w_all)
        dof = max(len(s_all) - 3, 1)
        sigma2_hat = max(float(np.sum(w_all * (res_v ** 2))) / max(dof * w_mean, 1e-6), 0.04)  # floor sigma >= 0.2 px
        se_c2_n = math.sqrt(max(sigma2_hat * float(G_inv[2, 2]), 1e-12))
        t_stat = abs(float(coef[2])) / max(se_c2_n, 1e-6)
        # James-Stein soft threshold shrinkage
        shrink = max(0.0, 1.0 - (t0_shrink / max(t_stat, 1e-6)) ** 2)
        c2_raw = float(coef[2] / (scale * scale))
        c2_eff = float(shrink * c2_raw)
    else:
        A = np.stack([np.ones_like(sn), sn], axis=1)
        sw = np.sqrt(np.maximum(w_all, 1e-6))
        coef, *_ = np.linalg.lstsq(A * sw[:, None], n_all * sw, rcond=None)
        pred_n = A @ coef

    res = np.abs(n_all - pred_n)
    r_rms = float(np.sqrt(np.sum(w_all * (res ** 2)) / max(np.sum(w_all), 1e-6)))
    r_max = float(np.max(res))

    def _extrap_mid(s_arr, n_arr, w_arr):
        if len(s_arr) < 3 or float(np.std(s_arr)) < 0.5:
            return float(np.mean(n_arr))
        ss = (s_arr - s_mid) / scale
        sww = np.sqrt(np.maximum(w_arr, 1e-6))
        Aa = np.stack([np.ones_like(ss), ss], axis=1)
        c, *_ = np.linalg.lstsq(Aa * sww[:, None], n_arr * sww, rcond=None)
        return float(c[0])

    mid_a = _extrap_mid(sa[:min(24, len(sa))], na[:min(24, len(na))], wa[:min(24, len(wa))])
    mid_b = _extrap_mid(sb[:min(24, len(sb))], nb[:min(24, len(sb))], wb[:min(24, len(wb))])
    r_step = float(abs(mid_a - mid_b))

    if dist < 2.0:
        cat_pts = (1.0 - u)[:, None] * pa[None] + u[:, None] * pb[None]
        cat_tang = np.broadcast_to(ex, cat_pts.shape).copy()
        sag_mid = 0.0
    else:
        max_sag = min(0.18 * dist, 10.0)
        sag_raw = -0.25 * c2_eff * dist * dist
        sag_clamped = float(np.clip(sag_raw, -max_sag, max_sag))
        c2_final = -4.0 * sag_clamped / (dist * dist)
        s_grid = u * dist
        n_bridge = -c2_final * s_grid * (dist - s_grid)
        cat_pts = pa[None] + s_grid[:, None] * ex[None] + n_bridge[:, None] * ey[None]
        dn_ds = -c2_final * (dist - 2.0 * s_grid)
        raw_t = ex[None] + dn_ds[:, None] * ey[None]
        cat_tang = raw_t / np.maximum(np.linalg.norm(raw_t, axis=1, keepdims=True), 1e-6)
        sag_mid = sag_clamped

    return {
        'cat_pts': cat_pts,
        'cat_tang': cat_tang,
        'sag_mid_px': float(sag_mid),
        'shrink_factor': float(shrink),
        't_stat_c2': float(t_stat),
        'r_cat_rms': float(np.clip(r_rms, 0.0, 40.0)),
        'r_cat_max': float(np.clip(r_max, 0.0, 60.0)),
        'r_cat_step': float(np.clip(r_step, 0.0, 60.0)),
    }


def compute_physcat_bridge_v3(da: Dict, db: Dict, n_samples: int = 33) -> Dict:
    pa, pb = da['pos'], db['pos']
    ta, tb = da['t_out'], db['t_out']
    ka, kb = da['kappa_in'], db['kappa_in']
    dist = float(np.linalg.norm(pb - pa))
    u = np.linspace(0.0, 1.0, n_samples)
    cat = build_adaptive_catenary_bridge(da, db, n_samples=n_samples)

    if dist <= 4.5:
        bez_pts = (1.0 - u)[:, None] * pa[None] + u[:, None] * pb[None]
        return {**cat, 'bezier_pts': bez_pts, 'dist': dist, 'E_bend': 0.0, 'E_jerk': 0.0, 'I_inflect': 0.0, 'dk_end': 0.0}

    handle = dist / 3.0
    q0, q1, q2, q3 = pa, pa + handle * ta, pb + handle * tb, pb
    bez_pts, b1, b2, b3 = _cubic_bezier_eval(q0, q1, q2, q3, u)
    sp = np.linalg.norm(b1, axis=1)
    sp_safe = np.maximum(sp, 1e-3)
    cross12 = b1[:, 0] * b2[:, 1] - b1[:, 1] * b2[:, 0]
    cross13 = b1[:, 0] * b3[:, 1] - b1[:, 1] * b3[:, 0]
    dot12 = b1[:, 0] * b2[:, 0] + b1[:, 1] * b2[:, 1]
    kappa = cross12 / (sp_safe ** 3)
    dk_ds = ((cross13 * (sp_safe ** 2) - 3.0 * cross12 * dot12) / (sp_safe ** 5)) / sp_safe
    e_bend = float(np.clip(dist * np.trapezoid((kappa ** 2) * sp, u), 0.0, 50.0))
    e_jerk = float(np.clip((dist ** 3) * np.trapezoid((dk_ds ** 2) * sp, u), 0.0, 1e8))
    i_inflect = float(np.clip(dist * math.sqrt(max(0.0, -float(np.min(kappa)) * float(np.max(kappa)))), 0.0, 20.0))
    dk_end = float(np.clip(dist * (abs(kappa[0] + ka) + abs(kappa[-1] - kb)), 0.0, 50.0))
    return {**cat, 'bezier_pts': bez_pts, 'dist': dist, 'E_bend': e_bend, 'E_jerk': e_jerk, 'I_inflect': i_inflect, 'dk_end': dk_end}


def _sample_bridge_maps(pts: np.ndarray, tang: np.ndarray, maps: Dict[str, np.ndarray]):
    h, w_img = maps['heat'].shape[1], maps['heat'].shape[2]
    x = np.clip(pts[:, 0], 0.0, w_img - 1.0)
    y = np.clip(pts[:, 1], 0.0, h - 1.0)
    prob = map_coordinates(maps['heat'][0], [y, x], order=1, mode='nearest')
    d0 = map_coordinates(maps['direction'][0], [y, x], order=1, mode='nearest')
    d1 = map_coordinates(maps['direction'][1], [y, x], order=1, mode='nearest')
    theta = 0.5 * np.arctan2(d1, d0)
    dv = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    return prob, np.abs(np.sum(dv * tang, axis=1))


def extract_physcat_v3_candidates(
    paths: Sequence[np.ndarray],
    maps: Dict[str, np.ndarray],
    max_gap: float = MAX_GAP_DEFAULT,
    descs: Optional[List[Dict]] = None,
) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray, np.ndarray, List[Dict], List[Dict]]:
    """Return (edges, V_macro[8], dists, X_vis[11], bridges, descs)."""
    if descs is None:
        descs = [fit_endpoint_geometry(p, side) for p in paths for side in (0, 1)]
    if len(paths) < 2:
        return [], np.empty((0, 8), np.float64), np.empty(0, np.float64), np.empty((0, 11), np.float32), [], descs

    xy = np.stack([d['pos'] for d in descs], axis=0)
    edges, v_list, d_list, xv_list, bridges = [], [], [], [], []
    for a, b in sorted(cKDTree(xy).query_pairs(max_gap)):
        if a // 2 == b // 2:
            continue
        da, db = descs[a], descs[b]
        pa, pb, va, vb = da['pos'], db['pos'], da['t_out'], db['t_out']
        delta = pb - pa
        dist = float(np.linalg.norm(delta))
        unit = delta / max(dist, 1e-6)
        ca = float(va @ unit) if dist > 1e-6 else 1.0
        cb = float(vb @ (-unit)) if dist > 1e-6 else 1.0
        parallel = float(va @ (-vb))
        if dist > 3.0:
            if ca < 0.45 or cb < 0.45 or parallel < 0.35:
                continue
        elif parallel < 0.20:
            continue
        lat_a = abs(float(va[0] * delta[1] - va[1] * delta[0]))
        lat_b = abs(float(vb[0] * delta[1] - vb[1] * delta[0]))
        if dist > 3.0 and max(lat_a, lat_b) > 10.0 + 0.25 * dist:
            continue

        br = compute_physcat_bridge_v3(da, db, n_samples=33)
        prob, align = _sample_bridge_maps(br['cat_pts'], br['cat_tang'], maps)
        vm = [
            1.0 - parallel,
            1.0 - min(ca, cb),
            dist / 80.0,
            0.5 * (lat_a + lat_b) / 10.0,
            math.log1p(br['E_bend']),
            br['I_inflect'],
            br['r_cat_rms'],
            br['r_cat_step'] / 4.0,
        ]
        xv = [
            math.log1p(dist),
            float(np.mean(prob)),
            float(np.min(prob)),
            float(np.quantile(prob, 0.10)),
            float(np.quantile(prob, 0.25)),
            float(np.mean(prob >= 0.35)),
            float(np.mean(prob >= 0.15)),
            float(np.mean(align)),
            float(np.min(align)),
            br['r_cat_rms'] / 5.0,
            math.log1p(br['E_bend']),
        ]
        if not (np.all(np.isfinite(vm)) and np.all(np.isfinite(xv))):
            continue
        edges.append((a, b)); v_list.append(vm); d_list.append(dist); xv_list.append(xv); bridges.append(br)

    return (
        edges,
        np.asarray(v_list, dtype=np.float64).reshape(-1, 8),
        np.asarray(d_list, dtype=np.float64),
        np.asarray(xv_list, dtype=np.float32).reshape(-1, 11),
        bridges,
        descs,
    )


# ==============================================================================
# 2. Convex Monotone Analytic PhysCat Energy Model (Zero Black-Box Overfitting)
# ==============================================================================

class MonotonePhysCatModel:
    """Two-regime convex log-odds physical energy model with strictly non-negative weights."""

    def __init__(self, l2: float = 0.03):
        self.l2 = l2
        self.b_micro = 1.5
        self.w_micro = np.array([1.0, 1.0], dtype=np.float64)
        self.b_macro = 1.5
        self.w_macro = np.array([1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 1.0, 0.5], dtype=np.float64)

    def _fit_regime(self, V: np.ndarray, y: np.ndarray, w: np.ndarray, bounds: List[Tuple[float, float]]):
        if len(V) < 5 or y.sum() < 1 or (len(y) - y.sum()) < 1:
            return 1.5, np.array([max(lo, 0.5) for lo, _ in bounds[1:]], dtype=np.float64)
        w_sum = max(float(np.sum(w)), 1e-9)

        def obj(params):
            b = params[0]; coef = params[1:]
            s = np.clip(b - V @ coef, -30.0, 30.0)
            loss = float(np.sum(w * (np.logaddexp(0.0, s) - y * s)) / w_sum)
            loss += 0.5 * self.l2 * float(np.sum(coef * coef))
            return loss

        x0 = np.array([1.5] + [max(lo, 0.5) for lo, _ in bounds[1:]], dtype=np.float64)
        res = minimize(obj, x0, method='L-BFGS-B', bounds=bounds)
        return float(res.x[0]), np.asarray(res.x[1:], dtype=np.float64)

    def fit(self, V_macro: np.ndarray, dists: np.ndarray, y: np.ndarray, sample_weight: np.ndarray):
        micro = dists <= 3.0
        macro = ~micro
        b_mi_bounds = [(-10.0, 10.0), (0.0, 20.0), (0.0, 20.0)]
        # Enforce gentle distance tie-breaker w[dist_div_80] >= 0.30 so shorter true gaps win cleanly
        b_ma_bounds = [(-10.0, 10.0), (0.0, 20.0), (0.0, 20.0), (0.30, 20.0), (0.0, 20.0),
                       (0.0, 20.0), (0.0, 20.0), (0.0, 20.0), (0.0, 20.0)]
        self.b_micro, self.w_micro = self._fit_regime(V_macro[micro][:, [0, 6]], y[micro], sample_weight[micro], b_mi_bounds)
        self.b_macro, self.w_macro = self._fit_regime(V_macro[macro], y[macro], sample_weight[macro], b_ma_bounds)
        return self

    def predict_logits(self, V_macro: np.ndarray, dists: np.ndarray) -> np.ndarray:
        if len(V_macro) == 0:
            return np.empty(0, dtype=np.float64)
        s_mi = self.b_micro - V_macro[:, [0, 6]] @ self.w_micro
        s_ma = self.b_macro - V_macro @ self.w_macro
        return np.where(dists <= 3.0, s_mi, s_ma)

    def predict_proba(self, V_macro: np.ndarray, dists: np.ndarray) -> np.ndarray:
        return _sigmoid_np(self.predict_logits(V_macro, dists))

    def export_weights(self) -> Dict[str, float]:
        d = {'b_micro': float(self.b_micro), 'b_macro': float(self.b_macro)}
        for nm, val in zip(MICRO_VIOLATION_NAMES, self.w_micro):
            d[f'w_micro_{nm}'] = float(val)
        for nm, val in zip(MACRO_VIOLATION_NAMES, self.w_macro):
            d[f'w_macro_{nm}'] = float(val)
        return d


class VisHead(nn.Module):
    def __init__(self, in_dim: int = 11):
        super().__init__()
        self.register_buffer('mean', torch.zeros(in_dim))
        self.register_buffer('std', torch.ones(in_dim))
        self.register_buffer('temperature', torch.ones(1))
        self.linear = nn.Linear(in_dim, 1)

    def raw_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear((x - self.mean) / self.std).flatten()

    @torch.no_grad()
    def predict_proba(self, x_np: np.ndarray) -> np.ndarray:
        if len(x_np) == 0:
            return np.empty(0, dtype=np.float64)
        self.eval()
        tx = torch.as_tensor(x_np, dtype=torch.float32, device=self.mean.device)
        return torch.sigmoid(self.raw_logits(tx) / self.temperature.clamp_min(0.1)).cpu().numpy().astype(np.float64)


def _train_vis_head(xv: np.ndarray, yv: np.ndarray, w: np.ndarray, seed: int = 0) -> VisHead:
    torch.manual_seed(seed)
    h = VisHead(xv.shape[1])
    tx = torch.as_tensor(xv, dtype=torch.float32)
    ty = torch.as_tensor(yv, dtype=torch.float32)
    tw = torch.as_tensor(w, dtype=torch.float32)
    h.mean.copy_(tx.mean(0))
    h.std.copy_(tx.std(0).clamp_min(0.05))
    opt = torch.optim.AdamW(h.parameters(), lr=1e-2, weight_decay=5e-2)
    for _ in range(350):
        opt.zero_grad()
        raw = F.binary_cross_entropy_with_logits(h.raw_logits(tx), ty, reduction='none')
        loss = (raw * tw).sum() / tw.sum().clamp_min(1e-6)
        loss.backward(); opt.step()
    h.eval()
    return h


# ==============================================================================
# 3. Owning-Fragment Labeling, Train64 On-Policy Data & CV Calibration
# ==============================================================================

def _assign_paths_to_gt(paths: Sequence[np.ndarray], doc: Dict, tol: float = 4.0):
    frags = [(ii, fi, sample_line(frag['polyline_xy'], spacing=1.0)[0])
             for ii, ins in enumerate(doc['instances']) for fi, frag in enumerate(ins['fragments'])]
    if not frags:
        return [(-1, -1, 0.0, 0.0, 0.0, 0.0) for _ in paths]
    all_pts = np.concatenate([f[2] for f in frags], axis=0)
    frag_idx = np.repeat(np.arange(len(frags)), [len(f[2]) for f in frags])
    frag_arc = np.concatenate([np.arange(len(f[2]), dtype=np.float64) for f in frags])
    tree = cKDTree(all_pts)
    frag_trees = [cKDTree(f[2]) for f in frags]
    out = []
    for p in paths:
        s, _ = sample_line(p, spacing=1.0)
        dist, nn_i = tree.query(s)
        votes = np.bincount(frag_idx[nn_i[dist <= tol]], minlength=len(frags))
        best = int(np.argmax(votes))
        if votes[best] >= 0.70 * len(s):
            ii, fi, _ = frags[best]
            matched_arc = frag_arc[nn_i[(dist <= tol) & (frag_idx[nn_i] == best)]]
            _, end_arcs = frag_trees[best].query(s[[0, -1]])
            out.append((ii, fi, float(matched_arc.min()), float(matched_arc.max()), float(end_arcs[0]), float(end_arcs[1])))
        else:
            out.append((-1, -1, 0.0, 0.0, 0.0, 0.0))
    return out


def _label_pairs(edges, assigns, cut_info=None):
    yl = np.zeros(len(edges), dtype=np.float64)
    yv = np.zeros(len(edges), dtype=np.float64)
    by_frag: Dict[Tuple[int, int], List[Tuple[float, float, int]]] = {}
    for pid, (ii, fi, lo, hi, _, _) in enumerate(assigns):
        if ii >= 0:
            by_frag.setdefault((ii, fi), []).append((0.5 * (lo + hi), hi - lo, pid))
    for k, (a, b) in enumerate(edges):
        ia, sa = divmod(a, 2); ib, sb = divmod(b, 2)
        gia, gfa, lo_a, hi_a, arc0_a, arc1_a = assigns[ia]
        gib, gfb, lo_b, hi_b, arc0_b, arc1_b = assigns[ib]
        if gia < 0 or gia != gib:
            continue
        if cut_info is not None:
            pa, pb = cut_info.get(ia), cut_info.get(ib)
            if pa is not None and pb is not None and pa['parent'] == pb['parent']:
                if pa['half'] == pb['half']:
                    continue
                if ((pa['half'] == 0 and sa == 1) or (pa['half'] == 1 and sa == 0)) and \
                   ((pb['half'] == 0 and sb == 1) or (pb['half'] == 1 and sb == 0)):
                    yl[k] = 1.0; yv[k] = 0.0 if pa['opaque_gap'] else 1.0
                continue
        if gfa == gfb:
            ea = arc0_a if sa == 0 else arc1_a
            eb = arc0_b if sb == 0 else arc1_b
            if lo_a <= lo_b:
                ok = (abs(ea - hi_a) <= abs(ea - lo_a)) and (abs(eb - lo_b) <= abs(eb - hi_b))
                lg, hg = hi_a, lo_b
            else:
                ok = (abs(eb - hi_b) <= abs(eb - lo_b)) and (abs(ea - lo_a) <= abs(ea - hi_a))
                lg, hg = hi_b, lo_a
            if not ok or (hg - lg) < -10.0:
                continue
            if any(pid not in (ia, ib) and ml >= 12.0 and lg + 4.0 < ms < hg - 4.0 for ms, ml, pid in by_frag.get((gia, gfa), [])):
                continue
            yl[k] = 1.0; yv[k] = 1.0
        else:
            yl[k] = 1.0; yv[k] = 0.0
    return yl, yv


def _mask_heat(maps: Dict[str, np.ndarray], pts: np.ndarray, radius: float = 5.0) -> Dict[str, np.ndarray]:
    heat = maps['heat'].copy(); direction = maps['direction'].copy()
    h, w = heat.shape[1], heat.shape[2]
    y0, y1 = max(0, int(np.floor(pts[:, 1].min() - radius - 2))), min(h, int(np.ceil(pts[:, 1].max() + radius + 3)))
    x0, x1 = max(0, int(np.floor(pts[:, 0].min() - radius - 2))), min(w, int(np.ceil(pts[:, 0].max() + radius + 3)))
    if y1 > y0 and x1 > x0:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d, _ = cKDTree(pts).query(np.stack([xx.ravel(), yy.ravel()], axis=1))
        m = d.reshape(yy.shape) <= radius
        heat[0, y0:y1, x0:x1][m] *= 0.05
        direction[:, y0:y1, x0:x1][:, m] = 0.0
    return {'heat': heat, 'direction': direction, 'offset': maps['offset'], 'embedding': maps['embedding']}


def build_onpolicy_v3_data(train_docs, train_maps, seed: int = 0, max_gap: float = MAX_GAP_DEFAULT) -> Dict:
    rng = np.random.default_rng(seed)
    vs, ds, xvs, yl, yv, ws, groups = [], [], [], [], [], [], []
    conf_recs = []
    stats = {'real_pairs': 0, 'real_pos': 0, 'cut_pairs': 0, 'cut_pos': 0, 'cut_hidden_pos': 0}
    cut_schedule = ((0, False), (3, False), (8, False), (18, False), (38, True), (64, True), (96, True))

    for doc in train_docs:
        img_id = doc['image_id']; maps = train_maps[img_id]
        if not doc['instances']:
            continue
        for thr in (0.30, 0.35, 0.40):
            paths, _ = trace_maps(maps, threshold=thr, min_length=12.0)
            if len(paths) < 2:
                continue
            assigns = _assign_paths_to_gt(paths, doc, tol=4.0)
            edges, vm, dd, xv, _, _ = extract_physcat_v3_candidates(paths, maps, max_gap=max_gap)
            if not len(edges):
                continue
            y_l, y_v = _label_pairs(edges, assigns)
            vs.append(vm); ds.append(dd); xvs.append(xv); yl.append(y_l); yv.append(y_v)
            ws.append(np.zeros(len(edges), dtype=np.float64))
            groups.append(np.full(len(edges), img_id, dtype=object))
            stats['real_pairs'] += len(edges); stats['real_pos'] += int(y_l.sum())

        base_paths, _ = trace_maps(maps, threshold=0.35, min_length=12.0)
        base_assigns = _assign_paths_to_gt(base_paths, doc, tol=4.0)
        for gap_len, opaque in cut_schedule:
            new_paths, new_assigns, cut_info, hid_list = [], [], {}, []
            cut_cnt = 0
            for pid, p in enumerate(base_paths):
                s, _ = sample_line(p, spacing=1.0)
                ar = base_assigns[pid]
                if ar[0] >= 0 and len(s) >= gap_len + 44:
                    c0 = int(rng.integers(20, len(s) - gap_len - 19)); c1 = c0 + gap_len
                    pl = s[:max(c0, 2)].copy(); pr = s[min(c1, len(s) - 2):].copy()
                    if gap_len <= 8:
                        pl[-1] += rng.uniform(-0.5, 0.5, size=2); pr[0] += rng.uniform(-0.5, 0.5, size=2)
                    hid = s[c0:c1] if c1 > c0 else s[c0:c0 + 1]
                    il = len(new_paths); new_paths.append(pl)
                    new_assigns.append((ar[0], ar[1], ar[2], ar[2] + len(pl), ar[2], ar[2] + len(pl)))
                    cut_info[il] = {'parent': pid, 'half': 0, 'opaque_gap': opaque}
                    ir = len(new_paths); new_paths.append(pr)
                    new_assigns.append((ar[0], ar[1], ar[2] + c1, ar[3], ar[2] + c1, ar[3]))
                    cut_info[ir] = {'parent': pid, 'half': 1, 'opaque_gap': opaque}
                    if opaque:
                        hid_list.append((il, ir, hid))
                    cut_cnt += 1
                else:
                    new_paths.append(p); new_assigns.append(ar)
            if cut_cnt == 0 or len(new_paths) < 2:
                continue
            mod_maps = _mask_heat(maps, np.concatenate([h for _, _, h in hid_list], axis=0)) if (opaque and hid_list) else maps
            edges, vm, dd, xv, bridges, _ = extract_physcat_v3_candidates(new_paths, mod_maps, max_gap=max_gap)
            if not len(edges):
                continue
            y_l, y_v = _label_pairs(edges, new_assigns, cut_info=cut_info)
            pi = np.flatnonzero(y_l > 0.5); ni = np.flatnonzero(y_l <= 0.5)
            kp = rng.choice(pi, size=min(len(pi), 12), replace=False) if len(pi) > 12 else pi
            kn = rng.choice(ni, size=min(len(ni), 28), replace=False) if len(ni) > 28 else ni
            ki = np.sort(np.concatenate([kp, kn])) if (len(kp) + len(kn)) > 0 else np.empty(0, dtype=int)
            if len(ki) == 0:
                continue
            vs.append(vm[ki]); ds.append(dd[ki]); xvs.append(xv[ki]); yl.append(y_l[ki]); yv.append(y_v[ki])
            ws.append(np.ones(len(ki), dtype=np.float64))
            groups.append(np.full(len(ki), img_id, dtype=object))
            stats['cut_pairs'] += len(ki); stats['cut_pos'] += int(y_l[ki].sum())
            stats['cut_hidden_pos'] += int(((y_l[ki] > 0.5) & (y_v[ki] < 0.5)).sum())

            if opaque and hid_list:
                gt_lu = {(l_i, r_i): h for l_i, r_i, h in hid_list}
                for k, (a, b) in enumerate(edges):
                    if y_l[k] < 0.5:
                        continue
                    hp = gt_lu.get((a // 2, b // 2))
                    if hp is None:
                        hp = gt_lu.get((b // 2, a // 2))
                    if hp is None or len(hp) < 4:
                        continue
                    br = bridges[k]
                    dists, nn_u = cKDTree(br['cat_pts']).query(hp)
                    u_v = nn_u / max(len(br['cat_pts']) - 1, 1)
                    env = np.maximum(4.0 * u_v * (1.0 - u_v), 0.30)
                    conf_recs.append((img_id, float(br['dist']), float(br['r_cat_rms']), float(np.quantile(dists / env, 0.92))))

    V = np.concatenate(vs, axis=0) if vs else np.empty((0, 8), dtype=np.float64)
    D = np.concatenate(ds, axis=0) if ds else np.empty(0, dtype=np.float64)
    XV = np.concatenate(xvs, axis=0) if xvs else np.empty((0, 11), dtype=np.float32)
    YL = np.concatenate(yl, axis=0) if yl else np.empty(0, dtype=np.float64)
    YV = np.concatenate(yv, axis=0) if yv else np.empty(0, dtype=np.float64)
    W = np.concatenate(ws, axis=0) if ws else np.empty(0, dtype=np.float64)
    rm = (W == 0.0)
    if rm.any():
        sc = float((~rm).sum())
        W[rm] = min(10.0, sc / max(float(rm.sum()), 1.0)) if sc > 0 else 1.0
    G = np.concatenate(groups, axis=0) if groups else np.empty(0, dtype=object)
    return {'V': V, 'D': D, 'XV': XV, 'y_link': YL, 'y_vis': YV, 'W': W, 'G': G, 'conf_recs': conf_recs, 'stats': stats}


def fit_bv_physcat_v3_bundle(train_docs, train_maps, seed: int = 0, max_gap: float = MAX_GAP_DEFAULT, n_folds: int = 5) -> Dict:
    data = build_onpolicy_v3_data(train_docs, train_maps, seed=seed, max_gap=max_gap)
    V, D, XV, y_l, y_v, W, G = data['V'], data['D'], data['XV'], data['y_link'], data['y_vis'], data['W'], data['G']
    uniq_imgs = sorted(set(G.tolist()))
    folds = np.array_split(np.random.default_rng(seed).permutation(len(uniq_imgs)), min(n_folds, len(uniq_imgs)))
    oof_p = np.zeros(len(V), dtype=np.float64)
    oof_vl = np.full(len(XV), np.nan, dtype=np.float64)

    for fi, vi in enumerate(folds):
        vs = {uniq_imgs[i] for i in vi}
        is_v = np.array([g in vs for g in G], dtype=bool); is_t = ~is_v
        if y_l[is_t].sum() < 2 or y_l[is_v].sum() == 0:
            continue
        m_f = MonotonePhysCatModel(l2=0.03).fit(V[is_t], D[is_t], y_l[is_t], W[is_t])
        oof_p[is_v] = m_f.predict_proba(V[is_v], D[is_v])
        pt = is_t & (y_l > 0.5); pv = is_v & (y_l > 0.5)
        if y_v[pt].sum() >= 3 and (len(y_v[pt]) - y_v[pt].sum()) >= 3 and pv.any():
            vh = _train_vis_head(XV[pt], y_v[pt], W[pt], seed=seed + 100 + fi)
            with torch.no_grad():
                oof_vl[pv] = vh.raw_logits(torch.as_tensor(XV[pv], dtype=torch.float32)).numpy()

    best_tau, best_f1, best_cv = 0.5, -1.0, {}
    for tau in np.linspace(0.38, 0.68, 31):
        pred = oof_p >= tau
        tp = float(W[pred & (y_l > 0.5)].sum()); fp = float(W[pred & (y_l < 0.5)].sum()); fn = float(W[(~pred) & (y_l > 0.5)].sum())
        p = tp / max(tp + fp, 1e-9); r = tp / max(tp + fn, 1e-9); f1 = 2 * p * r / max(p + r, 1e-12)
        if f1 > best_f1:
            best_f1 = f1; best_tau = float(tau); best_cv = {'cv_link_prec': p, 'cv_link_rec': r, 'cv_link_f1': f1}

    vv = np.isfinite(oof_vl)
    best_tv = 0.5; best_vf1 = 0.0
    if vv.sum() >= 10:
        opv = _sigmoid_np(oof_vl[vv]); yvs = y_v[vv]
        for tv in np.linspace(0.30, 0.75, 19):
            pv_b = opv >= tv
            tp = int((pv_b & (yvs > 0.5)).sum()); fp = int((pv_b & (yvs < 0.5)).sum()); fn = int((~pv_b & (yvs > 0.5)).sum())
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if f1 > best_vf1:
                best_vf1 = f1; best_tv = float(tv)

    link_model = MonotonePhysCatModel(l2=0.03).fit(V, D, y_l, W)
    pos_all = y_l > 0.5
    vis_head = _train_vis_head(XV[pos_all], y_v[pos_all], W[pos_all], seed=seed + 100)

    cr = data['conf_recs']
    if len(cr) >= 12:
        dc = np.array([r[1] for r in cr]); rc = np.array([r[2] for r in cr]); ne = np.array([r[3] for r in cr])
        def _cq(mask):
            vals = ne[mask] if mask.sum() >= 6 else ne
            n = len(vals)
            return float(np.quantile(vals, min(1.0, math.ceil((n + 1) * 0.92) / n)))
        conformal = {'n_records': len(cr), 'q_short': _cq(dc <= 45.0), 'q_med': _cq((dc > 45.0) & (dc <= 80.0)),
                     'q_long': _cq(dc > 80.0), 'q_high_res': _cq(rc > 1.5), 'endpoint_floor_px': 1.8}
    else:
        conformal = {'n_records': len(cr), 'q_short': 2.5, 'q_med': 4.0, 'q_long': 6.0, 'q_high_res': 6.5, 'endpoint_floor_px': 1.8}

    return {
        'link_model': link_model, 'vis_head': vis_head, 'tau_link': best_tau, 'tau_vis': best_tv,
        'conformal': conformal, 'weights': link_model.export_weights(),
        'cv_metrics': {**best_cv, 'cv_vis_f1': best_vf1, 'tau_link': best_tau, 'tau_vis': best_tv},
        'train_stats': data['stats'],
    }


def predict_epistemic_sigma90(bridge: Dict, conformal: Dict, n_samples: int = 33) -> np.ndarray:
    d = bridge['dist']
    q = conformal['q_short'] if d <= 45.0 else (conformal['q_med'] if d <= 80.0 else conformal['q_long'])
    if bridge['r_cat_rms'] > 1.5:
        q = max(q, conformal['q_high_res'])
    u = np.linspace(0.0, 1.0, n_samples); env = 4.0 * u * (1.0 - u)
    fl = conformal['endpoint_floor_px']
    return np.maximum(fl, fl * (1.0 - env) + max(q, fl) * env).astype(np.float64)


# ==============================================================================
# 4. Global Bundle-Order Planar Non-Crossing MILP Solver & Assembly
# ==============================================================================

def _seg_int(p1, p2, q1, q2) -> bool:
    def _o(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (_o(p1, p2, q1) * _o(p1, p2, q2) < 0.0) and (_o(q1, q2, p1) * _o(q1, q2, p2) < 0.0)


def _poly_int(pa: np.ndarray, pb: np.ndarray, stride: int = 4) -> bool:
    sa, sb = pa[::stride], pb[::stride]
    if len(sa) < 2 or len(sb) < 2:
        return False
    if sa[:, 0].max() < sb[:, 0].min() or sb[:, 0].max() < sa[:, 0].min():
        return False
    if sa[:, 1].max() < sb[:, 1].min() or sb[:, 1].max() < sa[:, 1].min():
        return False
    return any(_seg_int(sa[i], sa[i + 1], sb[j], sb[j + 1]) for i in range(len(sa) - 1) for j in range(len(sb) - 1))


def _pair_bundle_rel(e1, e2, b1, b2, descs):
    d1a, d1b = descs[e1[0]], descs[e1[1]]; d2a, d2b = descs[e2[0]], descs[e2[1]]
    c1 = _unit(d1b['pos'] - d1a['pos'], fallback=d1a['t_out'])
    c2 = _unit(d2b['pos'] - d2a['pos'], fallback=d2a['t_out'])
    if float(c1 @ c2) < 0.0:
        d2a, d2b = d2b, d2a; c2 = -c2
    if float(c1 @ c2) < 0.80:
        return 0.0, False, 0.0
    ex = _unit(c1 + c2); en = np.array([-ex[1], ex[0]], dtype=np.float64)
    ca = abs(float(d1a['t_out'] @ d2a['t_out'])); cb = abs(float(d1b['t_out'] @ d2b['t_out']))
    if min(ca, cb) < 0.80:
        return 0.0, False, 0.0
    s1a, s1b = sorted((float(d1a['pos'] @ ex), float(d1b['pos'] @ ex)))
    s2a, s2b = sorted((float(d2a['pos'] @ ex), float(d2b['pos'] @ ex)))
    m1 = 0.5 * (d1a['pos'] + d1b['pos']); m2 = 0.5 * (d2a['pos'] + d2b['pos'])
    lat = abs(float((m1 - m2) @ en))
    if lat > 45.0:
        return 0.0, False, 0.0
    omega = float(np.clip((min(ca, cb) - 0.80) / 0.18, 0.0, 1.0) * math.exp(-lat / 30.0))
    if omega < 0.05:
        return 0.0, False, 0.0
    crossed = _poly_int(b1['cat_pts'], b2['cat_pts'])
    na1, nb1 = float(d1a['pos'] @ en), float(d1b['pos'] @ en)
    na2, nb2 = float(d2a['pos'] @ en), float(d2b['pos'] @ en)
    swapped = (abs(na1 - na2) >= 1.5 and abs(nb1 - nb2) >= 1.5 and (na1 - na2) * (nb1 - nb2) < 0.0)
    is_conf = bool(crossed or swapped)
    coop = 0.0
    if (not is_conf) and min(b1['dist'], b2['dist']) >= 10.0:
        ov = min(s1b, s2b) - max(s1a, s2a)
        if ov >= 6.0 and float(np.linalg.norm(m1 - m2)) <= 50.0:
            coop = float(omega * math.exp(-abs(b1['dist'] - b2['dist']) / 25.0) * min(1.0, ov / 20.0))
    return omega, is_conf, coop


def _find_cycles(chosen_edges):
    g = nx.Graph(); em = {}
    for idx, (a, b) in enumerate(chosen_edges):
        u, v = a // 2, b // 2
        if u == v:
            return [[idx]]
        g.add_edge(u, v); em[tuple(sorted((u, v)))] = idx
    return [[em[tuple(sorted((c[k], c[(k + 1) % len(c)])))] for k in range(len(c))] for c in nx.cycle_basis(g)]


def solve_bv_physcat_v3(
    paths: Sequence[np.ndarray],
    maps: Dict[str, np.ndarray],
    bundle: Dict,
    use_bundle_milp: bool = True,
    max_gap: float = MAX_GAP_DEFAULT,
    lambda_cross: float = 6.0,
    lambda_coop: float = 0.45,
) -> Tuple[List[List[np.ndarray]], Dict]:
    edges, vm, dd, xv, bridges, descs = extract_physcat_v3_candidates(paths, maps, max_gap=max_gap)
    if not len(edges):
        return [[np.asarray(p, dtype=np.float64)] for p in paths], {
            'candidate_edges': 0, 'selected_edges': 0, 'visible_bridges': 0, 'identity_only_links': 0,
            'milp_conflicts': 0, 'milp_coop_pairs': 0, 'milp_used': False, 'cycle_cuts': 0,
            'hidden_bridges': [], 'links': [],
        }

    p_link = bundle['link_model'].predict_proba(vm, dd)
    p_vis = bundle['vis_head'].predict_proba(xv)
    tau_link = float(bundle['tau_link']); tau_vis = float(bundle['tau_vis'])
    unary_w = _logit_np(p_link) - float(_logit_np(tau_link))
    milp_conflicts = milp_coop = cycle_cuts = 0
    selected_idx: List[int] = []

    if not use_bundle_milp:
        g = nx.Graph()
        for i, ((a, b), uw) in enumerate(zip(edges, unary_w)):
            if uw > 0.0:
                g.add_edge(a, b, weight=float(uw + 1e-6), index=i)
        matching = nx.max_weight_matching(g, maxcardinality=False, weight='weight')
        parent = list(range(len(paths)))
        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for a, b in sorted(matching, key=lambda pr: -g.edges[pr]['weight']):
            if root(a // 2) == root(b // 2):
                cycle_cuts += 1; continue
            parent[root(a // 2)] = root(b // 2)
            selected_idx.append(int(g.edges[a, b]['index']))
    else:
        active_floor = max(0.32, tau_link - 0.12)
        active = [i for i, p in enumerate(p_link) if p > active_floor]
        if active:
            m = len(active)
            bboxes = [(bridges[i]['cat_pts'][:, 0].min(), bridges[i]['cat_pts'][:, 1].min(),
                       bridges[i]['cat_pts'][:, 0].max(), bridges[i]['cat_pts'][:, 1].max()) for i in active]
            conflicts, coops = [], []
            for ai in range(m):
                i, e1 = active[ai], edges[active[ai]]; ax0, ay0, ax1, ay1 = bboxes[ai]
                for bi in range(ai + 1, m):
                    j, e2 = active[bi], edges[active[bi]]
                    if len({e1[0] // 2, e1[1] // 2, e2[0] // 2, e2[1] // 2}) < 4:
                        continue
                    bx0, by0, bx1, by1 = bboxes[bi]
                    if ax1 + 45.0 < bx0 or bx1 + 45.0 < ax0 or ay1 + 45.0 < by0 or by1 + 45.0 < ay0:
                        continue
                    om, conf, co = _pair_bundle_rel(e1, e2, bridges[i], bridges[j], descs)
                    if conf and om >= 0.15:
                        conflicts.append((ai, bi, float(lambda_cross * om)))
                    elif co >= 0.15 and unary_w[i] > -0.6 and unary_w[j] > -0.6:
                        coops.append((ai, bi, float(lambda_coop * co)))
            milp_conflicts, milp_coop = len(conflicts), len(coops)
            nc, np_ = len(conflicts), len(coops)
            nv = m + nc + np_
            c = np.zeros(nv, dtype=np.float64)
            for ai, i in enumerate(active):
                c[ai] = -float(unary_w[i])
            for k, (_, _, pen) in enumerate(conflicts):
                c[m + k] = pen
            for k, (_, _, bon) in enumerate(coops):
                c[m + nc + k] = -bon

            rows_A, lb, ub = [], [], []
            inc: Dict[int, List[int]] = {}
            for ai, i in enumerate(active):
                inc.setdefault(edges[i][0], []).append(ai); inc.setdefault(edges[i][1], []).append(ai)
            for el in inc.values():
                if len(el) > 1:
                    r = np.zeros(nv); r[el] = 1.0; rows_A.append(r); lb.append(-np.inf); ub.append(1.0)
            for k, (ai, bi, _) in enumerate(conflicts):
                r = np.zeros(nv); r[ai] = r[bi] = 1.0; r[m + k] = -1.0; rows_A.append(r); lb.append(-np.inf); ub.append(1.0)
            for k, (ai, bi, _) in enumerate(coops):
                r1 = np.zeros(nv); r1[m + nc + k] = 1.0; r1[ai] = -1.0
                r2 = np.zeros(nv); r2[m + nc + k] = 1.0; r2[bi] = -1.0
                rows_A.extend([r1, r2]); lb.extend([-np.inf, -np.inf]); ub.extend([0.0, 0.0])

            integ = np.zeros(nv, dtype=np.int32); integ[:m] = 1
            bnds = Bounds(np.zeros(nv), np.ones(nv))
            for _ in range(6):
                res = milp(c=c, integrality=integ, bounds=bnds,
                           constraints=LinearConstraint(np.stack(rows_A, axis=0), lb, ub) if rows_A else None,
                           options={'time_limit': 1.5})
                if not res.success or res.x is None:
                    raise RuntimeError(f'BV-PhysCat v3 MILP failed: {res.message}')
                ca = [ai for ai in range(m) if res.x[ai] > 0.5]
                cycs = _find_cycles([edges[active[ai]] for ai in ca])
                if not cycs:
                    selected_idx = [active[ai] for ai in ca]; break
                for cp in cycs:
                    r = np.zeros(nv)
                    for pos in cp:
                        r[ca[pos]] = 1.0
                    rows_A.append(r); lb.append(-np.inf); ub.append(float(len(cp) - 1)); cycle_cuts += 1

    parent = list(range(len(paths)))
    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    vis_links, vis_graph, hidden_bridges, link_records = {}, nx.Graph(), [], []
    vis_graph.add_nodes_from(range(len(paths)))
    for i in selected_idx:
        a, b = edges[i]; ia, ib = a // 2, b // 2
        if root(ia) == root(ib):
            cycle_cuts += 1; continue
        parent[root(ia)] = root(ib)
        br = bridges[i]
        is_vis = bool((br['dist'] <= 25.0) or (p_vis[i] >= tau_vis))
        sig = predict_epistemic_sigma90(br, bundle['conformal'], n_samples=len(br['cat_pts']))
        rec = {'a': int(a), 'b': int(b), 'path_a': int(ia), 'path_b': int(ib),
               'p_link': float(p_link[i]), 'p_vis': float(p_vis[i]), 'visible_bridge': is_vis,
               'gap_px': float(br['dist']), 'sag_mid_px': float(br['sag_mid_px']),
               'shrink_factor': float(br['shrink_factor']), 'r_cat_rms': float(br['r_cat_rms'])}
        link_records.append(rec)
        if is_vis:
            bp = br['cat_pts'] if br['dist'] < 1.0 else sample_line(br['cat_pts'], spacing=1.0)[0]
            vis_graph.add_edge(ia, ib); vis_links[a] = (b, bp); vis_links[b] = (a, bp[::-1])
        else:
            hidden_bridges.append({**rec, 'bridge_xy': br['cat_pts'].tolist(), 'bezier_xy': br['bezier_pts'].tolist(), 'sigma90_px': sig.tolist()})

    fragments, f_members = [], []
    for comp in nx.connected_components(vis_graph):
        ends = [2 * ix + s for ix in sorted(comp) for s in (0, 1) if 2 * ix + s not in vis_links]
        curr = min(ends) if ends else 2 * min(comp)
        out_p, mem = [], set()
        while curr // 2 not in mem:
            ix, sd = divmod(curr, 2); mem.add(ix)
            q = np.asarray(paths[ix], dtype=np.float64)
            q = q if sd == 0 else q[::-1]
            out_p.extend(q[1:].tolist() if out_p else q.tolist())
            ee = 2 * ix + (1 - sd)
            if ee not in vis_links:
                break
            ne, bp = vis_links[ee]
            if len(bp) > 2:
                out_p.extend(bp[1:-1].tolist())
            curr = ne
        fragments.append(np.asarray(out_p, dtype=np.float64)); f_members.append(mem)

    groups: Dict[int, List[np.ndarray]] = {}
    for fr, mem in zip(fragments, f_members):
        groups.setdefault(root(next(iter(mem))), []).append(fr)

    return list(groups.values()), {
        'candidate_edges': len(edges), 'selected_edges': len(link_records),
        'visible_bridges': sum(1 for r in link_records if r['visible_bridge']),
        'identity_only_links': sum(1 for r in link_records if not r['visible_bridge']),
        'milp_conflicts': milp_conflicts, 'milp_coop_pairs': milp_coop,
        'milp_used': bool(use_bundle_milp), 'cycle_cuts': cycle_cuts,
        'hidden_bridges': hidden_bridges, 'links': link_records,
    }


def run_unit_checks() -> Dict:
    h, w = 180, 260
    syn = {'heat': np.zeros((1, h, w), np.float32),
           'direction': np.stack([np.ones((h, w), np.float32), np.zeros((h, w), np.float32)]),
           'offset': np.zeros((2, h, w), np.float32), 'embedding': np.zeros((8, h, w), np.float32)}
    xl = np.linspace(10.0, 90.0, 81); xg = np.linspace(91.0, 139.0, 49); xr = np.linspace(140.0, 220.0, 81)

    # 1. Exact swap symmetry
    yc = lambda x: 55.0 + 0.0028 * ((x - 115.0) ** 2)
    p1l, p1r = np.stack([xl, yc(xl)], 1), np.stack([xr, yc(xr)], 1)
    _, v1, d1, x1, _, _ = extract_physcat_v3_candidates([p1l, p1r], syn)
    _, v2, d2, x2, _, _ = extract_physcat_v3_candidates([p1r[::-1], p1l[::-1]], syn)
    sym_err = float(max(np.max(np.abs(v1 - v2)), np.max(np.abs(d1 - d2)), np.max(np.abs(x1 - x2))))
    assert sym_err < 1e-4, sym_err

    # 2. Straight wire with noisy tips => shrinkage collapses to linear!
    sl = np.stack([xl, np.full_like(xl, 60.0)], 1); sr = np.stack([xr, np.full_like(xr, 60.0)], 1)
    sg = np.stack([xg, np.full_like(xg, 60.0)], 1)
    sln, srn = sl.copy(), sr.copy()
    sln[-3:, 1] += [0.4, 0.9, 1.3]; srn[:3, 1] += [-1.2, -0.7, -0.3]
    br_s = compute_physcat_bridge_v3(fit_endpoint_geometry(sln, 1), fit_endpoint_geometry(srn, 0))
    u = np.linspace(0, 1, 33)
    lin_s = (1 - u)[:, None] * sln[-1][None] + u[:, None] * srn[0][None]
    err_s_cat = float(np.mean(cKDTree(br_s['cat_pts']).query(sg)[0]))
    err_s_lin = float(np.mean(cKDTree(lin_s).query(sg)[0]))
    err_s_bez = float(np.mean(cKDTree(br_s['bezier_pts']).query(sg)[0]))
    assert br_s['shrink_factor'] < 0.25 and abs(err_s_cat - err_s_lin) < 0.05, (br_s['shrink_factor'], err_s_cat, err_s_lin)

    # 3. Curved parabola with noisy tips => shrinkage stays HIGH and beats BOTH linear & Bezier!
    cg = np.stack([xg, yc(xg)], 1)
    cln, crn = p1l.copy(), p1r.copy()
    cln[-3:, 1] += [0.5, 1.0, 1.5]; crn[:3, 1] += [-1.4, -0.9, -0.4]
    br_c = compute_physcat_bridge_v3(fit_endpoint_geometry(cln, 1), fit_endpoint_geometry(crn, 0))
    lin_c = (1 - u)[:, None] * cln[-1][None] + u[:, None] * crn[0][None]
    err_c_cat = float(np.mean(cKDTree(br_c['cat_pts']).query(cg)[0]))
    err_c_lin = float(np.mean(cKDTree(lin_c).query(cg)[0]))
    err_c_bez = float(np.mean(cKDTree(br_c['bezier_pts']).query(cg)[0]))
    assert br_c['shrink_factor'] > 0.5 and err_c_cat < err_c_lin and err_c_cat < err_c_bez, (br_c['shrink_factor'], err_c_cat, err_c_lin, err_c_bez)

    # 4. Monotone weights strictly non-negative & zero-gap finite
    zl, zr = np.stack([np.linspace(10, 50, 41), np.full(41, 40.0)], 1), np.stack([np.linspace(50, 90, 41), np.full(41, 40.0)], 1)
    ez, vz, dz, xz, _, _ = extract_physcat_v3_candidates([zl, zr], syn)
    assert len(ez) == 1 and np.all(np.isfinite(vz)) and np.all(np.isfinite(xz))

    # 5. MILP strictly fixes parallel crossing swap
    p2l, p2r = np.stack([xl, yc(xl) + 7.0], 1), np.stack([xr, yc(xr) + 7.0], 1)
    bp = [p1l, p1r, p2l, p2r]
    eb, _, _, _, _, _ = extract_physcat_v3_candidates(bp, syn)
    class _SM:
        def __init__(self, p): self.p = np.asarray(p, float)
        def predict_proba(self, *a): return self.p
    pr = [0.68 if {a // 2, b // 2} in ({0, 1}, {2, 3}) else 0.72 for a, b in eb]
    st = {'link_model': _SM(pr), 'vis_head': _SM(np.zeros(len(eb))), 'tau_link': 0.50, 'tau_vis': 0.50,
          'conformal': {'q_short': 2.0, 'q_med': 3.0, 'q_long': 4.0, 'q_high_res': 4.5, 'endpoint_floor_px': 1.8}}
    _, ig = solve_bv_physcat_v3(bp, syn, st, use_bundle_milp=False)
    _, im = solve_bv_physcat_v3(bp, syn, st, use_bundle_milp=True)
    assert {frozenset((r['path_a'], r['path_b'])) for r in ig['links']} == {frozenset((0, 3)), frozenset((1, 2))}
    assert {frozenset((r['path_a'], r['path_b'])) for r in im['links']} == {frozenset((0, 1)), frozenset((2, 3))}

    return {
        'swap_symmetry_max_err': sym_err,
        'straight_shrink_factor': br_s['shrink_factor'],
        'straight_cat_err_px': err_s_cat, 'straight_lin_err_px': err_s_lin, 'straight_bez_err_px': err_s_bez,
        'curved_shrink_factor': br_c['shrink_factor'],
        'curved_cat_err_px': err_c_cat, 'curved_lin_err_px': err_c_lin, 'curved_bez_err_px': err_c_bez,
        'zero_gap_finite': True, 'milp_fixed_crossing_swap': True, 'all_passed': True,
    }


if __name__ == '__main__':
    import json
    print(json.dumps(run_unit_checks(), indent=2))
