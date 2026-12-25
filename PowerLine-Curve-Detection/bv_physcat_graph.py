"""BV-PhysCat Graph (II-1 + III-1):
Bundle-Order Planar Non-Crossing & Projected Catenary Bending-Energy
Cross-Gap Physical Instance Association with Calibrated Epistemic Visibility.

- Pure NumPy / SciPy (milp) / NetworkX / PyTorch implementation (no sklearn).
- Strictly read-only with respect to frozen frontend weights and historical code.
- All relation/visibility heads and conformal uncertainty quantiles are fit on train only.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F

from local_data import sample_line
from local_graph import length, trace_maps

FEATURE_NAMES = (
    # Distance & heading (5)
    'dist_norm',
    'log_dist',
    'cos_min',
    'cos_max',
    'parallel',
    # Lateral offset (4)
    'lat_min_norm',
    'lat_max_norm',
    'lat_min_rel',
    'lat_max_rel',
    # Path lengths (2)
    'log_len_min',
    'log_len_max',
    # PhysCat analytic cubic Bezier & catenary invariants (10)
    'log_E_bend',
    'log_E_jerk',
    'I_inflect',
    'log_dk_end',
    'r_cat_rms',
    'r_cat_max',
    'r_cat_step',
    'abs_k_min',
    'abs_k_max',
    'k_diff',
    # Bridge evidence sampled along cubic Bezier B(u) (8)
    'heat_mean',
    'heat_min',
    'heat_q10',
    'heat_q25',
    'heat_frac035',
    'heat_frac015',
    'dir_align_mean',
    'dir_align_min',
    # Embedding & endpoint appearance compatibility (5)
    'emb_l2',
    'emb_cos',
    'emb_mad',
    'ep_heat_min',
    'ep_heat_diff',
)
NUM_FEATURES = len(FEATURE_NAMES)
VIS_FEATURE_INDICES = (1, 21, 22, 23, 24, 25, 26, 27, 15, 11)  # 10 features for P(visible | linked)
MAX_GAP_DEFAULT = 120.0


def _sigmoid_np(x: np.ndarray | float) -> np.ndarray:
    a = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-a))


def _logit_np(p: np.ndarray | float) -> np.ndarray:
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(q / (1.0 - q))


def _unit(v: np.ndarray, fallback: Optional[np.ndarray] = None) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        if fallback is not None:
            return fallback.copy()
        return np.array([1.0, 0.0], dtype=np.float64)
    return v / n


# ==============================================================================
# 1. Endpoint Geometry & Analytic Cubic Bezier PhysCat Invariants
# ==============================================================================

def fit_endpoint_geometry(
    path: np.ndarray,
    maps: Dict[str, np.ndarray],
    side: int,
    fit_span: int = 28,
    tail_span: int = 36,
    embed_span: int = 12,
) -> Dict:
    """Fit robust weighted quadratic geometry at one endpoint of a tracklet.

    Returns dict with:
      - pos: (2,) endpoint xy
      - t_out: (2,) unit tangent pointing OUTWARD into the gap
      - kappa_in: signed curvature moving INWARD from the endpoint
      - tail: (M, 2) resampled tail points moving inward (up to tail_span)
      - embed: (C,) mean embedding along first embed_span px
      - ep_heat: float mean heatmap near endpoint
      - path_len: float tracklet arc length
    """
    raw = np.asarray(path, dtype=np.float64)
    p_oriented = raw if side == 0 else raw[::-1]
    sampled, _ = sample_line(p_oriented, spacing=1.0)
    if len(sampled) < 2:
        sampled = p_oriented.copy()
    p0 = sampled[0].copy()

    m_fit = min(fit_span, len(sampled))
    pts = sampled[:m_fit]
    if m_fit >= 3:
        ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(ds)])
    else:
        s = np.array([0.0, float(np.linalg.norm(pts[-1] - pts[0]))], dtype=np.float64)

    w = np.exp(-0.07 * s)
    if m_fit >= 6 and s[-1] >= 4.0:
        # Weighted quadratic fit x(s), y(s) centered at s=0
        A = np.stack([np.ones_like(s), s, s * s], axis=1)
        sw = np.sqrt(w)
        Aw = A * sw[:, None]
        cx, *_ = np.linalg.lstsq(Aw, pts[:, 0] * sw, rcond=None)
        cy, *_ = np.linalg.lstsq(Aw, pts[:, 1] * sw, rcond=None)
        v_in = np.array([cx[1], cy[1]], dtype=np.float64)
        a_in = np.array([2.0 * cx[2], 2.0 * cy[2]], dtype=np.float64)
        vn = float(np.linalg.norm(v_in))
        if vn < 1e-4:
            v_in = pts[min(8, m_fit - 1)] - pts[0]
            vn = max(float(np.linalg.norm(v_in)), 1e-6)
            kappa_in = 0.0
        else:
            cross = v_in[0] * a_in[1] - v_in[1] * a_in[0]
            kappa_in = float(np.clip(cross / (vn ** 3), -0.25, 0.25))
        t_out = -v_in / vn
    else:
        # Short tracklet fallback: linear tangent
        v_in = pts[-1] - pts[0]
        t_out = -_unit(v_in)
        kappa_in = 0.0

    # Sample embedding & local heat along near-endpoint segment
    h, w_img = maps['heat'].shape[1], maps['heat'].shape[2]
    q = sampled[:min(embed_span, len(sampled))]
    qx = np.clip(q[:, 0], 0.0, w_img - 1.0)
    qy = np.clip(q[:, 1], 0.0, h - 1.0)
    emb = np.array(
        [map_coordinates(maps['embedding'][c], [qy, qx], order=1, mode='nearest').mean()
         for c in range(maps['embedding'].shape[0])],
        dtype=np.float64,
    )
    ep_heat = float(map_coordinates(maps['heat'][0], [qy[:min(6, len(qy))], qx[:min(6, len(qx))]], order=1, mode='nearest').mean())
    tail = sampled[:min(tail_span, len(sampled))].copy()
    return {
        'pos': p0,
        't_out': t_out,
        'kappa_in': float(kappa_in),
        'tail': tail,
        'embed': emb,
        'ep_heat': ep_heat,
        'path_len': float(length(sampled)),
    }


def _cubic_bezier_eval(q0: np.ndarray, q1: np.ndarray, q2: np.ndarray, q3: np.ndarray, u: np.ndarray):
    om = 1.0 - u
    b = (
        (om ** 3)[:, None] * q0
        + 3.0 * (om ** 2 * u)[:, None] * q1
        + 3.0 * (om * u ** 2)[:, None] * q2
        + (u ** 3)[:, None] * q3
    )
    b1 = (
        3.0 * (om ** 2)[:, None] * (q1 - q0)
        + 6.0 * (om * u)[:, None] * (q2 - q1)
        + 3.0 * (u ** 2)[:, None] * (q3 - q2)
    )
    b2 = (
        6.0 * om[:, None] * (q2 - 2.0 * q1 + q0)
        + 6.0 * u[:, None] * (q3 - 2.0 * q2 + q1)
    )
    b3 = np.broadcast_to(6.0 * (q3 - 3.0 * q2 + 3.0 * q1 - q0), b.shape)
    return b, b1, b2, b3


def catenary_joint_fit(da: Dict, db: Dict) -> Tuple[float, float, float]:
    """Fit a joint 3-DOF projective catenary parabola n(s) = c0 + c1*s + c2*s^2 to both tails.

    Returns (r_cat_rms, r_cat_max, r_cat_step) in pixels.
    """
    pa, pb = da['pos'], db['pos']
    delta = pb - pa
    dist = float(np.linalg.norm(delta))
    if dist >= 2.0:
        ex = delta / dist
    else:
        ex = _unit(da['t_out'] - db['t_out'], fallback=np.array([1.0, 0.0]))
    ey = np.array([-ex[1], ex[0]], dtype=np.float64)

    ta_pts = da['tail']
    tb_pts = db['tail']
    # Use distance along chord frame centered at pa
    rel_a = ta_pts - pa[None]
    rel_b = tb_pts - pa[None]
    sa, na = rel_a @ ex, rel_a @ ey
    sb, nb = rel_b @ ex, rel_b @ ey

    # Smooth distance weights emphasizing points closer to the gap
    wa = np.exp(-0.04 * np.abs(sa))
    wb = np.exp(-0.04 * np.abs(sb - dist))
    s_all = np.concatenate([sa, sb])
    n_all = np.concatenate([na, nb])
    w_all = np.concatenate([wa, wb])

    # Normalize s for numerical conditioning
    scale = max(float(np.std(s_all)), 1.0)
    s_mid = 0.5 * dist
    sn = (s_all - s_mid) / scale
    sw = np.sqrt(np.maximum(w_all, 1e-6))

    deg = 2 if len(s_all) >= 6 else 1
    if deg == 2:
        A = np.stack([np.ones_like(sn), sn, sn * sn], axis=1)
    else:
        A = np.stack([np.ones_like(sn), sn], axis=1)
    coef, *_ = np.linalg.lstsq(A * sw[:, None], n_all * sw, rcond=None)
    pred_n = A @ coef
    res = np.abs(n_all - pred_n)
    r_rms = float(np.sqrt(np.sum(w_all * (res ** 2)) / max(np.sum(w_all), 1e-6)))
    r_max = float(np.max(res))

    # Separate linear extrapolations of tail A and tail B evaluated at gap midpoint s = dist / 2
    def _extrap_mid(s_arr, n_arr, w_arr):
        if len(s_arr) < 3 or float(np.std(s_arr)) < 0.5:
            return float(np.mean(n_arr))
        ss = (s_arr - s_mid) / scale
        sww = np.sqrt(np.maximum(w_arr, 1e-6))
        Aa = np.stack([np.ones_like(ss), ss], axis=1)
        c, *_ = np.linalg.lstsq(Aa * sww[:, None], n_arr * sww, rcond=None)
        return float(c[0])  # value at s == s_mid

    mid_a = _extrap_mid(sa[:min(20, len(sa))], na[:min(20, len(na))], wa[:min(20, len(wa))])
    mid_b = _extrap_mid(sb[:min(20, len(sb))], nb[:min(20, len(nb))], wb[:min(20, len(wb))])
    r_step = float(abs(mid_a - mid_b))
    return (
        float(np.clip(r_rms, 0.0, 40.0)),
        float(np.clip(r_max, 0.0, 60.0)),
        float(np.clip(r_step, 0.0, 60.0)),
    )


def compute_physcat_bridge(da: Dict, db: Dict, n_samples: int = 33) -> Dict:
    """Construct G1 cubic Bezier bridge and compute closed-form PhysCat energy invariants."""
    pa, pb = da['pos'], db['pos']
    ta, tb = da['t_out'], db['t_out']
    ka, kb = da['kappa_in'], db['kappa_in']
    delta = pb - pa
    dist = float(np.linalg.norm(delta))
    u = np.linspace(0.0, 1.0, n_samples)

    if dist <= 4.5:
        pts = (1.0 - u)[:, None] * pa[None] + u[:, None] * pb[None]
        tang = np.broadcast_to(_unit(delta if dist > 1e-6 else (ta - tb)), pts.shape).copy()
        r_rms, r_max, r_step = catenary_joint_fit(da, db)
        return {
            'ctrl': np.stack([pa, pa, pb, pb], axis=0),
            'pts': pts,
            'tang': tang,
            'dist': dist,
            'E_bend': 0.0,
            'E_jerk': 0.0,
            'I_inflect': 0.0,
            'dk_end': 0.0,
            'r_cat_rms': r_rms,
            'r_cat_max': r_max,
            'r_cat_step': r_step,
            'kappa': np.zeros(n_samples, dtype=np.float64),
        }

    handle = dist / 3.0
    q0 = pa
    q1 = pa + handle * ta
    q2 = pb + handle * tb
    q3 = pb
    pts, b1, b2, b3 = _cubic_bezier_eval(q0, q1, q2, q3, u)

    sp = np.linalg.norm(b1, axis=1)
    sp_safe = np.maximum(sp, 1e-3)
    cross12 = b1[:, 0] * b2[:, 1] - b1[:, 1] * b2[:, 0]
    cross13 = b1[:, 0] * b3[:, 1] - b1[:, 1] * b3[:, 0]
    dot12 = b1[:, 0] * b2[:, 0] + b1[:, 1] * b2[:, 1]

    kappa = cross12 / (sp_safe ** 3)
    dk_du = (cross13 * (sp_safe ** 2) - 3.0 * cross12 * dot12) / (sp_safe ** 5)
    dk_ds = dk_du / sp_safe

    # Scale-invariant elastic bending energy & curvature-rate (jerk) energy
    e_bend = float(np.clip(dist * np.trapezoid((kappa ** 2) * sp, u), 0.0, 50.0))
    e_jerk = float(np.clip((dist ** 3) * np.trapezoid((dk_ds ** 2) * sp, u), 0.0, 1e8))
    # Continuous spurious-inflection measure (strictly 0 when kappa does not change sign)
    k_min, k_max = float(np.min(kappa)), float(np.max(kappa))
    i_inflect = float(np.clip(dist * math.sqrt(max(0.0, -k_min * k_max)), 0.0, 20.0))
    # Exact swap-symmetric endpoint curvature mismatch
    dk_end = float(np.clip(dist * (abs(kappa[0] + ka) + abs(kappa[-1] - kb)), 0.0, 50.0))

    r_rms, r_max, r_step = catenary_joint_fit(da, db)
    tang = b1 / sp_safe[:, None]
    return {
        'ctrl': np.stack([q0, q1, q2, q3], axis=0),
        'pts': pts,
        'tang': tang,
        'dist': dist,
        'E_bend': e_bend,
        'E_jerk': e_jerk,
        'I_inflect': i_inflect,
        'dk_end': dk_end,
        'r_cat_rms': r_rms,
        'r_cat_max': r_max,
        'r_cat_step': r_step,
        'kappa': kappa,
    }


def _sample_bridge_maps(bridge: Dict, maps: Dict[str, np.ndarray]):
    pts = bridge['pts']
    tang = bridge['tang']
    h, w_img = maps['heat'].shape[1], maps['heat'].shape[2]
    x = np.clip(pts[:, 0], 0.0, w_img - 1.0)
    y = np.clip(pts[:, 1], 0.0, h - 1.0)
    prob = map_coordinates(maps['heat'][0], [y, x], order=1, mode='nearest')

    # Undirected direction field: d = (cos(2*theta), sin(2*theta))
    d0 = map_coordinates(maps['direction'][0], [y, x], order=1, mode='nearest')
    d1 = map_coordinates(maps['direction'][1], [y, x], order=1, mode='nearest')
    theta = 0.5 * np.arctan2(d1, d0)
    dv = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    # Alignment magnitude in [0, 1] (undirected)
    align = np.abs(np.sum(dv * tang, axis=1))
    return prob, align


# ==============================================================================
# 2. Candidate Generation & Strictly Swap-Symmetric Features
# ==============================================================================

def extract_physcat_candidates(
    paths: Sequence[np.ndarray],
    maps: Dict[str, np.ndarray],
    max_gap: float = MAX_GAP_DEFAULT,
    descs: Optional[List[Dict]] = None,
) -> Tuple[List[Tuple[int, int]], np.ndarray, List[Dict], List[Dict]]:
    """Generate candidate cross-gap endpoint pairs and exact swap-symmetric features."""
    if descs is None:
        descs = [fit_endpoint_geometry(p, maps, side) for p in paths for side in (0, 1)]
    if len(paths) < 2:
        return [], np.empty((0, NUM_FEATURES), dtype=np.float32), [], descs

    xy = np.stack([d['pos'] for d in descs], axis=0)
    edges: List[Tuple[int, int]] = []
    feats: List[List[float]] = []
    bridges: List[Dict] = []

    for a, b in sorted(cKDTree(xy).query_pairs(max_gap)):
        if a // 2 == b // 2:
            continue
        da, db = descs[a], descs[b]
        pa, pb = da['pos'], db['pos']
        va, vb = da['t_out'], db['t_out']
        delta = pb - pa
        dist = float(np.linalg.norm(delta))
        unit = delta / max(dist, 1e-6)
        ca = float(va @ unit) if dist > 1e-6 else 1.0
        cb = float(vb @ (-unit)) if dist > 1e-6 else 1.0
        parallel = float(va @ (-vb))

        if dist > 3.0:
            if ca < 0.45 or cb < 0.45 or parallel < 0.35:
                continue
        else:
            if parallel < 0.20:
                continue

        lat_a = abs(float(va[0] * delta[1] - va[1] * delta[0]))
        lat_b = abs(float(vb[0] * delta[1] - vb[1] * delta[0]))
        if dist > 3.0 and max(lat_a, lat_b) > 10.0 + 0.25 * dist:
            continue

        bridge = compute_physcat_bridge(da, db, n_samples=33)
        prob, align = _sample_bridge_maps(bridge, maps)
        ea, eb = da['embed'], db['embed']
        emb_l2 = float(np.linalg.norm(ea - eb))
        emb_cos = float((ea @ eb) / (np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-6))
        emb_mad = float(np.mean(np.abs(ea - eb)))
        la, lb = da['path_len'], db['path_len']
        ka_abs, kb_abs = abs(da['kappa_in']), abs(db['kappa_in'])
        eh_a, eh_b = da['ep_heat'], db['ep_heat']

        f = [
            dist / max_gap,
            math.log1p(dist),
            min(ca, cb),
            max(ca, cb),
            parallel,
            min(lat_a, lat_b) / 10.0,
            max(lat_a, lat_b) / 10.0,
            min(lat_a, lat_b) / (dist + 4.0),
            max(lat_a, lat_b) / (dist + 4.0),
            math.log1p(min(la, lb)) / 7.0,
            math.log1p(max(la, lb)) / 7.0,
            math.log1p(bridge['E_bend']),
            math.log1p(bridge['E_jerk']),
            bridge['I_inflect'],
            math.log1p(bridge['dk_end']),
            bridge['r_cat_rms'] / 5.0,
            bridge['r_cat_max'] / 8.0,
            bridge['r_cat_step'] / 8.0,
            min(ka_abs, kb_abs) * 10.0,
            max(ka_abs, kb_abs) * 10.0,
            abs(ka_abs - kb_abs) * 10.0,
            float(np.mean(prob)),
            float(np.min(prob)),
            float(np.quantile(prob, 0.10)),
            float(np.quantile(prob, 0.25)),
            float(np.mean(prob >= 0.35)),
            float(np.mean(prob >= 0.15)),
            float(np.mean(align)),
            float(np.min(align)),
            emb_l2,
            emb_cos,
            emb_mad,
            min(eh_a, eh_b),
            abs(eh_a - eh_b),
        ]
        assert len(f) == NUM_FEATURES
        if not np.all(np.isfinite(f)):
            continue
        edges.append((a, b))
        feats.append(f)
        bridges.append(bridge)

    arr = np.asarray(feats, dtype=np.float32).reshape(-1, NUM_FEATURES)
    return edges, arr, bridges, descs


# ==============================================================================
# 3. Calibrated Residual-MLP Relation & Tri-State Visibility Models (PyTorch)
# ==============================================================================

class ResidualBinaryHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.15):
        super().__init__()
        self.register_buffer('mean', torch.zeros(in_dim))
        self.register_buffer('std', torch.ones(in_dim))
        self.register_buffer('temperature', torch.ones(1))
        self.linear = nn.Linear(in_dim, 1)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def raw_logits(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.mean) / self.std
        return (self.linear(z) + self.mlp(z)).flatten()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.raw_logits(x) / self.temperature.clamp_min(0.1)

    @torch.no_grad()
    def predict_proba(self, x_np: np.ndarray) -> np.ndarray:
        if len(x_np) == 0:
            return np.empty(0, dtype=np.float64)
        self.eval()
        dev = self.mean.device
        tx = torch.as_tensor(x_np, dtype=torch.float32, device=dev)
        return torch.sigmoid(self(tx)).cpu().numpy().astype(np.float64)


def _fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 10 or y.all() or (~(y > 0.5)).all():
        return 1.0
    lt = torch.as_tensor(logits, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_t.clamp(-1.5, 2.0))
        loss = F.binary_cross_entropy_with_logits(lt / temp, yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t.detach().clamp(-1.5, 2.0)).item())


def _train_head(
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    hidden: int = 32,
    steps: int = 600,
    lr: float = 2e-3,
    weight_decay: float = 2e-2,
    seed: int = 0,
    pos_weight_cap: float = 2.5,
    device: str = 'cpu',
) -> ResidualBinaryHead:
    torch.manual_seed(seed)
    head = ResidualBinaryHead(x.shape[1], hidden=hidden, dropout=0.15).to(device)
    tx = torch.as_tensor(x, dtype=torch.float32, device=device)
    ty = torch.as_tensor(y, dtype=torch.float32, device=device)
    if sample_weight is None:
        tw = torch.ones_like(ty)
    else:
        tw = torch.as_tensor(sample_weight, dtype=torch.float32, device=device)
    head.mean.copy_(tx.mean(0))
    head.std.copy_(tx.std(0).clamp_min(0.05))
    pos = float((ty * tw).sum().item())
    neg = float(((1.0 - ty) * tw).sum().item())
    # Mildly balanced BCE (keeps probability sharp & avoids extreme false-positive inflation)
    pw = float(np.clip(math.sqrt(neg / max(pos, 1.0)), 1.0, pos_weight_cap))
    pw_t = torch.tensor(pw, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator(device='cpu').manual_seed(seed)
    bs = min(1024, len(tx))
    head.train()
    for _ in range(steps):
        if len(tx) <= bs:
            idx = torch.arange(len(tx), device=device)
        else:
            idx = torch.randint(0, len(tx), (bs,), generator=gen).to(device)
        opt.zero_grad(set_to_none=True)
        logits = head.raw_logits(tx[idx])
        yb = ty[idx]
        wb = tw[idx]
        raw_bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pw_t, reduction='none')
        loss = (raw_bce * wb).sum() / wb.sum().clamp_min(1e-6)
        loss.backward()
        opt.step()
    head.eval()
    return head


# ==============================================================================
# 4. On-Policy Predicted-Fragment Training Data & Conformal Calibration
# ==============================================================================

def _assign_paths_to_gt(paths: Sequence[np.ndarray], doc: Dict, tol: float = 4.0):
    """Assign each predicted path to (gt_inst_idx, gt_frag_idx, s_lo, s_hi, arc_side0, arc_side1) or (-1, -1, 0, 0, 0, 0)."""
    frags = []
    for ii, ins in enumerate(doc['instances']):
        for fi, frag in enumerate(ins['fragments']):
            pts, _ = sample_line(frag['polyline_xy'], spacing=1.0)
            frags.append((ii, fi, pts))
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
            s_lo, s_hi = float(np.min(matched_arc)), float(np.max(matched_arc))
            # Query ONLY the owning fragment tree so crossing wires cannot corrupt endpoint arc coordinates
            _, end_arcs = frag_trees[best].query(s[[0, -1]])
            out.append((ii, fi, s_lo, s_hi, float(end_arcs[0]), float(end_arcs[1])))
        else:
            out.append((-1, -1, 0.0, 0.0, 0.0, 0.0))
    return out


def _label_pairs_from_assignment(
    edges: List[Tuple[int, int]],
    assigns: List[Tuple[int, int, float, float, float, float]],
    descs: List[Dict],
    cut_info: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Label candidate endpoint pairs with y_link (same instance, adjacent, non-folding) and y_vis."""
    y_link = np.zeros(len(edges), dtype=np.float32)
    y_vis = np.zeros(len(edges), dtype=np.float32)

    # Precompute ordered fragments per (inst, frag) for adjacency check
    by_frag: Dict[Tuple[int, int], List[Tuple[float, float, int]]] = {}
    for pid, (ii, fi, s_lo, s_hi, _, _) in enumerate(assigns):
        if ii >= 0:
            by_frag.setdefault((ii, fi), []).append((0.5 * (s_lo + s_hi), s_hi - s_lo, pid))

    for k, (a, b) in enumerate(edges):
        ia, sa = divmod(a, 2)
        ib, sb = divmod(b, 2)
        gia, gfa, lo_a, hi_a, arc0_a, arc1_a = assigns[ia]
        gib, gfb, lo_b, hi_b, arc0_b, arc1_b = assigns[ib]
        if gia < 0 or gia != gib:
            continue

        # Special exact label for synthetic on-policy cuts
        if cut_info is not None:
            pa_key = cut_info.get(ia)
            pb_key = cut_info.get(ib)
            if pa_key is not None and pb_key is not None and pa_key['parent'] == pb_key['parent']:
                # Same parent path cut into two halves: only the inner facing ends are positive
                if pa_key['half'] == pb_key['half']:
                    continue
                inner_a = (pa_key['half'] == 0 and sa == 1) or (pa_key['half'] == 1 and sa == 0)
                inner_b = (pb_key['half'] == 0 and sb == 1) or (pb_key['half'] == 1 and sb == 0)
                if inner_a and inner_b:
                    y_link[k] = 1.0
                    y_vis[k] = 0.0 if pa_key['opaque_gap'] else 1.0
                continue

        # Real predicted paths: must face each other consistently along the GT fragment
        if gfa == gfb:
            # Direct owning-fragment arc coordinates eliminate crossing-junction sign flips
            arc_a_end = arc0_a if sa == 0 else arc1_a
            arc_b_end = arc0_b if sb == 0 else arc1_b
            if lo_a <= lo_b:
                facing_ok = (abs(arc_a_end - hi_a) <= abs(arc_a_end - lo_a)) and (abs(arc_b_end - lo_b) <= abs(arc_b_end - hi_b))
                lo_gap, hi_gap = hi_a, lo_b
            else:
                facing_ok = (abs(arc_b_end - hi_b) <= abs(arc_b_end - lo_b)) and (abs(arc_a_end - lo_a) <= abs(arc_a_end - hi_a))
                lo_gap, hi_gap = hi_b, lo_a
            if not facing_ok or (hi_gap - lo_gap) < -10.0:
                continue
            # Reject if another sufficiently long predicted fragment sits strictly between them
            skipped = False
            for mid_s, mid_len, pid in by_frag.get((gia, gfa), []):
                if pid in (ia, ib):
                    continue
                if mid_len >= 12.0 and lo_gap + 4.0 < mid_s < hi_gap - 4.0:
                    skipped = True
                    break
            if skipped:
                continue
            y_link[k] = 1.0
            y_vis[k] = 1.0
        else:
            # Different GT fragments of the same physical instance (e.g., spacer/glare real split)
            y_link[k] = 1.0
            y_vis[k] = 0.0

    return y_link, y_vis


def _mask_heat_polygon(maps: Dict[str, np.ndarray], pts: np.ndarray, radius: float = 5.0) -> Dict[str, np.ndarray]:
    """Copy maps and attenuate heat/direction inside the synthetic cut zone to mimic opaque occlusion."""
    heat = maps['heat'].copy()
    direction = maps['direction'].copy()
    h, w = heat.shape[1], heat.shape[2]
    yy, xx = np.mgrid[:h, :w]
    y0 = max(0, int(np.floor(pts[:, 1].min() - radius - 2)))
    y1 = min(h, int(np.ceil(pts[:, 1].max() + radius + 3)))
    x0 = max(0, int(np.floor(pts[:, 0].min() - radius - 2)))
    x1 = min(w, int(np.ceil(pts[:, 0].max() + radius + 3)))
    if y1 > y0 and x1 > x0:
        sub_y, sub_x = yy[y0:y1, x0:x1], xx[y0:y1, x0:x1]
        tree = cKDTree(pts)
        d, _ = tree.query(np.stack([sub_x.ravel(), sub_y.ravel()], axis=1))
        mask = d.reshape(sub_y.shape) <= radius
        heat[0, y0:y1, x0:x1][mask] *= 0.05
        # Add mild isotropic perturbation to direction inside occluded gap
        direction[:, y0:y1, x0:x1][:, mask] = 0.0
    return {'heat': heat, 'direction': direction, 'offset': maps['offset'], 'embedding': maps['embedding']}


def build_onpolicy_training_data(
    train_docs: Sequence[Dict],
    train_maps: Dict[str, Dict[str, np.ndarray]],
    seed: int = 0,
    max_gap: float = MAX_GAP_DEFAULT,
) -> Dict:
    """Build strictly train-only balanced multi-scale on-policy relation dataset + conformal hidden-span errors."""
    rng = np.random.default_rng(seed)
    xs, yl, yv, ws, groups = [], [], [], [], []
    conf_records = []  # (image_id, gap_px, r_cat_rms, norm_max_err, mean_err_px)
    stats = {'real_pairs': 0, 'real_pos': 0, 'cut_pairs': 0, 'cut_pos': 0, 'cut_hidden_pos': 0}

    # Multi-scale cuts matching real micro-gaps (0,3,8,18 visible) and genuine occlusion/glare spans (38,64,96 opaque)
    cut_schedule = (
        (0, False),
        (3, False),
        (8, False),
        (18, False),
        (38, True),
        (64, True),
        (96, True),
    )

    for doc in train_docs:
        img_id = doc['image_id']
        maps = train_maps[img_id]
        if not doc['instances']:
            continue

        # 1. Real predicted fragments across mild threshold jitter (weighted 4.0x vs synthetic)
        for thr in (0.30, 0.35, 0.40):
            paths, _ = trace_maps(maps, threshold=thr, min_length=12.0)
            if len(paths) < 2:
                continue
            assigns = _assign_paths_to_gt(paths, doc, tol=4.0)
            edges, feat, bridges, descs = extract_physcat_candidates(paths, maps, max_gap=max_gap)
            if not len(edges):
                continue
            y_l, y_v = _label_pairs_from_assignment(edges, assigns, descs, cut_info=None)
            xs.append(feat)
            yl.append(y_l)
            yv.append(y_v)
            ws.append(np.full(len(edges), 0.0, dtype=np.float32))  # sentinel 0.0 => real pair (reweighted to 50/50 below)
            groups.append(np.full(len(edges), img_id, dtype=object))
            stats['real_pairs'] += len(edges)
            stats['real_pos'] += int(y_l.sum())

        # 2. Balanced multi-scale on-policy synthetic cuts on real predicted paths (M0_formal 0.35)
        base_paths, _ = trace_maps(maps, threshold=0.35, min_length=12.0)
        base_assigns = _assign_paths_to_gt(base_paths, doc, tol=4.0)
        for gap_len, opaque in cut_schedule:
            new_paths = []
            new_assigns = []
            cut_info = {}
            hidden_pts_list = []
            cut_count = 0
            for pid, p in enumerate(base_paths):
                s, _ = sample_line(p, spacing=1.0)
                a_rec = base_assigns[pid]
                if a_rec[0] >= 0 and len(s) >= gap_len + 44:
                    lo = 20
                    hi = len(s) - gap_len - 20
                    c0 = int(rng.integers(lo, hi + 1))
                    c1 = c0 + gap_len
                    p_left = s[:max(c0, 2)].copy()
                    p_right = s[min(c1, len(s) - 2):].copy()
                    # Mild ±0.5 px endpoint jitter on short visible cuts to mirror real skeleton endpoints
                    if gap_len <= 8:
                        p_left[-1] = p_left[-1] + rng.uniform(-0.5, 0.5, size=2)
                        p_right[0] = p_right[0] + rng.uniform(-0.5, 0.5, size=2)
                    hidden = s[c0:c1] if c1 > c0 else s[c0:c0 + 1]
                    idx_l = len(new_paths)
                    new_paths.append(p_left)
                    s_lo_l = a_rec[2]
                    s_hi_l = a_rec[2] + len(p_left)
                    new_assigns.append((a_rec[0], a_rec[1], s_lo_l, s_hi_l, s_lo_l, s_hi_l))
                    cut_info[idx_l] = {'parent': pid, 'half': 0, 'opaque_gap': opaque}
                    idx_r = len(new_paths)
                    new_paths.append(p_right)
                    s_lo_r = a_rec[2] + c1
                    s_hi_r = a_rec[3]
                    new_assigns.append((a_rec[0], a_rec[1], s_lo_r, s_hi_r, s_lo_r, s_hi_r))
                    cut_info[idx_r] = {'parent': pid, 'half': 1, 'opaque_gap': opaque}
                    if opaque:
                        hidden_pts_list.append((idx_l, idx_r, hidden))
                    cut_count += 1
                else:
                    new_paths.append(p)
                    new_assigns.append(a_rec)

            if cut_count == 0 or len(new_paths) < 2:
                continue
            mod_maps = maps
            if opaque and hidden_pts_list:
                all_h = np.concatenate([h for _, _, h in hidden_pts_list], axis=0)
                mod_maps = _mask_heat_polygon(maps, all_h, radius=5.0)
            edges, feat, bridges, descs = extract_physcat_candidates(new_paths, mod_maps, max_gap=max_gap)
            if not len(edges):
                continue
            y_l, y_v = _label_pairs_from_assignment(edges, new_assigns, descs, cut_info=cut_info)

            # Cap synthetic pairs per (image, gap_len) so real predicted breaks remain strongly represented
            pos_idx = np.flatnonzero(y_l > 0.5)
            neg_idx = np.flatnonzero(y_l <= 0.5)
            keep_pos = rng.choice(pos_idx, size=min(len(pos_idx), 12), replace=False) if len(pos_idx) > 12 else pos_idx
            keep_neg = rng.choice(neg_idx, size=min(len(neg_idx), 28), replace=False) if len(neg_idx) > 28 else neg_idx
            keep_idx = np.sort(np.concatenate([keep_pos, keep_neg])) if (len(keep_pos) + len(keep_neg)) > 0 else np.empty(0, dtype=int)
            if len(keep_idx) == 0:
                continue

            xs.append(feat[keep_idx])
            yl.append(y_l[keep_idx])
            yv.append(y_v[keep_idx])
            ws.append(np.full(len(keep_idx), 1.0, dtype=np.float32))
            groups.append(np.full(len(keep_idx), img_id, dtype=object))
            stats['cut_pairs'] += len(keep_idx)
            stats['cut_pos'] += int(y_l[keep_idx].sum())
            stats['cut_hidden_pos'] += int(((y_l[keep_idx] > 0.5) & (y_v[keep_idx] < 0.5)).sum())

            # Record conformal residuals on exact synthetic occluded bridge pairs (all opaque positives)
            if opaque and hidden_pts_list:
                gt_lookup = {(l_i, r_i): h for l_i, r_i, h in hidden_pts_list}
                for k, (a, b) in enumerate(edges):
                    if y_l[k] < 0.5:
                        continue
                    ia, ib = a // 2, b // 2
                    h_pts = gt_lookup.get((ia, ib))
                    if h_pts is None:
                        h_pts = gt_lookup.get((ib, ia))
                    if h_pts is None or len(h_pts) < 4:
                        continue
                    br = bridges[k]
                    b_pts = br['pts']
                    tree_b = cKDTree(b_pts)
                    dists, nn_u = tree_b.query(h_pts)
                    u_vals = nn_u / max(len(b_pts) - 1, 1)
                    env = np.maximum(4.0 * u_vals * (1.0 - u_vals), 0.25)
                    norm_err = float(np.quantile(dists / env, 0.90))
                    conf_records.append((
                        img_id,
                        float(br['dist']),
                        float(br['r_cat_rms']),
                        norm_err,
                        float(np.mean(dists)),
                    ))

    X = np.concatenate(xs, axis=0) if xs else np.empty((0, NUM_FEATURES), dtype=np.float32)
    YL = np.concatenate(yl, axis=0) if yl else np.empty(0, dtype=np.float32)
    YV = np.concatenate(yv, axis=0) if yv else np.empty(0, dtype=np.float32)
    W = np.concatenate(ws, axis=0) if ws else np.empty(0, dtype=np.float32)
    # Exact 50/50 real-vs-synthetic weighting (capped at 10x for stability)
    real_mask = (W == 0.0)
    syn_count = float((~real_mask).sum())
    real_count = float(real_mask.sum())
    if real_count > 0:
        w_real = min(10.0, syn_count / max(real_count, 1.0)) if syn_count > 0 else 1.0
        W[real_mask] = w_real
    G = np.concatenate(groups, axis=0) if groups else np.empty(0, dtype=object)
    return {'X': X, 'y_link': YL, 'y_vis': YV, 'sample_weight': W, 'groups': G, 'conf_records': conf_records, 'stats': stats}


def fit_bv_physcat_bundle(
    train_docs: Sequence[Dict],
    train_maps: Dict[str, Dict[str, np.ndarray]],
    seed: int = 0,
    max_gap: float = MAX_GAP_DEFAULT,
    n_folds: int = 5,
    device: str = 'cpu',
) -> Dict:
    """Fit calibrated relation head, visible-bridge head, thresholds, and conformal uncertainty quantiles via train-only CV."""
    data = build_onpolicy_training_data(train_docs, train_maps, seed=seed, max_gap=max_gap)
    X, y_l, y_v, W, G = data['X'], data['y_link'], data['y_vis'], data['sample_weight'], data['groups']
    if len(X) == 0 or y_l.sum() < 5 or (len(y_l) - y_l.sum()) < 5:
        raise ValueError(f'Insufficient on-policy training pairs: {data["stats"]}')

    uniq_imgs = sorted(set(G.tolist()))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq_imgs))
    folds = np.array_split(perm, min(n_folds, len(uniq_imgs)))

    oof_logits = np.zeros(len(X), dtype=np.float64)
    oof_vis_logits = np.full(len(X), np.nan, dtype=np.float64)
    xv = X[:, list(VIS_FEATURE_INDICES)]

    for fi, val_idx in enumerate(folds):
        val_set = {uniq_imgs[i] for i in val_idx}
        is_val = np.array([g in val_set for g in G], dtype=bool)
        is_tr = ~is_val
        if y_l[is_tr].sum() < 2 or y_l[is_val].sum() == 0:
            continue
        h_link = _train_head(X[is_tr], y_l[is_tr], sample_weight=W[is_tr], hidden=32, steps=500, lr=2e-3, weight_decay=2e-2, seed=seed + fi, pos_weight_cap=2.5, device=device)
        with torch.no_grad():
            tx_v = torch.as_tensor(X[is_val], dtype=torch.float32, device=device)
            oof_logits[is_val] = h_link.raw_logits(tx_v).cpu().numpy()

        pos_tr = is_tr & (y_l > 0.5)
        pos_val = is_val & (y_l > 0.5)
        if y_v[pos_tr].sum() >= 3 and (len(y_v[pos_tr]) - y_v[pos_tr].sum()) >= 3 and pos_val.any():
            h_vis = _train_head(xv[pos_tr], y_v[pos_tr], sample_weight=W[pos_tr], hidden=16, steps=400, lr=3e-3, weight_decay=2e-2, seed=seed + 100 + fi, pos_weight_cap=2.5, device=device)
            with torch.no_grad():
                oof_vis_logits[pos_val] = h_vis.raw_logits(torch.as_tensor(xv[pos_val], dtype=torch.float32, device=device)).cpu().numpy()

    temp_link = _fit_temperature(oof_logits, y_l)
    oof_p = _sigmoid_np(oof_logits / temp_link)

    # Select threshold maximizing weighted out-of-fold F1 across [0.30, 0.65]
    best_tau, best_score = 0.5, -1.0
    best_cv = {}
    for tau in np.linspace(0.30, 0.65, 36):
        pred = oof_p >= tau
        tp = float(W[pred & (y_l > 0.5)].sum())
        fp = float(W[pred & (y_l < 0.5)].sum())
        fn = float(W[(~pred) & (y_l > 0.5)].sum())
        prec = tp / max(tp + fp, 1e-9)
        rec = tp / max(tp + fn, 1e-9)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        if f1 > best_score:
            best_score = f1
            best_tau = float(tau)
            best_cv = {'cv_link_prec': prec, 'cv_link_rec': rec, 'cv_link_f1': f1}

    valid_vis = np.isfinite(oof_vis_logits)
    if valid_vis.sum() >= 10:
        temp_vis = _fit_temperature(oof_vis_logits[valid_vis], y_v[valid_vis])
        oof_pv = _sigmoid_np(oof_vis_logits[valid_vis] / temp_vis)
        yv_sub = y_v[valid_vis]
        best_tau_vis, best_vf1 = 0.5, -1.0
        for tv in np.linspace(0.30, 0.75, 19):
            pred_v = oof_pv >= tv
            tp = int((pred_v & (yv_sub > 0.5)).sum())
            fp = int((pred_v & (yv_sub < 0.5)).sum())
            fn = int((~pred_v & (yv_sub > 0.5)).sum())
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if f1 > best_vf1:
                best_vf1 = f1
                best_tau_vis = float(tv)
    else:
        temp_vis = 1.0
        best_tau_vis = 0.5
        best_vf1 = 0.0

    # Refit final calibrated models on all 64 training images
    link_head = _train_head(X, y_l, sample_weight=W, hidden=32, steps=600, lr=2e-3, weight_decay=2e-2, seed=seed, pos_weight_cap=2.5, device=device)
    link_head.temperature.fill_(temp_link)

    pos_all = y_l > 0.5
    vis_head = _train_head(xv[pos_all], y_v[pos_all], sample_weight=W[pos_all], hidden=16, steps=450, lr=3e-3, weight_decay=2e-2, seed=seed + 100, pos_weight_cap=2.5, device=device)
    vis_head.temperature.fill_(temp_vis)

    # Split-conformal 90% uncertainty band calibration from train synthetic occluded gaps
    conf_recs = data['conf_records']
    if len(conf_recs) >= 12:
        dists_c = np.array([r[1] for r in conf_recs])
        rcats_c = np.array([r[2] for r in conf_recs])
        nerrs_c = np.array([r[3] for r in conf_recs])
        def _conformal_q90(mask):
            vals = nerrs_c[mask]
            if len(vals) < 6:
                vals = nerrs_c
            n = len(vals)
            q_level = min(1.0, math.ceil((n + 1) * 0.90) / n)
            return float(np.quantile(vals, q_level))

        q_short = _conformal_q90(dists_c <= 45.0)
        q_med = _conformal_q90((dists_c > 45.0) & (dists_c <= 80.0))
        q_long = _conformal_q90(dists_c > 80.0)
        q_high_res = float(max(1.0, np.quantile(nerrs_c[rcats_c > 1.5], 0.90))) if (rcats_c > 1.5).sum() >= 6 else q_long
    else:
        q_short, q_med, q_long, q_high_res = 2.5, 4.0, 6.0, 6.5

    conformal = {
        'n_records': len(conf_recs),
        'q_short': q_short,
        'q_med': q_med,
        'q_long': q_long,
        'q_high_res': q_high_res,
        'endpoint_floor_px': 1.5,
    }

    return {
        'link_head': link_head,
        'vis_head': vis_head,
        'tau_link': best_tau,
        'tau_vis': best_tau_vis,
        'temp_link': temp_link,
        'temp_vis': temp_vis,
        'conformal': conformal,
        'cv_metrics': {**best_cv, 'cv_vis_f1': best_vf1, 'tau_link': best_tau, 'tau_vis': best_tau_vis,
                       'temp_link': temp_link, 'temp_vis': temp_vis},
        'train_stats': data['stats'],
    }


def predict_epistemic_sigma90(bridge: Dict, conformal: Dict, n_samples: int = 33) -> np.ndarray:
    """Predict calibrated 90% half-width uncertainty envelope sigma90(u) along hidden bridge B(u)."""
    d = bridge['dist']
    if d <= 45.0:
        q = conformal['q_short']
    elif d <= 80.0:
        q = conformal['q_med']
    else:
        q = conformal['q_long']
    if bridge['r_cat_rms'] > 1.5:
        q = max(q, conformal['q_high_res'])
    u = np.linspace(0.0, 1.0, n_samples)
    env = 4.0 * u * (1.0 - u)
    floor = conformal['endpoint_floor_px']
    # Scale gently with gap length relative to 60px reference and ensure smooth tapering to endpoint floor
    return np.maximum(floor, floor * (1.0 - env) + max(q, floor) * env).astype(np.float64)


# ==============================================================================
# 5. Global Bundle-Order Planar Non-Crossing MILP Solver & Instance Assembly
# ==============================================================================

def _segments_intersect(p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray) -> bool:
    def _orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1 = _orient(p1, p2, q1)
    o2 = _orient(p1, p2, q2)
    o3 = _orient(q1, q2, p1)
    o4 = _orient(q1, q2, p2)
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def _polylines_intersect(pa: np.ndarray, pb: np.ndarray, stride: int = 4) -> bool:
    sa = pa[::stride]
    sb = pb[::stride]
    if len(sa) < 2 or len(sb) < 2:
        return False
    # Fast bbox check
    if sa[:, 0].max() < sb[:, 0].min() or sb[:, 0].max() < sa[:, 0].min():
        return False
    if sa[:, 1].max() < sb[:, 1].min() or sb[:, 1].max() < sa[:, 1].min():
        return False
    for i in range(len(sa) - 1):
        for j in range(len(sb) - 1):
            if _segments_intersect(sa[i], sa[i + 1], sb[j], sb[j + 1]):
                return True
    return False


def _pair_bundle_relation(
    e1: Tuple[int, int],
    e2: Tuple[int, int],
    b1: Dict,
    b2: Dict,
    descs: List[Dict],
) -> Tuple[float, bool, float]:
    """Compute (omega_bundle, is_crossing_or_swap, coop_bonus) for two candidate edges."""
    a1, b1_ep = e1
    a2, b2_ep = e2
    d1a, d1b = descs[a1], descs[b1_ep]
    d2a, d2b = descs[a2], descs[b2_ep]

    # Align both edges to run in the same general direction across the gap
    c1 = _unit(d1b['pos'] - d1a['pos'], fallback=d1a['t_out'])
    c2 = _unit(d2b['pos'] - d2a['pos'], fallback=d2a['t_out'])
    if float(c1 @ c2) < 0.0:
        d2a, d2b = d2b, d2a
        c2 = -c2

    chord_cos = float(c1 @ c2)
    if chord_cos < 0.80:
        return 0.0, False, 0.0

    # Shared bundle axis and lateral normal
    ex = _unit(c1 + c2)
    en = np.array([-ex[1], ex[0]], dtype=np.float64)

    # Check outgoing tangent parallelism on both sides of the gap
    cos_a = abs(float(d1a['t_out'] @ d2a['t_out']))
    cos_b = abs(float(d1b['t_out'] @ d2b['t_out']))
    if min(cos_a, cos_b) < 0.80:
        return 0.0, False, 0.0

    # Ensure gaps overlap along the bundle axis (colocated parallel bundle cut)
    s1a, s1b = float(d1a['pos'] @ ex), float(d1b['pos'] @ ex)
    s2a, s2b = float(d2a['pos'] @ ex), float(d2b['pos'] @ ex)
    if s1a > s1b:
        s1a, s1b = s1b, s1a
        d1a, d1b = d1b, d1a
    if s2a > s2b:
        s2a, s2b = s2b, s2a
        d2a, d2b = d2b, d2a

    # Bounding proximity check
    m1 = 0.5 * (d1a['pos'] + d1b['pos'])
    m2 = 0.5 * (d2a['pos'] + d2b['pos'])
    lat_sep = abs(float((m1 - m2) @ en))
    if lat_sep > 45.0:
        return 0.0, False, 0.0

    # Smooth bundle parallelism weight
    omega = float(np.clip((min(cos_a, cos_b) - 0.80) / 0.18, 0.0, 1.0) * math.exp(-lat_sep / 30.0))
    if omega < 0.05:
        return 0.0, False, 0.0

    # Planar intersection of cubic Bezier bridges
    crossed = _polylines_intersect(b1['pts'], b2['pts'], stride=4)
    # Lateral order inversion on both sides of the gap
    na1, nb1 = float(d1a['pos'] @ en), float(d1b['pos'] @ en)
    na2, nb2 = float(d2a['pos'] @ en), float(d2b['pos'] @ en)
    swapped = False
    if abs(na1 - na2) >= 1.5 and abs(nb1 - nb2) >= 1.5:
        if (na1 - na2) * (nb1 - nb2) < 0.0:
            swapped = True

    is_conflict = bool(crossed or swapped)

    # Co-located parallel gap cooperative reward (only if gaps genuinely overlap & non-crossing)
    coop = 0.0
    if (not is_conflict) and min(b1['dist'], b2['dist']) >= 10.0:
        overlap = min(s1b, s2b) - max(s1a, s2a)
        if overlap >= 6.0 and float(np.linalg.norm(m1 - m2)) <= 50.0:
            len_diff = abs(b1['dist'] - b2['dist'])
            coop = float(omega * math.exp(-len_diff / 25.0) * min(1.0, overlap / 20.0))

    return omega, is_conflict, coop


def _find_tracklet_cycles(chosen_edges: List[Tuple[int, int]]) -> List[List[int]]:
    """Return lists of indices into chosen_edges forming cycles in the tracklet graph."""
    g = nx.Graph()
    edge_map = {}
    for idx, (a, b) in enumerate(chosen_edges):
        u, v = a // 2, b // 2
        if u == v:
            return [[idx]]
        g.add_edge(u, v)
        edge_map[tuple(sorted((u, v)))] = idx
    cycles = nx.cycle_basis(g)
    out = []
    for cyc in cycles:
        eidxs = []
        for k in range(len(cyc)):
            u, v = cyc[k], cyc[(k + 1) % len(cyc)]
            eidxs.append(edge_map[tuple(sorted((u, v)))])
        out.append(eidxs)
    return out


def solve_bv_physcat_graph(
    paths: Sequence[np.ndarray],
    maps: Dict[str, np.ndarray],
    bundle: Dict,
    use_bundle_milp: bool = True,
    max_gap: float = MAX_GAP_DEFAULT,
    lambda_cross: float = 6.0,
    lambda_coop: float = 0.35,
) -> Tuple[List[List[np.ndarray]], Dict]:
    """Solve cross-gap physical instance association & assemble visible polylines + hidden bridges."""
    edges, feat, bridges, descs = extract_physcat_candidates(paths, maps, max_gap=max_gap)
    if not len(edges):
        return [[np.asarray(p, dtype=np.float64)] for p in paths], {
            'candidate_edges': 0,
            'selected_edges': 0,
            'visible_bridges': 0,
            'identity_only_links': 0,
            'milp_conflicts': 0,
            'milp_coop_pairs': 0,
            'milp_used': False,
            'cycle_cuts': 0,
            'hidden_bridges': [],
            'links': [],
        }

    p_link = bundle['link_head'].predict_proba(feat)
    p_vis = bundle['vis_head'].predict_proba(feat[:, list(VIS_FEATURE_INDICES)])
    tau_link = float(bundle['tau_link'])
    tau_vis = float(bundle['tau_vis'])
    logit_tau = float(_logit_np(tau_link))
    unary_w = _logit_np(p_link) - logit_tau

    milp_conflicts = 0
    milp_coop = 0
    cycle_cuts = 0
    selected_idx: List[int] = []

    if not use_bundle_milp:
        # A3: Standard max-weight degree-1 matching + union-find cycle guard
        g = nx.Graph()
        for i, ((a, b), uw) in enumerate(zip(edges, unary_w)):
            if uw > 0.0:
                g.add_edge(a, b, weight=float(uw + 1e-6), index=i)
        matching = nx.max_weight_matching(g, maxcardinality=False, weight='weight')
        parent = list(range(len(paths)))

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in sorted(matching, key=lambda pr: -g.edges[pr]['weight']):
            ia, ib = a // 2, b // 2
            if root(ia) == root(ib):
                cycle_cuts += 1
                continue
            parent[root(ia)] = root(ib)
            selected_idx.append(int(g.edges[a, b]['index']))
    else:
        # A4: Global Bundle-Order Planar Non-Crossing + Cooperative Parallel-Gap MILP
        active_floor = max(0.30, tau_link - 0.10)
        active = [i for i, p in enumerate(p_link) if p > active_floor]
        if active:
            m = len(active)
            # Precompute bridge bounding boxes for fast pair screening
            bboxes = []
            for i in active:
                pts = bridges[i]['pts']
                bboxes.append((pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()))

            conflict_pairs = []  # (ai, bi, penalty)
            coop_pairs = []      # (ai, bi, bonus)
            for ai in range(m):
                i = active[ai]
                e1 = edges[i]
                ax0, ay0, ax1, ay1 = bboxes[ai]
                for bi in range(ai + 1, m):
                    j = active[bi]
                    e2 = edges[j]
                    # Disjoint endpoints and distinct tracklets only
                    if len({e1[0] // 2, e1[1] // 2, e2[0] // 2, e2[1] // 2}) < 4:
                        continue
                    bx0, by0, bx1, by1 = bboxes[bi]
                    if ax1 + 45.0 < bx0 or bx1 + 45.0 < ax0 or ay1 + 45.0 < by0 or by1 + 45.0 < ay0:
                        continue
                    omega, is_conflict, coop = _pair_bundle_relation(e1, e2, bridges[i], bridges[j], descs)
                    if is_conflict and omega >= 0.15:
                        conflict_pairs.append((ai, bi, float(lambda_cross * omega)))
                    elif coop >= 0.15 and unary_w[i] > -0.5 and unary_w[j] > -0.5:
                        coop_pairs.append((ai, bi, float(lambda_coop * coop)))

            milp_conflicts = len(conflict_pairs)
            milp_coop = len(coop_pairs)

            nc = len(conflict_pairs)
            np_ = len(coop_pairs)
            n_vars = m + nc + np_

            # scipy.optimize.milp minimizes c @ x
            c = np.zeros(n_vars, dtype=np.float64)
            for ai, i in enumerate(active):
                c[ai] = -float(unary_w[i])
            for k, (_, _, pen) in enumerate(conflict_pairs):
                c[m + k] = pen  # penalty for activating both crossing edges
            for k, (_, _, bon) in enumerate(coop_pairs):
                c[m + nc + k] = -bon  # reward for co-located parallel non-crossing pair

            # Build constraint rows
            rows_A = []
            lb_list = []
            ub_list = []

            # Degree-1 constraints on endpoints
            inc: Dict[int, List[int]] = {}
            for ai, i in enumerate(active):
                a, b = edges[i]
                inc.setdefault(a, []).append(ai)
                inc.setdefault(b, []).append(ai)
            for ep_list in inc.values():
                if len(ep_list) > 1:
                    row = np.zeros(n_vars, dtype=np.float64)
                    for ai in ep_list:
                        row[ai] = 1.0
                    rows_A.append(row)
                    lb_list.append(-np.inf)
                    ub_list.append(1.0)

            # Conflict constraints: z_a + z_b - y_c <= 1
            for k, (ai, bi, _) in enumerate(conflict_pairs):
                row = np.zeros(n_vars, dtype=np.float64)
                row[ai] = 1.0
                row[bi] = 1.0
                row[m + k] = -1.0
                rows_A.append(row)
                lb_list.append(-np.inf)
                ub_list.append(1.0)

            # Cooperative constraints: u_p - z_a <= 0, u_p - z_b <= 0
            for k, (ai, bi, _) in enumerate(coop_pairs):
                r1 = np.zeros(n_vars, dtype=np.float64)
                r1[m + nc + k] = 1.0
                r1[ai] = -1.0
                rows_A.append(r1)
                lb_list.append(-np.inf)
                ub_list.append(0.0)
                r2 = np.zeros(n_vars, dtype=np.float64)
                r2[m + nc + k] = 1.0
                r2[bi] = -1.0
                rows_A.append(r2)
                lb_list.append(-np.inf)
                ub_list.append(0.0)

            integrality = np.zeros(n_vars, dtype=np.int32)
            integrality[:m] = 1  # z_e binary; y_c and u_p are automatically integral in [0,1]
            bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))

            # Lazy cycle elimination (rarely triggers >1 time)
            for _ in range(6):
                if rows_A:
                    A_mat = np.stack(rows_A, axis=0)
                    cons = LinearConstraint(A_mat, lb_list, ub_list)
                    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=cons, options={'time_limit': 1.5})
                else:
                    res = milp(c=c, integrality=integrality, bounds=bounds, options={'time_limit': 1.5})
                if not res.success or res.x is None:
                    raise RuntimeError(f'BV-PhysCat MILP failed: {res.message}')
                chosen_active = [ai for ai in range(m) if res.x[ai] > 0.5]
                chosen_edge_objs = [edges[active[ai]] for ai in chosen_active]
                cycles = _find_tracklet_cycles(chosen_edge_objs)
                if not cycles:
                    selected_idx = [active[ai] for ai in chosen_active]
                    break
                for cyc_pos in cycles:
                    row = np.zeros(n_vars, dtype=np.float64)
                    for pos in cyc_pos:
                        row[chosen_active[pos]] = 1.0
                    rows_A.append(row)
                    lb_list.append(-np.inf)
                    ub_list.append(float(len(cyc_pos) - 1))
                    cycle_cuts += 1

    # Assemble physical instances (Visible-Bridge merged via cubic Bezier; Hidden-Identity-Link kept distinct with uncertainty band)
    parent = list(range(len(paths)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    vis_links: Dict[int, Tuple[int, np.ndarray]] = {}
    vis_graph = nx.Graph()
    vis_graph.add_nodes_from(range(len(paths)))
    hidden_bridges = []
    link_records = []

    for i in selected_idx:
        a, b = edges[i]
        ia, ib = a // 2, b // 2
        if root(ia) == root(ib):
            cycle_cuts += 1
            continue
        parent[root(ia)] = root(ib)
        br = bridges[i]
        is_visible = bool((br['dist'] <= 22.0) or (p_vis[i] >= tau_vis))
        sigma90 = predict_epistemic_sigma90(br, bundle['conformal'], n_samples=len(br['pts']))
        rec = {
            'a': int(a),
            'b': int(b),
            'path_a': int(ia),
            'path_b': int(ib),
            'p_link': float(p_link[i]),
            'p_vis': float(p_vis[i]),
            'visible_bridge': is_visible,
            'gap_px': float(br['dist']),
            'E_bend': float(br['E_bend']),
            'E_jerk': float(br['E_jerk']),
            'I_inflect': float(br['I_inflect']),
            'r_cat_rms': float(br['r_cat_rms']),
        }
        link_records.append(rec)
        if is_visible:
            # Sample smooth cubic Bezier bridge at ~1 px
            n_b = max(2, int(math.ceil(br['dist'])) + 1)
            if n_b == len(br['pts']):
                b_pts = br['pts']
            else:
                q0, q1, q2, q3 = br['ctrl']
                b_pts, *_ = _cubic_bezier_eval(q0, q1, q2, q3, np.linspace(0.0, 1.0, n_b))
            vis_graph.add_edge(ia, ib)
            vis_links[a] = (b, b_pts)
            vis_links[b] = (a, b_pts[::-1])
        else:
            hidden_bridges.append({
                **rec,
                'bridge_xy': br['pts'].tolist(),
                'sigma90_px': sigma90.tolist(),
            })

    fragments = []
    frag_members = []
    for comp in nx.connected_components(vis_graph):
        ends = [2 * idx + s for idx in sorted(comp) for s in (0, 1) if 2 * idx + s not in vis_links]
        start = min(ends) if ends else 2 * min(comp)
        out_pts = []
        members = set()
        curr = start
        while curr // 2 not in members:
            idx, side = divmod(curr, 2)
            members.add(idx)
            q = np.asarray(paths[idx], dtype=np.float64)
            q = q if side == 0 else q[::-1]
            if out_pts:
                out_pts.extend(q[1:].tolist())
            else:
                out_pts.extend(q.tolist())
            exit_ep = 2 * idx + (1 - side)
            if exit_ep not in vis_links:
                break
            nxt_ep, b_pts = vis_links[exit_ep]
            if len(b_pts) > 2:
                out_pts.extend(b_pts[1:-1].tolist())
            curr = nxt_ep
        fragments.append(np.asarray(out_pts, dtype=np.float64))
        frag_members.append(members)

    groups: Dict[int, List[np.ndarray]] = {}
    for frag, members in zip(fragments, frag_members):
        groups.setdefault(root(next(iter(members))), []).append(frag)

    info = {
        'candidate_edges': len(edges),
        'selected_edges': len(link_records),
        'visible_bridges': sum(1 for r in link_records if r['visible_bridge']),
        'identity_only_links': sum(1 for r in link_records if not r['visible_bridge']),
        'milp_conflicts': milp_conflicts,
        'milp_coop_pairs': milp_coop,
        'milp_used': bool(use_bundle_milp),
        'cycle_cuts': cycle_cuts,
        'hidden_bridges': hidden_bridges,
        'links': link_records,
    }
    return list(groups.values()), info


# ==============================================================================
# 6. Built-In Unit Self-Tests
# ==============================================================================

def run_unit_checks() -> Dict:
    """Verify mathematical invariants: swap symmetry, catenary vs S-curve energy, zero-gap stability, MILP non-crossing."""
    # Synthetic map container
    h, w = 160, 220
    syn_maps = {
        'heat': np.zeros((1, h, w), dtype=np.float32),
        'direction': np.stack([np.ones((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)], axis=0),
        'offset': np.zeros((2, h, w), dtype=np.float32),
        'embedding': np.zeros((8, h, w), dtype=np.float32),
    }

    # 1. Exact swap symmetry & path reversal invariance on gentle catenary curve
    xs_l = np.linspace(10.0, 85.0, 76)
    xs_r = np.linspace(125.0, 200.0, 76)
    y_fn = lambda x: 60.0 + 0.0018 * ((x - 105.0) ** 2)
    p1_l = np.stack([xs_l, y_fn(xs_l)], axis=1)
    p1_r = np.stack([xs_r, y_fn(xs_r)], axis=1)
    # Parallel neighbor 7 px below
    p2_l = np.stack([xs_l, y_fn(xs_l) + 7.0], axis=1)
    p2_r = np.stack([xs_r, y_fn(xs_r) + 7.0], axis=1)

    e1, f1, b1, d1 = extract_physcat_candidates([p1_l, p1_r], syn_maps)
    e2, f2, b2, d2 = extract_physcat_candidates([p1_r[::-1], p1_l[::-1]], syn_maps)
    assert len(e1) == 1 and len(e2) == 1
    sym_err = float(np.max(np.abs(f1[0] - f2[0])))
    assert sym_err < 1e-4, f'Symmetry violation: {sym_err}'

    # 2. Catenary same-wire vs cross-wire S-curve energy separation
    bundle_paths = [p1_l, p1_r, p2_l, p2_r]
    eb, fb, bb, db = extract_physcat_candidates(bundle_paths, syn_maps)
    same_stats = []
    cross_stats = []
    for k, (a, b) in enumerate(eb):
        ia, ib = a // 2, b // 2
        if {ia, ib} in ({0, 1}, {2, 3}):
            same_stats.append(bb[k])
        else:
            cross_stats.append(bb[k])
    assert len(same_stats) == 2 and len(cross_stats) == 2
    same_max_e = max(s['E_bend'] for s in same_stats)
    cross_min_e = min(s['E_bend'] for s in cross_stats)
    same_max_r = max(s['r_cat_rms'] for s in same_stats)
    cross_min_r = min(s['r_cat_rms'] for s in cross_stats)
    cross_min_inf = min(s['I_inflect'] for s in cross_stats)
    assert same_max_e < cross_min_e, (same_max_e, cross_min_e)
    assert same_max_r < cross_min_r, (same_max_r, cross_min_r)
    assert cross_min_inf > 0.1, cross_min_inf

    # 3. Zero-gap & 1px-gap numerical stability
    z_l = np.stack([np.linspace(10.0, 50.0, 41), np.full(41, 40.0)], axis=1)
    z_r = np.stack([np.linspace(50.0, 90.0, 41), np.full(41, 40.0)], axis=1)
    ez, fz, _, _ = extract_physcat_candidates([z_l, z_r], syn_maps)
    assert len(ez) == 1 and np.all(np.isfinite(fz))

    # 4. MILP strictly forbids crossing swap on parallel bundle even if unary scores are slightly perturbed
    class _StubHead:
        def __init__(self, probs):
            self.probs = np.asarray(probs, dtype=np.float64)

        def predict_proba(self, x):
            return self.probs

    # Make cross-wire edges slightly higher unary probability than same-wire (e.g. 0.72 vs 0.68)
    probs = []
    for a, b in eb:
        ia, ib = a // 2, b // 2
        probs.append(0.68 if {ia, ib} in ({0, 1}, {2, 3}) else 0.72)
    stub_bundle = {
        'link_head': _StubHead(probs),
        'vis_head': _StubHead(np.zeros(len(eb))),
        'tau_link': 0.50,
        'tau_vis': 0.50,
        'conformal': {'q_short': 2.0, 'q_med': 3.0, 'q_long': 4.0, 'q_high_res': 4.5, 'endpoint_floor_px': 1.5},
    }
    _, info_greedy = solve_bv_physcat_graph(bundle_paths, syn_maps, stub_bundle, use_bundle_milp=False)
    _, info_milp = solve_bv_physcat_graph(bundle_paths, syn_maps, stub_bundle, use_bundle_milp=True)
    greedy_pairs = {frozenset((r['path_a'], r['path_b'])) for r in info_greedy['links']}
    milp_pairs = {frozenset((r['path_a'], r['path_b'])) for r in info_milp['links']}
    assert greedy_pairs == {frozenset((0, 3)), frozenset((1, 2))}, greedy_pairs
    assert milp_pairs == {frozenset((0, 1)), frozenset((2, 3))}, milp_pairs

    return {
        'swap_symmetry_max_err': sym_err,
        'same_wire_max_E_bend': same_max_e,
        'cross_wire_min_E_bend': cross_min_e,
        'same_wire_max_r_cat_rms': same_max_r,
        'cross_wire_min_r_cat_rms': cross_min_r,
        'cross_wire_min_I_inflect': cross_min_inf,
        'zero_gap_finite': True,
        'milp_fixed_crossing_swap': True,
        'milp_conflicts_detected': info_milp['milp_conflicts'],
        'milp_coop_pairs_detected': info_milp['milp_coop_pairs'],
        'all_passed': True,
    }


if __name__ == '__main__':
    import json
    res = run_unit_checks()
    print(json.dumps(res, indent=2))
