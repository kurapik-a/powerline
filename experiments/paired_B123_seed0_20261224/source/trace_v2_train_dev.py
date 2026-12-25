"""Train-only development and ablation of trace_maps_v2 variants on frozen B0-Full (seed 0/1/2).
Does NOT touch val or test during design/parameter verification.
"""
import math
import time
from collections import defaultdict

import networkx as nx
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label as cc_label, map_coordinates
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from local_data import load_documents, sample_line
from local_graph import length, trace_maps
from local_model import predict_maps
from trace_v2_verify import evaluate_all_metrics, load_b0full_model, verify_frozen_integrity


def _build_skeleton_graph(ridge):
    """Exact same skeletonization + staircase-free 8-neighbor graph as baseline trace_maps."""
    sk = skeletonize(ridge)
    ys, xs = np.nonzero(sk)
    pixels = set(zip(xs.tolist(), ys.tolist()))
    adj = {}
    for x, y in pixels:
        neighbors = []
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                q = (x + dx, y + dy)
                if (dx == 0 and dy == 0) or q not in pixels:
                    continue
                if dx and dy and ((x + dx, y) in pixels or (x, y + dy) in pixels):
                    continue
                neighbors.append(q)
        adj[(x, y)] = sorted(neighbors)
    return pixels, adj


def _extract_chains(pixels, adj):
    """Decompose skeleton graph into maximal degree-2 chains and isolated loops."""
    visited = set()
    chains = []
    starts = sorted(k for k, v in adj.items() if len(v) != 2)

    def walk(a, b):
        result = [a]
        previous, current = a, b
        while True:
            visited.add(tuple(sorted([previous, current])))
            result.append(current)
            if len(adj[current]) != 2:
                break
            nxt = adj[current][0] if adj[current][1] == previous else adj[current][1]
            if tuple(sorted([current, nxt])) in visited:
                break
            previous, current = current, nxt
        return result

    for a in starts + sorted(pixels):
        for b in adj[a]:
            if tuple(sorted([a, b])) in visited:
                continue
            chains.append(walk(a, b))
    return chains


def _chain_len(pts):
    if len(pts) < 2:
        return 0.0
    a = np.asarray(pts, dtype=np.float64)
    return float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum())


def _outgoing_tangent(pts, from_start=True, span=10):
    """Unit vector pointing AWAY from the endpoint along the chain."""
    arr = np.asarray(pts if from_start else pts[::-1], dtype=np.float64)
    if len(arr) < 2:
        return np.array([1.0, 0.0])
    k = min(span, len(arr) - 1)
    v = arr[k] - arr[0]
    n = np.linalg.norm(v)
    if n < 1e-6:
        v = arr[-1] - arr[0]
        n = np.linalg.norm(v)
    return v / max(n, 1e-6)


def _merge_two_chains(c1, end1, c2, end2):
    """Merge c1 (joining at end1: 0=start, 1=end) with c2 (joining at end2: 0=start, 1=end)."""
    a = list(c1[::-1]) if end1 == 0 else list(c1)
    b = list(c2) if end2 == 0 else list(c2[::-1])
    if a[-1] == b[0]:
        return a + b[1:]
    return a + b


def _clean_skeleton_chains(pixels, adj, spur_len=12.0, junction_cos=0.766, bridge_max_len=4.0):
    """M1: Iterative short-spur pruning + tiny junction-cluster handling + collinear pass-through."""
    chains = _extract_chains(pixels, adj)
    if not chains:
        return []

    # Active chains stored in dict cid -> list of (x, y)
    active = {i: c for i, c in enumerate(chains)}

    def node_incidence():
        inc = defaultdict(list)  # node -> list of (cid, side) where side 0=start, 1=end
        for cid, c in active.items():
            if c[0] == c[-1] and len(c) > 2:
                # closed loop, no endpoints
                continue
            inc[c[0]].append((cid, 0))
            inc[c[-1]].append((cid, 1))
        return inc

    # Step 1a: Iteratively prune short dead-end spurs attached to degree>=3 junctions
    changed = True
    while changed:
        changed = False
        inc = node_incidence()
        # Find dead-end spurs: one end deg==1, other end deg>=3, length < spur_len
        spurs = []
        for cid, c in list(active.items()):
            if c[0] == c[-1] and len(c) > 2:
                continue
            d0, d1 = len(inc[c[0]]), len(inc[c[-1]])
            if (d0 == 1 and d1 >= 3) or (d1 == 1 and d0 >= 3):
                L = _chain_len(c)
                if L < spur_len:
                    spurs.append((L, cid))
        if spurs:
            # Remove shortest spur first to avoid deleting both arms of a fork simultaneously
            spurs.sort()
            _, cid = spurs[0]
            c = active.pop(cid)
            changed = True
            # Re-check if the junction node dropped to degree 2 -> merge the two remaining chains
            inc = node_incidence()
            for end_node in (c[0], c[-1]):
                if len(inc[end_node]) == 2:
                    (c1, s1), (c2, s2) = inc[end_node]
                    if c1 != c2 and c1 in active and c2 in active:
                        merged = _merge_two_chains(active.pop(c1), s1, active.pop(c2), s2)
                        active[max(active.keys(), default=-1) + 1] = merged

    # Step 1b: Handle tiny internal bridge edges (len <= bridge_max_len) connecting two deg>=3 nodes
    # (classic X-crossing decomposed into two Y-junctions 1-3 px apart by skeletonize)
    changed = True
    while changed:
        changed = False
        inc = node_incidence()
        bridges = []
        for cid, c in list(active.items()):
            if c[0] == c[-1]:
                continue
            if len(inc[c[0]]) >= 3 and len(inc[c[-1]]) >= 3:
                L = _chain_len(c)
                if L <= bridge_max_len:
                    bridges.append((L, cid))
        if not bridges:
            break
        bridges.sort()
        _, bcid = bridges[0]
        bc = active[bcid]
        u, v = bc[0], bc[-1]
        u_arms = [(c, s) for c, s in inc[u] if c != bcid]
        v_arms = [(c, s) for c, s in inc[v] if c != bcid]
        # Score cross-pairs (arm at u, arm at v) by collinearity
        pairs = []
        for ca, sa in u_arms:
            ta = _outgoing_tangent(active[ca], from_start=(sa == 0))
            for cb, sb in v_arms:
                if ca == cb:
                    continue
                tb = _outgoing_tangent(active[cb], from_start=(sb == 0))
                cos_val = float(-np.dot(ta, tb))
                if cos_val >= junction_cos:
                    pairs.append((cos_val, ca, sa, cb, sb))
        if pairs:
            pairs.sort(reverse=True)
            _, ca, sa, cb, sb = pairs[0]
            # Merge ca -- bridge -- cb
            active.pop(bcid)
            chain_a = active.pop(ca)
            chain_b = active.pop(cb)
            tmp = _merge_two_chains(chain_a, sa, bc, 0)
            merged = _merge_two_chains(tmp, 1, chain_b, sb)
            active[max(active.keys(), default=-1) + 1] = merged
            changed = True
            # Also merge any degree-2 nodes left at u or v
            inc2 = node_incidence()
            for node in (u, v):
                if len(inc2[node]) == 2:
                    (c1, s1), (c2, s2) = inc2[node]
                    if c1 != c2 and c1 in active and c2 in active:
                        m2 = _merge_two_chains(active.pop(c1), s1, active.pop(c2), s2)
                        active[max(active.keys(), default=-1) + 1] = m2
        else:
            break

    # Step 1c: Collinear pass-through at remaining degree >= 3 junctions
    inc = node_incidence()
    junction_nodes = sorted(n for n, arms in inc.items() if len(arms) >= 3)
    for node in junction_nodes:
        inc = node_incidence()
        arms = [(c, s) for c, s in inc.get(node, []) if c in active]
        if len(arms) < 3:
            continue
        pairs = []
        for idx_i in range(len(arms)):
            ci, si = arms[idx_i]
            ti = _outgoing_tangent(active[ci], from_start=(si == 0))
            for idx_j in range(idx_i + 1, len(arms)):
                cj, sj = arms[idx_j]
                if ci == cj:
                    continue
                tj = _outgoing_tangent(active[cj], from_start=(sj == 0))
                cos_val = float(-np.dot(ti, tj))
                if cos_val >= junction_cos:
                    pairs.append((cos_val, ci, si, cj, sj))
        pairs.sort(reverse=True)
        used = set()
        for cos_val, ci, si, cj, sj in pairs:
            if ci in used or cj in used or ci not in active or cj not in active:
                continue
            used.add(ci)
            used.add(cj)
            merged = _merge_two_chains(active.pop(ci), si, active.pop(cj), sj)
            active[max(active.keys(), default=-1) + 1] = merged

    return [np.asarray(c, dtype=np.float32) for c in active.values()]


def _micro_gap_stitch(chains, heat, max_gap=6.0, min_bridge_heat=0.20, min_cos=0.80, max_lat=2.0, min_pair_long=8.0):
    """Bridge tiny visible-ridge raster/NMS gaps (<= max_gap px) where heat stays >= min_bridge_heat."""
    if len(chains) < 2:
        return chains
    # Work on pixel-grid chains (before offset)
    active = {i: c.copy() for i, c in enumerate(chains)}
    changed = True
    while changed and len(active) >= 2:
        changed = False
        cids = sorted(active.keys())
        endpoints = []  # (cid, side, xy, out_tan, L)
        for cid in cids:
            c = active[cid]
            L = length(c)
            if L < 2.0:
                continue
            for side in (0, 1):
                xy = c[0] if side == 0 else c[-1]
                # Outgoing tangent pointing OUT of the endpoint (opposite of inward tangent)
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
            if max(Li, Lj) < min_pair_long:
                continue
            delta = pj - pi
            dist = float(np.linalg.norm(delta))
            if dist < 1e-6:
                ca = cb = 1.0
                lat = 0.0
            else:
                unit = delta / dist
                ca = float(np.dot(vi, unit))
                cb = float(np.dot(vj, -unit))
                lat = max(abs(float(vi[0] * delta[1] - vi[1] * delta[0])),
                          abs(float(vj[0] * delta[1] - vj[1] * delta[0])))
            parallel = float(np.dot(vi, -vj))
            if dist > 2.0 and (ca < min_cos or cb < min_cos or lat > max_lat):
                continue
            if parallel < min_cos:
                continue
            # Check continuous heat support along the tiny bridge
            n_steps = max(3, int(math.ceil(dist * 2)) + 1)
            t = np.linspace(0.0, 1.0, n_steps)
            q = pi[None] + t[:, None] * delta[None]
            vals = map_coordinates(heat, [q[:, 1], q[:, 0]], order=1, mode='nearest')
            if float(vals.min()) < min_bridge_heat:
                continue
            score = parallel - 0.1 * dist + 0.3 * float(vals.mean())
            if best is None or score > best[0]:
                best = (score, ci, si, cj, sj)
        if best is not None:
            _, ci, si, cj, sj = best
            a = active.pop(ci)
            b = active.pop(cj)
            a_seq = a[::-1] if si == 0 else a
            b_seq = b if sj == 0 else b[::-1]
            # Avoid duplicate point if distance == 0
            if np.allclose(a_seq[-1], b_seq[0]):
                merged = np.concatenate([a_seq, b_seq[1:]], axis=0)
            else:
                merged = np.concatenate([a_seq, b_seq], axis=0)
            active[max(active.keys(), default=-1) + 1] = merged
            changed = True
    return list(active.values())


def _apply_offset_and_filter(chains, maps, min_length=12.0, min_high_px=0, heat_high=0.35):
    p = maps['heat'][0]
    paths = []
    short = 0
    for q in chains:
        if length(q) < min_length:
            short += 1
            continue
        ix = np.rint(q[:, 0]).astype(int).clip(0, p.shape[1] - 1)
        iy = np.rint(q[:, 1]).astype(int).clip(0, p.shape[0] - 1)
        if min_high_px > 0 and int((p[iy, ix] >= heat_high).sum()) < min_high_px:
            short += 1
            continue
        off = maps['offset'][:, iy, ix].T.clip(-1, 1) * 4.0
        q_out = q.astype(np.float32) + off.astype(np.float32)
        q_out[:, 0] = q_out[:, 0].clip(0, p.shape[1] - 1)
        q_out[:, 1] = q_out[:, 1].clip(0, p.shape[0] - 1)
        paths.append(q_out)
    return paths, short


def _narrow_path_dedup(paths, heat, max_dist=2.5, min_overlap=0.80, min_cos=0.94):
    """Suppress narrow parallel double-ridge duplicates (strictly < 2.5 px, collinear within ~20 deg)."""
    if len(paths) < 2:
        return paths
    # Sort descending by arc length
    order = sorted(range(len(paths)), key=lambda i: -length(paths[i]))
    kept = []
    kept_samples = []
    kept_tangents = []
    kept_trees = []
    for idx in order:
        p = paths[idx]
        pts, tans = sample_line(p, spacing=1.0)
        is_dup = False
        for k_pts, k_tans, k_tree in zip(kept_samples, kept_tangents, kept_trees):
            d, nn = k_tree.query(pts)
            near = d <= max_dist
            if near.mean() >= min_overlap:
                cos_align = np.abs(np.sum(tans[near] * k_tans[nn[near]], axis=1))
                if float(cos_align.mean()) >= min_cos:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(p)
            kept_samples.append(pts)
            kept_tangents.append(tans)
            kept_trees.append(cKDTree(pts))
    return kept


def make_tracer(mode, t_high=0.35, t_low=0.20, min_length=12.0, max_gap=6.0, junction_cos=0.766, dedup_dist=2.5):
    def tracer(maps):
        p = maps['heat'][0]
        d = maps['direction']
        theta = 0.5 * np.arctan2(d[1], d[0])
        yy, xx = np.mgrid[:p.shape[0], :p.shape[1]]
        nx_, ny_ = -np.sin(theta), np.cos(theta)
        plus = map_coordinates(p, [yy + ny_, xx + nx_], order=1, mode='nearest')
        minus = map_coordinates(p, [yy - ny_, xx - nx_], order=1, mode='nearest')
        is_peak = (p >= plus) & (p >= minus)

        if mode == 'M0_base':
            return trace_maps(maps, threshold=t_high, min_length=min_length)

        ridge_high = (p >= t_high) & is_peak
        if mode in ('M1_spur_junc', 'M2b_microgap', 'M3_microgap_dedup'):
            ridge = ridge_high
            min_high_px = 0
        elif mode in ('M2a_hyst_core', 'M2ab_hyst_microgap', 'M3_all'):
            ridge_low = (p >= t_low) & is_peak
            # Keep only 8-connected components of ridge_low containing a strong ridge_high core (>=12 px)
            lbl, n_cc = cc_label(ridge_low, structure=np.ones((3, 3), dtype=int))
            if n_cc > 0:
                high_counts = np.bincount(lbl[ridge_high], minlength=n_cc + 1)
                keep_cc = np.zeros(n_cc + 1, dtype=bool)
                keep_cc[1:] = high_counts[1:] >= 12
                ridge = keep_cc[lbl]
            else:
                ridge = ridge_high
            min_high_px = 12
        else:
            raise ValueError(mode)

        pixels, adj = _build_skeleton_graph(ridge)
        chains = _clean_skeleton_chains(pixels, adj, spur_len=min_length, junction_cos=junction_cos)

        if mode in ('M2b_microgap', 'M2ab_hyst_microgap', 'M3_microgap_dedup', 'M3_all'):
            chains = _micro_gap_stitch(
                chains, p, max_gap=max_gap, min_bridge_heat=t_low,
                min_cos=0.80, max_lat=2.0, min_pair_long=8.0
            )

        paths, short = _apply_offset_and_filter(chains, maps, min_length=min_length, min_high_px=min_high_px, heat_high=t_high)

        if mode in ('M3_microgap_dedup', 'M3_all'):
            paths = _narrow_path_dedup(paths, p, max_dist=dedup_dist, min_overlap=0.80, min_cos=0.94)

        return paths, {'ridge_pixels': len(pixels), 'paths_after_min_length': len(paths), 'short_paths_removed': short}
    return tracer


def main():
    verify_frozen_integrity()
    docs, _ = load_documents()
    modes = ['M0_base', 'M1_spur_junc', 'M2a_hyst_core', 'M2b_microgap', 'M2ab_hyst_microgap', 'M3_microgap_dedup', 'M3_all']
    agg = {m: [] for m in modes}

    for s in range(3):
        model = load_b0full_model(s)
        train_maps = {}
        for d in docs['train']:
            rgb = np.array(Image.open(d['image_path']).convert('RGB'))
            train_maps[d['image_id']] = predict_maps(model, rgb)
        del model
        torch.cuda.empty_cache()
        for m in modes:
            det, integ, _, _ = evaluate_all_metrics(docs['train'], train_maps, make_tracer(m), s, exclude_032001=False)
            agg[m].append((det, integ))
        print(f'Finished train seed {s}', flush=True)

    print('\n=== TRAIN (64 manual images, 3-seed mean) ===')
    hdr = f"{'Mode':20s} | {'Comp/611':8s} | {'Whole/669':9s} | {'Multi':5s} | {'NoGap':5s} | {'Gap':4s} | {'Dup':4s} | {'Br':4s} | {'Hit%':6s} | {'Med':5s} | {'P90':5s} | {'Prec4':6s} | {'Rec4':6s} | {'ShRec':6s} | {'EmpP':4s}"
    print(hdr)
    print('-' * len(hdr))
    for m in modes:
        dets = [x[0] for x in agg[m]]
        ints = [x[1] for x in agg[m]]
        comp = np.mean([x['complete'] for x in ints])
        whole = np.mean([x['whole'] for x in ints])
        multi = np.mean([x['multi'] for x in ints])
        nogap = np.mean([x['multi_no_gap'] for x in ints])
        gap = np.mean([x['gap'] for x in ints])
        dup = np.mean([x['dup'] for x in ints])
        br = np.mean([x['branches'] for x in ints])
        hit = 100 * np.mean([x['hit'] / x['total_endpoints'] for x in ints])
        med = np.mean([x['median'] for x in ints])
        p90 = np.mean([x['p90'] for x in ints])
        pr = 100 * np.mean([x['precision4'] for x in dets])
        rc = 100 * np.mean([x['recall4'] for x in dets])
        sh = 100 * np.mean([x['short_recall4'] for x in dets])
        ep = np.mean([x['empty_false_paths'] for x in dets])
        print(f"{m:20s} | {comp:8.1f} | {whole:9.1f} | {multi:5.1f} | {nogap:5.1f} | {gap:4.1f} | {dup:4.1f} | {br:4.1f} | {hit:5.2f}% | {med:5.2f} | {p90:5.2f} | {pr:5.2f}% | {rc:5.2f}% | {sh:5.2f}% | {ep:4.1f}")


if __name__ == '__main__':
    main()
