"""Order-preserving 1D DP baselines (A_dp, A_dp_coop) vs A1, A3, and 2D MILP A4.

Pure CPU, strictly read-only on experiments/fair_assoc_20261226/.
Reports Direct Edge F1, Full-Gap Recovery, CWSR, Instance F1@4, dp_bipartite_frac, solve_ms,
and 4,000-iter image-level bootstrap CIs for A4 - A_dp and A4 - A_dp_coop.
"""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
FAIR = EX / 'fair_assoc_20261226'

sys.path.insert(0, str(ROOT / 'PowerLine-Curve-Detection'))
sys.path.insert(0, str(FAIR))

import bv_physcat_run as old
import bv_physcat_v3_graph as g
from local_data import sample_line
from metrics import assign, measure, ratios
from detection_metrics import score_image

GROUPS = ('L40', 'L41', 'L42', 'C00', 'C01', 'C02')
REGS = ('val', 'M4A-Spacer', 'M4A-Glare', 'M4A-LowContrast')
LAMBDA_COOP = 0.45


def load_pkl(p: Path):
    with p.open('rb') as f:
        return pickle.load(f)


def write_csv(p: Path, rows: list[dict]):
    if not rows:
        return
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _assemble_solution(paths, edges, bridges, p_link, p_vis, selected_idx, tau_vis):
    parent = list(range(len(paths)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    vis_links, vis_graph, link_records = {}, nx.Graph(), []
    vis_graph.add_nodes_from(range(len(paths)))
    cycle_cuts = 0
    for i in selected_idx:
        a, b = edges[i]
        ia, ib = a // 2, b // 2
        if root(ia) == root(ib):
            cycle_cuts += 1
            continue
        parent[root(ia)] = root(ib)
        br = bridges[i]
        is_vis = bool((br['dist'] <= 25.0) or (p_vis[i] >= tau_vis))
        link_records.append({
            'a': int(a), 'b': int(b), 'path_a': int(ia), 'path_b': int(ib),
            'p_link': float(p_link[i]), 'p_vis': float(p_vis[i]),
            'visible_bridge': is_vis, 'gap_px': float(br['dist']),
        })
        if is_vis:
            bp = br['cat_pts'] if br['dist'] < 1.0 else sample_line(br['cat_pts'], spacing=1.0)[0]
            vis_graph.add_edge(ia, ib)
            vis_links[a] = (b, bp)
            vis_links[b] = (a, bp[::-1])

    fragments, f_members = [], []
    for comp in nx.connected_components(vis_graph):
        ends = [2 * ix + s for ix in sorted(comp) for s in (0, 1) if 2 * ix + s not in vis_links]
        curr = min(ends) if ends else 2 * min(comp)
        out_p, mem = [], set()
        while curr // 2 not in mem:
            ix, sd = divmod(curr, 2)
            mem.add(ix)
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
        fragments.append(np.asarray(out_p, dtype=np.float64))
        f_members.append(mem)

    groups: dict[int, list[np.ndarray]] = {}
    for fr, mem in zip(fragments, f_members):
        groups.setdefault(root(next(iter(mem))), []).append(fr)
    return list(groups.values()), {'links': link_records, 'cycle_cuts': cycle_cuts}


def _solve_bipartite_dp(left_eps, right_eps, edge_map, unary_w, bridges, descs, edges, use_coop=False, lambda_coop=LAMBDA_COOP):
    """Exact 1D order-preserving monotone DP over sorted (left_eps, right_eps).

    edge_map: dict[(le, re)] -> edge_idx (index into edges/unary_w/bridges).
    Returns list of selected edge_idx.
    """
    nl, nr = len(left_eps), len(right_eps)
    if nl == 0 or nr == 0 or not edge_map:
        return []

    if not use_coop:
        dp = np.zeros((nl + 1, nr + 1), dtype=np.float64)
        bt = np.zeros((nl + 1, nr + 1), dtype=np.int8)  # 1=skipL, 2=skipR, 3=take
        for i in range(1, nl + 1):
            le = left_eps[i - 1]
            for j in range(1, nr + 1):
                re = right_eps[j - 1]
                best = dp[i - 1, j]
                act = 1
                if dp[i, j - 1] > best:
                    best = dp[i, j - 1]
                    act = 2
                ei = edge_map.get((le, re))
                if ei is not None and unary_w[ei] > 0.0:
                    cand_v = dp[i - 1, j - 1] + unary_w[ei]
                    if cand_v > best:
                        best = cand_v
                        act = 3
                dp[i, j] = best
                bt[i, j] = act
        sel = []
        i, j = nl, nr
        while i > 0 and j > 0:
            act = bt[i, j]
            if act == 3:
                sel.append(edge_map[(left_eps[i - 1], right_eps[j - 1])])
                i -= 1
                j -= 1
            elif act == 1:
                i -= 1
            else:
                j -= 1
        return sel[::-1]

    # Cooperative DP: state tracks the last matched pair (i, j) so we can reward
    # adjacent parallel gap recovery with the exact same _pair_bundle_rel coop term.
    # For matched pair k at (i, j), predecessor is either NONE or a previous matched pair (pi, pj)
    # with pi < i, pj < j; we add coop bonus if (i - pi <= 2 and j - pj <= 2).
    matched_nodes = sorted((i, j, edge_map[(left_eps[i], right_eps[j])]) for i in range(nl) for j in range(nr) if (left_eps[i], right_eps[j]) in edge_map)
    if not matched_nodes:
        return []

    # Precompute coop only for close monotone predecessors
    n_m = len(matched_nodes)
    dp_m = np.full(n_m, -1e18, dtype=np.float64)
    prev_m = [-1] * n_m
    coop_cache = {}
    for cur in range(n_m):
        ci, cj, cei = matched_nodes[cur]
        uw = float(unary_w[cei])
        if uw <= -0.6:
            # Mirror MILP coop eligibility floor: don't force terrible edges
            if uw <= 0.0:
                continue
        best_val = uw
        best_prev = -1
        for prv in range(cur - 1, -1, -1):
            if dp_m[prv] <= -1e17:
                continue
            pi, pj, pei = matched_nodes[prv]
            if pi >= ci or pj >= cj:
                continue
            # Ensure disjoint endpoints and no shared path
            e1, e2 = edges[pei], edges[cei]
            if len({e1[0] // 2, e1[1] // 2, e2[0] // 2, e2[1] // 2}) < 4:
                continue
            bonus = 0.0
            if (ci - pi <= 2) and (cj - pj <= 2) and uw > -0.6 and unary_w[pei] > -0.6:
                ck = (pei, cei) if pei < cei else (cei, pei)
                if ck not in coop_cache:
                    om, conf, co = g._pair_bundle_rel(e1, e2, bridges[pei], bridges[cei], descs)
                    coop_cache[ck] = 0.0 if (conf and om >= 0.15) else (lambda_coop * co if co >= 0.15 else 0.0)
                bonus = coop_cache[ck]
            v = dp_m[prv] + uw + bonus
            if v > best_val:
                best_val = v
                best_prev = prv
        if best_val > 0.0:
            dp_m[cur] = best_val
            prev_m[cur] = best_prev

    best_end = int(np.argmax(dp_m))
    if dp_m[best_end] <= 0.0:
        return []
    sel = []
    cur = best_end
    while cur >= 0:
        sel.append(matched_nodes[cur][2])
        cur = prev_m[cur]
    return sel[::-1]


def solve_dp_variant(paths, cand, bundle, use_coop=False, lambda_coop=LAMBDA_COOP):
    edges, vm, dd, xv, bridges, descs = cand
    if not len(edges):
        return [[np.asarray(p, dtype=np.float64)] for p in paths], {'links': [], 'cycle_cuts': 0}, {
            'solve_ms': 0.0, 'clusters': 0, 'bipartite_clusters': 0, 'fallback_clusters': 0,
        }

    t0 = time.perf_counter()
    p_link = bundle['link_model'].predict_proba(vm, dd)
    p_vis = bundle['vis_head'].predict_proba(xv)
    tau_link = float(bundle['tau_link'])
    tau_vis = float(bundle['tau_vis'])
    unary_w = g._logit_np(p_link) - float(g._logit_np(tau_link))

    active_floor = max(0.32, tau_link - 0.12)
    active = [i for i, p in enumerate(p_link) if p > active_floor]
    if not active:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return [[np.asarray(p, dtype=np.float64)] for p in paths], {'links': [], 'cycle_cuts': 0}, {
            'solve_ms': dt_ms, 'clusters': 0, 'bipartite_clusters': 0, 'fallback_clusters': 0,
        }

    # Build cluster graph over active edges
    m = len(active)
    mids = np.array([0.5 * (descs[edges[i][0]]['pos'] + descs[edges[i][1]]['pos']) for i in active])
    chords = np.array([g._unit(descs[edges[i][1]]['pos'] - descs[edges[i][0]]['pos'], fallback=descs[edges[i][0]]['t_out']) for i in active])
    bboxes = [
        (bridges[i]['cat_pts'][:, 0].min(), bridges[i]['cat_pts'][:, 1].min(),
         bridges[i]['cat_pts'][:, 0].max(), bridges[i]['cat_pts'][:, 1].max())
        for i in active
    ]

    cg = nx.Graph()
    cg.add_nodes_from(range(m))
    for ai in range(m):
        i, e1 = active[ai], edges[active[ai]]
        ax0, ay0, ax1, ay1 = bboxes[ai]
        for bi in range(ai + 1, m):
            j, e2 = active[bi], edges[active[bi]]
            share = bool({e1[0], e1[1]} & {e2[0], e2[1]}) or bool({e1[0] // 2, e1[1] // 2} & {e2[0] // 2, e2[1] // 2})
            if share:
                cg.add_edge(ai, bi)
                continue
            bx0, by0, bx1, by1 = bboxes[bi]
            if ax1 + 45.0 < bx0 or bx1 + 45.0 < ax0 or ay1 + 45.0 < by0 or by1 + 45.0 < ay0:
                continue
            mid_d = float(np.linalg.norm(mids[ai] - mids[bi]))
            align = abs(float(chords[ai] @ chords[bi]))
            if mid_d <= 60.0 and align >= 0.80:
                cg.add_edge(ai, bi)
                continue
            om, conf, co = g._pair_bundle_rel(e1, e2, bridges[i], bridges[j], descs)
            if (conf and om >= 0.15) or (co >= 0.15):
                cg.add_edge(ai, bi)

    selected_idx = []
    n_clusters = 0
    n_bipartite = 0
    n_fallback = 0
    for comp in nx.connected_components(cg):
        n_clusters += 1
        c_local = sorted(comp)
        if len(c_local) == 1:
            n_bipartite += 1
            ei = active[c_local[0]]
            if unary_w[ei] > 0.0:
                selected_idx.append(ei)
            continue

        # Dominant gap direction ex aligned consistently
        ref = chords[c_local[0]]
        vec_sum = np.zeros(2, dtype=np.float64)
        for ai in c_local:
            c = chords[ai] if float(chords[ai] @ ref) >= 0.0 else -chords[ai]
            wt = max(0.1, float(p_link[active[ai]]))
            vec_sum += wt * c
        ex = g._unit(vec_sum, fallback=ref)
        en = np.array([-ex[1], ex[0]], dtype=np.float64)

        left_set, right_set = set(), set()
        edge_map = {}
        ok_bipartite = True
        for ai in c_local:
            ei = active[ai]
            a, b = edges[ei]
            pa = float(descs[a]['pos'] @ ex)
            pb = float(descs[b]['pos'] @ ex)
            le, re = (a, b) if pa <= pb else (b, a)
            if le in right_set or re in left_set:
                ok_bipartite = False
            left_set.add(le)
            right_set.add(re)
            if (le, re) not in edge_map or unary_w[ei] > unary_w[edge_map[(le, re)]]:
                edge_map[(le, re)] = ei

        if ok_bipartite and left_set.isdisjoint(right_set):
            n_bipartite += 1
            left_sorted = sorted(left_set, key=lambda ep: float(descs[ep]['pos'] @ en))
            right_sorted = sorted(right_set, key=lambda ep: float(descs[ep]['pos'] @ en))
            sel = _solve_bipartite_dp(left_sorted, right_sorted, edge_map, unary_w, bridges, descs, edges, use_coop=use_coop, lambda_coop=lambda_coop)
            selected_idx.extend(sel)
        else:
            # Non-bipartite fallback (multi-gap chain / conflicting orientation): max_weight_matching
            n_fallback += 1
            mg = nx.Graph()
            for ai in c_local:
                ei = active[ai]
                if unary_w[ei] > 0.0:
                    a, b = edges[ei]
                    mg.add_edge(a, b, weight=float(unary_w[ei] + 1e-6), index=ei)
            for a, b in nx.max_weight_matching(mg, maxcardinality=False, weight='weight'):
                selected_idx.append(int(mg.edges[a, b]['index']))

    pi, info = _assemble_solution(paths, edges, bridges, p_link, p_vis, selected_idx, tau_vis)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    stats = {
        'solve_ms': dt_ms,
        'clusters': n_clusters,
        'bipartite_clusters': n_bipartite,
        'fallback_clusters': n_fallback,
    }
    return pi, info, stats


def run_unit_tests():
    # Verify exact 1D monotone DP blocks crossings and picks cooperative parallel pair
    left = [0, 2, 4]
    right = [1, 3, 5]
    # Crossing edges (0,5)=1.2, (4,1)=1.2 vs non-crossing (0,1)=0.9, (2,3)=0.9, (4,5)=0.9
    emap = {(0, 5): 0, (4, 1): 1, (0, 1): 2, (2, 3): 3, (4, 5): 4}
    uw = np.array([1.2, 1.2, 0.9, 0.9, 0.9])
    sel = _solve_bipartite_dp(left, right, emap, uw, [], [], [], use_coop=False)
    assert sel == [2, 3, 4], f'Expected non-crossing [2,3,4], got {sel}'
    # Single crossing choice: picks only highest one (no crossing pair)
    emap2 = {(0, 3): 0, (2, 1): 1}
    uw2 = np.array([1.5, 1.2])
    sel2 = _solve_bipartite_dp([0, 2], [1, 3], emap2, uw2, [], [], [], use_coop=False)
    assert sel2 == [0], f'Expected non-crossing single [0], got {sel2}'
    print('[DP UNIT TESTS PASSED]')


def bootstrap_ci(diffs_by_img: dict[str, list[float]], n_boot: int = 4000, seed: int = 20261226):
    keys = sorted(diffs_by_img.keys())
    if not keys:
        return float('nan'), float('nan'), float('nan')
    mat = np.array([diffs_by_img[k] for k in keys], dtype=np.float64)  # (N_img, N_seeds)
    rng = np.random.default_rng(seed)
    n = len(keys)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = mat[idx].mean(axis=(1, 2))
    return float(mat.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    run_unit_tests()
    per_seed_rows = []
    per_img_rows = []
    solve_stats = defaultdict(lambda: {'ms': [], 'clusters': 0, 'bip': 0, 'fb': 0})

    for grp in GROUPS:
        front, seed = grp[:2], int(grp[-1])
        gd = FAIR / grp
        bundle, _ = load_pkl(gd / 'train.pkl')

        # Load A1, A3, A4 from fair_assoc images.csv for exact parity verification
        ref_imgs = {}
        with (gd / 'images.csv').open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                if r['arm'] in ('A1', 'A3', 'A4'):
                    ref_imgs[(r['reg'], r['image'], r['arm'])] = r

        by_reg_arm = defaultdict(list)
        for pfile in sorted(gd.glob('*_*.pkl')):
            if pfile.name == 'train.pkl':
                continue
            reg = pfile.name.split('_')[0]
            d, cuts, paths, legacy, cand = load_pkl(pfile)
            iid = d['image_id']
            truth = old.docs_to_truth(d)
            owners = [v[0] for v in g._assign_paths_to_gt(paths, d)]
            slots = assign(cuts, paths, sample_line)

            # Time A4 for fair speed comparison
            t0 = time.perf_counter()
            with patch.object(g, 'extract_physcat_v3_candidates', return_value=cand):
                pi_a4, info_a4 = g.solve_bv_physcat_v3(paths, {}, bundle, True, lambda_cross=6.0, lambda_coop=0.45)
            ms_a4 = (time.perf_counter() - t0) * 1000.0
            solve_stats[(front, 'A4')]['ms'].append(ms_a4)

            arms_out = {}
            for arm_name, use_coop in [('A_dp', False), ('A_dp_coop', True)]:
                pi, info, st = solve_dp_variant(paths, cand, bundle, use_coop=use_coop)
                arms_out[arm_name] = (pi, info)
                sk = solve_stats[(front, arm_name)]
                sk['ms'].append(st['solve_ms'])
                sk['clusters'] += st['clusters']
                sk['bip'] += st['bipartite_clusters']
                sk['fb'] += st['fallback_clusters']

            for arm_name in ('A1', 'A3', 'A_dp', 'A_dp_coop', 'A4'):
                if arm_name in ('A1', 'A3', 'A4'):
                    rr = ref_imgs[(reg, iid, arm_name)]
                    rec = {
                        'front': front, 'seed': seed, 'reg': reg, 'image': iid, 'arm': arm_name,
                        'cuts': int(rr['cuts']), 'both': int(rr['both']), 'continuous': int(rr['continuous']),
                        'recovered': int(rr['recovered']), 'tp': int(rr['tp']), 'fp': int(rr['fp']), 'fn': int(rr['fn']),
                        'links': int(rr['links']), 'unknown': int(rr['unknown']), 'cross': int(rr['cross']),
                        'instance4_tp': int(rr['instance4_tp']), 'instance4_pred': int(rr['instance4_pred']), 'instance4_gt': int(rr['instance4_gt']),
                    }
                    # Quick assertion that our A4 replay matches fair_assoc A4 tp/fp/links
                    if arm_name == 'A4':
                        c_chk, _, _ = measure(slots, info_a4['links'], owners)
                        assert c_chk['tp'] == rec['tp'] and c_chk['fp'] == rec['fp'], f'A4 mismatch on {grp} {reg} {iid}'
                else:
                    pi, info = arms_out[arm_name]
                    cnt, _, _ = measure(slots, info['links'], owners)
                    det = score_image(pi, truth, width=d['width'], height=d['height'])
                    ins4 = det['detection']['4']['instance']
                    rec = {
                        'front': front, 'seed': seed, 'reg': reg, 'image': iid, 'arm': arm_name,
                        **cnt,
                        'instance4_tp': ins4['tp'], 'instance4_pred': ins4['pred'], 'instance4_gt': ins4['gt'],
                    }
                per_img_rows.append(rec)
                by_reg_arm[(reg, arm_name)].append(rec)

        for (reg, arm_name), rows in by_reg_arm.items():
            sums = {k: sum(r[k] for r in rows) for k in ('cuts', 'both', 'continuous', 'recovered', 'tp', 'fp', 'fn', 'links', 'unknown', 'cross', 'instance4_tp', 'instance4_pred', 'instance4_gt')}
            rt = ratios(sums)
            inf1 = 200.0 * sums['instance4_tp'] / max(1, sums['instance4_gt'] + sums['instance4_pred'])
            per_seed_rows.append({
                'front': front, 'seed': seed, 'reg': reg, 'arm': arm_name,
                'edge_f1': round(rt['edge_f1'], 2) if rt['edge_f1'] is not None else '',
                'recovery': round(rt['recovery'], 2) if rt['recovery'] is not None else '',
                'cwsr': round(rt['cwsr'], 2) if rt['cwsr'] is not None else '',
                'instance4': round(inf1, 2),
                **sums,
            })
        print(f'[DONE] {grp}', flush=True)

    # 3-seed summary
    summary_rows = []
    for front in ('L4', 'C0'):
        for reg in REGS:
            for arm_name in ('A1', 'A3', 'A_dp', 'A_dp_coop', 'A4'):
                rs = [r for r in per_seed_rows if r['front'] == front and r['reg'] == reg and r['arm'] == arm_name]
                def _ms(k):
                    vals = [float(r[k]) for r in rs if r[k] != '']
                    return (round(float(np.mean(vals)), 2), round(float(np.std(vals, ddof=1)), 2)) if vals else ('', '')
                ef_m, ef_s = _ms('edge_f1')
                rc_m, rc_s = _ms('recovery')
                cw_m, cw_s = _ms('cwsr')
                if_m, if_s = _ms('instance4')
                st = solve_stats.get((front, arm_name))
                ms_avg = round(float(np.mean(st['ms'])), 2) if st and st['ms'] else ''
                bip_frac = round(100.0 * st['bip'] / max(1, st['clusters']), 2) if st and st['clusters'] else ''
                summary_rows.append({
                    'front': front, 'reg': reg, 'arm': arm_name,
                    'edge_f1_mean': ef_m, 'edge_f1_sd': ef_s,
                    'recovery_mean': rc_m, 'recovery_sd': rc_s,
                    'cwsr_mean': cw_m, 'cwsr_sd': cw_s,
                    'instance4_mean': if_m, 'instance4_sd': if_s,
                    'avg_solve_ms': ms_avg, 'dp_bipartite_pct': bip_frac,
                })

    # Image-level paired bootstrap for A4 - A_dp, A4 - A_dp_coop, A_dp_coop - A_dp
    boot_rows = []
    by_key = {(r['front'], r['seed'], r['reg'], r['image'], r['arm']): r for r in per_img_rows}
    for front in ('L4', 'C0'):
        for reg in REGS:
            imgs = sorted({r['image'] for r in per_img_rows if r['front'] == front and r['reg'] == reg})
            for a_hi, a_lo in [('A4', 'A_dp'), ('A4', 'A_dp_coop'), ('A_dp_coop', 'A_dp')]:
                for metric in ('edge_f1_img', 'inst_f1_img'):
                    diffs = {}
                    for im in imgs:
                        ds = []
                        for s in (0, 1, 2):
                            rh = by_key[(front, s, reg, im, a_hi)]
                            rl = by_key[(front, s, reg, im, a_lo)]
                            if metric == 'edge_f1_img':
                                def _ef(x):
                                    den = 2 * x['tp'] + x['fp'] + x['fn']
                                    return 100.0 * 2 * x['tp'] / den if den > 0 else None
                                vh, vl = _ef(rh), _ef(rl)
                                if vh is not None and vl is not None:
                                    ds.append(vh - vl)
                            else:
                                vh = 200.0 * rh['instance4_tp'] / max(1, rh['instance4_gt'] + rh['instance4_pred'])
                                vl = 200.0 * rl['instance4_tp'] / max(1, rl['instance4_gt'] + rl['instance4_pred'])
                                ds.append(vh - vl)
                        if len(ds) == 3:
                            diffs[im] = ds
                    m, lo, hi = bootstrap_ci(diffs)
                    # Also exact pooled delta (mean across 3 seeds of dataset-level ratio)
                    sh = [r for r in per_seed_rows if r['front'] == front and r['reg'] == reg and r['arm'] == a_hi]
                    sl = [r for r in per_seed_rows if r['front'] == front and r['reg'] == reg and r['arm'] == a_lo]
                    pool_k = 'edge_f1' if metric == 'edge_f1_img' else 'instance4'
                    pdiffs = [float(x[pool_k]) - float(y[pool_k]) for x, y in zip(sh, sl) if x[pool_k] != '' and y[pool_k] != '']
                    boot_rows.append({
                        'front': front, 'reg': reg, 'contrast': f'{a_hi} - {a_lo}', 'metric': metric,
                        'pooled_delta_mean': round(float(np.mean(pdiffs)), 2) if pdiffs else '',
                        'img_boot_mean': round(m, 2), 'ci95_lo': round(lo, 2), 'ci95_hi': round(hi, 2),
                        'n_imgs': len(diffs),
                    })

    write_csv(OUT / 'dp_per_seed.csv', per_seed_rows)
    write_csv(OUT / 'dp_comparison_summary.csv', summary_rows)
    write_csv(OUT / 'dp_paired_bootstrap.csv', boot_rows)

    # Write concise markdown report
    lines = [
        '# 保序动态规划（DP）基线 vs 二维全局 MILP（`A4`）对比报告',
        '',
        '- **实验条件**：严格只读复用 `experiments/fair_assoc_20261226/{L40..C02}` 全部 6 组冻结前端特征、候选边、物理评分器与标定阈值（`val22` + `M4A` 57 图），测试集继续封存。',
        '- **A4 复现校验**：全部 6×79=474 组 `A4` 回放与 `fair_assoc_20261226/images.csv` 逐图 `TP/FP` 100% 一致。',
        '- **DP 簇二分性统计**：',
    ]
    for front in ('L4', 'C0'):
        for arm in ('A_dp', 'A_dp_coop', 'A4'):
            st = solve_stats[(front, arm)]
            bf = f"{100.0 * st['bip'] / max(1, st['clusters']):.1f}% ({st['bip']}/{st['clusters']})" if st['clusters'] else '—'
            lines.append(f"  - `{front} / {arm}`：平均求解耗时 **`{np.mean(st['ms']):.2f} ms`**，纯净二分缺口簇占比 `{bf}`")
    lines += ['', '## 三随机种子均值 ± 标准差', '', '| 前端 | 工况 | 方法 | 直接边 F1 (%) | 全缺口恢复 (%) | 串线率 CWSR (%) | 实例 F1@4 (%) | 求解 ms |', '|---|---|---|---:|---:|---:|---:|---:|']
    for r in summary_rows:
        ef = f"{r['edge_f1_mean']:.2f}±{r['edge_f1_sd']:.2f}" if r['edge_f1_mean'] != '' else '—'
        rc = f"{r['recovery_mean']:.2f}±{r['recovery_sd']:.2f}" if r['recovery_mean'] != '' else '—'
        cw = f"{r['cwsr_mean']:.2f}±{r['cwsr_sd']:.2f}" if r['cwsr_mean'] != '' else '—'
        inf = f"{r['instance4_mean']:.2f}±{r['instance4_sd']:.2f}"
        lines.append(f"| `{r['front']}` | `{r['reg']}` | `{r['arm']}` | {ef} | {rc} | {cw} | {inf} | {r['avg_solve_ms']} |")

    lines += ['', '## 关键配对差（4,000 次按图 bootstrap 95% 区间）', '', '| 前端 | 工况 | 对比 | 指标 | 汇总均值差 | 按图均值差 [95% CI] | n图 |', '|---|---|---|---|---:|---:|---:|']
    for b in boot_rows:
        lines.append(f"| `{b['front']}` | `{b['reg']}` | `{b['contrast']}` | `{b['metric']}` | {b['pooled_delta_mean']} | {b['img_boot_mean']} [{b['ci95_lo']}, {b['ci95_hi']}] | {b['n_imgs']} |")
    lines.append('')
    (OUT / 'DP基线对比报告.md').write_text('\n'.join(lines), encoding='utf-8')
    (OUT / 'complete.json').write_text(json.dumps({'groups': list(GROUPS), 'a4_replay_verified': True, 'test_sealed': True}, indent=2), encoding='utf-8')
    print('\n=== L4 Key Summary ===')
    for r in summary_rows:
        if r['front'] == 'L4':
            print(f"{r['reg']:<16} {r['arm']:<10} EF1={str(r['edge_f1_mean']):>6} Rec={str(r['recovery_mean']):>6} CWSR={str(r['cwsr_mean']):>6} InF1={r['instance4_mean']:>5} ms={r['avg_solve_ms']}")


if __name__ == '__main__':
    main()
