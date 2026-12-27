"""Phase 0 read-only audit: inspect D (refit) val22 cross-wire & unknown links
plus M4A-Spacer snow_110_2_1 cross-wire link. Never modifies any historical file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
P = EX / 'p0_transfer_20261226'
MD = EX / 'mixed_domains_20261226'

# Strict sys.path ordering to avoid shadowing p0_transfer modules
sys.path[:0] = [
    str(OUT),
    str(P),
    str(EX / 'short_cross_20261226'),
    str(EX / 'c2f_corridor_img61_20261226'),
    str(EX / 'ext_val15_prep_20261226'),
]

import paired_eval
assert Path(paired_eval.__file__).resolve().parent == P
import adaptive
assert Path(adaptive.__file__).resolve().parent == P
import links
assert Path(links.__file__).resolve().parent == P

from paired_eval import official, features_at, load, old, g, sample_line, assign
from adaptive import options as adaptive_options


def _path_gt_details(path: np.ndarray, doc: dict, tol: float = 4.0):
    """Return owner, best_cov, second_owner, second_cov, min_dist_to_gt_end."""
    pts = sample_line(path, spacing=1.0)[0]
    if not doc['instances']:
        return {'owner': -1, 'best_inst': -1, 'best_cov': 0.0, 'best_mean_dist': 999.0, 'best_min_dist': 999.0, 'second_inst': -1, 'second_cov': 0.0, 'any_gt_cov4': 0.0, 'mean_dist_any_gt': 999.0, 'n_pts': int(len(pts)), 'length_px': 0.0}
    inst_cov = []
    all_pts = []
    for inst_idx, ins in enumerate(doc['instances']):
        gt_pts = []
        for f in ins['fragments']:
            gt_pts.append(sample_line(np.asarray(f['polyline_xy'], np.float64), spacing=0.5)[0])
        if not gt_pts:
            continue
        gp = np.concatenate(gt_pts)
        all_pts.append(gp)
        dists, _ = cKDTree(gp).query(pts)
        cov = float((dists <= tol).mean())
        inst_cov.append((cov, inst_idx, float(dists.mean()), float(np.min(dists))))
    inst_cov.sort(reverse=True)
    best = inst_cov[0]
    second = inst_cov[1] if len(inst_cov) > 1 else (0.0, -1, 999.0, 999.0)
    all_dists, _ = cKDTree(np.concatenate(all_pts)).query(pts)
    return {
        'best_inst': int(best[1]),
        'best_cov': round(best[0], 4),
        'best_mean_dist': round(best[2], 3),
        'best_min_dist': round(best[3], 3),
        'second_inst': int(second[1]),
        'second_cov': round(second[0], 4),
        'any_gt_cov4': round(float((all_dists <= tol).mean()), 4),
        'mean_dist_any_gt': round(float(all_dists.mean()), 3),
        'n_pts': int(len(pts)),
        'length_px': round(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()), 2),
    }


def _endpoint_xy(ps, ep_id: int):
    return ps[ep_id // 2][-(ep_id % 2)]


def _junction_check(xy: np.ndarray, doc: dict, radius: float = 12.0):
    """Check distance to nearest GT crossing / other-instance curve."""
    inst_trees = []
    for i, ins in enumerate(doc['instances']):
        gp = np.concatenate([sample_line(np.asarray(f['polyline_xy'], np.float64), spacing=0.5)[0] for f in ins['fragments']])
        inst_trees.append((i, cKDTree(gp)))
    ds = sorted((float(t.query(xy)[0]), i) for i, t in inst_trees)
    return {
        'nearest_inst': int(ds[0][1]) if ds else -1,
        'nearest_dist': round(ds[0][0], 2) if ds else 999.0,
        'second_inst': int(ds[1][1]) if len(ds) > 1 else -1,
        'second_dist': round(ds[1][0], 2) if len(ds) > 1 else 999.0,
        'is_near_crossing_12px': bool(len(ds) > 1 and ds[1][0] <= radius),
    }


def _audit_heat_bridge(heat: np.ndarray, p1: np.ndarray, p2: np.ndarray, n_samp: int = 21):
    ts = np.linspace(0.0, 1.0, n_samp)
    pts = p1[None] * (1.0 - ts[:, None]) + p2[None] * ts[:, None]
    h, w = heat.shape
    xs = np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1)
    vals = heat[ys, xs]
    return {
        'min_heat': round(float(vals.min()), 4),
        'mean_heat': round(float(vals.mean()), 4),
        'max_heat': round(float(vals.max()), 4),
        'frac_gt_035': round(float((vals >= 0.35).mean()), 4),
        'frac_gt_050': round(float((vals >= 0.50).mean()), 4),
    }


def _plain(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def main():
    _, va = old.load_confirmed_docs()
    va_by_id = {d['image_id']: d for d in va}
    bundle = load(MD / 'cache/refit_D/calibrated.pkl')
    refit_meta = json.loads((MD / 'refit_D.json').read_text(encoding='utf-8'))

    suite_m4a, _ = old.build_m4a_suite(va)

    val_links = []
    cross_details = []
    unknown_details = []

    for d in va:
        iid = d['image_id']
        rgb = np.array(Image.open(d['image_path']).convert('RGB'))
        m = load(MD / f'cache/D/val_{iid}.pkl')
        rec = official(m, rgb, bundle)
        # Attach guided=False & compute near/far
        for x in rec[4].values():
            x['guided'] = False
        _, ps, sel = next(adaptive_options(rec))
        zmap = rec[4]
        owners = [q[0] for q in g._assign_paths_to_gt(ps, d)]
        raw_owners = g._assign_paths_to_gt(ps, d)

        for (a, b), vis in sel.items():
            oa, ob = owners[a // 2], owners[b // 2]
            lbl = links.category(owners, (a, b))
            pa = _endpoint_xy(ps, a)
            pb = _endpoint_xy(ps, b)
            feat = {k: _plain(v) for k, v in zmap[(a, b)].items()} if (a, b) in zmap else {}
            entry = {
                'reg': 'val',
                'image': iid,
                'a': int(a), 'b': int(b),
                'path_a': int(a // 2), 'path_b': int(b // 2),
                'visible': bool(vis),
                'label': lbl,
                'ownerA': int(oa), 'ownerB': int(ob),
                'raw_assign_A': [int(raw_owners[a // 2][0]), round(float(raw_owners[a // 2][1]), 4)],
                'raw_assign_B': [int(raw_owners[b // 2][0]), round(float(raw_owners[b // 2][1]), 4)],
                'xyA': [round(float(pa[0]), 2), round(float(pa[1]), 2)],
                'xyB': [round(float(pb[0]), 2), round(float(pb[1]), 2)],
                'features': feat,
                'heat_line': _audit_heat_bridge(m['heat'][0], pa, pb),
                'juncA': _junction_check(pa, d),
                'juncB': _junction_check(pb, d),
                'gtA': _path_gt_details(ps[a // 2], d),
                'gtB': _path_gt_details(ps[b // 2], d),
            }
            val_links.append(entry)
            if lbl == 'cross':
                cross_details.append(entry)
            elif lbl == 'unknown':
                # Classify unknown reason
                if oa == -1 and ob == -1:
                    utype = 'both_unassigned'
                else:
                    utype = 'one_unassigned'
                un_gt = entry['gtA'] if oa == -1 else entry['gtB']
                if oa == -1 and ob == -1:
                    un_max_cov = max(entry['gtA']['best_cov'], entry['gtB']['best_cov'])
                    un_min_dist = min(entry['gtA']['best_mean_dist'], entry['gtB']['best_mean_dist'])
                else:
                    un_max_cov = un_gt['best_cov']
                    un_min_dist = un_gt['best_mean_dist']
                if un_max_cov >= 0.4:
                    subcause = 'partial_wire_cov_40_to_70'
                elif un_gt['any_gt_cov4'] >= 0.5:
                    subcause = 'multi_wire_mixed_or_crossing'
                elif un_min_dist <= 12.0:
                    subcause = 'near_gt_shifted_or_noisy_frag'
                else:
                    subcause = 'background_false_path'
                entry['unknown_type'] = utype
                entry['unknown_subcause'] = subcause
                unknown_details.append(entry)

    # Also inspect M4A-Spacer snow_110_2_1 and any other M4A cross links
    m4a_cross = []
    for reg, part in suite_m4a.items():
        for iid, (rgb, d, cuts) in part.items():
            m = load(MD / f'cache/D/{reg}_{iid}.pkl')
            rec = official(m, rgb, bundle)
            for x in rec[4].values():
                x['guided'] = False
            _, ps, sel = next(adaptive_options(rec))
            owners = [q[0] for q in g._assign_paths_to_gt(ps, d)]
            for (a, b), vis in sel.items():
                lbl = links.category(owners, (a, b))
                if lbl == 'cross':
                    pa, pb = _endpoint_xy(ps, a), _endpoint_xy(ps, b)
                    feat = {k: _plain(v) for k, v in rec[4][(a, b)].items()} if (a, b) in rec[4] else {}
                    m4a_cross.append({
                        'reg': reg, 'image': iid,
                        'a': int(a), 'b': int(b),
                        'visible': bool(vis),
                        'ownerA': int(owners[a // 2]), 'ownerB': int(owners[b // 2]),
                        'xyA': [round(float(pa[0]), 2), round(float(pa[1]), 2)],
                        'xyB': [round(float(pb[0]), 2), round(float(pb[1]), 2)],
                        'features': feat,
                        'heat_line': _audit_heat_bridge(m['heat'][0], pa, pb),
                        'juncA': _junction_check(pa, d),
                        'juncB': _junction_check(pb, d),
                        'gtA': _path_gt_details(ps[a // 2], d),
                        'gtB': _path_gt_details(ps[b // 2], d),
                    })

    # Summary stats
    from collections import Counter
    counts = Counter(e['label'] for e in val_links)
    unk_types = Counter(e['unknown_type'] for e in unknown_details)
    unk_causes = Counter(e['unknown_subcause'] for e in unknown_details)

    out = {
        'refit_D_meta': refit_meta,
        'val22_link_counts': dict(counts),
        'val22_unknown_types': dict(unk_types),
        'val22_unknown_subcauses': dict(unk_causes),
        'val22_cross_links': cross_details,
        'val22_unknown_links': unknown_details,
        'm4a_cross_links': m4a_cross,
    }
    dest = OUT / 'cross_wire_audit.json'
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('val22 counts:', dict(counts))
    print('val22 unknown types:', dict(unk_types))
    print('val22 unknown subcauses:', dict(unk_causes))
    print('val22 cross:')
    for c in cross_details:
        print(
            f"  {c['image']} ({c['a']},{c['b']}) owners=({c['ownerA']},{c['ownerB']}) vis={c['visible']} "
            f"xyA={c['xyA']} xyB={c['xyB']} gap={c['features'].get('gap')} par={c['features'].get('par')} "
            f"cos={c['features'].get('cos')} lat={c['features'].get('lat')} step={c['features'].get('step')} "
            f"heat={c['features'].get('heat')} lo={c['features'].get('lo')} near={c['features'].get('near')} "
            f"far={c['features'].get('far')} heat_line_min={c['heat_line']['min_heat']} "
            f"juncA={c['juncA']['is_near_crossing_12px']}({c['juncA']['second_dist']}) "
            f"juncB={c['juncB']['is_near_crossing_12px']}({c['juncB']['second_dist']})"
        )
    print('val22 unknown:')
    for u in unknown_details:
        print(
            f"  {u['image']} ({u['a']},{u['b']}) owners=({u['ownerA']},{u['ownerB']}) "
            f"type={u['unknown_type']} cause={u['unknown_subcause']} "
            f"A(best={u['gtA']['best_inst']}:{u['gtA']['best_cov']},any4={u['gtA']['any_gt_cov4']},len={u['gtA']['length_px']}) "
            f"B(best={u['gtB']['best_inst']}:{u['gtB']['best_cov']},any4={u['gtB']['any_gt_cov4']},len={u['gtB']['length_px']})"
        )
    print('m4a cross:')
    for c in m4a_cross:
        print(
            f"  {c['reg']} {c['image']} ({c['a']},{c['b']}) owners=({c['ownerA']},{c['ownerB']}) vis={c['visible']} "
            f"gap={c['features'].get('gap')} par={c['features'].get('par')} lat={c['features'].get('lat')} "
            f"near={c['features'].get('near')} juncA={c['juncA']['second_dist']} juncB={c['juncB']['second_dist']}"
        )
    print('saved:', dest)


if __name__ == '__main__':
    main()
