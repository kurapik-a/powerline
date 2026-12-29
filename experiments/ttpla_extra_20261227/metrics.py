from __future__ import annotations

import numpy as np, cv2

from scipy.spatial import cKDTree

from skimage.morphology import skeletonize

from pycocotools import mask as masklib

def sample_line(points, spacing=.5):
    p = np.asarray(points, np.float64)
    delta = np.diff(p, axis=0); length = np.linalg.norm(delta, axis=1)
    good = length > 1e-8
    a, delta, length = p[:-1][good], delta[good], length[good]
    if not len(length):
        raise ValueError('Degenerate visible polyline')
    cum = np.r_[0., np.cumsum(length)]
    s = np.linspace(0., cum[-1], max(2, int(np.ceil(cum[-1]/spacing))+1))
    k = np.minimum(np.searchsorted(cum, s, side='right')-1, len(length)-1)
    xy = a[k] + delta[k]*((s-cum[k])/length[k])[:, None]
    tangent = delta[k]/length[k, None]
    return xy.astype(np.float32), tangent.astype(np.float32)

def length(p):return float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())

def _sample_paths(paths, spacing=1.5):
    pts = []
    for p in paths:
        a = np.asarray(p, dtype=np.float64)
        if len(a) >= 2:
            pts.append(sample_line(a, spacing=spacing)[0])
    return np.concatenate(pts, axis=0) if pts else np.zeros((0, 2), dtype=np.float64)

def _score_one(paths, cable_mask, cable_skel, tower_only, scale_to_864: float):
    pred_pts = _sample_paths(paths, spacing=1.5)
    n_pred_pts = len(pred_pts)
    arc_px_864 = float(sum(length(np.asarray(p, float)) for p in paths) * scale_to_864)
    has_cable = bool(cable_skel.any())

    if n_pred_pts == 0:
        return {
            'has_cable': int(has_cable), 'n_paths': 0, 'arc_864': 0.0,
            'n_pred_pts': 0, 'n_gt_skel': int(cable_skel.sum()),
            'mp4': 0, 'ms4': 0, 'gr4': 0, 'mp8': 0, 'ms8': 0, 'gr8': 0,
            'tower_pts': 0, 'tower_arc_864': 0.0,
        }

    # Distance to cable_mask and cable_skel (in 864-equiv px)
    mask_dist = cv2.distanceTransform((cable_mask == 0).astype(np.uint8), cv2.DIST_L2, 5) * scale_to_864
    h, w = cable_mask.shape
    px = np.clip(np.rint(pred_pts[:, 0]).astype(int), 0, w - 1)
    py = np.clip(np.rint(pred_pts[:, 1]).astype(int), 0, h - 1)
    d_pm = mask_dist[py, px]
    tower_pts = int(tower_only[py, px].sum())
    tower_arc_864 = float(tower_pts * 1.5 * scale_to_864)

    if has_cable:
        skel_ys, skel_xs = np.nonzero(cable_skel)
        skel_xy = np.stack([skel_xs, skel_ys], axis=1).astype(np.float64)
        # Subsample dense GT skeleton if huge (>20k pts) only? No, cKDTree handles 20k easily at 864/1536
        d_ps = cKDTree(skel_xy).query(pred_pts)[0] * scale_to_864
        d_gp = cKDTree(pred_pts).query(skel_xy)[0] * scale_to_864
        mp4, ms4, gr4 = int((d_pm <= 4.0).sum()), int((d_ps <= 4.0).sum()), int((d_gp <= 4.0).sum())
        mp8, ms8, gr8 = int((d_pm <= 8.0).sum()), int((d_ps <= 8.0).sum()), int((d_gp <= 8.0).sum())
    else:
        mp4 = ms4 = gr4 = mp8 = ms8 = gr8 = 0

    return {
        'has_cable': int(has_cable), 'n_paths': len(paths), 'arc_864': round(arc_px_864, 1),
        'n_pred_pts': n_pred_pts, 'n_gt_skel': int(cable_skel.sum()),
        'mp4': mp4, 'ms4': ms4, 'gr4': gr4, 'mp8': mp8, 'ms8': ms8, 'gr8': gr8,
        'tower_pts': tower_pts, 'tower_arc_864': round(tower_arc_864, 1),
    }

def _agg_run(rows: list[dict], run_name: str, family: str, seed: int, scale_tag: str) -> dict:
    cab = [r for r in rows if r['has_cable'] == 1]
    emp = [r for r in rows if r['has_cable'] == 0]
    n_p = max(1, sum(r['n_pred_pts'] for r in cab))
    n_g = max(1, sum(r['n_gt_skel'] for r in cab))

    def _prf(tp_p, tp_g):
        p = 100.0 * tp_p / n_p
        r = 100.0 * tp_g / n_g
        f1 = 2 * p * r / max(p + r, 1e-9)
        return round(p, 2), round(r, 2), round(f1, 2)

    mp4, mr4, mf4 = _prf(sum(r['mp4'] for r in cab), sum(r['gr4'] for r in cab))
    mp8, mr8, mf8 = _prf(sum(r['mp8'] for r in cab), sum(r['gr8'] for r in cab))
    sp4, sr4, sf4 = _prf(sum(r['ms4'] for r in cab), sum(r['gr4'] for r in cab))
    sp8, sr8, sf8 = _prf(sum(r['ms8'] for r in cab), sum(r['gr8'] for r in cab))
    tot_p_all = max(1, sum(r['n_pred_pts'] for r in rows))
    tower_pt_pct = round(100.0 * sum(r['tower_pts'] for r in rows) / tot_p_all, 2)
    tower_arc_img = round(sum(r['tower_arc_864'] for r in rows) / max(1, len(rows)), 1)
    return {
        'run': run_name, 'family': family, 'seed': seed, 'scale': scale_tag,
        'n_images': len(rows), 'n_cable_imgs': len(cab), 'n_empty_imgs': len(emp),
        'mask_p4': mp4, 'mask_r4': mr4, 'mask_f1_4': mf4,
        'mask_p8': mp8, 'mask_r8': mr8, 'mask_f1_8': mf8,
        'skel_p4': sp4, 'skel_r4': sr4, 'skel_f1_4': sf4,
        'skel_p8': sp8, 'skel_r8': sr8, 'skel_f1_8': sf8,
        'tower_fp_arc_per_img': tower_arc_img,
        'tower_fp_pt_pct': tower_pt_pct,
        'empty_fp_paths': sum(r['n_paths'] for r in emp),
        'empty_fp_arc_864': round(sum(r['arc_864'] for r in emp), 1),
    }

def trace_prob_skeleton(prob: np.ndarray, threshold: float = 0.35, min_length: float = 12.0):
    """Standard threshold + morphological skeletonization + degree-walk (no direction/offset heads)."""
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

def _rle(xs, ys):
    v = np.sort(xs * 2160 + ys)
    ends = np.flatnonzero(np.diff(v) != 1)
    lo = np.r_[v[0], v[ends + 1]]
    hi = np.r_[v[ends] + 1, v[-1] + 1]
    counts = np.r_[np.column_stack([lo - np.r_[0, hi[:-1]], hi - lo]).ravel(), 8294400 - hi[-1]]
    return masklib.frPyObjects({'counts': counts.tolist(), 'size': [2160, 3840]}, 2160, 3840)

def _proposals_from_prob(prob: np.ndarray, ps, iid: int):
    if not ps:
        return []
    pts = np.concatenate(ps)
    ids = np.repeat(np.arange(len(ps)), [len(p) for p in ps])
    y, x = np.nonzero(prob >= 0.5)
    if not len(y):
        return []
    dist, idx = cKDTree(pts).query(np.column_stack([x, y]))
    canvas = np.zeros_like(prob, dtype=np.int32)
    good = dist <= 3.0
    canvas[y[good], x[good]] = ids[idx[good]] + 1
    ymap = np.floor((np.arange(2160) + 0.5) * 0.225).astype(int)
    xmap = np.floor((np.arange(3840) + 0.5) * 0.225).astype(int)
    cy, cx = np.nonzero(canvas)
    if not len(cy):
        return []
    x0 = np.ceil(cx / 0.225 - 0.5).astype(int)
    y0 = np.ceil(cy / 0.225 - 0.5).astype(int)
    xx = x0[:, None] + np.tile(np.arange(5), 5)
    yy = y0[:, None] + np.repeat(np.arange(5), 5)
    valid = (xx < 3840) & (yy < 2160) & (xmap[xx.clip(0, 3839)] == cx[:, None]) & (ymap[yy.clip(0, 2159)] == cy[:, None])
    labels = np.broadcast_to(canvas[cy, cx, None], valid.shape)[valid]
    xx = xx[valid]
    yy = yy[valid]
    out = []
    for k in np.unique(labels):
        take = labels == k
        rm = _rle(xx[take], yy[take])
        assert int(masklib.area(rm)) == int(take.sum())
        path = np.rint(ps[k - 1]).astype(int)
        path[:, 0] = path[:, 0].clip(0, prob.shape[1] - 1)
        path[:, 1] = path[:, 1].clip(0, prob.shape[0] - 1)
        conf = float(prob[path[:, 1], path[:, 0]].mean() * min(1.0, len(path) / 80.0) ** 0.25)
        rm['counts'] = rm['counts'].decode()
        out.append({'image_id': iid, 'category_id': 1, 'score': conf, 'segmentation': rm})
    return out
