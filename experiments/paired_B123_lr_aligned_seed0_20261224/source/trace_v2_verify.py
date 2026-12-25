"""Offline verification of trace_maps improvements on frozen B0-Full (seed 0/1/2).
Does NOT modify any frozen code, weights, labels, or read test data.
"""
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from b0_freeze import read, set_seed, state_digest
from data import ROOT, sha256
from local_data import load_documents, sample_line
from local_focus import cloud, inspect_image, summarize
from local_graph import length, trace_maps
from local_model import LocalDetector, predict_maps
from train import protected_hashes

BASE = ROOT / 'experiments/fullmask_reviewed_v1'
OUT = ROOT / 'experiments/b0full_trace_v2_offline_20261218'


def verify_frozen_integrity():
    for name in ['local_graph.py', 'local_model.py', 'local_data.py', 'local_focus.py']:
        assert sha256(ROOT / 'PowerLine-Curve-Detection' / name) == sha256(BASE / 'source' / name), name


def load_b0full_model(seed):
    set_seed(seed)
    folder = BASE / f'seed{seed}/full_mask'
    model = LocalDetector(False)
    weights = torch.load(folder / 'fine_phase2.pt', map_location='cpu', weights_only=True)
    assert state_digest(weights) == read(folder / 'train_summary.json')['final_state_sha256']
    model.load_state_dict(weights)
    model.cuda().eval()
    return model


def runs(a):
    z = np.flatnonzero(np.diff(np.r_[0, a, 0]))
    return [(int(i), int(j)) for i, j in z.reshape(-1, 2)]


def longest(a):
    return max([j - i for i, j in runs(a)] + [0])


def gt_fragments(doc):
    return [(i, j, sample_line(f['polyline_xy'], 1)[0])
            for i, ins in enumerate(doc['instances'])
            for j, f in enumerate(ins['fragments'])]


def evaluate_integrity_single(doc, paths, seed):
    """Exact copy of integrity.py evaluation口径 for a single wired image."""
    fs = gt_fragments(doc)
    ps = [sample_line(p, 1)[0] for p in paths]
    G = cKDTree(np.concatenate([g for _, _, g in fs]))
    idx = np.repeat(np.arange(len(fs)), [len(g) for _, _, g in fs])
    owned = [[] for _ in fs]
    trees = [cKDTree(p) for p in ps]
    ends = Counter(tuple(x) for p in ps for x in p[[0, -1]])
    branches = []
    for k, p in enumerate(ps):
        dist, ii = G.query(p)
        votes = np.bincount(idx[ii[dist <= 4]], minlength=len(fs))
        a = votes.argmax()
        if votes[a] >= 0.7 * len(p):
            owned[a].append(k)
        for u in (p, p[::-1]):
            if G.query(u[0])[0] > 4 or longest(G.query(u)[0] > 4) < 8 or G.query(u[-1])[0] <= 4:
                continue
            for h, t in enumerate(trees):
                if h == k or len(ps[h]) < len(p):
                    continue
                r, b = t.query(u[0])
                if r <= 4 and min(b, len(ps[h]) - 1 - b) >= 6 and G.query(ps[h][b])[0] <= 4:
                    branches.append((k, h, *u[0], *u[-1]))
                    break
    complete = set(range(len(doc['instances'])))
    frag_rows = []
    ep_errors = []
    for a, (i, j, g) in enumerate(fs):
        ks = owned[a]
        D = np.array([trees[k].query(g)[0] for k in ks] + [np.full(len(g), np.inf)])
        ok = D <= 4
        union = ok.any(0)
        best = float(ok.mean(1).max())
        if best < 0.9:
            complete.discard(i)
        num = int(sum(((D.argmin(0) == k) & union).sum() >= 12 for k in range(len(ks))))
        dup = int(longest(ok.sum(0) >= 2))
        gap = int(max([v - u for u, v in runs(~union) if u > 0 and v < len(g)] + [0]))
        end = np.concatenate([ps[k][[0, -1]] for k in ks]) if ks else np.empty((0, 2))
        cost = np.linalg.norm(g[[0, -1], None] - end[None], axis=2)
        for e, b in zip(*linear_sum_assignment(cost)):
            ep_errors.append(float(cost[e, b]))
        frag_rows.append(dict(
            seed=seed, image=doc['image_id'], i=i, j=j, n=len(g),
            paths=ks, best=best, union=float(union.mean()),
            multi=num, gap=gap, duplicate=dup,
        ))
    img_row = dict(
        seed=seed, image=doc['image_id'],
        instances=len(doc['instances']), complete=len(complete),
        paths=len(ps), assigned=sum(len(x) for x in owned),
        junctions=sum(n >= 3 for n in ends.values()),
        branches=len(branches),
    )
    return img_row, frag_rows, ep_errors


def evaluate_all_metrics(docs_split, maps_by_id, tracer_fn, seed, exclude_032001=True):
    """Computes both the 22-image detection/empty metrics and 19-image integrity metrics."""
    det_rows = []
    empty_arc = 0.0
    int_imgs = []
    int_frags = []
    int_eps = []
    preds_by_id = {}
    for d in docs_split:
        maps = maps_by_id[d['image_id']]
        paths, trace_info = tracer_fn(maps)
        preds_by_id[d['image_id']] = paths
        row = inspect_image(d, maps, paths)
        row['trace'] = trace_info
        det_rows.append(row)
        if not d['instances']:
            empty_arc += sum(length(np.asarray(p, dtype=np.float64)) for p in paths)
        elif (not exclude_032001) or ('032001' not in d['image_id']):
            im_r, fr_r, ep_r = evaluate_integrity_single(d, paths, seed)
            int_imgs.append(im_r)
            int_frags.extend(fr_r)
            int_eps.extend(ep_r)
    det = summarize(det_rows)
    det['empty_arc_length_px'] = float(empty_arc)
    e = np.array(int_eps, dtype=np.float64) if int_eps else np.array([np.nan])
    multi_mask = [r['multi'] >= 2 for r in int_frags]
    gap_mask = [r['gap'] >= 8 for r in int_frags]
    integ = dict(
        seed=seed,
        images=len(int_imgs),
        instances=sum(r['instances'] for r in int_imgs),
        complete=sum(r['complete'] for r in int_imgs),
        fragments=len(int_frags),
        paths=sum(r['paths'] for r in int_imgs),
        assigned=sum(r['assigned'] for r in int_imgs),
        junctions=sum(r['junctions'] for r in int_imgs),
        branches=sum(r['branches'] for r in int_imgs),
        whole=sum(r['best'] >= 0.9 for r in int_frags),
        union90=sum(r['union'] >= 0.9 for r in int_frags),
        multi=sum(multi_mask),
        gap=sum(gap_mask),
        multi_and_gap=sum(m and g for m, g in zip(multi_mask, gap_mask)),
        multi_no_gap=sum(m and (not g) for m, g in zip(multi_mask, gap_mask)),
        dup=sum(r['duplicate'] >= 12 for r in int_frags),
        hit=int(np.sum(e <= 4.0)) if int_eps else 0,
        matched=len(int_eps),
        total_endpoints=2 * len(int_frags),
        median=float(np.median(e)) if int_eps else float('nan'),
        p90=float(np.percentile(e, 90)) if int_eps else float('nan'),
    )
    return det, integ, preds_by_id, int_frags


def main():
    verify_frozen_integrity()
    docs, _ = load_documents()
    ref_scores = read(BASE / 'scores.json')['full_mask']
    ref_integ_rows = list(csv.DictReader((ROOT / '输电线检测_同事讨论/指标与依据/summary.csv').open(encoding='utf-8-sig')))

    print('=== Verifying exact baseline reproduction on B0-Full (seed 0/1/2) ===')
    for s in range(3):
        model = load_b0full_model(s)
        val_maps = {}
        for d in docs['val']:
            rgb = np.array(Image.open(d['image_id'] and d['image_path']).convert('RGB'))
            val_maps[d['image_id']] = predict_maps(model, rgb)
        det, integ, _, _ = evaluate_all_metrics(docs['val'], val_maps, trace_maps, s)
        rs = ref_scores[s]
        ri = ref_integ_rows[s]
        assert abs(det['precision4'] - rs['precision4']) < 1e-12
        assert abs(det['recall4'] - rs['recall4']) < 1e-12
        assert abs(det['short_recall4'] - rs['short_recall4']) < 1e-12
        assert det['near_total_misses'] == rs['near_total_misses']
        assert det['empty_false_paths'] == rs['empty_false_paths']
        assert abs(det['empty_arc_length_px'] - rs['empty_arc_length_px']) < 1e-9
        for k in ['instances', 'complete', 'paths', 'assigned', 'junctions', 'branches', 'whole', 'multi', 'gap', 'dup', 'hit', 'matched']:
            assert integ[k] == int(ri[k]), (s, k, integ[k], ri[k])
        assert abs(integ['median'] - float(ri['median'])) < 1e-9
        assert abs(integ['p90'] - float(ri['p90'])) < 1e-9
        print(f"Seed {s} EXACT MATCH! complete={integ['complete']}/217, whole={integ['whole']}/227, "
              f"multi={integ['multi']} (no_gap={integ['multi_no_gap']}), gap={integ['gap']}, "
              f"empty_paths={det['empty_false_paths']}, empty_arc={det['empty_arc_length_px']:.1f}")
        del model
        torch.cuda.empty_cache()

    print('\n=== Inspecting train split (64 manual images) baseline anatomy on seed 0 ===')
    model = load_b0full_model(0)
    train_maps = {}
    for d in docs['train']:
        rgb = np.array(Image.open(d['image_path']).convert('RGB'))
        train_maps[d['image_id']] = predict_maps(model, rgb)
    det_tr, integ_tr, _, frags_tr = evaluate_all_metrics(docs['train'], train_maps, trace_maps, 0, exclude_032001=False)
    print(f"Train Seed 0: imgs={integ_tr['images']} wired (+{64-integ_tr['images']} empty), "
          f"complete={integ_tr['complete']}/{integ_tr['instances']} ({100*integ_tr['complete']/integ_tr['instances']:.2f}%), "
          f"whole={integ_tr['whole']}/{integ_tr['fragments']} ({100*integ_tr['whole']/integ_tr['fragments']:.2f}%), "
          f"multi={integ_tr['multi']} (no_gap={integ_tr['multi_no_gap']}, with_gap={integ_tr['multi_and_gap']}), "
          f"gap={integ_tr['gap']}, dup={integ_tr['dup']}, branches={integ_tr['branches']}/{integ_tr['paths']}, "
          f"hit={integ_tr['hit']}/{integ_tr['total_endpoints']} ({100*integ_tr['hit']/integ_tr['total_endpoints']:.2f}%), "
          f"short_rec4={100*det_tr['short_recall4']:.2f}%, empty_paths={det_tr['empty_false_paths']}, empty_arc={det_tr['empty_arc_length_px']:.1f}")


if __name__ == '__main__':
    main()
