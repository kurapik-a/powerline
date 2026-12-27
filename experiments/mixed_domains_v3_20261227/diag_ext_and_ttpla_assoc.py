"""Part 1B:
  1. Per-image attribution of ext_val11 strict Instance F1 drop (-4.52%) between L4_v2 and D1_long_anchor (3 seeds).
  2. Read-only test of attaching BV-PhysCat + anchored / oof_risk association to D1_long_anchor Seed 0
     on TTPLA val109 (NO test220!) to verify AP/fragment gains, and render showcase_ttpla_assoc_demo.png
     featuring 52_00236 (the user's 15-segment screenshot).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'
EXT_DIR = EX / 'ext_val15_prep_20261226'
MDV2_DIR = EX / 'mixed_domains_v2_20261226'
TT_CACHE_RO = P / 'ttcache'
TT_MANIFEST_RO = P / 'ttmanifest.json'
VIS_DIR = OUT / 'visuals'

sys.path[:0] = [
    str(OUT),
    str(P),
    str(SRC),
    str(TOOLS),
    str(EX / 'short_cross_20261226'),
    str(EX / 'c2f_corridor_img61_20261226'),
    str(EX / 'ext_val15_prep_20261226'),
    str(EX / 'ttpla_zeroshot_20261226'),
    str(TT_CACHE_RO / 'vendor'),
]

import oof_risk_calibrator as orc
assert Path(orc.__file__).resolve().parent == OUT
import paired_eval
assert Path(paired_eval.__file__).resolve().parent == P
import adaptive
assert Path(adaptive.__file__).resolve().parent == P
import links
assert Path(links.__file__).resolve().parent == P
import fixed_external
assert Path(fixed_external.__file__).resolve().parent == P

from b0_freeze import read
from local_graph import length, trace_maps
from local_model import predict_maps
from run_c2f61 import COARSE_SIDE, FLOOR_WEIGHT, build_global_corridor
from eval_ext_val15 import point_f1 as ext_point_f1
from eval_ttpla_zeroshot import _agg_run, _score_one
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as masklib

FONT_PATH = Path(r'C:\Windows\Fonts\msyh.ttc')
PALETTE = [
    (0, 230, 180), (255, 210, 40), (70, 180, 255), (255, 110, 200),
    (130, 255, 90), (255, 150, 50), (175, 130, 255), (60, 240, 255),
    (255, 85, 85), (210, 255, 120), (255, 195, 145), (120, 210, 255),
]
PANEL_W = 560
PAD = 10
TITLE_H = 54
ROW_LABEL_H = 30
BG_COLOR = (16, 26, 38)


def get_font(sz: int):
    return ImageFont.truetype(str(FONT_PATH), size=sz)


def draw_badge(img: Image.Image, text: str, pos=(8, 8), font_size=15):
    font = get_font(font_size)
    ov = Image.new('RGBA', img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    x, y = pos
    d.rounded_rectangle([x - 4, y - 3, x + tw + 10, y + th + 7], radius=5, fill=(8, 14, 22, 205))
    d.text((x + 3, y), text, font=font, fill=(245, 250, 255, 255))
    return Image.alpha_composite(img.convert('RGBA'), ov).convert('RGB')


def draw_groups(rgb: np.ndarray, groups, line_w: int = 3):
    img = Image.fromarray(rgb.copy())
    dr = ImageDraw.Draw(img)
    for gi, grp in enumerate(groups):
        col = PALETTE[gi % len(PALETTE)]
        for p in grp:
            pts = np.asarray(p, dtype=np.float32)
            if len(pts) < 2:
                continue
            dr.line([(float(x), float(y)) for x, y in pts], fill=col, width=line_w, joint='curve')
    return img


def resize_panel(img: Image.Image, w: int = PANEL_W):
    ow, oh = img.size
    return img.resize((w, int(round(oh * w / ow))), Image.Resampling.LANCZOS)


def make_grid(title, headers, rows, out_path):
    ft, fh, fr = get_font(22), get_font(17), get_font(15)
    ncols = len(headers)
    norm_rows = [(lbl, [resize_panel(im) for im in ims]) for lbl, ims in rows]
    tw = PAD + ncols * (PANEL_W + PAD)
    th = TITLE_H + 34 + sum(ROW_LABEL_H + max(im.height for im in ims) + PAD for _, ims in norm_rows)
    canvas = Image.new('RGB', (tw, th), BG_COLOR)
    dr = ImageDraw.Draw(canvas)
    dr.text((PAD + 4, 12), title, font=ft, fill=(235, 245, 255))
    y = TITLE_H
    for ci, h in enumerate(headers):
        dr.text((PAD + ci * (PANEL_W + PAD) + 6, y + 4), h, font=fh, fill=(105, 224, 219))
    y += 34
    for lbl, ims in norm_rows:
        dr.text((PAD + 4, y + 4), lbl, font=fr, fill=(215, 228, 242))
        y += ROW_LABEL_H
        for ci, im in enumerate(ims):
            canvas.paste(im, (PAD + ci * (PANEL_W + PAD), y))
        y += max(im.height for im in ims) + PAD
    canvas.save(out_path, optimize=True)
    print(f'saved {out_path.name}: {canvas.size}', flush=True)


def run_ext_attribution():
    """Per-image comparison of L4_v2 vs D1_long_anchor on ext_val11 (3 seeds)."""
    ext_items = read(EXT_DIR / 'ext_val11_manifest.json')['items']
    rows = []
    for arm in ('L4_v2', 'D1_long_anchor'):
        for s in (0, 1, 2):
            model = orc.load_ckpt_model(arm, s)
            bundle = orc.load(P / f'cache/v2{s}/fit.pkl') if arm == 'L4_v2' else orc.load(MDV2_DIR / f'D1_long_anchor/seed{s}/refit_fit.pkl')
            for it in ext_items:
                iid = it['id']
                doc = read(ROOT / it['annotation_file'])
                rgb = np.array(Image.open(ROOT / it['rgb_png']).convert('RGB'))
                h, w = rgb.shape[:2]
                m = predict_maps(model, rgb)
                scale = 1.0
                if max(w, h) > 1000:
                    scale = max(w, h) / float(COARSE_SIDE)
                    small = np.array(Image.fromarray(rgb).resize((round(w / scale), round(h / scale)), Image.Resampling.BICUBIC))
                    corridor, _ = build_global_corridor(predict_maps(model, small)['heat'][0], (h, w))
                    m['heat'] = (m['heat'] * (FLOOR_WEIGHT + (1.0 - FLOOR_WEIGHT) * corridor)[None]).astype(np.float32)
                rec = paired_eval.build(m, scale, rgb, bundle) if scale > 1.0 else paired_eval.official(m, rgb, bundle)
                for e, x in rec[4].items():
                    x['near'], x['far'] = paired_eval.features_at(rec[0], e)
                    x['guided'] = (scale > 1.0)
                _, ps_ada, sel_ada = next(adaptive.options(rec))
                pi = paired_eval.assemble(ps_ada, sel_ada, rec[-1])
                st = float(it['scale_vs_864'])
                sc = fixed_external.score_linked(pi, doc, ps_ada, sel_ada, scale_tol=st)
                pp_e, pt_e, pg_e, gt_e = ext_point_f1(pi, doc, 4.0 * st)
                pr = 100.0 * pp_e / max(1, pt_e)
                rc = 100.0 * pg_e / max(1, gt_e)
                ptf1 = 2 * pr * rc / max(1e-9, pr + rc)
                rows.append({
                    'arm': arm, 'seed': s, 'id': iid,
                    'cat': it.get('category', 'field' if max(w, h) > 1000 else 'closeup'),
                    'n_gt': sc['n_gt'], 'n_raw_paths': len(ps_ada), 'n_links': len(sel_ada),
                    'n_pred_groups': sc['n_pred'],
                    'tp_eq4': sc['tp_eq4'], 'fp_eq4': sc['fp_eq4'], 'fn_eq4': sc['fn_eq4'],
                    'f1_eq4': sc['f1_eq4'], 'pt_f1_eq4': round(ptf1, 2),
                    'cross_eq': sc['link_cross_eq'], 'same_eq': sc['link_same_eq'], 'unk_eq': sc['link_unk_eq'],
                })
            del model
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'ext_val11_drop_per_seed.csv', index=False, encoding='utf-8-sig')
    piv = df.groupby(['id', 'cat', 'n_gt', 'arm'])[['n_raw_paths', 'n_links', 'n_pred_groups', 'tp_eq4', 'fp_eq4', 'fn_eq4', 'f1_eq4', 'pt_f1_eq4']].mean().reset_index()
    v2_p = piv[piv.arm == 'L4_v2'].set_index('id')
    d1_p = piv[piv.arm == 'D1_long_anchor'].set_index('id')
    attr_rows = []
    for iid in sorted(v2_p.index):
        a, b = v2_p.loc[iid], d1_p.loc[iid]
        attr_rows.append({
            'id': iid, 'cat': a['cat'], 'n_gt': int(a['n_gt']),
            'v2_raw': round(a['n_raw_paths'], 1), 'd1_raw': round(b['n_raw_paths'], 1),
            'v2_links': round(a['n_links'], 1), 'd1_links': round(b['n_links'], 1),
            'v2_pred': round(a['n_pred_groups'], 1), 'd1_pred': round(b['n_pred_groups'], 1),
            'v2_tp': round(a['tp_eq4'], 2), 'd1_tp': round(b['tp_eq4'], 2), 'd_tp': round(b['tp_eq4'] - a['tp_eq4'], 2),
            'v2_fp': round(a['fp_eq4'], 2), 'd1_fp': round(b['fp_eq4'], 2), 'd_fp': round(b['fp_eq4'] - a['fp_eq4'], 2),
            'v2_inf1': round(a['f1_eq4'], 2), 'd1_inf1': round(b['f1_eq4'], 2), 'd_inf1': round(b['f1_eq4'] - a['f1_eq4'], 2),
            'v2_ptf1': round(a['pt_f1_eq4'], 2), 'd1_ptf1': round(b['pt_f1_eq4'], 2), 'd_ptf1': round(b['pt_f1_eq4'] - a['pt_f1_eq4'], 2),
        })
    attr_df = pd.DataFrame(attr_rows).sort_values('d_inf1')
    attr_df.to_csv(OUT / 'ext_val11_drop_attribution.csv', index=False, encoding='utf-8-sig')
    print('\n=== ext_val11 ATTRIBUTION (D1 - L4_v2, 3-seed mean) ===')
    print(attr_df.to_string(index=False))


def _rle(xs, ys):
    v = np.sort(xs * 2160 + ys)
    ends = np.flatnonzero(np.diff(v) != 1)
    lo = np.r_[v[0], v[ends + 1]]
    hi = np.r_[v[ends] + 1, v[-1] + 1]
    counts = np.r_[np.column_stack([lo - np.r_[0, hi[:-1]], hi - lo]).ravel(), 8294400 - hi[-1]]
    return masklib.frPyObjects({'counts': counts.tolist(), 'size': [2160, 3840]}, 2160, 3840)


def _group_proposals(m, groups, iid):
    """Build COCO cable mask proposals per ASSOCIATED instance group (instead of raw fragment)."""
    if not groups:
        return []
    heat = m['heat'][0]
    y, x = np.nonzero(heat >= 0.5)
    if not len(y):
        return []
    pts_list, gid_list = [], []
    for gi, grp in enumerate(groups):
        for p in grp:
            pa = np.asarray(p, dtype=np.float32)
            if len(pa) == 0:
                continue
            pts_list.append(pa)
            gid_list.append(np.full(len(pa), gi, dtype=np.int32))
    if not pts_list:
        return []
    pts = np.concatenate(pts_list)
    gids = np.concatenate(gid_list)
    dist, idx = cKDTree(pts).query(np.column_stack([x, y]))
    canvas = np.zeros_like(heat, dtype=np.int32)
    good = dist <= 3.0
    canvas[y[good], x[good]] = gids[idx[good]] + 1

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
        all_p = np.concatenate([np.rint(np.asarray(p)).astype(int) for p in groups[k - 1]])
        all_p[:, 0] = all_p[:, 0].clip(0, heat.shape[1] - 1)
        all_p[:, 1] = all_p[:, 1].clip(0, heat.shape[0] - 1)
        conf = float(heat[all_p[:, 1], all_p[:, 0]].mean() * min(1.0, len(all_p) / 80.0) ** 0.25)
        rm['counts'] = rm['counts'].decode()
        out.append({'image_id': iid, 'category_id': 1, 'score': conf, 'segmentation': rm})
    return out


def run_ttpla_assoc_demo():
    """Attach BV-PhysCat + anchored / oof_risk to D1_long_anchor Seed 0 on TTPLA val109 (NO test220!)."""
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    tt_manifest = read(TT_MANIFEST_RO)
    rs_meta = tt_manifest['val']
    assert len(rs_meta) == 109
    tbl = {}
    for sp in ('train', 'val', 'test'):
        z = ROOT / '_external_datasets' / f'ttpla_{sp}'
        recs = json.loads((z / ('annotations.json' if sp == 'test' else 'records.json')).read_text(encoding='utf-8'))
        for rec in recs:
            tbl[Path(rec.get('orig_file_name', rec['file_name'])).stem] = rec

    model = orc.load_ckpt_model('D1_long_anchor', 0)
    bundle = orc.load(MDV2_DIR / 'D1_long_anchor/seed0/refit_fit.pkl')
    risk_obj = orc.load(OUT / 'oof_risk_D1_long_anchor_s0.pkl')

    gt = COCO()
    images, anns = [], []
    preds = {'raw_trace': [], 'anchored': [], 'oof_risk': []}
    seg_counts = {'raw_trace': [], 'anchored': [], 'oof_risk': []}
    demo_keys = ['52_00236', '14_02011', '18_00362', '48_01811']
    demo_panels = {}
    skel_rows = {'raw_trace': [], 'anchored': [], 'oof_risk': []}

    t0 = time.time()
    for rm in rs_meta:
        key = rm['key']
        rec_gt = tbl[key]
        iid = rec_gt['image_id']
        images.append({'id': iid, 'width': 3840, 'height': 2160})
        for cat, poly in zip(rec_gt['annotations']['category_id'], rec_gt['annotations']['segmentation']):
            if cat != 1 or len(poly) < 6:
                continue
            rr = masklib.frPyObjects([poly], 2160, 3840)[0]
            anns.append({
                'id': len(anns) + 1, 'image_id': iid, 'category_id': 1,
                'segmentation': [poly], 'bbox': masklib.toBbox(rr).tolist(),
                'area': float(masklib.area(rr)), 'iscrowd': 0,
            })
        a = np.load(TT_CACHE_RO / f'{key}.npy')
        rgb = np.ascontiguousarray(a[:, :, :3])
        mask = a[:, :, 3]
        sk = a[:, :, 5]
        m = predict_maps(model, rgb)
        ps_raw, _ = trace_maps(m, 0.35, 12.0)
        raw_groups = [[p] for p in ps_raw]

        rec_a = paired_eval.official(m, rgb, bundle)
        for e, x in rec_a[4].items():
            x['near'], x['far'] = paired_eval.features_at(rec_a[0], e)
            x['guided'] = False
        anc_groups = paired_eval.assemble(rec_a[0], rec_a[3], rec_a[-1])
        ps_oof, sel_oof = orc.apply_oof_risk_filter(rec_a, risk_obj, scale=1.0)
        oof_groups = paired_eval.assemble(ps_oof, sel_oof, rec_a[-1])

        mode_groups = {'raw_trace': raw_groups, 'anchored': anc_groups, 'oof_risk': oof_groups}
        for mn, grps in mode_groups.items():
            preds[mn].extend(_group_proposals(m, grps, iid))
            seg_counts[mn].append(len(grps))
            flat_ps = [np.asarray(p) for grp in grps for p in grp]
            skel_rows[mn].append(_score_one(flat_ps, mask, sk, np.zeros_like(mask), 1.0))

        if key in demo_keys:
            vis_gt = rgb.copy()
            vis_gt[mask > 0] = (vis_gt[mask > 0].astype(np.float32) * 0.55 + np.array([30, 220, 120]) * 0.45).astype(np.uint8)
            sk_dil = cv2.dilate((sk > 0).astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
            vis_gt[sk_dil] = [40, 255, 110]
            im_gt = draw_badge(Image.fromarray(vis_gt), 'TTPLA 真值掩膜 / 骨架')
            im_raw = draw_badge(draw_groups(rgb, raw_groups, line_w=3), f'纯前端 trace_maps  |  {len(raw_groups)} 段（碎段着色）')
            im_anc = draw_badge(draw_groups(rgb, anc_groups, line_w=3), f'接入关联器 anchored  |  {len(anc_groups)} 实例（{len(rec_a[3])} 链接）')
            demo_panels[key] = (im_gt, im_raw, im_anc)

    gt.dataset = {'info': {}, 'images': images, 'annotations': anns, 'categories': [{'id': 1, 'name': 'cable'}]}
    gt.createIndex()
    results = []
    for mn in ('raw_trace', 'anchored', 'oof_risk'):
        dt = gt.loadRes(preds[mn])
        row = {'mode': mn, 'mean_instances_per_img': round(float(np.mean(seg_counts[mn])), 2), 'total_instances': int(sum(seg_counts[mn]))}
        sk_stat = _agg_run(skel_rows[mn], f'tt_val_{mn}', 'D1_long_anchor', 0, '864')
        row['skel_f1_4'] = round(sk_stat['skel_f1_4'], 2)
        for typ in ('segm', 'bbox'):
            ev = COCOeval(gt, dt, typ)
            ev.evaluate(); ev.accumulate(); ev.summarize()
            row[f'{typ}AP'] = round(100.0 * float(ev.stats[0]), 2)
            row[f'{typ}AP50'] = round(100.0 * float(ev.stats[1]), 2)
            row[f'{typ}AP75'] = round(100.0 * float(ev.stats[2]), 2)
        results.append(row)

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT / 'ttpla_val109_assoc_eval.csv', index=False, encoding='utf-8-sig')
    print(f'\n=== TTPLA val109 ASSOCIATION EVAL (D1_long_anchor s0, {time.time()-t0:.1f}s) ===')
    print(res_df.to_string(index=False))

    rows_vis = [(f'TTPLA val109 · {k}' + ('（截图 15 段原图）' if k == '52_00236' else ''), list(demo_panels[k])) for k in demo_keys if k in demo_panels]
    make_grid(
        'TTPLA 航拍接入断段关联模块前后对比（D1_long_anchor Seed 0 · val109）',
        ['TTPLA 真值掩膜 / 骨架', '纯前端 trace_maps（每碎段一色）', '接入 BV-PhysCat anchored（按实例 ID 同色）'],
        rows_vis,
        VIS_DIR / 'showcase_ttpla_assoc_demo.png',
    )
    del model
    torch.cuda.empty_cache()


def main():
    run_ext_attribution()
    run_ttpla_assoc_demo()


if __name__ == '__main__':
    main()
