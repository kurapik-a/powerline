"""Zero-shot cross-domain evaluation on official TTPLA test split (187 aerial images).

Zero training/tuning on TTPLA. Evaluates:
  - Scale A (864): B0-Full (s0), C0_vgg512_base (s0), L4_thinline_hrnet (s0/1/2), L4_hn_ms_v2 (s0/1/2)
  - Scale B (1536 & C2F_1536): L4_thinline_hrnet (s0/1/2), L4_hn_ms_v2 (s0/1/2)

Reports mask_tol4/8, skel_tol4/8 P/R/F1 (in 864-equiv px), tower_only FP arc/pt%,
empty-cable images (if any), and 6 side-by-side visual comparison grids.
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
DATA_DIR = ROOT / '_external_datasets/ttpla_test'
IMG_DIR = DATA_DIR / 'images'

sys.path.insert(0, str(ROOT / 'PowerLine-Curve-Detection'))
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(EX / 'c2f_corridor_img61_20261226'))

from b0_freeze import read, set_seed, state_digest
from dred_frontend_run import VggUnetDetector
from light_hr_frontend_run import ThinLineHRNetDetector, write_csv
from local_data import sample_line
from local_graph import length, trace_maps
from local_model import LocalDetector, predict_maps
from run_c2f61 import FLOOR_WEIGHT, build_global_corridor
from trace_v2_verify import verify_frozen_integrity

B0_DIR = EX / 'fullmask_reviewed_v1'
C0_DIR = EX / 'dred_frontend_v1_seed0_20261224/C0_vgg512_base'
L4_3S_DIR = EX / 'light_hr_3seeds_v1_20261225'
V2_3S_DIR = EX / 'l4_hn_ms_v2_3seeds_20261226'


def _load_model(family: str, seed: int):
    if family == 'B0':
        ckpt = B0_DIR / f'seed{seed}/full_mask/fine_phase2.pt'
        m = LocalDetector(pretrained=False)
    elif family == 'C0':
        ckpt = C0_DIR / 'fine_phase2.pt'
        m = VggUnetDetector(pretrained=False)
    elif family == 'L4':
        ckpt = L4_3S_DIR / f'seed{seed}/L4_thinline_hrnet/fine_phase2.pt'
        m = ThinLineHRNetDetector(pretrained=False)
    elif family == 'L4_v2':
        ckpt = V2_3S_DIR / f'seed{seed}/fine_final.pt'
        m = ThinLineHRNetDetector(pretrained=False)
    else:
        raise ValueError(family)
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    m.load_state_dict(sd)
    m.cuda().eval()
    return m, state_digest(sd)[:16]


def _rasterize_gt(rec: dict, target_hw: tuple[int, int]):
    """Rasterizes TTPLA COCO polygon annotations for 'cable' and 'tower*' at target_hw."""
    ht, wt = target_hw
    w0, h0 = float(rec['width']), float(rec['height'])
    sx, sy = wt / w0, ht / h0
    cable_mask = np.zeros((ht, wt), dtype=np.uint8)
    tower_mask = np.zeros((ht, wt), dtype=np.uint8)
    anns = rec['annotations']
    cats = anns.get('category_name', [])
    segs = anns.get('segmentation', [])
    for cat, seg in zip(cats, segs):
        if not seg or len(seg) < 6:
            continue
        arr = np.asarray(seg, dtype=np.float64).reshape(-1, 2)
        arr[:, 0] *= sx
        arr[:, 1] *= sy
        pts = np.rint(arr).astype(np.int32)
        c_low = str(cat).lower()
        if c_low == 'cable':
            cv2.fillPoly(cable_mask, [pts], 1)
        elif c_low.startswith('tower'):
            cv2.fillPoly(tower_mask, [pts], 1)
    cable_skel = skeletonize(cable_mask > 0).astype(np.uint8) if cable_mask.any() else np.zeros_like(cable_mask)
    halo = cv2.dilate(cable_mask, np.ones((13, 13), dtype=np.uint8))
    tower_only = ((tower_mask > 0) & (halo == 0)).astype(np.uint8)
    return cable_mask, cable_skel, tower_only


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


def _render_grid(out_path: Path, rgb_864: np.ndarray, gt_mask_864: np.ndarray, panels_data: list[tuple[str, list, tuple[int, int]]]):
    tw, th = 640, round(640 * rgb_864.shape[0] / rgb_864.shape[1])
    font_sm = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 18)
    canvas = Image.new('RGB', (tw * 2 + 24, th * 2 + 76), '#101b28')
    pen = ImageDraw.Draw(canvas)
    positions = [(8, 32), (tw + 16, 32), (8, th + 64), (tw + 16, th + 64)]
    for (title, paths, src_hw), (px, py) in zip(panels_data, positions):
        im = Image.fromarray(rgb_864).resize((tw, th), Image.Resampling.BICUBIC)
        ov = np.asarray(im, dtype=np.float32)
        gm = cv2.resize(gt_mask_864, (tw, th), interpolation=cv2.INTER_NEAREST) > 0
        # Subtle green GT cable overlay
        ov[gm] = 0.65 * ov[gm] + 0.35 * np.array([0, 255, 100], dtype=np.float32)
        im = Image.fromarray(np.clip(ov, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        sh, sw = src_hw
        for p in paths:
            if len(p) >= 2:
                pts = [((u[0] + 0.5) * tw / sw - 0.5, (u[1] + 0.5) * th / sh - 0.5) for u in p]
                d.line(pts, '#ff3366', width=2)
        pen.text((px, py - 24), title, '#7dd3fc', font=font_sm)
        canvas.paste(im, (px, py))
    canvas.save(out_path, quality=88)


def main():
    verify_frozen_integrity()
    assert (DATA_DIR / 'annotations.json').exists(), 'Run download_ttpla_test.py first!'
    records = read(DATA_DIR / 'annotations.json')
    assert len(records) == 187
    print(f'[TTPLA] Loaded {len(records)} official test records.', flush=True)

    # Pre-rasterize GT masks at 864 and 1536 scales (fast, reused across all runs)
    gt_864, gt_1536 = {}, {}
    imgs_864, imgs_1536 = {}, {}
    t0 = time.time()
    for rec in records:
        iid = rec['image_id']
        im = Image.open(IMG_DIR / rec['file_name']).convert('RGB')
        w0, h0 = im.size
        s8 = 864.0 / max(w0, h0)
        w8, h8 = int(round(w0 * s8)), int(round(h0 * s8))
        s15 = 1536.0 / max(w0, h0)
        w15, h15 = int(round(w0 * s15)), int(round(h0 * s15))
        imgs_864[iid] = np.asarray(im.resize((w8, h8), Image.Resampling.BICUBIC))
        imgs_1536[iid] = np.asarray(im.resize((w15, h15), Image.Resampling.BICUBIC))
        gt_864[iid] = _rasterize_gt(rec, (h8, w8))
        gt_1536[iid] = _rasterize_gt(rec, (h15, w15))
    print(f'[TTPLA] Pre-resized & rasterized GT masks in {time.time()-t0:.1f}s', flush=True)

    # Pick 6 representative visual samples (mix of high-cable and tower-heavy scenes)
    vis_ids = [r['image_id'] for r in sorted(records, key=lambda x: sum(1 for c in x['annotations'].get('category_name', []) if c == 'cable'), reverse=True)[:3]]
    tower_heavy = [r['image_id'] for r in sorted(records, key=lambda x: sum(1 for c in x['annotations'].get('category_name', []) if str(c).startswith('tower')), reverse=True) if r['image_id'] not in vis_ids][:3]
    vis_ids = vis_ids + tower_heavy
    vis_store = {iid: {} for iid in vis_ids}

    run_specs = [
        ('B0', 0, ('864',)),
        ('C0', 0, ('864',)),
        ('L4', 0, ('864', '1536', 'C2F_1536')),
        ('L4', 1, ('864', '1536', 'C2F_1536')),
        ('L4', 2, ('864', '1536', 'C2F_1536')),
        ('L4_v2', 0, ('864', '1536', 'C2F_1536')),
        ('L4_v2', 1, ('864', '1536', 'C2F_1536')),
        ('L4_v2', 2, ('864', '1536', 'C2F_1536')),
    ]

    all_per_img = []
    run_summaries = []
    for family, seed, scales in run_specs:
        model, sha = _load_model(family, seed)
        t_r = time.time()
        by_scale = {sc: [] for sc in scales}
        for rec in records:
            iid = rec['image_id']
            rgb8 = imgs_864[iid]
            h8, w8 = rgb8.shape[:2]
            with torch.autocast('cuda', dtype=torch.float16):
                m8 = predict_maps(model, rgb8)
            if '864' in scales:
                ps8, _ = trace_maps(m8, 0.35, 12.0)
                sc8 = _score_one(ps8, *gt_864[iid], scale_to_864=1.0)
                by_scale['864'].append({'image_id': iid, 'run': f'{family}_s{seed}_864', **sc8})
                if seed == 0 and iid in vis_store and family in ('B0', 'C0', 'L4'):
                    vis_store[iid][f'{family}_864'] = (ps8, (h8, w8))

            if '1536' in scales or 'C2F_1536' in scales:
                rgb15 = imgs_1536[iid]
                h15, w15 = rgb15.shape[:2]
                scale_to_864 = 864.0 / float(max(h15, w15))
                with torch.autocast('cuda', dtype=torch.float16):
                    m15 = predict_maps(model, rgb15)
                if '1536' in scales:
                    ps15, _ = trace_maps(m15, 0.35, 12.0)
                    sc15 = _score_one(ps15, *gt_1536[iid], scale_to_864=scale_to_864)
                    by_scale['1536'].append({'image_id': iid, 'run': f'{family}_s{seed}_1536', **sc15})
                if 'C2F_1536' in scales:
                    g15, _ = build_global_corridor(m8['heat'][0], (h15, w15))
                    wt = FLOOR_WEIGHT + (1.0 - FLOOR_WEIGHT) * g15
                    mg = {'heat': (m15['heat'] * wt[None]).astype(np.float32), 'direction': m15['direction'], 'offset': m15['offset'], 'embedding': m15['embedding']}
                    psc, _ = trace_maps(mg, 0.35, 12.0)
                    scc = _score_one(psc, *gt_1536[iid], scale_to_864=scale_to_864)
                    by_scale['C2F_1536'].append({'image_id': iid, 'run': f'{family}_s{seed}_C2F_1536', **scc})
                    if seed == 0 and iid in vis_store and family == 'L4_v2':
                        vis_store[iid]['L4_v2_C2F_1536'] = (psc, (h15, w15))
                del m15
            del m8

        for sc in scales:
            all_per_img.extend(by_scale[sc])
            sr = _agg_run(by_scale[sc], f'{family}_s{seed}_{sc}', family, seed, sc)
            run_summaries.append(sr)
            print(f"[{sr['run']:<20}] maskF1@4={sr['mask_f1_4']:>5.2f} (P={sr['mask_p4']:>5.2f}/R={sr['mask_r4']:>5.2f}) "
                  f"maskF1@8={sr['mask_f1_8']:>5.2f} skelF1@4={sr['skel_f1_4']:>5.2f} towerFP={sr['tower_fp_arc_per_img']:>5.1f}px ({sr['tower_fp_pt_pct']:.1f}%) ({time.time()-t_r:.1f}s)", flush=True)
        del model
        torch.cuda.empty_cache()

    # Aggregate 3-seed mean ± std for L4 & L4_v2
    agg_rows = []
    for family, scales in [('B0', ('864',)), ('C0', ('864',)), ('L4', ('864', '1536', 'C2F_1536')), ('L4_v2', ('864', '1536', 'C2F_1536'))]:
        for sc in scales:
            rs = [r for r in run_summaries if r['family'] == family and r['scale'] == sc]
            row = {'family': family, 'scale': sc, 'n_seeds': len(rs)}
            for k in ('mask_p4', 'mask_r4', 'mask_f1_4', 'mask_p8', 'mask_r8', 'mask_f1_8', 'skel_f1_4', 'skel_f1_8', 'tower_fp_arc_per_img', 'tower_fp_pt_pct'):
                vs = [float(r[k]) for r in rs]
                row[f'{k}_mean'] = round(float(np.mean(vs)), 2)
                row[f'{k}_sd'] = round(float(np.std(vs, ddof=1)), 2) if len(vs) > 1 else 0.0
            agg_rows.append(row)

    write_csv(OUT / 'ttpla_per_image.csv', all_per_img)
    write_csv(OUT / 'ttpla_per_seed_summary.csv', run_summaries)
    write_csv(OUT / 'ttpla_zeroshot_summary.csv', agg_rows)

    # Render 6 side-by-side visuals (B0_864 | C0_864 | L4_864 | L4_v2_C2F_1536)
    vis_dir = OUT / 'visuals'
    vis_dir.mkdir(exist_ok=True)
    for idx, iid in enumerate(vis_ids, 1):
        vs = vis_store[iid]
        panels = [
            ('B0-Full · 864', *vs['B0_864']),
            ('C0 VGG512 · 864', *vs['C0_864']),
            ('L4 ThinLine · 864', *vs['L4_864']),
            ('L4_hn_ms_v2 · C2F_1536', *vs['L4_v2_C2F_1536']),
        ]
        _render_grid(vis_dir / f'ttpla_cmp_{idx}_{iid}.jpg', imgs_864[iid], gt_864[iid][0], panels)

    # Write report
    lines = [
        '# TTPLA 公开航拍数据集零样本跨域评测报告',
        '',
        f'- **数据集**：官方 TTPLA `test` 划分（`{len(records)}` 张航拍图，有线图 `{run_summaries[0]["n_cable_imgs"]}` 张，空线图 `{run_summaries[0]["n_empty_imgs"]}` 张），**零训练、零微调、零阈值搜索**。',
        '- **GT 标注说明**：`cable` 多边形光栅化为 `cable_mask` 并骨架化为 `cable_skel`；`tower_only_mask` 剔除导线周围 6 px 缓冲带。绿底为 GT `cable` 区域，红线为预测中心线。',
        '',
        '## 汇总结果（`B0/C0` 为 Seed 0，`L4/L4_hn_ms_v2` 为 3 种子均值 ± 标准差）',
        '',
        '| 模型 | 尺度 | n_seed | `mask P/R/F1 @4px` | `mask F1 @8px` | `skel F1 @4px` | `skel F1 @8px` | 铁塔区误检弧长/图 (px) | 铁塔区误检点占比 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in agg_rows:
        sd_s = lambda k: f"{r[k+'_mean']}±{r[k+'_sd']}" if r['n_seeds'] > 1 else f"{r[k+'_mean']}"
        lines.append(
            f"| `{r['family']}` | `{r['scale']}` | {r['n_seeds']} | "
            f"{r['mask_p4_mean']}% / {r['mask_r4_mean']}% / **{sd_s('mask_f1_4')}%** | "
            f"{sd_s('mask_f1_8')}% | {sd_s('skel_f1_4')}% | {sd_s('skel_f1_8')}% | "
            f"{sd_s('tower_fp_arc_per_img')} | {sd_s('tower_fp_pt_pct')}% |"
        )
    lines.append('')
    (OUT / 'TTPLA零样本跨域评测报告.md').write_text('\n'.join(lines), encoding='utf-8')
    (OUT / 'complete.json').write_text(json.dumps({'n_images': len(records), 'vis_ids': vis_ids, 'test14_sealed': True}, indent=2), encoding='utf-8')
    print('[TTPLA EVAL DONE]', OUT / 'TTPLA零样本跨域评测报告.md', flush=True)


if __name__ == '__main__':
    main()
