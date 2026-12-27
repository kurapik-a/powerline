"""Generate 5 high-clarity visual comparison grids for mixed_domains_v2_20261226 (Seed 0).

Strictly read-only on all frozen weights, caches, and annotations.
Never touches sealed test14 images.

Outputs (under visuals/):
  1. showcase_val22_hard.png   : 1854, 063014, 020214, 031501 (GT | L4_v2 | D1_long_anchor)
  2. showcase_val22_empty.png  : snow_14, snow_15 (L4_v2 | D_old | D1_long_anchor)
  3. showcase_ttpla_wires.png  : 4 TTPLA val109 wire images (GT | L4_v2 | D1_long_anchor)
  4. showcase_ttpla_empty.png  : 2 TTPLA val109 empty images (L4_v2 | D1_long_anchor | D3_tt_empty)
  5. showcase_ext_val11.png    : ext #04, #19, #34 (GT | L4_v2 C2F | D1_long_anchor C2F)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'
MD = EX / 'mixed_domains_20261226'
V2_DIR = EX / 'l4_hn_ms_v2_3seeds_20261226'
EXT_DIR = EX / 'ext_val15_prep_20261226'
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
]

import paired_eval
assert Path(paired_eval.__file__).resolve().parent == P
import adaptive
assert Path(adaptive.__file__).resolve().parent == P
import links
assert Path(links.__file__).resolve().parent == P
import inputs as p0_inputs
assert Path(p0_inputs.__file__).resolve().parent == P
import fixed_external
assert Path(fixed_external.__file__).resolve().parent == P

from b0_freeze import read, set_seed, state_digest
from light_hr_frontend_run import ThinLineHRNetDetector
from local_graph import length, trace_maps
from local_model import predict_maps
from run_c2f61 import COARSE_SIDE, FLOOR_WEIGHT, build_global_corridor
from eval_ext_val15 import point_f1 as ext_point_f1
from reeval_b0_full import score_image as local_score

FONT_PATH = Path(r'C:\Windows\Fonts\msyh.ttc')
PALETTE = [
    (0, 230, 180),
    (255, 210, 40),
    (70, 180, 255),
    (255, 110, 200),
    (130, 255, 90),
    (255, 150, 50),
    (175, 130, 255),
    (60, 240, 255),
    (255, 85, 85),
    (210, 255, 120),
    (255, 195, 145),
    (120, 210, 255),
]
RED_FP = (255, 45, 45)
GREEN_GT = (40, 245, 110)
PANEL_W = 560
PAD = 10
TITLE_H = 54
ROW_LABEL_H = 30
BG_COLOR = (16, 26, 38)


def get_font(size: int) -> ImageFont.FreeTypeFont:
    assert FONT_PATH.exists(), f'Missing font: {FONT_PATH}'
    return ImageFont.truetype(str(FONT_PATH), size=size)


def load_model_ckpt(ckpt_path: Path, expected_state_sha: str | None = None):
    set_seed(0)
    m = ThinLineHRNetDetector(pretrained=False)
    sd = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    if expected_state_sha:
        assert state_digest(sd) == expected_state_sha, f'Digest mismatch: {ckpt_path}'
    m.load_state_dict(sd)
    return m.cuda().eval()


def resize_panel(img: Image.Image, target_w: int = PANEL_W) -> Image.Image:
    w, h = img.size
    target_h = int(round(h * target_w / w))
    return img.resize((target_w, target_h), Image.Resampling.LANCZOS)


def draw_badge(img: Image.Image, text: str, pos=(8, 8), font_size=15, text_color=(245, 250, 255)):
    font = get_font(font_size)
    ov = Image.new('RGBA', img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = pos
    d.rounded_rectangle([x - 4, y - 3, x + tw + 10, y + th + 7], radius=5, fill=(8, 14, 22, 200))
    d.text((x + 3, y), text, font=font, fill=text_color + (255,))
    return Image.alpha_composite(img.convert('RGBA'), ov).convert('RGB')


def draw_groups(rgb: np.ndarray, groups, line_w: int = 3, color_override=None, alpha_blend: float = 0.0) -> Image.Image:
    base = rgb.copy()
    if alpha_blend > 0:
        base = (base.astype(np.float32) * (1.0 - alpha_blend)).astype(np.uint8)
    img = Image.fromarray(base)
    draw = ImageDraw.Draw(img)
    for gi, grp in enumerate(groups):
        col = color_override if color_override is not None else PALETTE[gi % len(PALETTE)]
        for p in grp:
            pts = np.asarray(p, dtype=np.float32)
            if len(pts) < 2:
                continue
            xy = [(float(x), float(y)) for x, y in pts]
            draw.line(xy, fill=col, width=line_w, joint='curve')
    return img


def make_grid(title: str, col_headers: list[str], rows: list[tuple[str, list[Image.Image]]], out_path: Path):
    f_title = get_font(22)
    f_head = get_font(17)
    f_row = get_font(15)
    ncols = len(col_headers)
    # Uniform width per column
    norm_rows = []
    for label, imgs in rows:
        assert len(imgs) == ncols
        r_imgs = [resize_panel(im, PANEL_W) for im in imgs]
        norm_rows.append((label, r_imgs))
    total_w = PAD + ncols * (PANEL_W + PAD)
    total_h = TITLE_H + 34 + sum(ROW_LABEL_H + max(im.height for im in r_imgs) + PAD for _, r_imgs in norm_rows)
    canvas = Image.new('RGB', (total_w, total_h), BG_COLOR)
    draw = ImageDraw.Draw(canvas)
    draw.text((PAD + 4, 12), title, font=f_title, fill=(235, 245, 255))
    y = TITLE_H
    for ci, ch in enumerate(col_headers):
        cx = PAD + ci * (PANEL_W + PAD)
        draw.text((cx + 6, y + 4), ch, font=f_head, fill=(105, 224, 219))
    y += 34
    for label, r_imgs in norm_rows:
        draw.text((PAD + 4, y + 4), label, font=f_row, fill=(215, 228, 242))
        y += ROW_LABEL_H
        rh = max(im.height for im in r_imgs)
        for ci, im in enumerate(r_imgs):
            cx = PAD + ci * (PANEL_W + PAD)
            canvas.paste(im, (cx, y))
        y += rh + PAD
    canvas.save(out_path, optimize=True)
    print(f'saved {out_path.name}: {canvas.size}', flush=True)


def run_adaptive_on_maps(m, rgb, bundle, scale=1.0):
    rec = paired_eval.build(m, scale, rgb, bundle) if scale > 1.0 else paired_eval.official(m, rgb, bundle)
    for e, x in rec[4].items():
        x['near'], x['far'] = paired_eval.features_at(rec[0], e)
        x['guided'] = (scale > 1.0)
    _, ps, sel = next(adaptive.options(rec))
    pi = paired_eval.assemble(ps, sel, rec[-1])
    return ps, sel, pi


def main():
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    _, va_docs = p0_inputs.old.load_confirmed_docs()
    va_by_id = {d['image_id']: d for d in va_docs}

    # Load Seed 0 models & calibrators
    l4_v2_ckpt = V2_DIR / 'seed0/fine_final.pt'
    l4_v2_sha = read(V2_DIR / 'seed0/train_summary.json')['final_state_sha256']
    d_old_ckpt = MD / 'D.pt'
    d_old_sha = read(MD / 'D.json')['state']
    d1_ckpt = OUT / 'D1_long_anchor/seed0/final.pt'
    d1_sha = read(OUT / 'D1_long_anchor/seed0/train_summary.json')['final_state_sha256']
    d3_ckpt = OUT / 'D3_tt_empty/seed0/final.pt'
    d3_sha = read(OUT / 'D3_tt_empty/seed0/train_summary.json')['final_state_sha256']

    b_v2 = p0_inputs.load(P / 'cache/v20/fit.pkl')
    b_d1 = p0_inputs.load(OUT / 'D1_long_anchor/seed0/refit_fit.pkl')
    b_d3 = p0_inputs.load(OUT / 'D3_tt_empty/seed0/refit_fit.pkl')

    # Cache predictions cleanly per model to minimize GPU switches
    hard_keys = ['1854_20240520_050214_2_0_2_1', '20240519_063014_2_0_2_1', '20240520_020214_2_0_2_1', '20240520_031501_2_0_2_1']
    hard_short = {'1854_20240520_050214_2_0_2_1': '1854（密集 33 线）', '20240519_063014_2_0_2_1': '063014（建筑背景）', '20240520_020214_2_0_2_1': '020214（塔头细短线）', '20240520_031501_2_0_2_1': '031501（暗夜有线）'}
    empty_keys = ['snow_14_2_1', 'snow_15_2_1']
    ext_pick = ['04', '19', '34']

    # Select 4 TTPLA val109 wire images + 2 empty images automatically
    d1_tt_df = pd.read_csv(OUT / 'D1_long_anchor/seed0/tt_val.csv')
    v2_tt_df = pd.read_csv(P / 'tt_val_init.csv')
    # Align by id
    tt_merge = d1_tt_df.merge(v2_tt_df[['id', 'ms4', 'gr4', 'n_pred_pts', 'n_gt_skel']], on='id', suffixes=('_d1', '_v2'))
    def _row_skel_f1(ms, npred, gr, ngt):
        p = 100.0 * ms / max(1, npred)
        r = 100.0 * gr / max(1, ngt)
        return 2 * p * r / max(1e-9, p + r)
    tt_merge['f1_d1'] = [_row_skel_f1(r.ms4_d1, r.n_pred_pts_d1, r.gr4_d1, r.n_gt_skel_d1) for r in tt_merge.itertuples()]
    tt_merge['f1_v2'] = [_row_skel_f1(r.ms4_v2, r.n_pred_pts_v2, r.gr4_v2, r.n_gt_skel_v2) for r in tt_merge.itertuples()]
    tt_merge['gain'] = tt_merge['f1_d1'] - tt_merge['f1_v2']
    tt_merge['bright_frac'] = tt_merge['bright'] / np.maximum(1, tt_merge['bright'] + tt_merge['dark'])
    wire_df = tt_merge[(tt_merge.has_cable == 1) & (tt_merge.n_gt_skel_d1 >= 600)].copy()
    # 2 highest-bright-frac with strong D1 gain
    bright_picks = wire_df[wire_df.bright_frac >= 0.80].sort_values('gain', ascending=False).head(2)['key'].tolist()
    # 2 darker / mixed-background scenes with meaningful wire density
    dark_picks = wire_df[wire_df.bright_frac <= 0.45].sort_values('f1_d1', ascending=False).head(2)['key'].tolist()
    if len(dark_picks) < 2:
        dark_picks = wire_df[~wire_df.key.isin(bright_picks)].sort_values('bright_frac', ascending=True).head(2)['key'].tolist()
    tt_wire_keys = bright_picks + dark_picks
    tt_empty_keys = d1_tt_df[d1_tt_df.has_cable == 0]['key'].tolist()
    assert len(tt_empty_keys) == 2, f'Expected 2 TTPLA val empty images, got {tt_empty_keys}'
    print('TTPLA wire picks:', tt_wire_keys, flush=True)
    print('TTPLA empty picks:', tt_empty_keys, flush=True)

    # Storage for rendered panels
    val_hard_panels = {k: {} for k in hard_keys}
    val_empty_panels = {k: {} for k in empty_keys}
    tt_wire_panels = {k: {} for k in tt_wire_keys}
    tt_empty_panels = {k: {} for k in tt_empty_keys}
    ext_panels = {k: {} for k in ext_pick}

    # Build GT panels for val22 hard
    for k in hard_keys:
        d = va_by_id[k]
        rgb = np.array(Image.open(d['image_path']).convert('RGB'))
        gt_groups = [[np.asarray(f['polyline_xy'], float) for f in ins['fragments']] for ins in d['instances']]
        im = draw_groups(rgb, gt_groups, line_w=3)
        im = draw_badge(im, f"GT  |  实例 {len(gt_groups)} 根  /  片段 {sum(len(g) for g in gt_groups)} 段")
        val_hard_panels[k]['gt'] = im

    # Build GT panels for TTPLA wires
    for k in tt_wire_keys:
        a = np.load(TT_CACHE_RO / f'{k}.npy')
        rgb = np.ascontiguousarray(a[:, :, :3])
        mask = a[:, :, 3] > 0
        sk = a[:, :, 5] > 0
        vis = rgb.copy()
        vis[mask] = (vis[mask].astype(np.float32) * 0.55 + np.array([30, 220, 120]) * 0.45).astype(np.uint8)
        sk_dil = cv2.dilate(sk.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        vis[sk_dil] = [40, 255, 110]
        row = tt_merge[tt_merge.key == k].iloc[0]
        bf = 100.0 * row.bright_frac
        im = draw_badge(Image.fromarray(vis), f"GT  |  亮线占比 {bf:.0f}%  |  骨架 {int(row.n_gt_skel_d1)} 点")
        tt_wire_panels[k]['gt'] = im

    # Build GT panels for ext_val11
    ext_manifest = read(EXT_DIR / 'ext_val11_manifest.json')
    ext_by_id = {it['id']: it for it in ext_manifest['items']}
    for eid in ext_pick:
        it = ext_by_id[eid]
        doc = read(ROOT / it['annotation_file'])
        rgb = np.array(Image.open(ROOT / it['rgb_png']).convert('RGB'))
        h, w = rgb.shape[:2]
        lw = max(3, int(round(max(w, h) / 480.0)))
        gt_groups = [[np.asarray(f['polyline_xy'], float) for f in ins['fragments']] for ins in doc['instances']]
        im = draw_groups(rgb, gt_groups, line_w=lw)
        if eid == '04':
            # Subtle dashed-style highlight box around OSD corner (same 480x125 @1920x1080)
            dr = ImageDraw.Draw(im)
            bx, by = int(480 * w / 1920.0), int(125 * h / 1080.0)
            dr.rectangle([4, 4, bx, by], outline=(255, 220, 60), width=max(2, lw // 2))
        im = resize_panel(im, PANEL_W)
        im = draw_badge(im, f"GT  |  {w}x{h}  |  实例 {len(gt_groups)} 根")
        ext_panels[eid]['gt'] = im

    def _run_model(tag, ckpt_path, state_sha, bundle, do_hard, do_val_emp, do_tt_wire, do_tt_emp, do_ext):
        print(f'Running visual inference for {tag}...', flush=True)
        model = load_model_ckpt(ckpt_path, state_sha)
        if do_hard:
            for k in hard_keys:
                d = va_by_id[k]
                rgb = np.array(Image.open(d['image_path']).convert('RGB'))
                m = predict_maps(model, rgb)
                ps_raw, _ = trace_maps(m, 0.35, 12.0)
                q, _ = local_score(d, ps_raw)
                r4 = 100.0 * q['gt_covered4'] / max(1, q['gt_points'])
                ps, sel, pi = run_adaptive_on_maps(m, rgb, bundle, 1.0)
                owners = [z[0] for z in p0_inputs.g._assign_paths_to_gt(ps, d)]
                cross = sum(1 for e in sel if links.category(owners, e) == 'cross')
                im = draw_groups(rgb, pi, line_w=3)
                im = draw_badge(im, f"{tag}  |  R@4 {r4:.1f}%  |  实例 {len(pi)}  |  串线 {cross}")
                val_hard_panels[k][tag] = im
        if do_val_emp:
            for k in empty_keys:
                d = va_by_id[k]
                rgb = np.array(Image.open(d['image_path']).convert('RGB'))
                m = predict_maps(model, rgb)
                ps_raw, _ = trace_maps(m, 0.35, 12.0)
                arc = sum(length(p) for p in ps_raw)
                im = draw_groups(rgb, [[p] for p in ps_raw], line_w=4, color_override=RED_FP)
                im = draw_badge(im, f"{tag}  |  假路径 {len(ps_raw)} 条  /  {arc:.1f} px", text_color=(255, 220, 220) if ps_raw else (150, 255, 175))
                val_empty_panels[k][tag] = im
        if do_tt_wire:
            for k in tt_wire_keys:
                a = np.load(TT_CACHE_RO / f'{k}.npy')
                rgb = np.ascontiguousarray(a[:, :, :3])
                m = predict_maps(model, rgb)
                ps_raw, _ = trace_maps(m, 0.35, 12.0)
                row = tt_merge[tt_merge.key == k].iloc[0]
                f1v = row.f1_d1 if tag == 'D1_long_anchor' else row.f1_v2
                im = draw_groups(rgb, [[p] for p in ps_raw], line_w=3)
                im = draw_badge(im, f"{tag}  |  skel F1@4 {f1v:.1f}%  |  {len(ps_raw)} 段")
                tt_wire_panels[k][tag] = im
        if do_tt_emp:
            for k in tt_empty_keys:
                a = np.load(TT_CACHE_RO / f'{k}.npy')
                rgb = np.ascontiguousarray(a[:, :, :3])
                m = predict_maps(model, rgb)
                ps_raw, _ = trace_maps(m, 0.35, 12.0)
                arc = sum(length(p) for p in ps_raw)
                im = draw_groups(rgb, [[p] for p in ps_raw], line_w=4, color_override=RED_FP)
                im = draw_badge(im, f"{tag}  |  假路径 {len(ps_raw)} 条  /  {arc:.1f} px", text_color=(255, 220, 220) if ps_raw else (150, 255, 175))
                tt_empty_panels[k][tag] = im
        if do_ext:
            for eid in ext_pick:
                it = ext_by_id[eid]
                doc = read(ROOT / it['annotation_file'])
                rgb = np.array(Image.open(ROOT / it['rgb_png']).convert('RGB'))
                h, w = rgb.shape[:2]
                m = predict_maps(model, rgb)
                scale = max(w, h) / float(COARSE_SIDE) if max(w, h) > 1000 else 1.0
                if scale > 1.0:
                    small = np.array(Image.fromarray(rgb).resize((round(w / scale), round(h / scale)), Image.Resampling.BICUBIC))
                    corridor, _ = build_global_corridor(predict_maps(model, small)['heat'][0], (h, w))
                    m['heat'] = (m['heat'] * (FLOOR_WEIGHT + (1.0 - FLOOR_WEIGHT) * corridor)[None]).astype(np.float32)
                ps, sel, pi = run_adaptive_on_maps(m, rgb, bundle, scale)
                st = float(it['scale_vs_864'])
                sc_out = fixed_external.score_linked(pi, doc, ps, sel, scale_tol=st)
                pp_e, pt_e, pg_e, gt_e = ext_point_f1(pi, doc, 4.0 * st)
                pr = 100.0 * pp_e / max(1, pt_e)
                rc = 100.0 * pg_e / max(1, gt_e)
                ptf1 = 2 * pr * rc / max(1e-9, pr + rc)
                lw = max(3, int(round(max(w, h) / 480.0)))
                im = draw_groups(rgb, pi, line_w=lw)
                if eid == '04':
                    dr = ImageDraw.Draw(im)
                    bx, by = int(480 * w / 1920.0), int(125 * h / 1080.0)
                    dr.rectangle([4, 4, bx, by], outline=(255, 220, 60), width=max(2, lw // 2))
                im = resize_panel(im, PANEL_W)
                im = draw_badge(im, f"{tag}  |  PtF1 {ptf1:.1f}%  |  InF1 {sc_out['f1_eq4']:.1f}%  |  预测 {len(pi)}")
                ext_panels[eid][tag] = im
        del model
        torch.cuda.empty_cache()

    _run_model('L4_v2', l4_v2_ckpt, l4_v2_sha, b_v2, True, True, True, True, True)
    _run_model('D_old', d_old_ckpt, d_old_sha, None, False, True, False, False, False)
    _run_model('D1_long_anchor', d1_ckpt, d1_sha, b_d1, True, True, True, True, True)
    _run_model('D3_tt_empty', d3_ckpt, d3_sha, b_d3, False, False, False, True, False)

    # Assemble & save 5 grids
    make_grid(
        '原始监控典型难图对比（val22 · Seed 0 · adaptive 关联实例着色）',
        ['确认版真值 GT', 'L4_v2（纯监控）', 'D1_long_anchor（新混合域）'],
        [(hard_short[k], [val_hard_panels[k]['gt'], val_hard_panels[k]['L4_v2'], val_hard_panels[k]['D1_long_anchor']]) for k in hard_keys],
        VIS_DIR / 'showcase_val22_hard.png',
    )
    make_grid(
        '原始监控空图误检对比（val22 · Seed 0 · 亮红为假检出路径）',
        ['L4_v2（纯监控）', '旧 D 组（362 步）', 'D1_long_anchor（新混合域）'],
        [(k, [val_empty_panels[k]['L4_v2'], val_empty_panels[k]['D_old'], val_empty_panels[k]['D1_long_anchor']]) for k in empty_keys],
        VIS_DIR / 'showcase_val22_empty.png',
    )
    tt_wire_rows = []
    for i, k in enumerate(tt_wire_keys):
        tag_t = '亮线主场景' if i < 2 else '暗/混合背景'
        tt_wire_rows.append((f'TTPLA val109 · {k}（{tag_t}）', [tt_wire_panels[k]['gt'], tt_wire_panels[k]['L4_v2'], tt_wire_panels[k]['D1_long_anchor']]))
    make_grid(
        'TTPLA 航拍有线图跨域飞跃（val109 · Seed 0 · 864 尺度）',
        ['TTPLA 真值掩膜 / 骨架', 'L4_v2（零样本）', 'D1_long_anchor（混合域）'],
        tt_wire_rows,
        VIS_DIR / 'showcase_ttpla_wires.png',
    )
    make_grid(
        'TTPLA 航拍空图误检定位与抑制（val109 全部 2 张空图 · 亮红为假路径）',
        ['L4_v2（零样本）', 'D1_long_anchor（无空图约束）', 'D3_tt_empty（空图无Dice + 0.03 OHEM）'],
        [(f'TTPLA val109 空图 · {k}', [tt_empty_panels[k]['L4_v2'], tt_empty_panels[k]['D1_long_anchor'], tt_empty_panels[k]['D3_tt_empty']]) for k in tt_empty_keys],
        VIS_DIR / 'showcase_ttpla_empty.png',
    )
    ext_labels = {'04': '#04（现场 · 含左上角 OSD 黄框）', '19': '#19（密集 47 线大图）', '34': '#34（塔内杂乱难图）'}
    make_grid(
        '外部高分辨跨场景对比（ext_val11 · Seed 0 · C2F_A_scale + adaptive）',
        ['人工精标 GT', 'L4_v2（纯监控）', 'D1_long_anchor（新混合域）'],
        [(ext_labels[eid], [ext_panels[eid]['gt'], ext_panels[eid]['L4_v2'], ext_panels[eid]['D1_long_anchor']]) for eid in ext_pick],
        VIS_DIR / 'showcase_ext_val11.png',
    )
    print('ALL 5 SHOWCASE GRIDS COMPLETE', flush=True)


if __name__ == '__main__':
    main()
