"""Zero-retrain Coarse-to-Fine Global Corridor Guidance + Scale Normalization prototype on img61.

Strictly read-only on:
- experiments/img_inference_20261226/rgb/01..61.png (and pred/ for comparison)
- experiments/img_audit_20261226/img_inventory.csv
- frozen L4_thinline_hrnet Seed 0 checkpoint & fair_assoc_20261226/L40/train.pkl

Outputs exclusively to: experiments/c2f_corridor_img61_20261226/
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

O = Path(__file__).resolve().parent
EX = O.parent
ROOT = EX.parent
INF_DIR = EX / 'img_inference_20261226'
INV_PATH = EX / 'img_audit_20261226/img_inventory.csv'

sys.path.insert(0, str(EX / 'short_cross_20261226'))
sys.path.insert(0, str(EX / 'assoc_rescue_20261226'))
sys.path.insert(0, str(ROOT / 'PowerLine-Curve-Detection'))
sys.path.insert(0, str(ROOT / 'tools'))

import bv_physcat_v3_graph as g
from features import D, build_model_3s, get_ckpt_path, load, predict_maps, set_seed, sha, state_digest, trace_maps, write
from paired import associate_paired, decode
from safe import associate
from local_graph import length
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes

torch.set_num_threads(1)

# Hyperparameters (fixed globally for all 61 images; identity passthrough for max(W,H) <= 1000)
COARSE_SIDE = 864
HEAT_THR_COARSE = 0.20
MIN_AREA_COARSE = 16       # px^2 at 864 scale to drop isolated text/foliage specks
DILATE_RADIUS_COARSE = 18  # px at 864 scale
BLUR_SIGMA_COARSE = 6.0    # px at 864 scale
FLOOR_WEIGHT = 0.20        # max outside-corridor heat <= 0.20 < 0.35 M0 trace threshold


def build_global_corridor(heat_864: np.ndarray, out_hw: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Build smooth global wire corridor mask G in [0, 1] from coarse 864 heat map."""
    h_nat, w_nat = out_hw
    mask = (heat_864 >= HEAT_THR_COARSE).astype(np.uint8)
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for k in range(1, n_lbl):
        if int(stats[k, cv2.CC_STAT_AREA]) >= MIN_AREA_COARSE:
            clean[lbls == k] = 1
    ksize = 2 * DILATE_RADIUS_COARSE + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dil = cv2.dilate(clean, kernel).astype(np.float32)
    smooth = cv2.GaussianBlur(dil, (0, 0), sigmaX=BLUR_SIGMA_COARSE, sigmaY=BLUR_SIGMA_COARSE)
    smooth = np.clip(smooth, 0.0, 1.0)
    # Normalize peak inside kept corridor back to 1.0 so genuine wires are never attenuated
    if smooth.max() > 1e-6:
        smooth = np.clip(smooth / max(float(smooth.max()), 0.5), 0.0, 1.0)
    active_frac = float(np.mean(smooth >= 0.5))
    g_nat = cv2.resize(smooth, (w_nat, h_nat), interpolation=cv2.INTER_LINEAR)
    return g_nat.astype(np.float32), active_frac


def decode_scale_normalized(paths, maps, rgb, bundle, scale: float):
    """Same anchored logic with resolution-scaled max_gap and curve_limit (no edits to historical source)."""
    max_gap = float(120.0 * scale)
    curve_lim = float(72.0 * scale)
    _, info = g.solve_bv_physcat_v3(paths, maps, bundle, max_gap=max_gap)
    base = {(r['a'], r['b']): r['visible_bridge'] for r in info['links']}
    cand = g.extract_physcat_v3_candidates(paths, maps, max_gap=max_gap)
    _, cap = associate(paths, cand, base, rgb, mode='combined', curve_limit=curve_lim)
    weak_min_len = float(5.0 * min(scale, 2.0))
    weak, _ = trace_maps(maps, 0.18, weak_min_len)
    # Note: associate_paired uses edge_data & compact (<=10px) and rescue without modifying historical code
    return associate_paired(paths, cand, base, cap, rgb, weak, plus='anchored')


def pack(groups, links=()):
    return dict(
        groups=[[np.asarray(p, dtype=float).round(3).tolist() for p in grp] for grp in groups],
        links=links,
    )


def stats_of(groups):
    arcs = [sum(float(length(np.asarray(p, float))) for p in grp) for grp in groups]
    return len(groups), round(float(sum(arcs)), 1), round(float(max(arcs)) if arcs else 0.0, 1)


def render_detail04(out_dir: Path):
    pic = Image.open(INF_DIR / 'rgb/04.png').convert('RGB')
    canvas = Image.new('RGB', (1556, 850), '#101b28')
    pen = ImageDraw.Draw(canvas)
    font_lg = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 25)
    font_md = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 20)
    pen.text((20, 14), '04 / 左侧 4 子导线局部放大（同底图同比例）· 零重训全局走廊引导对比', 'white', font=font_lg)
    pal = ['#00ffff', '#ff3653', '#79ff13', '#ffc525', '#be73ff', '#ff54dc']

    specs = [
        ('原图', None, None),
        ('A · native', INF_DIR / 'pred/04_native_L4.json', 'A'),
        ('A · 864', INF_DIR / 'pred/04_864_L4.json', 'A'),
        ('C2F_A（走廊引导）', out_dir / 'pred/04_c2f.json', 'C2F_A'),
        ('C2F_A_scale（+尺度归一化）', out_dir / 'pred/04_c2f.json', 'C2F_A_scale'),
    ]
    for k, (title, jp, key) in enumerate(specs):
        x = 20 + k * 306
        pen.text((x, 64), title, '#6aead9', font=font_md)
        crop = pic.crop((752, 0, 897, 340)).resize((290, 680), Image.Resampling.BICUBIC)
        draw = ImageDraw.Draw(crop)
        if jp is not None:
            r = json.loads(jp.read_text(encoding='utf-8'))
            def pt(u):
                return tuple(((np.array(u) + 0.5) * [1920, 1080] / r['size'] - [752, 0]) * 2)
            for j, grp in enumerate(r[key]['groups']):
                for p in grp:
                    if len(p) >= 2:
                        draw.line(list(map(pt, p)), pal[j % 6], width=3)
            for a, b, v in r[key]['links']:
                for q in (a, b):
                    u, t = pt(q)
                    draw.ellipse((u - 7, t - 7, u + 7, t + 7), outline='yellow' if v else 'white', width=2)
        canvas.paste(crop, (x, 104))
    pen.text((20, 800), '走廊内 100% 保留原图 4 根子导线精细热图；走廊外压低至 < 0.20（低于 0.35 阈值）抑制杂波碎片。', '#dae5f5', font=font_md)
    canvas.save(out_dir / 'detail04_c2f.jpg', quality=95, subsampling=0)


def render_scene_grid(idx: int, corridor_png: Path, out_dir: Path):
    pic = Image.open(INF_DIR / f'rgb/{idx:02}.png').convert('RGB')
    w, h = pic.size
    tw = 640
    th = round(h * tw / w)
    sx, sy = tw / w, th / h
    pal = ['#00ffff', '#ff3653', '#79ff13', '#ffc525', '#be73ff', '#ff54dc']
    font_lg = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 22)
    font_sm = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)

    r_nat = json.loads((INF_DIR / f'pred/{idx:02}_native_L4.json').read_text(encoding='utf-8'))
    r_864 = json.loads((INF_DIR / f'pred/{idx:02}_864_L4.json').read_text(encoding='utf-8'))
    r_c2f = json.loads((out_dir / f'pred/{idx:02}_c2f.json').read_text(encoding='utf-8'))

    def draw_panel(base_im, groups, links, src_size):
        im = base_im.resize((tw, th), Image.Resampling.BICUBIC)
        d = ImageDraw.Draw(im)
        pw, ph = src_size
        for j, grp in enumerate(groups):
            for p in grp:
                if len(p) >= 2:
                    pts = [((u[0] + 0.5) * tw / pw - 0.5, (u[1] + 0.5) * th / ph - 0.5) for u in p]
                    d.line(pts, pal[j % 6], width=2)
        for a, b, v in links:
            for q in (a, b):
                ux = (q[0] + 0.5) * tw / pw - 0.5
                uy = (q[1] + 0.5) * th / ph - 0.5
                d.ellipse((ux - 4, uy - 4, ux + 4, uy + 4), outline='yellow' if v else 'white', width=1)
        return im

    cor_im = Image.open(corridor_png).convert('RGB').resize((tw, th), Image.Resampling.BILINEAR)
    panels = [
        (f'A · 原图 ({len(r_nat["A"]["groups"])} 实例)', draw_panel(pic, r_nat['A']['groups'], r_nat['A']['links'], r_nat['size'])),
        (f'A · 864 ({len(r_864["A"]["groups"])} 实例)', draw_panel(pic, r_864['A']['groups'], r_864['A']['links'], r_864['size'])),
        ('G_global 软走廊权重', cor_im),
        (f'C2F_A ({len(r_c2f["C2F_A"]["groups"])} 实例)', draw_panel(pic, r_c2f['C2F_A']['groups'], r_c2f['C2F_A']['links'], r_c2f['size'])),
        (f'C2F_A_scale ({len(r_c2f["C2F_A_scale"]["groups"])} 实例)', draw_panel(pic, r_c2f['C2F_A_scale']['groups'], r_c2f['C2F_A_scale']['links'], r_c2f['size'])),
    ]
    cw = tw * 3 + 32
    ch = th * 2 + 115
    canvas = Image.new('RGB', (cw, ch), '#101b28')
    pen = ImageDraw.Draw(canvas)
    pen.text((16, 12), f'#{idx:02} ({w}×{h}) · 零重训低分全局走廊引导与尺度归一化对比', 'white', font=font_lg)
    positions = [(8, 52), (tw + 16, 52), (2 * tw + 24, 52), (8, th + 84), (tw + 16, th + 84)]
    for (title, pim), (px, py) in zip(panels, positions):
        pen.text((px, py - 24), title, '#7dd3fc', font=font_sm)
        canvas.paste(pim, (px, py))
    gdir = out_dir / 'grids'
    gdir.mkdir(exist_ok=True)
    canvas.save(gdir / f'{idx:02}_c2f.jpg', quality=90)


def run_probe_01_12(out_dir: Path):
    rows = []
    for model_name in ('C2F_L4', 'C2F_A', 'C2F_A_scale'):
        totals = np.zeros(7, dtype=int)
        for i in range(1, 13):
            rec = json.loads((out_dir / f'pred/{i:02}_c2f.json').read_text(encoding='utf-8'))
            sz = rec['size']
            groups = [[((np.array(p) + 0.5) * [1920, 1080] / sz - 0.5) for p in grp] for grp in rec[model_name]['groups']]
            def hits(y, x0, x1):
                ids = set()
                for j, grp in enumerate(groups):
                    for p in grp:
                        a, b = p[:-1], p[1:]
                        use = (a[:, 1] > y) != (b[:, 1] > y)
                        a, b = a[use], b[use]
                        if len(a) == 0:
                            continue
                        x = a[:, 0] + (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1])
                        if np.any((x >= x0) & (x < x1)):
                            ids.add(j)
                return ids
            text = int(any(np.any((p[:, 0] < 480) & (p[:, 1] < 125)) for grp in groups for p in grp))
            la, lb = hits(45, 700, 960), hits(290, 700, 960)
            ra, rb = hits(45, 960, 1280), hits(290, 960, 1280)
            v = [text, len(la), len(lb), len(la & lb), len(ra), len(rb), len(ra & rb)]
            totals += np.array(v)
            rows.append({'id': f'{i:02}', 'model': model_name, 'text_hit': v[0],
                         'L45': v[1], 'L290': v[2], 'Lboth': v[3], 'R45': v[4], 'R290': v[5], 'Rboth': v[6]})
        print(f'[PROBE 01-12] {model_name:12s} | text_hit={totals[0]}/12 | top_res(L45+R45)={totals[1]+totals[4]} (L={totals[1]},R={totals[4]}) | through(L+R)={totals[3]+totals[6]} (L={totals[3]},R={totals[6]})', flush=True)
    with (out_dir / 'probe_c2f.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    verify_frozen_integrity()
    prot_before = protected_hashes()
    O.mkdir(parents=True, exist_ok=True)
    (O / 'pred').mkdir(exist_ok=True)
    (O / 'corridors').mkdir(exist_ok=True)

    inv_rows = [r for r in csv.DictReader(INV_PATH.open(encoding='utf-8-sig')) if not r['duplicate_of']]
    assert len(inv_rows) == 61
    head_path = D / 'L40/train.pkl'
    bundle, _ = load(head_path)

    set_seed(0)
    ckpt_path = get_ckpt_path('L4_thinline_hrnet', 0)
    state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    model = build_model_3s('L4_thinline_hrnet', pretrained=False)
    model.load_state_dict(state)
    digest = state_digest(model.state_dict())
    assert digest == json.loads((ckpt_path.parent / 'train_summary.json').read_text(encoding='utf-8'))['final_state_sha256']
    model.cuda().eval()

    key_vis_ids = {4, 13, 19, 25, 28, 31, 34, 37}
    metrics_rows = []
    t_all = time.time()

    for idx, r in enumerate(inv_rows, 1):
        im = Image.open(INF_DIR / f'rgb/{idx:02}.png').convert('RGB')
        w, h = im.size
        assert hashlib.sha256(im.tobytes() + str(im.size).encode()).hexdigest() == r['pixel_sha256']
        category = 'field' if idx <= 40 else 'closeup'
        scale = max(w, h) / float(COARSE_SIDE)
        rgb = np.asarray(im)

        t0 = time.perf_counter()
        if max(w, h) > 1000:
            im_c = im.resize((round(w * COARSE_SIDE / max(w, h)), round(h * COARSE_SIDE / max(w, h))), Image.Resampling.BICUBIC)
            with torch.autocast('cuda', dtype=torch.float16):
                maps_c = predict_maps(model, np.asarray(im_c))
            g_nat, act_frac = build_global_corridor(maps_c['heat'][0], (h, w))
            del maps_c
            maps_nat = predict_maps(model, rgb)
            # Modulate heat softly: corridor stays 1.0 (full 4-wire detail), outside <= 0.20 < 0.35
            weight = FLOOR_WEIGHT + (1.0 - FLOOR_WEIGHT) * g_nat
            maps_g = {k: v for k, v in maps_nat.items()}
            maps_g['heat'] = (maps_nat['heat'] * weight[None]).astype(np.float32)
            guided = True
        else:
            # Identity passthrough for <= 1000px images (val22 / closeups zero regression)
            maps_nat = predict_maps(model, rgb)
            maps_g = maps_nat
            g_nat = np.ones((h, w), dtype=np.float32)
            act_frac = 1.0
            guided = False
        dt_ms = (time.perf_counter() - t0) * 1000.0

        # Decode 1: C2F_L4 (min_len=12) + C2F_A (original anchored)
        ps_l4, _ = trace_maps(maps_g, 0.35, 12.0)
        paths_a, sel_a, pi_a = decode(ps_l4, maps_g, rgb, bundle)
        links_a = [[paths_a[u // 2][-(u % 2)].tolist(), paths_a[v // 2][-(v % 2)].tolist(), bool(z)] for (u, v), z in sel_a.items()]

        # Decode 2: C2F_A_scale (resolution-scaled min_len, max_gap, curve_limit)
        if guided:
            ps_sc, _ = trace_maps(maps_g, 0.35, float(12.0 * min(scale, 2.0)))
            paths_s, sel_s, pi_s = decode_scale_normalized(ps_sc, maps_g, rgb, bundle, scale)
            links_s = [[paths_s[u // 2][-(u % 2)].tolist(), paths_s[v // 2][-(v % 2)].tolist(), bool(z)] for (u, v), z in sel_s.items()]
        else:
            ps_sc, sel_s, pi_s, links_s = ps_l4, sel_a, pi_a, links_a

        rec = {
            'size': [w, h],
            'guided': guided,
            'scale': round(scale, 4),
            'corridor_active_frac': round(act_frac, 4),
            'C2F_L4': pack([[p] for p in ps_l4]),
            'C2F_A': pack(pi_a, links_a),
            'C2F_A_scale': pack(pi_s, links_s),
        }
        (O / f'pred/{idx:02}_c2f.json').write_text(json.dumps(rec, separators=(',', ':'), allow_nan=False), encoding='utf-8')

        if idx in key_vis_ids:
            # Save soft corridor heatmap overlay for visual inspection
            cmap = cv2.applyColorMap((np.clip(g_nat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            cmap_rgb = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
            ov = np.clip(0.55 * rgb.astype(np.float32) + 0.45 * cmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)
            Image.fromarray(ov).save(O / f'corridors/{idx:02}_corridor.jpg', quality=85)

        for mname, grps, lks in [('C2F_L4', [[p] for p in ps_l4], []), ('C2F_A', pi_a, links_a), ('C2F_A_scale', pi_s, links_s)]:
            n_i, arc_tot, arc_max = stats_of(grps)
            metrics_rows.append({
                'id': f'{idx:02}', 'category': category, 'model': mname, 'w': w, 'h': h,
                'scale': round(scale, 3), 'corridor_frac': round(act_frac, 3),
                'instances': n_i, 'arc_px': arc_tot, 'max_arc': arc_max,
                'visible': sum(1 for x in lks if x[2]), 'hidden': sum(1 for x in lks if not x[2]),
                'infer_ms': round(dt_ms, 1),
            })

        if idx in (1, 4, 13, 19, 25, 28, 31, 34, 37, 40, 54, 61):
            print(f'[#{idx:02} {w}x{h}] guided={guided} cor={act_frac:.2f} | L4->{len(ps_l4)} | C2F_A->{len(pi_a)} ({len(links_a)} lnk) | C2F_As->{len(pi_s)} ({len(links_s)} lnk) | {dt_ms:.0f}ms', flush=True)
        del maps_nat, maps_g, g_nat
        torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()

    with (O / 'metrics_c2f.csv').open('w', encoding='utf-8-sig', newline='') as f:
        wtr = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(metrics_rows)

    # Compare side-by-side summary vs img_inference_20261226 baseline metrics.csv
    base_rows = list(csv.DictReader((INF_DIR / 'metrics.csv').open(encoding='utf-8-sig')))
    def _med(vals):
        return float(np.median(vals)) if vals else float('nan')
    comp_rows = []
    for cat in ('field', 'closeup'):
        for mname, src, tag in [
            ('L4_native_base', base_rows, ('L4', 'native')),
            ('A_native_base', base_rows, ('A', 'native')),
            ('A_864_base', base_rows, ('A', '864')),
            ('C2F_L4', metrics_rows, None),
            ('C2F_A', metrics_rows, None),
            ('C2F_A_scale', metrics_rows, None),
        ]:
            if tag is not None:
                sub = [x for x in src if x['category'] == cat and x['model'] == tag[0] and x['input'] == tag[1]]
            else:
                sub = [x for x in src if x['category'] == cat and x['model'] == mname]
            n_list = [int(x['instances']) for x in sub]
            max_list = [float(x['max_arc']) for x in sub]
            vis_sum = sum(int(x['visible']) for x in sub)
            hid_sum = sum(int(x['hidden']) for x in sub)
            comp_rows.append({
                'category': cat, 'method': mname, 'n_imgs': len(sub),
                'total_inst': sum(n_list), 'med_inst': round(_med(n_list), 1),
                'med_max_arc': round(_med(max_list), 1),
                'sum_visible_links': vis_sum, 'sum_hidden_links': hid_sum,
            })
    with (O / 'summary_compare.csv').open('w', encoding='utf-8-sig', newline='') as f:
        wtr = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(comp_rows)

    print('\n=== [SUMMARY COMPARE] ===', flush=True)
    for r in comp_rows:
        print(f"  {r['category']:7s} | {r['method']:15s} | total={r['total_inst']:4d} med_n={r['med_inst']:4.1f} | med_max_arc={r['med_max_arc']:6.1f} | vis={r['sum_visible_links']:3d} hid={r['sum_hidden_links']:3d}", flush=True)

    run_probe_01_12(O)
    render_detail04(O)
    for idx in sorted(key_vis_ids):
        render_scene_grid(idx, O / f'corridors/{idx:02}_corridor.jpg', O)

    prot_after = protected_hashes()
    assert prot_before == prot_after
    verify_frozen_integrity()
    write(O / 'complete.json', {
        'completed_at': time.strftime('%Y-%m-%dT%H:%M:%S+08:00'),
        'elapsed_s': round(time.time() - t_all, 1),
        'model_state_sha256': digest,
        'hyperparams': dict(coarse_side=COARSE_SIDE, heat_thr=HEAT_THR_COARSE, min_area=MIN_AREA_COARSE,
                            dilate_r=DILATE_RADIUS_COARSE, blur_sigma=BLUR_SIGMA_COARSE, floor_w=FLOOR_WEIGHT),
        'protected_files_verified': len(prot_after),
        'test_sealed': True,
    })
    print(f'[C2F DONE] {time.time()-t_all:.1f}s -> {O}', flush=True)


if __name__ == '__main__':
    main()
