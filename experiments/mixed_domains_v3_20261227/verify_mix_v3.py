"""Render 4-column monotonic lambda_ohem_tt empty-image visual + run full integrity verification
for mixed_domains_v3_20261227.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
MDV2_DIR = EX / 'mixed_domains_v2_20261226'
P = EX / 'p0_transfer_20261226'
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
TT_CACHE_RO = P / 'ttcache'
TT_MANIFEST_RO = P / 'ttmanifest.json'
VIS_DIR = OUT / 'visuals'

sys.path[:0] = [
    str(OUT),
    str(MDV2_DIR),
    str(P),
    str(SRC),
    str(TOOLS),
]

from b0_freeze import read, set_seed, state_digest
from light_hr_frontend_run import ThinLineHRNetDetector
from local_graph import length, trace_maps
from local_model import predict_maps
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes

FONT_PATH = Path(r'C:\Windows\Fonts\msyh.ttc')
RED_FP = (255, 45, 45)
PANEL_W = 430
PAD = 10
TITLE_H = 54
ROW_LABEL_H = 30
BG_COLOR = (16, 26, 38)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def get_font(sz: int):
    return ImageFont.truetype(str(FONT_PATH), size=sz)


def draw_badge(img: Image.Image, text: str, ok: bool = False):
    font = get_font(14)
    ov = Image.new('RGBA', img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.rounded_rectangle([6, 6, 6 + tw + 14, 6 + th + 10], radius=5, fill=(8, 14, 22, 210))
    col = (150, 255, 175, 255) if ok else (255, 225, 225, 255)
    d.text((13, 10), text, font=font, fill=col)
    return Image.alpha_composite(img.convert('RGBA'), ov).convert('RGB')


def render_empty_curve():
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    tt_df = pd.read_csv(MDV2_DIR / 'D1_long_anchor/seed0/tt_val.csv')
    empty_keys = tt_df[tt_df.has_cable == 0]['key'].tolist()
    assert len(empty_keys) == 2

    specs = [
        ('D1_long_anchor\n（无空图约束）', MDV2_DIR / 'D1_long_anchor/seed0/final.pt', MDV2_DIR / 'D1_long_anchor/seed0/train_summary.json'),
        ('D4_no_ohem\n（空图无Dice, λ=0）', OUT / 'D4_tt_empty_no_ohem/seed0/final.pt', OUT / 'D4_tt_empty_no_ohem/seed0/train_summary.json'),
        ('D4b_ohem001\n（空图无Dice, λ=0.01）', OUT / 'D4b_tt_empty_ohem001/seed0/final.pt', OUT / 'D4b_tt_empty_ohem001/seed0/train_summary.json'),
        ('D3_tt_empty\n（空图无Dice, λ=0.03）', MDV2_DIR / 'D3_tt_empty/seed0/final.pt', MDV2_DIR / 'D3_tt_empty/seed0/train_summary.json'),
    ]
    panels = {k: [] for k in empty_keys}
    for label, ckpt, meta_p in specs:
        meta = read(meta_p)
        set_seed(0)
        m = ThinLineHRNetDetector(pretrained=False)
        sd = torch.load(ckpt, map_location='cpu', weights_only=True)
        assert state_digest(sd) == meta['final_state_sha256']
        m.load_state_dict(sd)
        m.cuda().eval()
        for k in empty_keys:
            a = np.load(TT_CACHE_RO / f'{k}.npy')
            rgb = np.ascontiguousarray(a[:, :, :3])
            maps = predict_maps(m, rgb)
            ps, _ = trace_maps(maps, 0.35, 12.0)
            arc = sum(length(p) for p in ps)
            im = Image.fromarray(rgb.copy())
            dr = ImageDraw.Draw(im)
            for p in ps:
                if len(p) >= 2:
                    dr.line([(float(x), float(y)) for x, y in p], fill=RED_FP, width=4, joint='curve')
            ow, oh = im.size
            im = im.resize((PANEL_W, int(round(oh * PANEL_W / ow))), Image.Resampling.LANCZOS)
            im = draw_badge(im, f'假路径 {len(ps)} 条 / {arc:.1f} px', ok=(len(ps) <= 2))
            panels[k].append(im)
        del m
        torch.cuda.empty_cache()

    ft, fh, fr = get_font(20), get_font(14), get_font(15)
    ncols = len(specs)
    tw = PAD + ncols * (PANEL_W + PAD)
    rh = panels[empty_keys[0]][0].height
    th = TITLE_H + 44 + len(empty_keys) * (ROW_LABEL_H + rh + PAD)
    canvas = Image.new('RGB', (tw, th), BG_COLOR)
    dr = ImageDraw.Draw(canvas)
    dr.text((PAD + 4, 14), 'TTPLA 空图误检随 λ_ohem_tt 单调变化（val109 全部 2 张空图 · Seed 0 · 亮红为假路径）', font=ft, fill=(235, 245, 255))
    y = TITLE_H
    for ci, (label, _, _) in enumerate(specs):
        dr.text((PAD + ci * (PANEL_W + PAD) + 4, y), label, font=fh, fill=(105, 224, 219))
    y += 44
    for k in empty_keys:
        dr.text((PAD + 4, y + 4), f'TTPLA val109 空图 · {k}', font=fr, fill=(215, 228, 242))
        y += ROW_LABEL_H
        for ci, im in enumerate(panels[k]):
            canvas.paste(im, (PAD + ci * (PANEL_W + PAD), y))
        y += rh + PAD
    out_p = VIS_DIR / 'showcase_d4_ttpla_empty.png'
    canvas.save(out_p, optimize=True)
    print(f'saved {out_p.name}: {canvas.size}', flush=True)


def verify_all():
    verify_frozen_integrity()
    prot_count = len(protected_hashes())

    # TTPLA disjoint check
    tt = read(TT_MANIFEST_RO)
    assert [len(tt[s]) for s in ('train', 'val', 'test')] == [905, 109, 220]
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        assert not ({r['sha'] for r in tt[a]} & {r['sha'] for r in tt[b]})

    # Verify new training runs (D4, D4b Seed 0)
    run_checks = []
    curve_rows = []
    for label, arm, lam, base_dir in (
        ('D1_long_anchor', 'D1_long_anchor', None, MDV2_DIR),
        ('D4_tt_empty_no_ohem', 'D4_tt_empty_no_ohem', 0.0, OUT),
        ('D4b_tt_empty_ohem001', 'D4b_tt_empty_ohem001', 0.01, OUT),
        ('D3_tt_empty', 'D3_tt_empty', 0.03, MDV2_DIR),
    ):
        adir = base_dir / arm / 'seed0'
        meta = read(adir / 'train_summary.json')
        logs = [json.loads(line) for line in (adir / 'train_log.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(logs) == 724 and [r['step'] for r in logs] == list(range(1, 725)) and not any(r['skip'] for r in logs)
        assert meta['skips'] == 0 and meta['protected_hashes_unchanged'] is True and meta['test_sealed_disjoint'] is True
        assert sha256_file(adir / 'final.pt') == meta['final_weight_sha256']
        if base_dir == OUT:
            run_checks.append({'arm': arm, 'seed': 0, 'steps': 724, 'skips': 0, 'weight_sha256': meta['final_weight_sha256']})
        ev = read(adir / 'eval_summary.json')
        t = read(adir / 'tt_val.json')
        mon = ev['monitor']
        ea = ev['ext_val11']['adaptive']
        ar = {(r['cal'], r['mode'], r['reg']): r for r in ev['assoc']}
        curve_rows.append({
            'arm': label, 'lam_ohem_tt': 'no_empty' if lam is None else lam,
            'val_f1_4': mon['f1_4'], 'val_short4': mon['short_recall4'], 'val_complete': mon['complete'],
            'snow14_px': mon['empty']['snow_14_2_1'][1],
            'snow15_paths': mon['empty']['snow_15_2_1'][0], 'snow15_px': mon['empty']['snow_15_2_1'][1],
            'val_ada_inf1': ar[('refit', 'adaptive', 'val')]['instance_f1'],
            'val_ada_cwsr': ar[('refit', 'adaptive', 'val')]['cwsr'],
            'sp_ada_ef1': ar[('refit', 'adaptive', 'M4A-Spacer')]['edge_f1'],
            'sp_ada_cwsr': ar[('refit', 'adaptive', 'M4A-Spacer')]['cwsr'],
            'gl_ada_ef1': ar[('refit', 'adaptive', 'M4A-Glare')]['edge_f1'],
            'gl_ada_cwsr': ar[('refit', 'adaptive', 'M4A-Glare')]['cwsr'],
            'ext_ada_ptf1_eq4': ea['pt_f1_eq4'], 'ext_ada_inf1_eq4': ea['inst_f1_eq4'], 'ext_ada_cwsr_eq': ea['cwsr_eq'],
            'osd_text_hit_12': ev['osd_01_12']['text_hit_12'],
            'ttv_skel_f1_4': round(t['skel_f1_4'], 4), 'ttv_bright': round(t['bright'], 4), 'ttv_dark': round(t['dark'], 4),
            'ttv_iou': round(t['IoU'], 4), 'ttv_segm_ap': round(t['segmAP'], 4), 'ttv_bbox_ap': round(t['bboxAP'], 4),
            'ttv_empty_paths': int(t['empty_fp_paths']), 'ttv_empty_px': round(t['empty_fp_arc_864'], 2),
        })
    pd.DataFrame(curve_rows).to_csv(OUT / 'phase2a_seed0_ohem_curve.csv', index=False, encoding='utf-8-sig')

    # Write checksums & complete.json
    track_files = sorted(
        p for p in OUT.rglob('*')
        if p.is_file() and p.suffix in ('.py', '.md', '.csv', '.json', '.jsonl', '.png') and p.name not in ('checksums.json', 'complete.json')
    )
    checksums = {str(p.relative_to(ROOT)).replace('\\', '/'): sha256_file(p) for p in track_files}
    (OUT / 'checksums.json').write_text(json.dumps(checksums, indent=2, ensure_ascii=False), encoding='utf-8')
    complete = {
        'commit': 'a6ac76d',
        'date': '2026-12-27',
        'part1a_oof_models': 6,
        'part1b_ttpla_assoc_demo': 'val109_only',
        'part2a_new_runs': len(run_checks),
        'part2a_total_steps': 724 * len(run_checks),
        'part2a_total_skips': 0,
        'part2b_gate_branch': 'B_stop_loss_strict',
        'recommended_locked_pair': 'D1_long_anchor (3-seed) + anchored/adaptive/oof_risk',
        'strong_pareto_candidate': 'D4b_tt_empty_ohem001 (Seed 0, 9/11 checks passed)',
        'ttpla_test220_touched_in_v3': False,
        'private_test14': 'sealed',
        'protected_files_verified': prot_count,
        'frozen_sources_verified': True,
        'ttpla_disjoint': True,
        'checksums_count': len(checksums),
        'checksums_sha256': sha256_file(OUT / 'checksums.json'),
    }
    (OUT / 'complete.json').write_text(json.dumps(complete, indent=2, ensure_ascii=False), encoding='utf-8')
    print('VERIFICATION COMPLETE:', json.dumps(complete, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    render_empty_curve()
    verify_all()
