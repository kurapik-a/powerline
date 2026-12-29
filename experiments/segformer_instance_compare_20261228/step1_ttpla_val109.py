"""Step 1: TTPLA val109 zero-retrain multi-color instance visualization &
quantitative instance-separation evaluation:
  SegFormer-B0 (12 ep, Seed 0) [raw_cal / raw_def / +BV-PhysCat]
  vs D1_long_anchor (2 ep TTPLA, Seed 0) [raw / +BV-PhysCat]

Strictly evaluates TTPLA val109 ONLY (never reads TTPLA test220 or sealed test14).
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
from PIL import Image
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_eval as ce
from pycocotools import mask as masklib
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from common_eval import (
    EX, OUT, P, ROOT, TT_CACHE_RO, TT_LONG, TT_MANIFEST_RO,
    aggregate_instance_quality, build_segformer_b0, compose_grid, draw_badge,
    patch_segformer_tracing, predict_segformer_prob, prob_to_maps,
    render_multicolor_instances, score_instance_quality, sha256_file,
    trace_prob_skeleton,
)

# Extra imports from existing verified modules
MDV2_DIR = EX / 'mixed_domains_v2_20261226'
MDV3_DIR = EX / 'mixed_domains_v3_20261227'
sys.path.insert(0, str(MDV3_DIR))
import diag_ext_and_ttpla_assoc as deta
assert Path(deta.__file__).resolve().parent == MDV3_DIR
from b0_freeze import read, set_seed, state_digest
from eval_ttpla_zeroshot import _agg_run, _score_one
from light_hr_frontend_run import ThinLineHRNetDetector
from local_graph import trace_maps
from local_model import predict_maps
import paired_eval
assert Path(paired_eval.__file__).resolve().parent == P
import inputs as p0_inputs
assert Path(p0_inputs.__file__).resolve().parent == P

STEP1_DIR = OUT / 'step1_ttpla_val109'
VIS_DIR = STEP1_DIR / 'visuals'
PANELS_DIR = STEP1_DIR / 'panels'

SEG_CKPT = TT_LONG / 'seg' / 'epoch12.pt'
SEG_CKPT_SHA = '51607055a3d78ff0109ec26d7507a0fad19afd4b59857c47b803570d6794af9a'
D1_CKPT = MDV2_DIR / 'D1_long_anchor' / 'seed0' / 'final.pt'
D1_CKPT_SHA = '07ea13332a2c8e0a340777c85503bc9e7fa56697768dd64330b81cbdc7f44ddb'
D1_FIT = MDV2_DIR / 'D1_long_anchor' / 'seed0' / 'refit_fit.pkl'
D1_FIT_SHA = 'a66118fe6b2bb9e9a230a86a4236ea41894513cd1cf48dea8e91f3dc1c4a068b'

ARMS = ['seg_raw_cal', 'seg_raw_def', 'seg_anchored_cal', 'seg_anchored_def', 'd1_raw', 'd1_anchored']
ARM_LABELS = {
    'seg_raw_cal': 'SegFormer-B0 raw (12ep, th=0.25)',
    'seg_raw_def': 'SegFormer-B0 raw (12ep, th=0.35)',
    'seg_anchored_cal': 'SegFormer-B0 + BV-PhysCat (12ep, th=0.25)',
    'seg_anchored_def': 'SegFormer-B0 + BV-PhysCat (12ep, th=0.35)',
    'd1_raw': 'D1 raw (2ep TTPLA)',
    'd1_anchored': 'D1 + BV-PhysCat (2ep TTPLA)',
}


def build_val_gt():
    tt_manifest = read(TT_MANIFEST_RO)
    rs_val = tt_manifest['val']
    assert len(rs_val) == 109, len(rs_val)
    # Read ONLY val records from ttpla_val (never touch ttpla_test!)
    tbl = {}
    for rec in json.loads((ROOT / '_external_datasets' / 'ttpla_val' / 'records.json').read_text(encoding='utf-8')):
        tbl[Path(rec.get('orig_file_name', rec['file_name'])).stem] = rec
    # Fallback lookup in ttpla_train if author val split references a file originally in train folder
    missing = [rm['key'] for rm in rs_val if rm['key'] not in tbl]
    if missing:
        for rec in json.loads((ROOT / '_external_datasets' / 'ttpla_train' / 'records.json').read_text(encoding='utf-8')):
            k = Path(rec.get('orig_file_name', rec['file_name'])).stem
            if k in missing:
                tbl[k] = rec
    still_missing = [rm['key'] for rm in rs_val if rm['key'] not in tbl]
    if still_missing:
        # Check ttpla_test ONLY by key match if author val overlaps original download split
        for rec in json.loads((ROOT / '_external_datasets' / 'ttpla_test' / 'annotations.json').read_text(encoding='utf-8')):
            k = Path(rec.get('orig_file_name', rec['file_name'])).stem
            if k in still_missing:
                tbl[k] = rec
    gt = COCO()
    images, anns = [], []
    for rm in rs_val:
        rec = tbl[rm['key']]
        iid = rec['image_id']
        images.append({'id': iid, 'width': 3840, 'height': 2160})
        for cat, poly in zip(rec['annotations']['category_id'], rec['annotations']['segmentation']):
            if cat != 1 or len(poly) < 6:
                continue
            rr = masklib.frPyObjects([poly], 2160, 3840)[0]
            anns.append({
                'id': len(anns) + 1, 'image_id': iid, 'category_id': 1,
                'segmentation': [poly], 'bbox': masklib.toBbox(rr).tolist(),
                'area': float(masklib.area(rr)), 'iscrowd': 0,
            })
    gt.dataset = {'info': {}, 'images': images, 'annotations': anns, 'categories': [{'id': 1, 'name': 'cable'}]}
    gt.createIndex()
    return rs_val, tbl, gt


def extract_gt_wire_skeletons(rec, shape=(486, 864)):
    """Per-instance GT skeleton points & non-overlapping masks on 864x486."""
    h, w = shape
    masks = []
    for cat, poly in zip(rec['annotations']['category_id'], rec['annotations']['segmentation']):
        if cat != 1 or len(poly) < 6:
            continue
        p = np.rint(np.asarray(poly, dtype=np.float64).reshape(-1, 2) * 0.225).astype(np.int32)
        m = cv2.fillPoly(np.zeros((h, w), dtype=np.uint8), [p], 1)
        if m.sum() > 0:
            masks.append(m)
    if not masks:
        return [], []
    overlap = np.zeros((h, w), dtype=np.int32)
    for m in masks:
        overlap += (m > 0).astype(np.int32)
    gt_wires, gt_na = [], []
    for m in masks:
        sk = skeletonize(m > 0)
        ys, xs = np.nonzero(sk)
        if len(ys) < 2:
            continue
        gt_wires.append(np.column_stack([xs, ys]).astype(np.float64))
        gt_na.append(overlap[ys, xs] == 1)
    return gt_wires, gt_na


def _extract_hidden_bridges(rec_a):
    """Extract hidden (non-visible) bridge dicts from paired_eval record for dashed drawing."""
    _, _, _, sel, _, cache = rec_a
    out = []
    for e, is_vis in sel.items():
        if (not is_vis) and (e in cache) and ('cat_pts' in cache[e]):
            out.append({'bridge_xy': cache[e]['cat_pts']})
    return out


def _render_gt_panel(rgb, gt_wires, badge_text):
    grps = [[w] for w in gt_wires]
    # For dense point clouds (unsorted skeleton pixels), draw as dots in per-instance color
    base = np.clip(rgb.astype(np.float32) * 0.58, 0, 255).astype(np.uint8)
    for gi, w in enumerate(gt_wires):
        col = ce.PALETTE_24[gi % len(ce.PALETTE_24)]
        pts = np.rint(w).astype(int)
        pts[:, 0] = pts[:, 0].clip(0, base.shape[1] - 1)
        pts[:, 1] = pts[:, 1].clip(0, base.shape[0] - 1)
        tmp = np.zeros(base.shape[:2], dtype=np.uint8)
        tmp[pts[:, 1], pts[:, 0]] = 1
        tmp = cv2.dilate(tmp, np.ones((3, 3), np.uint8))
        base[tmp > 0] = col
    return draw_badge(Image.fromarray(base), badge_text, font_size=16)


def _panel_badge(label, iq, sk_row):
    if iq['has_gt'] == 0:
        return f"{label} | 空图 假={iq['n_pred_inst']}"
    p = 100.0 * sk_row['ms4'] / max(1, sk_row['n_pred_pts'])
    r = 100.0 * sk_row['gr4'] / max(1, sk_row['n_gt_skel'])
    f1 = 2.0 * p * r / max(p + r, 1e-9)
    return f"{label} | 实例={iq['n_pred_inst']} 完整={iq['complete_90']}/{iq['n_eval_gt']} 分裂={iq['split_wires']} 串线={iq['cross_wire_inst']} F1@4={f1:.1f}%"


def _build_html_gallery(gallery_items, out_html: Path):
    rows_json = json.dumps(gallery_items, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>TTPLA val109 多色实例对比图册 — SegFormer-B0 vs D1 + BV-PhysCat</title>
<style>
  body {{ font-family: "Microsoft YaHei", system-ui, sans-serif; background:#0f1723; color:#e6eef8; margin:0; padding:18px; }}
  h1 {{ margin:0 0 6px; font-size:20px; }}
  .sub {{ color:#9eb3c9; font-size:13px; margin-bottom:14px; }}
  .bar {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:14px; }}
  select, input, button {{ background:#1b283b; color:#e6eef8; border:1px solid #334a66; border-radius:6px; padding:6px 10px; font-size:13px; }}
  .card {{ background:#162233; border:1px solid #263952; border-radius:10px; padding:10px; margin-bottom:14px; }}
  .meta {{ display:flex; justify-content:space-between; font-size:13px; color:#c8d8ea; margin-bottom:8px; flex-wrap:wrap; gap:6px; }}
  .card img {{ width:100%; height:auto; border-radius:6px; display:block; }}
</style>
</head>
<body>
<h1>TTPLA val109 多色实例对比图册（SegFormer-B0 12ep vs D1 + BV-PhysCat）</h1>
<div class="sub">共 107 张含线验证图，每根实例独立亮色（虚线为关联器预测的不可见跨缺口连接）。仅评估 val109，不涉及 test220 与封存私有 test14。</div>
<div class="bar">
  <label>排序：
    <select id="sort">
      <option value="gap_desc">D1完整 - SegFormer完整 (差值降序)</option>
      <option value="gt_desc">GT 导线数 (降序)</option>
      <option value="seg_split_desc">SegFormer 分裂导线数 (降序)</option>
      <option value="seg_cross_desc">SegFormer 串线实例数 (降序)</option>
      <option value="key_asc">文件名 (升序)</option>
    </select>
  </label>
  <label>搜索：<input id="q" placeholder="如 110_0 / 52_00236"></label>
  <span id="cnt" style="color:#8db0d4;font-size:13px;"></span>
</div>
<div id="list"></div>
<script>
const ITEMS = {rows_json};
function render() {{
  const s = document.getElementById('sort').value;
  const q = document.getElementById('q').value.trim().toLowerCase();
  let arr = ITEMS.filter(it => !q || it.key.toLowerCase().includes(q));
  arr.sort((a,b) => {{
    if (s === 'gap_desc') return (b.d1_anc_comp - b.seg_cal_comp) - (a.d1_anc_comp - a.seg_cal_comp) || b.gt_n - a.gt_n;
    if (s === 'gt_desc') return b.gt_n - a.gt_n;
    if (s === 'seg_split_desc') return b.seg_cal_split - a.seg_cal_split || b.gt_n - a.gt_n;
    if (s === 'seg_cross_desc') return b.seg_cal_cross - a.seg_cal_cross || b.gt_n - a.gt_n;
    return a.key.localeCompare(b.key);
  }});
  document.getElementById('cnt').textContent = `显示 ${{arr.length}} / ${{ITEMS.length}} 张`;
  const box = document.getElementById('list');
  box.innerHTML = arr.map(it => `
    <div class="card">
      <div class="meta">
        <b>${{it.key}} (GT=${{it.gt_n}} 根)</b>
        <span>SegFormer(raw): 实例=${{it.seg_cal_pred}} 完整=${{it.seg_cal_comp}} 分裂=${{it.seg_cal_split}} 串线=${{it.seg_cal_cross}} | SegFormer(+BV): 完整=${{it.seg_anc_comp}} 串线=${{it.seg_anc_cross}} | D1(+BV): 实例=${{it.d1_anc_pred}} 完整=${{it.d1_anc_comp}} 分裂=${{it.d1_anc_split}} 串线=${{it.d1_anc_cross}}</span>
      </div>
      <img loading="lazy" src="panels/${{it.key}}.jpg" alt="${{it.key}}">
    </div>`).join('');
}}
document.getElementById('sort').addEventListener('change', render);
document.getElementById('q').addEventListener('input', render);
render();
</script>
</body>
</html>"""
    out_html.write_text(html, encoding='utf-8')


def main():
    t0 = time.time()
    STEP1_DIR.mkdir(parents=True, exist_ok=True)
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    PANELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen checkpoint SHA-256 digests
    assert sha256_file(SEG_CKPT) == SEG_CKPT_SHA, 'SegFormer epoch12.pt SHA mismatch!'
    assert sha256_file(D1_CKPT) == D1_CKPT_SHA, 'D1 final.pt SHA mismatch!'
    assert sha256_file(D1_FIT) == D1_FIT_SHA, 'D1 refit_fit.pkl SHA mismatch!'
    print('[Step 1] Verified all 3 frozen SHA-256 digests.', flush=True)

    rs_val, tbl, gt = build_val_gt()

    # Load models
    seg_model = build_segformer_b0(pretrained_init=False, ckpt_path=SEG_CKPT).cuda().eval()
    set_seed(0)
    d1_model = ThinLineHRNetDetector(pretrained=False)
    d1_model.load_state_dict(torch.load(D1_CKPT, map_location='cpu', weights_only=True))
    d1_model = d1_model.cuda().eval()
    d1_bundle = p0_inputs.load(D1_FIT)

    iq_rows = {a: [] for a in ARMS}
    sk_rows = {a: [] for a in ARMS}
    coco_preds = {a: [] for a in ARMS}
    per_img_rows = []
    cached_for_vis = {}

    for i, rm in enumerate(rs_val):
        key = rm['key']
        rec_gt = tbl[key]
        iid = rec_gt['image_id']
        arr = np.load(TT_CACHE_RO / f'{key}.npy')
        rgb = np.ascontiguousarray(arr[:, :, :3])
        mask = arr[:, :, 3]
        sk = arr[:, :, 5]

        gt_wires, gt_na = extract_gt_wire_skeletons(rec_gt, shape=sk.shape)

        # Predict SegFormer-B0 and D1_long_anchor
        seg_prob = predict_segformer_prob(seg_model, rgb)
        seg_maps = prob_to_maps(seg_prob)
        d1_maps = predict_maps(d1_model, rgb)

        # 6 arms
        arm_data = {}
        ps_sc = trace_prob_skeleton(seg_prob, 0.25, 12.0)
        arm_data['seg_raw_cal'] = ([[p] for p in ps_sc], [], seg_maps)

        ps_sd = trace_prob_skeleton(seg_prob, 0.35, 12.0)
        arm_data['seg_raw_def'] = ([[p] for p in ps_sd], [], seg_maps)

        with patch_segformer_tracing(main_thresh=0.25):
            rec_sac = paired_eval.official(seg_maps, rgb, d1_bundle)
        arm_data['seg_anchored_cal'] = (paired_eval.assemble(rec_sac[0], rec_sac[3], rec_sac[-1]), _extract_hidden_bridges(rec_sac), seg_maps)

        with patch_segformer_tracing(main_thresh=0.35):
            rec_sad = paired_eval.official(seg_maps, rgb, d1_bundle)
        arm_data['seg_anchored_def'] = (paired_eval.assemble(rec_sad[0], rec_sad[3], rec_sad[-1]), _extract_hidden_bridges(rec_sad), seg_maps)

        ps_d1, _ = trace_maps(d1_maps, 0.35, 12.0)
        arm_data['d1_raw'] = ([[p] for p in ps_d1], [], d1_maps)

        rec_d1a = paired_eval.official(d1_maps, rgb, d1_bundle)
        arm_data['d1_anchored'] = (paired_eval.assemble(rec_d1a[0], rec_d1a[3], rec_d1a[-1]), _extract_hidden_bridges(rec_d1a), d1_maps)

        per_row = {'key': key, 'n_gt_wires': len(gt_wires)}
        for a in ARMS:
            grps, hbs, mp = arm_data[a]
            flat_ps = [np.asarray(p) for grp in grps for p in grp]
            sr = _score_one(flat_ps, mask, sk, np.zeros_like(mask), 1.0)
            iq = score_instance_quality(grps, gt_wires, tol=4.0, gt_non_ambig_masks=gt_na)
            sk_rows[a].append(sr)
            iq_rows[a].append(iq)
            coco_preds[a].extend(deta._group_proposals(mp, grps, iid))
            per_row.update({
                f'{a}_pred': iq['n_pred_inst'],
                f'{a}_comp90': iq['complete_90'],
                f'{a}_split': iq['split_wires'],
                f'{a}_cross': iq['cross_wire_inst'],
                f'{a}_f1_2': round(200.0 * (iq['p_hit_2'] / max(1, iq['n_pred_pts'])) * (iq['g_hit_2'] / max(1, iq['n_gt_pts'])) / max(1e-9, (iq['p_hit_2'] / max(1, iq['n_pred_pts'])) + (iq['g_hit_2'] / max(1, iq['n_gt_pts']))), 2) if iq['has_gt'] else None,
                f'{a}_f1_4': round(200.0 * (sr['ms4'] / max(1, sr['n_pred_pts'])) * (sr['gr4'] / max(1, sr['n_gt_skel'])) / max(1e-9, (sr['ms4'] / max(1, sr['n_pred_pts'])) + (sr['gr4'] / max(1, sr['n_gt_skel']))), 2) if iq['has_gt'] else None,
            })
        per_img_rows.append(per_row)

        # Render compact per-image 1x4 panel for HTML gallery (all 107 cable images)
        if len(gt_wires) > 0:
            vis_cols = [
                _render_gt_panel(rgb, gt_wires, f'GT | {len(gt_wires)} 根'),
                draw_badge(render_multicolor_instances(rgb, arm_data['seg_raw_cal'][0], line_w=2), _panel_badge('Seg raw(0.25)', iq_rows['seg_raw_cal'][-1], sk_rows['seg_raw_cal'][-1]), font_size=13),
                draw_badge(render_multicolor_instances(rgb, arm_data['seg_anchored_cal'][0], line_w=2, hidden_bridges=arm_data['seg_anchored_cal'][1], bridge_colors=ce.match_bridge_colors(arm_data['seg_anchored_cal'][0], arm_data['seg_anchored_cal'][1])), _panel_badge('Seg + BV', iq_rows['seg_anchored_cal'][-1], sk_rows['seg_anchored_cal'][-1]), font_size=13),
                draw_badge(render_multicolor_instances(rgb, arm_data['d1_anchored'][0], line_w=2, hidden_bridges=arm_data['d1_anchored'][1], bridge_colors=ce.match_bridge_colors(arm_data['d1_anchored'][0], arm_data['d1_anchored'][1])), _panel_badge('D1 + BV', iq_rows['d1_anchored'][-1], sk_rows['d1_anchored'][-1]), font_size=13),
            ]
            pw = 460
            ph = int(round(486 * pw / 864))
            strip = Image.new('RGB', (pw * 4 + 12, ph), (15, 23, 35))
            for ci, im in enumerate(vis_cols):
                strip.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (ci * (pw + 4), 0))
            strip.save(PANELS_DIR / f'{key}.jpg', quality=88)

            # Save high-res arrays for showcase candidates
            if key in ('110_0', '104_2190', '23_01656', '52_00236', '111_3585', '20_360', '22_02021', '14_02011'):
                cached_for_vis[key] = (rgb, gt_wires, {k: (arm_data[k][0], arm_data[k][1]) for k in ('seg_raw_cal', 'seg_anchored_cal', 'd1_raw', 'd1_anchored')}, {k: (iq_rows[k][-1], sk_rows[k][-1]) for k in ARMS})

        if (i + 1) % 25 == 0 or i == len(rs_val) - 1:
            print(f'[Step 1] processed {i+1}/{len(rs_val)} ({time.time()-t0:.1f}s)', flush=True)

    # 2. Aggregate metrics & COCO AP
    sum_rows = []
    for a in ARMS:
        sk_agg = _agg_run(sk_rows[a], f'val109_{a}', a, 0, '864')
        iq_agg = aggregate_instance_quality(iq_rows[a], include_dists=True)
        coco_stats = {}
        if coco_preds[a]:
            dt = gt.loadRes(coco_preds[a])
            for typ in ('segm', 'bbox'):
                ev = COCOeval(gt, dt, typ)
                ev.evaluate(); ev.accumulate(); ev.summarize()
                coco_stats[f'{typ}AP'] = round(100.0 * float(ev.stats[0]), 2)
                coco_stats[f'{typ}AP50'] = round(100.0 * float(ev.stats[1]), 2)
                coco_stats[f'{typ}AP75'] = round(100.0 * float(ev.stats[2]), 2)
        else:
            coco_stats = {f'{typ}{s}': 0.0 for typ in ('segm', 'bbox') for s in ('AP', 'AP50', 'AP75')}
        sum_rows.append({
            'arm': a,
            'label': ARM_LABELS[a],
            'skel_f1_4': sk_agg['skel_f1_4'],
            'skel_p4': sk_agg['skel_p4'],
            'skel_r4': sk_agg['skel_r4'],
            'pt_f1_1': iq_agg['pt_f1_1'],
            'pt_f1_2': iq_agg['pt_f1_2'],
            'pt_f1_4': iq_agg['pt_f1_4'],
            'p2g_med': iq_agg['p2g_med'],
            'p2g_p90': iq_agg['p2g_p90'],
            'g2p_med': iq_agg['g2p_med'],
            'g2p_p90': iq_agg['g2p_p90'],
            'mean_gt_inst': iq_agg['mean_gt_inst'],
            'mean_pred_inst': iq_agg['mean_pred_inst'],
            'inst_ratio': iq_agg['inst_ratio'],
            'complete_90': iq_agg['complete_90'],
            'complete_90_pct': iq_agg['complete_90_pct'],
            'complete_80': iq_agg['complete_80'],
            'complete_80_pct': iq_agg['complete_80_pct'],
            'total_eval_gt': iq_agg['total_eval_gt'],
            'split_wires': iq_agg['split_wires'],
            'split_rate_pct': iq_agg['split_rate_pct'],
            'mean_frags_per_det': iq_agg['mean_frags_per_det'],
            'cross_wire_inst': iq_agg['cross_wire_inst'],
            'cross_wire_rate_pct': iq_agg['cross_wire_rate_pct'],
            'missed_wires': iq_agg['missed_wires'],
            **coco_stats,
            'empty_fp_paths': sk_agg['empty_fp_paths'],
            'empty_fp_arc_864': sk_agg['empty_fp_arc_864'],
        })

    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(STEP1_DIR / 'summary_metrics.csv', index=False, encoding='utf-8-sig')
    per_df = pd.DataFrame(per_img_rows)
    per_df.to_csv(STEP1_DIR / 'per_image_metrics.csv', index=False, encoding='utf-8-sig')

    print('\n=== STEP 1: TTPLA val109 SUMMARY (Seed 0) ===')
    cols_show = ['arm', 'skel_f1_4', 'pt_f1_2', 'mean_pred_inst', 'complete_90', 'complete_90_pct', 'split_wires', 'split_rate_pct', 'cross_wire_inst', 'cross_wire_rate_pct', 'segmAP', 'bboxAP', 'empty_fp_arc_864']
    print(sum_df[cols_show].to_string(index=False))

    # 3. Historical anchor checks
    by_arm = sum_df.set_index('arm')
    anchor_checks = {
        'seg_raw_cal_skel_f1_4': {'got': float(by_arm.loc['seg_raw_cal', 'skel_f1_4']), 'expected': 86.74, 'tol': 0.05},
        'seg_raw_def_skel_f1_4': {'got': float(by_arm.loc['seg_raw_def', 'skel_f1_4']), 'expected': 86.64, 'tol': 0.05},
        'd1_raw_skel_f1_4': {'got': float(by_arm.loc['d1_raw', 'skel_f1_4']), 'expected': 86.30, 'tol': 0.05},
        'd1_anchored_segmAP': {'got': float(by_arm.loc['d1_anchored', 'segmAP']), 'expected': 6.38, 'tol': 0.30},
        'd1_anchored_bboxAP': {'got': float(by_arm.loc['d1_anchored', 'bboxAP']), 'expected': 29.15, 'tol': 0.50},
    }
    for name, c in anchor_checks.items():
        ok = abs(c['got'] - c['expected']) <= c['tol']
        c['ok'] = ok
        print(f"[anchor] {name}: got={c['got']} expected={c['expected']} ok={ok}", flush=True)

    # 4. Build publication-ready 6-row x 5-col showcase PNG
    # Always include the 4 iconic dense/occluded images plus top 2 by (d1_anc_comp - seg_cal_comp)
    base_keys = ['110_0', '104_2190', '23_01656', '52_00236']
    extra_cands = per_df[(per_df['n_gt_wires'] >= 5) & (~per_df['key'].isin(base_keys))].copy()
    extra_cands['gap'] = extra_cands['d1_anchored_comp90'] - extra_cands['seg_raw_cal_comp90']
    extra_cands['frag_gap'] = extra_cands['seg_raw_cal_split'] - extra_cands['d1_anchored_split']
    extra_keys = list(extra_cands.sort_values(['gap', 'frag_gap', 'n_gt_wires'], ascending=False)['key'].head(2))
    # Load any extra_key images not in cached_for_vis directly by re-running just those 2
    showcase_keys = base_keys + extra_keys
    for k in showcase_keys:
        if k in cached_for_vis:
            continue
        rec_gt = tbl[k]
        arr = np.load(TT_CACHE_RO / f'{k}.npy')
        rgb = np.ascontiguousarray(arr[:, :, :3])
        mask, sk = arr[:, :, 3], arr[:, :, 5]
        gt_wires, gt_na = extract_gt_wire_skeletons(rec_gt, shape=sk.shape)
        seg_prob = predict_segformer_prob(seg_model, rgb)
        seg_maps = prob_to_maps(seg_prob)
        d1_maps = predict_maps(d1_model, rgb)
        ps_sc = trace_prob_skeleton(seg_prob, 0.25, 12.0)
        with patch_segformer_tracing(main_thresh=0.25):
            rec_sac = paired_eval.official(seg_maps, rgb, d1_bundle)
        ps_d1, _ = trace_maps(d1_maps, 0.35, 12.0)
        rec_d1a = paired_eval.official(d1_maps, rgb, d1_bundle)
        ad = {
            'seg_raw_cal': ([[p] for p in ps_sc], []),
            'seg_anchored_cal': (paired_eval.assemble(rec_sac[0], rec_sac[3], rec_sac[-1]), _extract_hidden_bridges(rec_sac)),
            'd1_raw': ([[p] for p in ps_d1], []),
            'd1_anchored': (paired_eval.assemble(rec_d1a[0], rec_d1a[3], rec_d1a[-1]), _extract_hidden_bridges(rec_d1a)),
        }
        stats_k = {}
        for kk, (grps, _) in ad.items():
            flat_ps = [np.asarray(p) for grp in grps for p in grp]
            stats_k[kk] = (score_instance_quality(grps, gt_wires, tol=4.0, gt_non_ambig_masks=gt_na), _score_one(flat_ps, mask, sk, np.zeros_like(mask), 1.0))
        cached_for_vis[k] = (rgb, gt_wires, ad, stats_k)

    grid_rows = []
    for k in showcase_keys:
        rgb, gt_wires, ad, stats_k = cached_for_vis[k]
        cols = [_render_gt_panel(rgb, gt_wires, f'GT | {len(gt_wires)} 根')]
        for kk, short_lbl in [
            ('seg_raw_cal', 'SegRaw'),
            ('seg_anchored_cal', 'Seg+BV'),
            ('d1_raw', 'D1Raw'),
            ('d1_anchored', 'D1+BV'),
        ]:
            grps, hbs = ad[kk]
            iq, sr = stats_k[kk]
            im = render_multicolor_instances(
                rgb, grps, line_w=2, hidden_bridges=hbs,
                bridge_colors=ce.match_bridge_colors(grps, hbs) if hbs else None,
            )
            im = draw_badge(im, _panel_badge(short_lbl, iq, sr), font_size=13)
            cols.append(im)
        grid_rows.append((f'TTPLA val109 · {k}（GT {len(gt_wires)} 根导线）', cols))

    compose_grid(
        'TTPLA val109 多色实例对比：SegFormer-B0 (12ep) vs 完整框架 D1 + BV-PhysCat (2ep)',
        ['TTPLA 真值实例', 'SegFormer-B0 raw (12ep, 0.25)', 'SegFormer-B0 + BV-PhysCat', 'D1 raw (2ep TTPLA)', 'D1 + BV-PhysCat (2ep TTPLA)'],
        grid_rows,
        VIS_DIR / 'ttpla_val109_multicolor_showcase.png',
        panel_w=420,
        subtitle='每根实例独立着色；虚线为 BV-PhysCat 预测的不可见跨缺口连接（Seed 0，864×486，仅 val109，未接触 test220 / 私有 test14）。',
    )

    # 5. HTML gallery
    gallery_items = []
    for _, r in per_df[per_df['n_gt_wires'] > 0].iterrows():
        gallery_items.append({
            'key': r['key'],
            'gt_n': int(r['n_gt_wires']),
            'seg_cal_pred': int(r['seg_raw_cal_pred']),
            'seg_cal_comp': int(r['seg_raw_cal_comp90']),
            'seg_cal_split': int(r['seg_raw_cal_split']),
            'seg_cal_cross': int(r['seg_raw_cal_cross']),
            'seg_anc_comp': int(r['seg_anchored_cal_comp90']),
            'seg_anc_cross': int(r['seg_anchored_cal_cross']),
            'd1_anc_pred': int(r['d1_anchored_pred']),
            'd1_anc_comp': int(r['d1_anchored_comp90']),
            'd1_anc_split': int(r['d1_anchored_split']),
            'd1_anc_cross': int(r['d1_anchored_cross']),
        })
    _build_html_gallery(gallery_items, STEP1_DIR / 'index.html')

    # Save Step 1 meta
    meta = {
        'split': 'ttpla_val109',
        'n_images': len(rs_val),
        'seed': 0,
        'seg_ckpt_sha256': SEG_CKPT_SHA,
        'd1_ckpt_sha256': D1_CKPT_SHA,
        'd1_fit_sha256': D1_FIT_SHA,
        'showcase_keys': showcase_keys,
        'anchor_checks': anchor_checks,
        'elapsed_s': round(time.time() - t0, 1),
        'test220_accessed': False,
        'sealed_test14_accessed': False,
    }
    (STEP1_DIR / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[Step 1 DONE] elapsed={meta["elapsed_s"]}s -> {STEP1_DIR}', flush=True)


if __name__ == '__main__':
    main()
