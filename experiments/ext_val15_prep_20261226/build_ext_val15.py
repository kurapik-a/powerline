"""Build the frozen 15-viewpoint independent cross-scene evaluation package (ext_val15).

Reads img_audit_20261226/img_inventory.csv and img_inference_20261226/rgb/ (strictly read-only).
Outputs exclusively to: experiments/ext_val15_prep_20261226/
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from PIL import Image

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
INV_PATH = EX / 'img_audit_20261226/img_inventory.csv'
RGB_DIR = EX / 'img_inference_20261226/rgb'
GRID_DIR = EX / 'img_inference_20261226/grids'

# Visually verified independent fixed-camera viewpoint groups for the 40 deduplicated field images (01..40)
# Mapping: 1-based dedup id -> (viewpoint_id, scene_note)
FIELD_VIEWPOINTS = {
    **{i: ('V1', '470917/470921/470925/470929 山区双四分裂导线（同机位不同光照/时间）') for i in range(1, 13)},
    **{i: ('V2', '470933 近塔横担与远山背景') for i in range(13, 16)},
    **{i: ('V3', '471474 仰拍蓝天铁塔与多束分裂线') for i in range(16, 19)},
    **{i: ('V4', '471478/471482 雾天远塔与林地植被背景') for i in range(19, 25)},
    **{i: ('V5', '471486 前景斜梁交叉与多分裂线束') for i in range(25, 28)},
    **{i: ('V6', '472838 暗光/黄昏林地双塔') for i in range(28, 31)},
    **{i: ('V7', '472842 重度杆件遮挡与多线斜穿') for i in range(31, 34)},
    **{i: ('V8', '472846/472854 夜间塔内强钢构负例与角标文字水印') for i in (34, 35, 36, 40)},
    **{i: ('V9', '472850 黄昏山坡双塔') for i in range(37, 40)},
}

# Close-up 640x640 groups (21 images, 41..61) — conservative visual grouping of near-duplicates
CLOSEUP_VIEWPOINTS = {
    41: ('C01', '双平行线绝缘子串与小挂物'),
    42: ('C02', '铁塔横担边缘与复杂挂物交叉'),
    43: ('C03', '大绝缘子串与斜线异物'),
    44: ('C04', '双线悬挂红袋（同批次近景）'),
    45: ('C05', '塔架背景下的挂袋与斜线'),
    46: ('C04', '双线悬挂红袋（与44视角相近）'),
    47: ('C06', '塔臂斜向多束细线'),
    48: ('C04', '双线悬挂挂物（与44/46相近）'),
    49: ('C07', '绝缘子串水平侧视与挂物'),
    50: ('C08', '双斜向平行线与空中异物'),
    51: ('C09', '多条水平平行线与挂物遮挡'),
    52: ('C10', '斜向平行细线与绝缘子串'),
    53: ('C11', '低对比斜线与细小异物'),
    54: ('C12', '大角度交叉导线与悬垂布条'),
    55: ('C13', '多条近似水平密集导线与异物'),
    56: ('C14', '多条平行斜线与小型挂物'),
    57: ('C15', '斜线、绝缘子串与树枝/挂物'),
    58: ('C16', '暗光铁塔横担背景多线交错'),
    59: ('C17', '多平行斜线与深色异物'),
    60: ('C18', '纵向绝缘子串与多斜线近景'),
    61: ('C19', '草地强杂波背景与橙色吊挂物强负例'),
}

# Frozen representative sample: 9 field viewpoints + 6 diverse close-up viewpoints = 15 independent samples
SELECTED_IDS = [4, 13, 16, 19, 25, 28, 31, 34, 37, 42, 45, 51, 54, 58, 61]


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    raw_rows = list(csv.DictReader(INV_PATH.open(encoding='utf-8-sig')))
    dedup = [r for r in raw_rows if not r['duplicate_of']]
    assert len(dedup) == 61, f'Expected 61 dedup images, got {len(dedup)}'

    vp_rows = []
    sel_rows = []
    tmpl_dir = OUT / 'templates'
    tmpl_dir.mkdir(parents=True, exist_ok=True)

    for idx, r in enumerate(dedup, 1):
        img_id = f'{idx:02}'
        png_path = RGB_DIR / f'{img_id}.png'
        assert png_path.exists(), f'Missing frozen PNG: {png_path}'
        im = Image.open(png_path).convert('RGB')
        w, h = im.size
        pix_sha = hashlib.sha256(im.tobytes() + str(im.size).encode()).hexdigest()
        assert pix_sha == r['pixel_sha256'], f'Pixel SHA mismatch for {img_id}'
        assert (w, h) == (int(r['width']), int(r['height']))

        category = 'field' if idx <= 40 else 'closeup'
        vp_id, note = FIELD_VIEWPOINTS[idx] if idx <= 40 else CLOSEUP_VIEWPOINTS[idx]
        scale_864 = round(max(w, h) / 864.0, 4)
        selected = idx in SELECTED_IDS

        vp_rows.append({
            'id': img_id,
            'category': category,
            'viewpoint_group': vp_id,
            'is_selected_rep': int(selected),
            'width': w,
            'height': h,
            'scale_vs_864': scale_864,
            'source_file': r['file'],
            'preliminary_group': r['preliminary_group'],
            'pixel_sha256': pix_sha,
            'scene_note': note,
        })

        if selected:
            tol_equiv_4px = round(4.0 * scale_864, 2)
            sel_rows.append({
                'id': img_id,
                'category': category,
                'viewpoint_group': vp_id,
                'width': w,
                'height': h,
                'scale_vs_864': scale_864,
                'tol_native_px': 4.0,
                'tol_864_equiv_px': tol_equiv_4px,
                'rgb_png': str(png_path.relative_to(ROOT)).replace('\\', '/'),
                'pixel_sha256': pix_sha,
                'source_file': r['file'],
                'scene_note': note,
                'annotation_template': f'templates/{img_id}.json',
            })

            # Write clean empty annotation template matching visible_polylines_revision_v1 schema
            doc = {
                'schema_version': 'visible_polylines_revision_v1',
                'image_id': f'ext_val15_{img_id}',
                'ext_id': img_id,
                'viewpoint_group': vp_id,
                'category': category,
                'width': w,
                'height': h,
                'image_path': str(png_path),
                'split': 'ext_val15',
                'coordinate_system': 'original_image_pixel_xy',
                'annotation_status': 'pending_human_annotation',
                'qa_status': 'pending_review',
                'all_target_instances_confirmed_by_annotator': False,
                'unknown_or_ignored_regions': [],
                'occlusion_annotation_status': 'not_separately_annotated',
                'scale_vs_864': scale_864,
                'eval_tolerances_px': {'native_4px': 4.0, 'equiv_864_4px': tol_equiv_4px},
                'pixel_sha256': pix_sha,
                'source_file': r['file'],
                'notes': note,
                'instances': [],
            }
            (tmpl_dir / f'{img_id}.json').write_text(
                json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8'
            )

    assert len(sel_rows) == 15
    assert len({r['viewpoint_group'] for r in sel_rows}) == 15

    write_csv(OUT / 'viewpoint_groups_61.csv', vp_rows)
    write_csv(OUT / 'selected_15_manifest.csv', sel_rows)
    (OUT / 'selected_15_manifest.json').write_text(
        json.dumps(sel_rows, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    # Generate offline HTML selector preview page (links directly to existing rgb/ and grids/ — zero image copies!)
    cards = []
    for r in sel_rows:
        iid = r['id']
        rel_rgb = f'../img_inference_20261226/rgb/{iid}.png'
        rel_grid = f'../img_inference_20261226/grids/{iid}.jpg'
        members = [x['id'] for x in vp_rows if x['viewpoint_group'] == r['viewpoint_group']]
        badge = '现场高分' if r['category'] == 'field' else '近景'
        cards.append(f"""
        <div class="card">
          <div class="head">
            <span class="badge {r['category']}">{badge} · {r['viewpoint_group']}</span>
            <strong>#{iid}</strong>
            <span class="meta">{r['width']}×{r['height']} | scale={r['scale_vs_864']} | 双容差 4.0 / {r['tol_864_equiv_px']} px</span>
          </div>
          <div class="note">{r['scene_note']}</div>
          <div class="members">同视角全部帧（严禁混入训练）：{', '.join(members)}</div>
          <div class="imgs">
            <a href="{rel_rgb}" target="_blank"><img src="{rel_rgb}" loading="lazy" alt="#{iid} 原图"></a>
            <a href="{rel_grid}" target="_blank"><img src="{rel_grid}" loading="lazy" alt="#{iid} 模型对照"></a>
          </div>
          <div class="foot">模板：<code>templates/{iid}.json</code></div>
        </div>""")

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>ext_val15 独立跨场景验证集视角抽样预览</title>
<style>
  body {{ font-family: "Microsoft YaHei", system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
  h1 {{ margin-top: 0; font-size: 22px; }}
  .sub {{ color: #94a3b8; margin-bottom: 20px; line-height: 1.6; }}
  .grid {{ display: grid; grid-template-columns: 1fr; gap: 18px; max-width: 1360px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; }}
  .head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 6px; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge.field {{ background: #0ea5e9; color: #082f49; }}
  .badge.closeup {{ background: #f59e0b; color: #451a03; }}
  .meta {{ color: #cbd5e1; font-size: 13px; }}
  .note {{ font-size: 14px; color: #f8fafc; margin-bottom: 4px; }}
  .members {{ font-size: 12px; color: #94a3b8; margin-bottom: 10px; }}
  .imgs {{ display: grid; grid-template-columns: 1fr 2fr; gap: 10px; align-items: start; }}
  .imgs img {{ width: 100%; border-radius: 6px; border: 1px solid #475569; background: #020617; }}
  .foot {{ margin-top: 8px; font-size: 12px; color: #94a3b8; }}
  code {{ background: #0f172a; padding: 2px 6px; border-radius: 4px; color: #7dd3fc; }}
</style>
</head>
<body>
<h1>ext_val15 独立跨场景验证集（15 个独立视角代表帧）</h1>
<div class="sub">
  共从 61 张去重照片中归并出 <b>9 个高分辨现场固定视角</b>（<code>04, 13, 16, 19, 25, 28, 31, 34, 37</code>）+ <b>6 个多样化 640×640 近景视角</b>（<code>42, 45, 51, 54, 58, 61</code>）。<br>
  左侧为冻结原图 PNG，右侧为既有模型 8 格对照图。点击任意图片可放大检查。<b>同视角其余帧严禁加入任何训练集。</b>
</div>
<div class="grid">{''.join(cards)}</div>
</body>
</html>"""
    (OUT / 'selector_preview.html').write_text(html, encoding='utf-8')
    print(f'[OK] Built ext_val15 package: 61 grouped -> {len(sel_rows)} independent reps across 15 viewpoints.')
    print('  Field VPs:', len(set(FIELD_VIEWPOINTS[i][0] for i in range(1, 41))))
    print('  Selected:', [(r['id'], r['viewpoint_group'], f"{r['width']}x{r['height']}") for r in sel_rows])


if __name__ == '__main__':
    main()
