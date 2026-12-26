"""Ready-to-run evaluator for the independent 15-viewpoint cross-scene validation set (ext_val15).

Supports dual tolerance evaluation:
  1) native_4px:     fixed 4.0 px in original image coordinates
  2) equiv_864_4px:  4.0 * (max(W, H) / 864.0) px (resolution-normalized tolerance)

Also reports: strict instance F1, fragment F1, CWSR (when >= 2 GT instances matched),
unattributed edge ratio, and negative-object false positive counts/arc lengths.

Run `--self-test` to verify metric math on synthetic fixtures before real annotations arrive.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
sys.path.insert(0, str(ROOT / 'PowerLine-Curve-Detection'))
sys.path.insert(0, str(ROOT / 'tools'))

from local_data import sample_line
from local_graph import length


def _poly_pts(poly: np.ndarray, spacing: float = 1.0) -> np.ndarray:
    p = np.asarray(poly, dtype=np.float64)
    if len(p) < 2:
        return p
    return sample_line(p, spacing=spacing)[0]


def _match_instances_at_tol(
    pred_inst: List[List[np.ndarray]],
    gt_inst: List[List[np.ndarray]],
    tol_px: float,
    cov_thr: float = 0.70,
):
    """Strict 1-to-1 instance matching: matching fragment count AND mutual point coverage >= cov_thr."""
    n_p, n_g = len(pred_inst), len(gt_inst)
    if n_p == 0 or n_g == 0:
        return 0, n_p, n_g

    p_sets = [[_poly_pts(f, 1.0) for f in ins] for ins in pred_inst]
    g_sets = [[_poly_pts(f, 1.0) for f in ins] for ins in gt_inst]
    p_all = [np.concatenate(fs, axis=0) for fs in p_sets]
    g_all = [np.concatenate(fs, axis=0) for fs in g_sets]
    p_trees = [cKDTree(a) for a in p_all]
    g_trees = [cKDTree(a) for a in g_all]

    pairs = []
    for pi in range(n_p):
        for gi in range(n_g):
            if len(p_sets[pi]) != len(g_sets[gi]):
                continue
            rp = float(np.mean(p_trees[pi].query(g_all[gi])[0] <= tol_px))
            pr = float(np.mean(g_trees[gi].query(p_all[pi])[0] <= tol_px))
            if rp >= cov_thr and pr >= cov_thr:
                pairs.append((0.5 * (rp + pr), pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for _, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        tp += 1
    return tp, n_p - tp, n_g - tp


def _edge_cwsr(
    pred_inst: List[List[np.ndarray]],
    links: List,
    gt_inst: List[List[np.ndarray]],
    tol_px: float,
):
    """Attribute each link's two endpoint paths to GT instances (70% within tol_px)."""
    if not links:
        return 0, 0, 0
    g_trees = [cKDTree(np.concatenate([_poly_pts(f, 1.0) for f in ins], axis=0)) for ins in gt_inst]
    flat_paths = [np.asarray(p, dtype=np.float64) for ins in pred_inst for p in ins]
    if not flat_paths or not g_trees:
        return 0, 0, len(links)
    ep_xy = np.concatenate([[p[0], p[-1]] for p in flat_paths], axis=0)
    ep_tree = cKDTree(ep_xy)

    def _attr_path(end_xy: np.ndarray) -> int:
        d, idx = ep_tree.query(end_xy)
        if d > max(2.0, tol_px * 0.5):
            return -1
        pts = _poly_pts(flat_paths[int(idx) // 2], 1.0)
        best_g, best_cov = -1, 0.0
        for gi, tr in enumerate(g_trees):
            cov = float(np.mean(tr.query(pts)[0] <= tol_px))
            if cov > best_cov:
                best_cov, best_g = cov, gi
        return best_g if best_cov >= 0.70 else -1

    same = cross = unknown = 0
    for lnk in links:
        ga = _attr_path(np.asarray(lnk[0], dtype=np.float64))
        gb = _attr_path(np.asarray(lnk[1], dtype=np.float64))
        if ga < 0 or gb < 0:
            unknown += 1
        elif ga == gb:
            same += 1
        else:
            cross += 1
    return same, cross, unknown


def score_predictions(pred_groups: List[List[np.ndarray]], gt_doc: Dict, links: List = (), scale_tol: float = 1.0) -> Dict:
    gt_inst = [[np.asarray(f['polyline_xy'], dtype=np.float64) for f in ins['fragments']] for ins in gt_doc['instances']]
    tol_nat = 4.0
    tol_eq = 4.0 * scale_tol

    tp_n, fp_n, fn_n = _match_instances_at_tol(pred_groups, gt_inst, tol_nat)
    tp_e, fp_e, fn_e = _match_instances_at_tol(pred_groups, gt_inst, tol_eq)
    same_n, cross_n, unk_n = _edge_cwsr(pred_groups, links, gt_inst, tol_nat)
    same_e, cross_e, unk_e = _edge_cwsr(pred_groups, links, gt_inst, tol_eq)

    total_arc = float(sum(length(np.asarray(p, dtype=np.float64)) for ins in pred_groups for p in ins))
    f1_n = (2 * tp_n / max(2 * tp_n + fp_n + fn_n, 1))
    f1_e = (2 * tp_e / max(2 * tp_e + fp_e + fn_e, 1))
    return {
        'n_pred': len(pred_groups), 'n_gt': len(gt_inst), 'total_arc_px': round(total_arc, 1),
        'tp_nat4': tp_n, 'fp_nat4': fp_n, 'fn_nat4': fn_n, 'f1_nat4': round(100 * f1_n, 2),
        'tp_eq4': tp_e, 'fp_eq4': fp_e, 'fn_eq4': fn_e, 'f1_eq4': round(100 * f1_e, 2),
        'link_same_nat': same_n, 'link_cross_nat': cross_n, 'link_unk_nat': unk_n,
        'link_same_eq': same_e, 'link_cross_eq': cross_e, 'link_unk_eq': unk_e,
    }


def run_self_test():
    gt = {
        'instances': [
            {'instance_id': '1', 'fragments': [{'polyline_xy': [[0, 10], [100, 10]]}]},
            {'instance_id': '2', 'fragments': [{'polyline_xy': [[0, 40], [40, 40]]}, {'polyline_xy': [[60, 40], [100, 40]]}]},
        ]
    }
    # Case 1: exact match at native 4px
    pred_ok = [
        [np.array([[0.0, 11.0], [100.0, 11.0]])],
        [np.array([[0.0, 41.0], [40.0, 41.0]]), np.array([[60.0, 41.0], [100.0, 41.0]])],
    ]
    r1 = score_predictions(pred_ok, gt, links=[[[40.0, 41.0], [60.0, 41.0], False]], scale_tol=2.222)
    assert r1['tp_nat4'] == 2 and r1['fp_nat4'] == 0 and r1['fn_nat4'] == 0 and r1['f1_nat4'] == 100.0
    assert r1['link_same_nat'] == 1 and r1['link_cross_nat'] == 0

    # Case 2: cross-wire link + 6px shift (fails native 4px, passes equiv 8.9px)
    pred_shift = [
        [np.array([[0.0, 16.0], [100.0, 16.0]])],
        [np.array([[0.0, 40.0], [40.0, 40.0]]), np.array([[60.0, 40.0], [100.0, 40.0]])],
    ]
    r2 = score_predictions(pred_shift, gt, links=[[[40.0, 40.0], [100.0, 16.0], False]], scale_tol=2.222)
    assert r2['tp_nat4'] == 1 and r2['tp_eq4'] == 2 and r2['link_cross_eq'] == 1

    # Case 3: negative-only image (0 GT)
    gt_empty = {'instances': []}
    r3 = score_predictions([pred_ok[0]], gt_empty, scale_tol=2.0)
    assert r3['tp_nat4'] == 0 and r3['fp_nat4'] == 1 and r3['total_arc_px'] == 100.0
    print('[SELF-TEST PASSED]', {'exact': r1, 'shift_cross': r2, 'empty_fp': r3})


def point_f1(pred_groups: List[List[np.ndarray]], gt_doc: Dict, tol_px: float, spacing: float = 2.0):
    """Centerline point-level precision/recall/F1 at tolerance tol_px."""
    p_pts = [_poly_pts(p, spacing) for g in pred_groups for p in g if len(p) >= 2]
    g_pts = [
        _poly_pts(np.asarray(f['polyline_xy'], dtype=np.float64), spacing)
        for ins in gt_doc['instances']
        for f in ins['fragments']
        if len(f['polyline_xy']) >= 2
    ]
    p_all = np.concatenate(p_pts, axis=0) if p_pts else np.zeros((0, 2), dtype=np.float64)
    g_all = np.concatenate(g_pts, axis=0) if g_pts else np.zeros((0, 2), dtype=np.float64)
    if len(p_all) == 0 or len(g_all) == 0:
        return 0, len(p_all), 0, len(g_all)
    tp_p = int(np.sum(cKDTree(g_all).query(p_all)[0] <= tol_px))
    tp_g = int(np.sum(cKDTree(p_all).query(g_all)[0] <= tol_px))
    return tp_p, len(p_all), tp_g, len(g_all)


def load_suite_pred(item: Dict, model_name: str, base_pred_dir: Path, c2f_pred_dir: Path):
    iid = item['id']
    if model_name.startswith('C2F_'):
        rec = json.loads((c2f_pred_dir / f'{iid}_c2f.json').read_text(encoding='utf-8'))
        pw, ph = rec['size']
        sub = rec[model_name]
    else:
        m, tag = model_name.split('_', 1)
        src_name = 'L4' if m == 'A' else m
        rec = json.loads((base_pred_dir / f'{iid}_{tag}_{src_name}.json').read_text(encoding='utf-8'))
        pw, ph = rec['size']
        sub = rec[m]
    sx, sy = item['width'] / pw, item['height'] / ph
    groups = [[((np.asarray(p, float) + 0.5) * [sx, sy] - 0.5) for p in g] for g in sub['groups']]
    links = [
        [
            ((np.asarray(l[0], float) + 0.5) * [sx, sy] - 0.5),
            ((np.asarray(l[1], float) + 0.5) * [sx, sy] - 0.5),
            l[2],
        ]
        for l in sub.get('links', [])
    ]
    return groups, links


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _write_csv(p: Path, rows: List[Dict]):
    if not rows:
        return
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def aggregate_rows(rows: List[Dict], subset_name: str, model_name: str) -> Dict:
    n_img = len(rows)
    n_gt = sum(r['n_gt'] for r in rows)
    n_pred = sum(r['n_pred'] for r in rows)
    tp_n = sum(r['tp_nat4'] for r in rows)
    fp_n = sum(r['fp_nat4'] for r in rows)
    fn_n = sum(r['fn_nat4'] for r in rows)
    tp_e = sum(r['tp_eq4'] for r in rows)
    fp_e = sum(r['fp_eq4'] for r in rows)
    fn_e = sum(r['fn_eq4'] for r in rows)
    pp_n = sum(r['pt_tp_p_nat4'] for r in rows)
    pt_n = sum(r['pt_pred_nat4'] for r in rows)
    pg_n = sum(r['pt_tp_g_nat4'] for r in rows)
    gt_n = sum(r['pt_gt_nat4'] for r in rows)
    pp_e = sum(r['pt_tp_p_eq4'] for r in rows)
    pt_e = sum(r['pt_pred_eq4'] for r in rows)
    pg_e = sum(r['pt_tp_g_eq4'] for r in rows)
    gt_e = sum(r['pt_gt_eq4'] for r in rows)
    s_e = sum(r['link_same_eq'] for r in rows)
    c_e = sum(r['link_cross_eq'] for r in rows)
    u_e = sum(r['link_unk_eq'] for r in rows)
    s_n = sum(r['link_same_nat'] for r in rows)
    c_n = sum(r['link_cross_nat'] for r in rows)
    u_n = sum(r['link_unk_nat'] for r in rows)

    def _f1(tp, fp, fn):
        return 100.0 * 2 * tp / max(2 * tp + fp + fn, 1)

    def _pt_prf(tp_p, n_p, tp_g, n_g):
        pr = 100.0 * tp_p / max(n_p, 1)
        rc = 100.0 * tp_g / max(n_g, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-9)
        return pr, rc, f1

    ptp_n, ptr_n, ptf1_n = _pt_prf(pp_n, pt_n, pg_n, gt_n)
    ptp_e, ptr_e, ptf1_e = _pt_prf(pp_e, pt_e, pg_e, gt_e)
    cwsr_e = (100.0 * c_e / (s_e + c_e)) if (s_e + c_e) > 0 else float('nan')
    cwsr_n = (100.0 * c_n / (s_n + c_n)) if (s_n + c_n) > 0 else float('nan')
    return {
        'subset': subset_name,
        'model': model_name,
        'n_images': n_img,
        'n_gt': n_gt,
        'n_pred': n_pred,
        'pt_p_eq4': round(ptp_e, 2),
        'pt_r_eq4': round(ptr_e, 2),
        'pt_f1_eq4': round(ptf1_e, 2),
        'pt_p_nat4': round(ptp_n, 2),
        'pt_r_nat4': round(ptr_n, 2),
        'pt_f1_nat4': round(ptf1_n, 2),
        'inst_tp_eq4': tp_e,
        'inst_fp_eq4': fp_e,
        'inst_fn_eq4': fn_e,
        'inst_f1_eq4': round(_f1(tp_e, fp_e, fn_e), 2),
        'inst_tp_nat4': tp_n,
        'inst_fp_nat4': fp_n,
        'inst_fn_nat4': fn_n,
        'inst_f1_nat4': round(_f1(tp_n, fp_n, fn_n), 2),
        'link_same_eq': s_e,
        'link_cross_eq': c_e,
        'link_unk_eq': u_e,
        'cwsr_eq': round(cwsr_e, 2) if np.isfinite(cwsr_e) else '',
        'link_same_nat': s_n,
        'link_cross_nat': c_n,
        'link_unk_nat': u_n,
        'cwsr_nat': round(cwsr_n, 2) if np.isfinite(cwsr_n) else '',
        'total_arc_px': round(sum(r['total_arc_px'] for r in rows), 1),
    }


def run_suite(args):
    manifest = json.loads((OUT / 'selected_15_manifest.json').read_text(encoding='utf-8'))
    verified = []
    excluded = []
    for item in manifest:
        iid = item['id']
        gt_path = args.gt_dir / f'{iid}.json'
        if not gt_path.exists():
            excluded.append({'id': iid, 'viewpoint_group': item['viewpoint_group'], 'reason': 'not_annotated'})
            continue
        gt_doc = json.loads(gt_path.read_text(encoding='utf-8'))
        st = gt_doc.get('annotation_status')
        if st != 'human_verified':
            excluded.append({'id': iid, 'viewpoint_group': item['viewpoint_group'], 'reason': f'status={st}'})
            continue
        n_inst = len(gt_doc['instances'])
        n_frag = sum(len(ins['fragments']) for ins in gt_doc['instances'])
        verified.append((item, gt_doc, gt_path, n_inst, n_frag))

    assert len(verified) > 0, 'No human_verified annotations found'
    frozen_manifest = {
        'benchmark_name': f'ext_val{len(verified)}',
        'source_pool': 'selected_15_manifest.json',
        'n_verified': len(verified),
        'n_field': sum(1 for it, *_ in verified if it['category'] == 'field'),
        'n_closeup': sum(1 for it, *_ in verified if it['category'] == 'closeup'),
        'total_gt_instances': sum(x[3] for x in verified),
        'total_gt_fragments': sum(x[4] for x in verified),
        'excluded_ids': [e['id'] for e in excluded],
        'excluded': excluded,
        'items': [
            {
                **it,
                'annotation_file': str(gp.relative_to(ROOT)).replace('\\', '/'),
                'annotation_sha256': _sha256(gp),
                'annotation_status': doc['annotation_status'],
                'n_instances': ni,
                'n_fragments': nf,
            }
            for it, doc, gp, ni, nf in verified
        ],
    }

    base_pred_dir = EX / 'img_inference_20261226/pred'
    c2f_pred_dir = EX / 'c2f_corridor_img61_20261226/pred'
    suite_models = [
        'B0_native', 'B0_864', 'C0_native', 'C0_864',
        'L4_native', 'L4_864', 'A_native', 'A_864',
        'C2F_L4', 'C2F_A', 'C2F_A_scale',
    ]

    per_img_rows = []
    summary_rows = []
    for mname in suite_models:
        m_rows = []
        for it, doc, _, _, _ in verified:
            groups, links = load_suite_pred(it, mname, base_pred_dir, c2f_pred_dir)
            st = float(it['scale_vs_864'])
            sc = score_predictions(groups, doc, links=links, scale_tol=st)
            pp_n, pt_n, pg_n, gt_n = point_f1(groups, doc, 4.0)
            pp_e, pt_e, pg_e, gt_e = point_f1(groups, doc, 4.0 * st)
            ptp_n = 100.0 * pp_n / max(pt_n, 1)
            ptr_n = 100.0 * pg_n / max(gt_n, 1)
            ptf1_n = 2 * ptp_n * ptr_n / max(ptp_n + ptr_n, 1e-9)
            ptp_e = 100.0 * pp_e / max(pt_e, 1)
            ptr_e = 100.0 * pg_e / max(gt_e, 1)
            ptf1_e = 2 * ptp_e * ptr_e / max(ptp_e + ptr_e, 1e-9)
            row = {
                'model': mname, 'id': it['id'], 'vp': it['viewpoint_group'], 'cat': it['category'],
                'w': it['width'], 'h': it['height'], 'scale_vs_864': it['scale_vs_864'],
                **sc,
                'pt_tp_p_nat4': pp_n, 'pt_pred_nat4': pt_n, 'pt_tp_g_nat4': pg_n, 'pt_gt_nat4': gt_n,
                'pt_p_nat4': round(ptp_n, 2), 'pt_r_nat4': round(ptr_n, 2), 'pt_f1_nat4': round(ptf1_n, 2),
                'pt_tp_p_eq4': pp_e, 'pt_pred_eq4': pt_e, 'pt_tp_g_eq4': pg_e, 'pt_gt_eq4': gt_e,
                'pt_p_eq4': round(ptp_e, 2), 'pt_r_eq4': round(ptr_e, 2), 'pt_f1_eq4': round(ptf1_e, 2),
            }
            m_rows.append(row)
            per_img_rows.append(row)
        summary_rows.append(aggregate_rows(m_rows, 'overall', mname))
        summary_rows.append(aggregate_rows([r for r in m_rows if r['cat'] == 'field'], 'field', mname))
        summary_rows.append(aggregate_rows([r for r in m_rows if r['cat'] == 'closeup'], 'closeup', mname))

    prefix = f'ext_val{len(verified)}'
    (OUT / f'{prefix}_manifest.json').write_text(
        json.dumps(frozen_manifest, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    _write_csv(OUT / f'{prefix}_baseline_summary.csv', summary_rows)
    _write_csv(OUT / f'{prefix}_baseline_per_image.csv', per_img_rows)

    # Write concise markdown report
    lines = [
        f'# `{prefix}` 独立跨场景精标基线评测报告',
        '',
        f'- **冻结规模**：`{len(verified)}` 张 `human_verified`（`field` 高分辨现场 `{frozen_manifest["n_field"]}` 张：`#04, #13, #16, #19, #34`；`closeup` 近景 `{frozen_manifest["n_closeup"]}` 张：`#42, #45, #51, #54, #58, #61`）。',
        f'- **真值统计**：`{frozen_manifest["total_gt_instances"]}` 条导线实例、`{frozen_manifest["total_gt_fragments"]}` 条可见片段。',
        f'- **排除项（不纳入评测）**：`{", ".join(excluded[i]["id"] for i in range(len(excluded)))}`（`#25` 画到一半放弃保留草稿不入库；`#28/#31/#37` 放弃标注）。',
        '- **双容差口径**：`eq4` 为等效 864 尺度 4 px 容差（`4.0 * max(W,H)/864`）；`nat4` 为原图严格 4 px 容差；`InF1` 要求片段数一致且双向点覆盖 ≥ 70%。',
        '- **严格零泄漏原则**：全部 `ext_val11` 及其同视角姐妹帧（`V1–V4, V8` 与 `C02/C05/C09/C12/C16/C19`）严禁进入任何训练、微调或难负例挖掘。',
        '',
    ]
    for subset, title in [
        ('overall', f'## 总体（{len(verified)} 图，GT={frozen_manifest["total_gt_instances"]}）'),
        ('field', f'## 高分辨现场（{frozen_manifest["n_field"]} 图，#04/#13/#16/#19/#34）'),
        ('closeup', f'## 近景特写（{frozen_manifest["n_closeup"]} 图，#42/#45/#51/#54/#58/#61）'),
    ]:
        lines += [
            title, '',
            '| 模型 | 预测实例 | PtP@eq4 | PtR@eq4 | PtF1@eq4 | PtF1@nat4 | InF1@eq4 | InF1@nat4 | TP/FP | cross/attr (unk) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for r in summary_rows:
            if r['subset'] != subset:
                continue
            attr = r['link_same_eq'] + r['link_cross_eq']
            cstr = f"{r['link_cross_eq']}/{attr} ({r['link_unk_eq']}u)" if (attr or r['link_unk_eq']) else '-'
            lines.append(
                f"| `{r['model']}` | {r['n_pred']} | {r['pt_p_eq4']:.2f}% | {r['pt_r_eq4']:.2f}% | {r['pt_f1_eq4']:.2f}% | "
                f"{r['pt_f1_nat4']:.2f}% | {r['inst_f1_eq4']:.2f}% | {r['inst_f1_nat4']:.2f}% | {r['inst_tp_eq4']}/{r['inst_fp_eq4']} | {cstr} |"
            )
        lines.append('')

    lines += [
        '## 逐图核心诊断（`A_native` / `A_864` / `C2F_A` / `C2F_A_scale`）',
        '',
        '| ID | 类别 | 分辨率 | GT | `A_native` (pred/PtP/PtR/InF1@eq4) | `A_864` | `C2F_A` | `C2F_A_scale` |',
        '|---|---|---|---:|---|---|---|---|',
    ]
    by_im_m = {(r['id'], r['model']): r for r in per_img_rows}
    for it, doc, _, ni, _ in verified:
        iid = it['id']
        cells = []
        for mn in ('A_native', 'A_864', 'C2F_A', 'C2F_A_scale'):
            rr = by_im_m[(iid, mn)]
            cells.append(f"{rr['n_pred']} / {rr['pt_p_eq4']:.1f}% / {rr['pt_r_eq4']:.1f}% / {rr['f1_eq4']:.1f}%")
        lines.append(f"| `{iid}` | {it['category']} | {it['width']}×{it['height']} | {ni} | {' | '.join(cells)} |")
    lines.append('')

    (OUT / f'{prefix}_baseline_report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'[SUITE DONE] Froze {prefix} ({len(verified)} verified, excluded={frozen_manifest["excluded_ids"]})')
    for r in summary_rows:
        if r['subset'] in ('overall', 'field', 'closeup'):
            print(f"{r['subset']:<7} {r['model']:<12} pred={r['n_pred']:>3} PtF1_eq={r['pt_f1_eq4']:>5.2f} PtF1_n4={r['pt_f1_nat4']:>5.2f} InF1_eq={r['inst_f1_eq4']:>5.2f} InF1_n4={r['inst_f1_nat4']:>5.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--suite', action='store_true')
    parser.add_argument('--gt-dir', type=Path, default=OUT / 'annotations')
    parser.add_argument('--pred-dir', type=Path, default=EX / 'img_inference_20261226/pred')
    parser.add_argument('--tag', choices=('native', '864'), default='native')
    parser.add_argument('--model', default='A')
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.suite:
        run_suite(args)
        return

    manifest = json.loads((OUT / 'selected_15_manifest.json').read_text(encoding='utf-8'))
    rows = []
    for item in manifest:
        iid = item['id']
        gt_path = args.gt_dir / f'{iid}.json'
        if not gt_path.exists():
            print(f'[SKIP] Missing human annotation: {gt_path}')
            continue
        gt_doc = json.loads(gt_path.read_text(encoding='utf-8'))
        if gt_doc.get('annotation_status') != 'human_verified':
            print(f"[SKIP] {iid} status={gt_doc.get('annotation_status')}")
            continue
        src_name = 'L4' if args.model == 'A' else args.model
        pred_path = args.pred_dir / f'{iid}_{args.tag}_{src_name}.json'
        assert pred_path.exists(), f'Missing prediction: {pred_path}'
        rec = json.loads(pred_path.read_text(encoding='utf-8'))
        pw, ph = rec['size']
        sx, sy = item['width'] / pw, item['height'] / ph
        groups = [[((np.asarray(p, float) + 0.5) * [sx, sy] - 0.5) for p in g] for g in rec[args.model]['groups']]
        links = [[((np.asarray(l[0], float) + 0.5) * [sx, sy] - 0.5),
                  ((np.asarray(l[1], float) + 0.5) * [sx, sy] - 0.5), l[2]]
                 for l in rec[args.model].get('links', [])]
        sc = score_predictions(groups, gt_doc, links=links, scale_tol=float(item['scale_vs_864']))
        rows.append({'id': iid, 'vp': item['viewpoint_group'], 'cat': item['category'], **sc})

    if not rows:
        print('No confirmed annotations found yet. Place human-annotated JSONs in', args.gt_dir)
        return
    tot_tp_n = sum(r['tp_nat4'] for r in rows)
    tot_fp_n = sum(r['fp_nat4'] for r in rows)
    tot_fn_n = sum(r['fn_nat4'] for r in rows)
    tot_tp_e = sum(r['tp_eq4'] for r in rows)
    tot_fp_e = sum(r['fp_eq4'] for r in rows)
    tot_fn_e = sum(r['fn_eq4'] for r in rows)
    print(f'Evaluated {len(rows)}/15 images | F1@nat4={100*2*tot_tp_n/max(2*tot_tp_n+tot_fp_n+tot_fn_n,1):.2f}% '
          f'| F1@eq4={100*2*tot_tp_e/max(2*tot_tp_e+tot_fp_e+tot_fn_e,1):.2f}%')


if __name__ == '__main__':
    main()
