"""Validate current review100 annotations and export immutable gold v1.1 + train/val M2 labels.

Never modifies source annotations, gold v1 (20261025), or m2_goldv1_20261025_v3.
Never reads held-out test label geometry into train/val exports.
"""
from pathlib import Path
import collections
import csv
import datetime
import hashlib
import json
import shutil
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from m2_representation_study import clean, representation, metrics, PolylineDistance, dump

DATA = ROOT / 'transmission_line_dataset_v1_20261024'
REV = DATA / 'review100'
VOC = DATA / 'VOCdevkit/VOC2007'
OLD_GOLD = DATA / 'exports/reviewed_curves_gold_v1_20261025'
NEW_GOLD = DATA / 'exports/reviewed_curves_gold_v1_1_20261215'
NEW_M2 = ROOT / 'experiments/gold_v1_1_20261215'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def intersection(a, b, c, d):
    return cross(b - a, c - a) * cross(b - a, d - a) < -1e-6 and cross(d - c, a - c) * cross(d - c, b - c) < -1e-6


def curve_sample(seg):
    t = np.linspace(0, 1, 120)
    A = np.array([(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t * t, t ** 3]).T
    return A @ np.asarray(seg['control_points'], float)


def main():
    assert not NEW_GOLD.exists(), f'Refusing to overwrite existing gold release: {NEW_GOLD}'
    assert not NEW_M2.exists(), f'Refusing to overwrite existing export dir: {NEW_M2}'

    # Record old gold integrity before starting
    old_release_hashes = json.loads((OLD_GOLD / 'release_sha256.json').read_text(encoding='utf-8'))
    assert all(sha256(OLD_GOLD / p) == h for p, h in old_release_hashes.items()), 'Old gold v1 integrity check failed!'

    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    ss = json.loads((REV / 'selection.json').read_text(encoding='utf-8'))
    assert len(ss) == 100

    # Pass 1: QA check all 100 annotations before writing any frozen directory
    rows = []
    flags = []
    manifest = []
    hashes = {}
    built_labels = {}
    diff_vs_gold_v1 = []

    old_manifest = {m['image_id']: m for m in json.loads((OLD_GOLD / 'manifest.json').read_text(encoding='utf-8'))}

    for s in ss:
        src = REV / 'annotations' / (s['id'] + '.json')
        raw = src.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        hashes[s['id']] = h
        if old_manifest[s['id']]['source_sha256'] != h:
            diff_vs_gold_v1.append({'sample_index': s['index'], 'image_id': s['id'], 'split': s['split'],
                                    'old_sha256': old_manifest[s['id']]['source_sha256'], 'new_sha256': h})
        d = json.loads(raw)
        issues = []
        warnings = []
        instances = collections.defaultdict(list)

        if d.get('review_status') != 'reviewed' or not d.get('training_ready'):
            issues.append({'type': 'not_confirmed'})

        imagepath = VOC / 'JPEGImages' / (s['id'] + '.jpg')
        maskpath = VOC / 'SegmentationClass' / (s['id'] + '.png')
        with Image.open(imagepath) as image:
            if list(image.size) != [d['width'], d['height']]:
                issues.append({'type': 'image_size_mismatch'})
        with Image.open(maskpath) as mask:
            if list(mask.size) != [d['width'], d['height']]:
                issues.append({'type': 'mask_size_mismatch'})

        seen = set()
        for c in d['curves']:
            cid = c['candidate_id']
            iid = c.get('physical_instance_id')
            p = np.asarray(c['centerline'], float)
            if cid in seen:
                issues.append({'type': 'duplicate_candidate_id', 'candidate_id': cid})
            seen.add(cid)
            if iid in [None, '']:
                issues.append({'type': 'missing_instance_id', 'candidate_id': cid})
            if c.get('status') not in ['accepted', 'corrected']:
                issues.append({'type': 'curve_not_reviewed', 'candidate_id': cid})
            if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
                issues.append({'type': 'invalid_polyline', 'candidate_id': cid})
                continue
            if (p < 0).any() or (p[:, 0] > d['width'] - 1).any() or (p[:, 1] > d['height'] - 1).any():
                issues.append({'type': 'out_of_bounds', 'candidate_id': cid})
            delta = np.diff(p, axis=0)
            lens = np.linalg.norm(delta, axis=1)
            if lens.sum() < 1e-6:
                issues.append({'type': 'zero_length_curve', 'candidate_id': cid})
            if np.any(lens < 1e-8):
                warnings.append({'type': 'consecutive_duplicate_points', 'candidate_id': cid})
            if len(delta) > 1:
                cos = np.sum(delta[:-1] * delta[1:], axis=1) / np.maximum(lens[:-1] * lens[1:], 1e-8)
                sharp = np.flatnonzero((cos < -0.5) & (np.minimum(lens[:-1], lens[1:]) > 3))
                for k in sharp:
                    issues.append({'type': 'sharp_backtrack_over_120deg', 'candidate_id': cid,
                                   'instance_id': str(iid), 'vertex_index_0based': int(k + 1),
                                   'point_xy': p[k + 1].tolist(), 'following_point_xy': p[k + 2].tolist()})
            crossings = [(i, j) for i in range(len(p) - 1) for j in range(i + 2, len(p) - 1)
                         if intersection(p[i], p[i + 1], p[j], p[j + 1])]
            if crossings:
                issues.append({'type': 'self_intersecting_polyline', 'candidate_id': cid, 'segment_pairs': crossings})
            segs = c.get('bezier_segments', [])
            if not segs:
                issues.append({'type': 'missing_bezier', 'candidate_id': cid})
            for j, seg in enumerate(segs):
                cp = np.asarray(seg.get('control_points'), float)
                if cp.shape != (4, 2) or not np.isfinite(cp).all():
                    issues.append({'type': 'invalid_control_points', 'candidate_id': cid})
                    continue
                if j and not np.allclose(segs[j - 1]['control_points'][-1], cp[0], atol=0.001):
                    issues.append({'type': 'discontinuous_bezier_pieces', 'candidate_id': cid})
                q = curve_sample(seg)
                if (q[:, 0] < -0.5).any() or (q[:, 0] > d['width'] - 0.5).any() or (q[:, 1] < -0.5).any() or (q[:, 1] > d['height'] - 0.5).any():
                    warnings.append({'type': 'bezier_samples_outside_half_pixel_margin', 'candidate_id': cid, 'piece_index': j})
            if segs and (not np.allclose(segs[0]['control_points'][0], p[0], atol=0.001) or not np.allclose(segs[-1]['control_points'][-1], p[-1], atol=0.001)):
                issues.append({'type': 'bezier_endpoint_mismatch', 'candidate_id': cid})

            instances[str(iid)].append({
                'fragment_id': cid,
                'source_candidate_id': cid,
                'visibility': 'observed_candidate',
                'visibility_provenance': 'legacy_visible_candidate_not_separately_occlusion_annotated',
                'polyline_xy': p.tolist(),
                'bezier_segments': segs,
                'curve_review_status': c.get('status'),
                'length_px': float(lens.sum()),
            })

        output_instances = []
        for iid, frags in instances.items():
            pp = np.vstack([f['polyline_xy'] for f in frags])
            _, _, vt = np.linalg.svd(pp - pp.mean(axis=0), full_matrices=False)
            direction = vt[0]
            if direction[1] < 0 or (abs(direction[1]) < 1e-8 and direction[0] < 0):
                direction = -direction
            frags.sort(key=lambda f: float(np.mean(np.asarray(f['polyline_xy']) @ direction)))
            output_instances.append({
                'instance_id': iid,
                'group_id': None,
                'track_id': None,
                'fragments': frags,
                'fragment_order_rule': 'centroid_projection_on_instance_principal_axis',
                'occluded_geometry_ground_truth_available': False,
            })

        qa = 'needs_fix' if issues else 'human_reviewed_and_structure_checked'
        label = {
            'schema_version': 'powerline_curves_1.0',
            'image_id': d['image_id'],
            'width': d['width'],
            'height': d['height'],
            'image_path': str(imagepath),
            'mask_path': str(maskpath),
            'split': s['split'],
            'coordinate_system': 'original_image_pixel_xy',
            'annotation_status': 'human_reviewed',
            'qa_status': qa,
            'all_target_instances_confirmed_by_annotator': bool(d.get('complete_instance_annotation')),
            'instances': output_instances,
            'unknown_or_ignored_regions': [],
            'occlusion_annotation_status': 'not_separately_annotated',
            'mask_provenance': 'unknown_until_confirmed',
            'source_annotation_sha256': h,
            'source_annotation_path': f'../source_annotations/{src.name}',
            'notes': d.get('notes', ''),
        }
        built_labels[s['id']] = (src, label)
        row = {
            'sample_index': s['index'],
            'image_id': s['id'],
            'split': s['split'],
            'instances': len(instances),
            'fragments': len(d['curves']),
            'bezier_pieces': sum(len(c.get('bezier_segments', [])) for c in d['curves']),
            'qa_status': qa,
            'issue_count': len(issues),
            'warning_count': len(warnings),
        }
        rows.append(row)
        manifest.append(row | {'label_file': f'labels/{src.name}', 'source_sha256': h})
        if issues or warnings:
            flags.append({'sample_index': s['index'], 'image_id': s['id'], 'issues': issues, 'warnings': warnings})

    issue_imgs = [r['sample_index'] for r in rows if r['issue_count']]
    warning_imgs = [r['sample_index'] for r in rows if r['warning_count']]
    if issue_imgs:
        print('QA ISSUES FOUND:', json.dumps(flags, ensure_ascii=False, indent=2))
        raise RuntimeError(f'QA issues found in samples: {issue_imgs}')

    # Write new frozen gold v1.1 release
    for sub in ['source_annotations', 'labels', 'qa', 'splits']:
        (NEW_GOLD / sub).mkdir(parents=True, exist_ok=True)
    for image_id, (src, label) in built_labels.items():
        shutil.copy2(src, NEW_GOLD / 'source_annotations' / src.name)
        dump(NEW_GOLD / 'labels' / src.name, label)

    for split in ['train', 'val', 'test']:
        for subset in ['all_reviewed', 'structure_passed']:
            ids = [r['image_id'] for r in rows if r['split'] == split and (subset == 'all_reviewed' or r['issue_count'] == 0)]
            (NEW_GOLD / 'splits' / f'{subset}_{split}.txt').write_text('\n'.join(ids) + '\n', encoding='utf-8')

    with (NEW_GOLD / 'qa/per_image_audit.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    dump(NEW_GOLD / 'qa/flags.json', flags)
    dump(NEW_GOLD / 'manifest.json', manifest)
    stats = {
        'captured_at': now.isoformat(),
        'snapshot_directory': str(NEW_GOLD),
        'parent_release': 'reviewed_curves_gold_v1_20261025',
        'changed_samples_vs_gold_v1': diff_vs_gold_v1,
        'images': len(rows),
        'human_confirmed_images': len(rows),
        'instances': sum(r['instances'] for r in rows),
        'visible_fragments': sum(r['fragments'] for r in rows),
        'bezier_pieces': sum(r['bezier_pieces'] for r in rows),
        'reviewed_split_counts': dict(collections.Counter(r['split'] for r in rows)),
        'issue_images': issue_imgs,
        'warning_images': warning_imgs,
        'structure_passed_images': sum(r['issue_count'] == 0 for r in rows),
        'structure_passed_split_counts': dict(collections.Counter(r['split'] for r in rows if r['issue_count'] == 0)),
        'source_files_unchanged': all(sha256(REV / 'annotations' / (i + '.json')) == h for i, h in hashes.items()),
        'research_acceptance': 'human_reviewed_and_automated_structure_checked; not independent full semantic visual audit',
    }
    dump(NEW_GOLD / 'qa/summary.json', stats)

    changed_desc = ', '.join(f"#{c['sample_index']} {c['image_id']} ({c['split']})" for c in diff_vs_gold_v1) or '无'
    (NEW_GOLD / 'README_验收结果.md').write_text(f'''# 人工曲线标签 gold v1.1（2026-12-15 更新冻结版）

冻结日期：2026-12-15。基于 `reviewed_curves_gold_v1_20261025` 升级，旧版目录原封不动保留。

- 100 张均人工确认并通过自动格式/几何检查（0 错误，{len(warning_imgs)} 警告）；划分保持 64 训练 / 22 验证 / 14 测试。
- 聚合统计：{stats['instances']} 个图内物理实例、{stats['visible_fragments']} 个可见片段、{stats['bezier_pieces']} 段编辑器拟合 Bézier。
- 相对 gold v1 变更样本：{changed_desc}（其余 {100 - len(diff_vs_gold_v1)} 张与 gold v1 逐字节一致）。
- 路径已适配至当前工作目录 `{ROOT}`；测试集 14 张仅做结构检查与快照留存，不导出至 train/val 训练目录。
''', encoding='utf-8')

    release_files = {
        str(p.relative_to(NEW_GOLD)).replace('\\', '/'): sha256(p)
        for p in sorted(NEW_GOLD.rglob('*')) if p.is_file()
    }
    dump(NEW_GOLD / 'release_sha256.json', release_files)

    # Pass 2: Export train/val M2 labels (64 train + 22 val, NEVER reading 14 test geometry)
    selected = 'adaptive_floor1'
    export_dir = NEW_M2 / 'labels_train_val'
    export_dir.mkdir(parents=True, exist_ok=True)
    exported_ids = {'train': [], 'val': []}
    max_k = 0
    max_f = 0
    max_q = 0

    for m in manifest:
        if m['split'] not in ('train', 'val'):
            continue
        image_id = m['image_id']
        d = json.loads((NEW_GOLD / m['label_file']).read_text(encoding='utf-8'))
        diag = float(np.hypot(d['width'], d['height']))
        max_q = max(max_q, len(d['instances']))
        exported_ids[d['split']].append(image_id)

        dest = {k: v for k, v in d.items() if k not in ['instances', 'source_annotation_path']}
        dest.update(
            schema_version='powerline_m2_1.0',
            source_gold_label=str(NEW_GOLD / 'labels' / (image_id + '.json')),
            instances=[],
        )
        for inst in d['instances']:
            max_f = max(max_f, len(inst['fragments']))
            ii = {k: v for k, v in inst.items() if k != 'fragments'}
            ii['fragments'] = []
            for f in inst['fragments']:
                p = clean(f['polyline_xy'])
                reverse = tuple(p[-1][::-1]) < tuple(p[0][::-1])
                if reverse:
                    p = p[::-1].copy()
                refdist = PolylineDistance(p)
                ff = {k: v for k, v in f.items() if k not in ['bezier_segments', 'polyline_xy']}
                ff.update(polyline_xy=p.tolist(), source_direction_reversed=bool(reverse), representations={})
                for name, kind, value in [
                    ('polyline_16', 'polyline', 16),
                    ('bezier_4', 'fixed_bezier', 4),
                    (selected, 'adaptive_floor', 0.002),
                ]:
                    q, cps, _, k = representation(p, kind, value, diag)
                    err = metrics(p, q, refdist=refdist)
                    if name == selected:
                        max_k = max(max_k, k)
                    if cps is None:
                        ff['representations'][name] = {
                            'points_xy': q.tolist(),
                            'points_normalized': (q / [d['width'] - 1, d['height'] - 1]).tolist(),
                        }
                    else:
                        cps_arr = np.asarray(cps)
                        shared = np.vstack([cps_arr[0, 0:1]] + [cp[1:] for cp in cps_arr])
                        assert all(np.allclose(a[-1], b[0]) for a, b in zip(cps_arr[:-1], cps_arr[1:]))
                        ff['representations'][name] = {
                            'K': len(cps_arr),
                            'control_points_xy': cps_arr.tolist(),
                            'shared_points_xy': shared.tolist(),
                            'shared_points_normalized': (shared / [d['width'] - 1, d['height'] - 1]).tolist(),
                            'max_reconstruction_error_px': float(err['max_px']),
                        }
                ii['fragments'].append(ff)
            dest['instances'].append(ii)
        dump(export_dir / (image_id + '.json'), dest)

    for split in ['train', 'val']:
        (NEW_M2 / f'{split}.txt').write_text('\n'.join(exported_ids[split]) + '\n', encoding='utf-8')

    # Re-verify old gold v1 untouched
    assert all(sha256(OLD_GOLD / p) == h for p, h in old_release_hashes.items())
    export_summary = {
        'created_at': now.isoformat(),
        'gold_release': str(NEW_GOLD),
        'labels_train_val': str(export_dir),
        'train_images': len(exported_ids['train']),
        'val_images': len(exported_ids['val']),
        'test_labels_exported': 0,
        'test_geometry_read_for_export': False,
        'changed_samples_vs_gold_v1': diff_vs_gold_v1,
        'observed_train_val_max_K': max_k,
        'observed_max_fragments_per_instance': max_f,
        'observed_max_instances_per_image': max_q,
        'old_gold_v1_untouched': True,
        'warnings_count': len(warning_imgs),
    }
    dump(NEW_M2 / 'export_summary.json', export_summary)
    print(json.dumps(export_summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
