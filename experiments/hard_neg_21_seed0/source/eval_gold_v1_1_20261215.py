"""Re-evaluate saved B0 (3 seeds) and fullmask pilot checkpoints on gold v1.1 val (22 images).

Does not modify any historical experiment directory or labels; never reads test geometry.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

from data import ROOT, LABELS, sha256
from local_data import load_documents, LocalStore
from local_model import LocalDetector
from local_focus import evaluate
from local_ablation import extra_metrics
from local_run import dump
from b0_freeze import set_seed
from train import protected_hashes

OUT = ROOT / 'experiments/eval_goldv1_1_20261215'

MODELS = [
    ('B0_seed0', ROOT / 'experiments/b0_freeze_20261109/seed0_a/phase2.pt', ROOT / 'experiments/b0_freeze_20261109/seed0_a/final_summary.json'),
    ('B0_seed1', ROOT / 'experiments/b0_freeze_20261109/seed1/phase2.pt', ROOT / 'experiments/b0_freeze_20261109/seed1/final_summary.json'),
    ('B0_seed2', ROOT / 'experiments/b0_freeze_20261109/seed2/phase2.pt', ROOT / 'experiments/b0_freeze_20261109/seed2/final_summary.json'),
    ('small_mask_control_seed0', ROOT / 'experiments/fullmask_20261109/small_mask_control/fine_phase2.pt', ROOT / 'experiments/fullmask_20261109/small_mask_control/final_summary.json'),
    ('full_mask_seed0', ROOT / 'experiments/fullmask_20261109/full_mask/fine_phase2.pt', ROOT / 'experiments/fullmask_20261109/full_mask/final_summary.json'),
]


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    assert not OUT.exists(), f'Refusing to overwrite existing eval directory: {OUT}'
    OUT.mkdir(parents=True)

    set_seed(0)
    before = protected_hashes()
    dump(OUT / 'protected_before.json', before)

    docs, manifest = load_documents()
    dump(OUT / 'manifest.json', manifest)
    dump(OUT / 'environment.json', {
        'python': sys.version,
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0),
        'labels_dir': str(LABELS),
        'deterministic': True,
    })

    store = LocalStore(docs, OUT / 'val_target_cache')
    results = {}
    comparison = {}
    t0 = time.time()

    for name, ckpt, old_summary_path in MODELS:
        assert ckpt.exists(), f'Missing checkpoint: {ckpt}'
        m = LocalDetector(False).cuda()
        m.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        m.eval()
        dest = OUT / name / 'val'
        res = evaluate(m, docs['val'], store, dest)
        res['focused'] = extra_metrics(dest)
        res['checkpoint'] = str(ckpt.relative_to(ROOT)).replace('\\', '/')
        res['checkpoint_sha256'] = sha256(ckpt)
        dump(OUT / name / 'final_summary.json', res)
        results[name] = res

        old = read(old_summary_path)
        old_rows = read(old_summary_path.parent / 'val/rows.json')
        new_rows = read(dest / 'rows.json')
        old_487 = next(r for r in old_rows if r['image_id'] == '487_20240518_230214_2_0_2_1')
        new_487 = next(r for r in new_rows if r['image_id'] == '487_20240518_230214_2_0_2_1')
        comparison[name] = {
            'gold_v1': {
                'precision4': old['precision4'],
                'recall4': old['recall4'],
                'short_recall4': old['short_recall4'],
                'near_total_misses': old['near_total_misses'],
                'majority_misses': old['majority_misses'],
                'empty_false_paths': old['empty_false_paths'],
                'empty_arc_length_px': old['focused']['empty_arc_length_px'],
            },
            'gold_v1_1': {
                'precision4': res['precision4'],
                'recall4': res['recall4'],
                'short_recall4': res['short_recall4'],
                'near_total_misses': res['near_total_misses'],
                'majority_misses': res['majority_misses'],
                'empty_false_paths': res['empty_false_paths'],
                'empty_arc_length_px': res['focused']['empty_arc_length_px'],
            },
            'image_487_delta': {
                'old_gt_points': old_487['gt_points'],
                'new_gt_points': new_487['gt_points'],
                'old_recall4': old_487['gt_covered4'] / max(1, old_487['gt_points']),
                'new_recall4': new_487['gt_covered4'] / max(1, new_487['gt_points']),
                'old_precision4': old_487['pred_correct4'] / max(1, old_487['pred_points']),
                'new_precision4': new_487['pred_correct4'] / max(1, new_487['pred_points']),
            },
        }
        del m
        torch.cuda.empty_cache()

    b0_names = ['B0_seed0', 'B0_seed1', 'B0_seed2']
    b0_stats = {}
    for key in ['precision4', 'recall4', 'short_recall4', 'empty_false_paths']:
        vals = [results[n][key] for n in b0_names]
        b0_stats[key] = {'mean': float(np.mean(vals)), 'std_sample': float(np.std(vals, ddof=1)), 'values': vals}
    arc_vals = [results[n]['focused']['empty_arc_length_px'] for n in b0_names]
    b0_stats['empty_arc_length_px'] = {'mean': float(np.mean(arc_vals)), 'std_sample': float(np.std(arc_vals, ddof=1)), 'values': arc_vals}

    after = protected_hashes()
    assert before == after, 'Protected hashes changed during evaluation!'
    elapsed = time.time() - t0

    dump(OUT / 'comparison_v1_vs_v1_1.json', {'models': comparison, 'B0_three_seed_v1_1': b0_stats, 'elapsed_s': elapsed})
    dump(OUT / 'audit.json', {
        'protected_count': len(before),
        'protected_unchanged': True,
        'test_geometry_read': False,
        'labels_dir': str(LABELS),
        'elapsed_s': elapsed,
    })

    lines = [
        '# gold v1.1 验证集重评报告（2026-12-15）',
        '',
        '使用已保存的历史最终权重（未重新训练），在更新了 `val` 样本 `487_20240518_230214_2_0_2_1` 后的新版 `gold_v1_1_20261215`（22 张验证集）上按相同协议（无连接、阈值 0.35、最短路径 12px）重新推理评估。测试集 14 张未读取。',
        '',
        '## 新版 gold v1.1 指标汇总（括号内为相对旧 gold v1 的变化）',
        '',
        '| 模型 | 4px 精确率 | 4px 覆盖 | 短线覆盖 | 近全漏 / <半覆盖实例 | 空图假路径 / 弧长 px |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name in [x[0] for x in MODELS]:
        o = comparison[name]['gold_v1']
        n = comparison[name]['gold_v1_1']
        dp = 100 * (n['precision4'] - o['precision4'])
        dr = 100 * (n['recall4'] - o['recall4'])
        ds = 100 * (n['short_recall4'] - o['short_recall4'])
        lines.append(
            f"| {name} | {n['precision4']:.2%} ({dp:+.2f}%) | {n['recall4']:.2%} ({dr:+.2f}%) | "
            f"{n['short_recall4']:.2%} ({ds:+.2f}%) | {n['near_total_misses']}/{n['majority_misses']} | "
            f"{n['empty_false_paths']}/{n['empty_arc_length_px']:.1f} |"
        )

    lines += [
        '',
        '## B0 三种子均值 ± 样本标准差（gold v1.1）',
        '',
        f"- 4px 精确率：`{b0_stats['precision4']['mean']:.2%} ± {b0_stats['precision4']['std_sample']:.2%}`",
        f"- 4px 覆盖：`{b0_stats['recall4']['mean']:.2%} ± {b0_stats['recall4']['std_sample']:.2%}`",
        f"- 短线覆盖：`{b0_stats['short_recall4']['mean']:.2%} ± {b0_stats['short_recall4']['std_sample']:.2%}`",
        f"- 空图假路径：`{b0_stats['empty_false_paths']['mean']:.2f} ± {b0_stats['empty_false_paths']['std_sample']:.2f}`",
        f"- 空图假弧长：`{b0_stats['empty_arc_length_px']['mean']:.1f} ± {b0_stats['empty_arc_length_px']['std_sample']:.1f} px`",
        '',
        '## 单图 `487_20240518_230214_2_0_2_1` 变化',
        '',
        '| 模型 | GT 采样点数（旧→新） | 4px 精确率（旧→新） | 4px 覆盖（旧→新） |',
        '|---|---:|---:|---:|',
    ]
    for name in [x[0] for x in MODELS]:
        d487 = comparison[name]['image_487_delta']
        lines.append(
            f"| {name} | {d487['old_gt_points']} → {d487['new_gt_points']} | "
            f"{d487['old_precision4']:.2%} → {d487['new_precision4']:.2%} | "
            f"{d487['old_recall4']:.2%} → {d487['new_recall4']:.2%} |"
        )
    lines += [
        '',
        f'受保护文件 {len(before)} 份校验前后哈希全部一致；耗时 {elapsed:.1f}s。',
    ]
    (OUT / 'gold_v1_1_重评报告.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'complete': True, 'out': str(OUT), 'elapsed_s': elapsed, 'B0_three_seed_v1_1': b0_stats}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
