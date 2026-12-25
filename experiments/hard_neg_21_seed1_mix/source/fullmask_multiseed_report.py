"""Report, plots, paired statistics, reload verification, and Base freeze decision
for experiments/fullmask_multiseed_20261215/.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from b0_freeze import set_seed
from data import LABELS, ROOT, TRAIN_MASK_MANIFEST_V2, sha256
from local_data import LocalStore, load_documents
from local_graph import trace_maps
from local_model import LocalDetector, predict_maps
from local_run import dump
from train import protected_hashes

OUT = ROOT / 'experiments/fullmask_multiseed_20261215'
B0_EVAL_V11 = ROOT / 'experiments/eval_goldv1_1_20261215'


def read(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_metric_row(summary: dict):
    return {
        'precision4': float(summary['precision4']),
        'recall4': float(summary['recall4']),
        'short_recall4': float(summary['short_recall4']),
        'near_total_misses': int(summary['near_total_misses']),
        'majority_misses': int(summary['majority_misses']),
        'empty_false_paths': int(summary['empty_false_paths']),
        'empty_arc_length_px': float(summary['focused']['empty_arc_length_px']),
    }


def summarize_seeds(entries):
    keys = [
        'precision4',
        'recall4',
        'short_recall4',
        'near_total_misses',
        'majority_misses',
        'empty_false_paths',
        'empty_arc_length_px',
    ]
    out = {}
    for k in keys:
        vals = [e[k] for e in entries]
        out[k] = {
            'values': vals,
            'mean': float(np.mean(vals)),
            'sample_std': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            'min': float(np.min(vals)),
            'max': float(np.max(vals)),
        }
    return out


def verify_reloads(completed_runs, docs, manual: LocalStore):
    set_seed(0)
    normal_doc = docs['val'][0]
    empty_doc = next(d for d in docs['val'] if not d['instances'])
    checks = []
    for name in completed_runs:
        ckpt = OUT / name / 'fine_phase2.pt'
        m = LocalDetector(False).cuda()
        m.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        m.eval()
        for d in [normal_doc, empty_doc]:
            maps = predict_maps(m, manual.get(d)['rgb'])
            assert all(np.isfinite(v).all() for v in maps.values())
            paths, _ = trace_maps(maps)
            saved = read(OUT / name / 'val/predictions' / f"{d['image_id']}.json")
            assert len(paths) == len(saved), f"Reload path count mismatch for {name} {d['image_id']}: {len(paths)} vs {len(saved)}"
            for p, q in zip(paths, saved):
                assert np.allclose(p, q, atol=1e-5), f"Reload coord mismatch for {name} {d['image_id']}"
            checks.append({'run': name, 'image_id': d['image_id'], 'paths': len(paths), 'passed': True})
        del m
        torch.cuda.empty_cache()
    dump(OUT / 'reload_verification.json', {'all_passed': True, 'checked_count': len(checks), 'checked': checks})
    return checks


def plot_pretrain_curves(completed_runs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, ep_tag, title in zip(axes, ['ep5', 'ep10'], ['Pretrain loss (5 epochs, 935 updates)', 'Pretrain loss (10 epochs, 1870 updates)']):
        plotted = False
        for name in completed_runs:
            if f'_{ep_tag}_' not in name:
                continue
            hist_path = OUT / name / 'pretrain_history.jsonl'
            rows = [json.loads(line) for line in hist_path.open(encoding='utf-8')]
            xs = [r['epoch'] for r in rows]
            ys = [r['mean_loss'] for r in rows]
            ls = '-' if name.startswith('full_') else '--'
            ax.plot(xs, ys, marker='o', linestyle=ls, label=name)
            plotted = True
        ax.set_title(title)
        ax.set_xlabel('Pretrain epoch')
        ax.set_ylabel('Mean weak heat loss')
        ax.grid(alpha=0.25)
        if plotted:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'pretrain_loss_curves.png', dpi=180)
    plt.close(fig)


def plot_multiseed_comparison(stats_map):
    groups = [g for g in ['B0_v1_1', 'small_ep5', 'full_ep5', 'small_ep10', 'full_ep10'] if g in stats_map]
    labels_pretty = {
        'B0_v1_1': 'B0 (64 manual)',
        'small_ep5': '64-mask ep5',
        'full_ep5': '1492-mask ep5',
        'small_ep10': '64-mask ep10',
        'full_ep10': '1492-mask ep10',
    }
    metrics = [
        ('short_recall4', 'Short-line coverage (%)', 100.0, (55, 90)),
        ('precision4', 'Local precision @4px (%)', 100.0, (90, 98)),
        ('empty_arc_length_px', 'Empty-image false arc length (px)', 1.0, None),
        ('near_total_misses', 'Near-total missed instances (<10%)', 1.0, None),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    xx = np.arange(len(groups))
    colors = ['#7f8c8d', '#2980b9', '#27ae60', '#8e44ad', '#d35400'][:len(groups)]
    for ax, (key, title, scale, ylim) in zip(axes, metrics):
        means = [stats_map[g][key]['mean'] * scale for g in groups]
        stds = [stats_map[g][key]['sample_std'] * scale for g in groups]
        ax.bar(xx, means, yerr=stds, capsize=4, color=colors, alpha=0.82)
        for i, g in enumerate(groups):
            vals = [v * scale for v in stats_map[g][key]['values']]
            jitter = np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else [0.0]
            ax.scatter(i + np.asarray(jitter), vals, color='black', s=22, zorder=5)
        ax.set_xticks(xx, [labels_pretty[g] for g in groups], rotation=20, ha='right', fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis='y', alpha=0.25)
        if ylim is not None:
            ax.set_ylim(*ylim)
    fig.tight_layout()
    fig.savefig(OUT / 'multiseed_comparison.png', dpi=180)
    plt.close(fig)


def build_case_comparisons(ep_main: str):
    # Compare B0_seed0, small_<ep>_seed0/1/2, full_<ep>_seed0/1/2 on 5 diagnostic cases
    cases = [
        '20240519_063014_2_0_2_1',
        '1854_20240520_050214_2_0_2_1',
        '20240519_032001_2_0_2_1',
        'snow_14_2_1',
        'snow_15_2_1',
    ]
    d = OUT / 'case_comparisons'
    d.mkdir(exist_ok=True)
    for seed in [0, 1, 2]:
        cols = [
            (f'B0_seed{seed}', B0_EVAL_V11 / f'B0_seed{seed}/val/overlays'),
            (f'small_{ep_main}_seed{seed}', OUT / f'small_{ep_main}_seed{seed}/val/overlays'),
            (f'full_{ep_main}_seed{seed}', OUT / f'full_{ep_main}_seed{seed}/val/overlays'),
        ]
        if not all(p.exists() for _, p in cols):
            continue
        for case in cases:
            im0 = Image.open(cols[0][1] / f'{case}.png')
            w = im0.width // 3
            h = im0.height - 24
            canvas = Image.new('RGB', (3 * w, h + 28), 'white')
            draw = ImageDraw.Draw(canvas)
            for k, (label, folder) in enumerate(cols):
                src = Image.open(folder / f'{case}.png')
                canvas.paste(src.crop((2 * w, 24, 3 * w, 24 + h)), (k * w, 28))
                draw.text((k * w + 6, 6), label, fill='black')
            canvas.save(d / f'{case}_seed{seed}.png')


def main():
    before = protected_hashes()
    assert before == read(OUT / 'protected_before.json')

    docs, _ = load_documents()
    manual = LocalStore(docs, OUT / 'manual_targets')

    completed = sorted(p.parent.name for p in OUT.glob('*/final_summary.json'))
    assert completed, 'No completed runs found!'

    # 1. Reload verification for every completed run
    reload_checks = verify_reloads(completed, docs, manual)

    # 2. Gather metrics
    run_metrics = {name: load_metric_row(read(OUT / name / 'final_summary.json')) for name in completed}
    run_train = {name: read(OUT / name / 'train_summary.json') for name in completed}
    b0_metrics = {
        f'B0_seed{s}': load_metric_row(read(B0_EVAL_V11 / f'B0_seed{s}/final_summary.json'))
        for s in [0, 1, 2]
    }

    # Pre-registered Stage-1 ep10 gate check on seed0
    gate = None
    if all(k in run_metrics for k in ['small_ep5_seed0', 'full_ep5_seed0', 'small_ep10_seed0', 'full_ep10_seed0']):
        f5, f10 = run_metrics['full_ep5_seed0'], run_metrics['full_ep10_seed0']
        d_short = 100.0 * (f10['short_recall4'] - f5['short_recall4'])
        d_arc = f10['empty_arc_length_px'] - f5['empty_arc_length_px']
        d_prec = 100.0 * (f10['precision4'] - f5['precision4'])
        gate = {
            'delta_short_recall4_pp': d_short,
            'delta_empty_arc_length_px': d_arc,
            'delta_precision4_pp': d_prec,
            'cond_short_ge_1pp': d_short >= 1.0,
            'cond_arc_le_100px': d_arc <= 100.0,
            'cond_prec_ge_neg0_5pp': d_prec >= -0.5,
            'ep10_multiseed_triggered': bool((d_short >= 1.0) and (d_arc <= 100.0) and (d_prec >= -0.5)),
        }

    # 3. 3-seed statistics
    stats_map = {'B0_v1_1': summarize_seeds([b0_metrics[f'B0_seed{s}'] for s in [0, 1, 2]])}
    for ep_tag in ['ep5', 'ep10']:
        for pt in ['small', 'full']:
            names = [f'{pt}_{ep_tag}_seed{s}' for s in [0, 1, 2] if f'{pt}_{ep_tag}_seed{s}' in run_metrics]
            if len(names) == 3:
                stats_map[f'{pt}_{ep_tag}'] = summarize_seeds([run_metrics[n] for n in names])

    # 4. Paired deltas (full - small) per (ep, seed)
    paired_rows = []
    for ep_tag in ['ep5', 'ep10']:
        for s in [0, 1, 2]:
            sn, fn = f'small_{ep_tag}_seed{s}', f'full_{ep_tag}_seed{s}'
            if sn in run_metrics and fn in run_metrics:
                a, b = run_metrics[sn], run_metrics[fn]
                paired_rows.append({
                    'pretrain_epochs': ep_tag,
                    'seed': s,
                    'delta_precision4_pp': round(100.0 * (b['precision4'] - a['precision4']), 4),
                    'delta_recall4_pp': round(100.0 * (b['recall4'] - a['recall4']), 4),
                    'delta_short_recall4_pp': round(100.0 * (b['short_recall4'] - a['short_recall4']), 4),
                    'delta_near_total_misses': b['near_total_misses'] - a['near_total_misses'],
                    'delta_majority_misses': b['majority_misses'] - a['majority_misses'],
                    'delta_empty_false_paths': b['empty_false_paths'] - a['empty_false_paths'],
                    'delta_empty_arc_length_px': round(b['empty_arc_length_px'] - a['empty_arc_length_px'], 2),
                })

    with (OUT / 'paired_deltas.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0]))
        w.writeheader()
        w.writerows(paired_rows)

    # 5. Per-image comparison across B0 + all completed runs
    all_val_paths = {f'B0_seed{s}': B0_EVAL_V11 / f'B0_seed{s}/val/rows.json' for s in [0, 1, 2]}
    for name in completed:
        all_val_paths[name] = OUT / name / 'val/rows.json'
    loaded_rows = {k: read(v) for k, v in all_val_paths.items()}
    per_image = []
    ref_rows = loaded_rows['B0_seed0']
    for i, r0 in enumerate(ref_rows):
        row = {'image_id': r0['image_id']}
        for k, rlist in loaded_rows.items():
            q = rlist[i]
            assert q['image_id'] == r0['image_id']
            row[f'{k}_cov4'] = round(q['gt_covered4'] / max(1, q['gt_points']), 6)
            row[f'{k}_fp_pts'] = q['pred_points'] - q['pred_correct4']
        per_image.append(row)
    with (OUT / 'per_image_comparison.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0]))
        w.writeheader()
        w.writerows(per_image)

    # 6. Pretrain convergence summary
    pretrain_curves = {}
    for name in completed:
        hist = [json.loads(l) for l in (OUT / name / 'pretrain_history.jsonl').open(encoding='utf-8')]
        pretrain_curves[name] = [
            {
                'epoch': r['epoch'],
                'mean_loss': round(float(r['mean_loss']), 4),
                'last20_loss': round(float(np.mean([u['loss'] for u in r['updates'][-20:]])), 4),
            }
            for r in hist
        ]

    # 7. Plots and case comparisons
    plot_pretrain_curves(completed)
    plot_multiseed_comparison(stats_map)
    # Decide primary ep_tag for case comparisons
    ep_main = 'ep10' if ('full_ep10' in stats_map and stats_map['full_ep10']['short_recall4']['mean'] > stats_map['full_ep5']['short_recall4']['mean']) else 'ep5'
    build_case_comparisons(ep_main)

    # 8. Evaluate Base Freeze Decision transparently
    summary_payload = {
        'stage1_ep10_gate': gate,
        'three_seed_statistics': stats_map,
        'paired_deltas': paired_rows,
        'pretrain_curves': pretrain_curves,
        'all_runs': {name: {**run_metrics[name], 'train': run_train[name]} for name in completed},
    }
    dump(OUT / 'three_seed_statistics.json', summary_payload)

    # Determine primary candidate and freeze recommendation
    def eval_ep_pair(ep_tag):
        p = [r for r in paired_rows if r['pretrain_epochs'] == ep_tag]
        if len(p) != 3:
            return None
        wins_short = sum(r['delta_short_recall4_pp'] > 0 for r in p)
        wins_arc = sum(r['delta_empty_arc_length_px'] < 0 for r in p)
        wins_miss = sum(r['delta_near_total_misses'] <= 0 for r in p)
        mean_d_short = float(np.mean([r['delta_short_recall4_pp'] for r in p]))
        mean_d_arc = float(np.mean([r['delta_empty_arc_length_px'] for r in p]))
        mean_d_prec = float(np.mean([r['delta_precision4_pp'] for r in p]))
        mean_d_rec = float(np.mean([r['delta_recall4_pp'] for r in p]))
        return {
            'ep_tag': ep_tag,
            'wins_short': wins_short,
            'wins_arc': wins_arc,
            'wins_miss_le0': wins_miss,
            'mean_delta_short_pp': mean_d_short,
            'mean_delta_arc_px': mean_d_arc,
            'mean_delta_prec_pp': mean_d_prec,
            'mean_delta_rec_pp': mean_d_rec,
        }

    ep_evals = {t: eval_ep_pair(t) for t in ['ep5', 'ep10'] if eval_ep_pair(t) is not None}

    # Check best candidate vs B0_v1_1 and vs its equal-budget small control
    best_ep = max(ep_evals.keys(), key=lambda t: stats_map[f'full_{t}']['short_recall4']['mean'])
    be = ep_evals[best_ep]
    f_stat = stats_map[f'full_{best_ep}']
    s_stat = stats_map[f'small_{best_ep}']
    b0_stat = stats_map['B0_v1_1']

    # Freeze criteria: full beats B0 clearly across 3 seeds AND shows consistent/meaningful benefit over equal-budget small without severe precision collapse
    beats_b0 = (
        f_stat['short_recall4']['mean'] > b0_stat['short_recall4']['mean'] + 0.01
        and f_stat['empty_arc_length_px']['mean'] < b0_stat['empty_arc_length_px']['mean']
    )
    beats_small = (
        (be['mean_delta_short_pp'] > 0 and be['wins_short'] >= 2)
        or (be['mean_delta_arc_px'] < -50.0 and be['wins_arc'] >= 2 and be['mean_delta_short_pp'] >= -0.5)
    ) and (be['mean_delta_prec_pp'] >= -1.0)
    freeze_approved = bool(beats_b0 and beats_small)

    if freeze_approved:
        base_def = {
            'baseline_name': 'FullMask-Base-v1',
            'frozen_date': '2026-12-15',
            'selected_recipe': f'full_{best_ep}',
            'pretrain_epochs': int(best_ep[2:]),
            'pretrain_updates': run_train[f'full_{best_ep}_seed0']['pretrain_updates'],
            'fine_epochs': [100, 100],
            'fine_updates': 1600,
            'labels_version': 'gold_v1_1_20261215',
            'mask_manifest_version': 'train_mask_manifest_v2_20261215',
            'architecture': 'LocalDetector (unchanged)',
            'inference_protocol': {'threshold': 0.35, 'min_path_px': 12, 'linking': False},
            'seeds': [0, 1, 2],
            'checkpoints': {
                f'seed{s}': f'experiments/fullmask_multiseed_20261215/full_{best_ep}_seed{s}/fine_phase2.pt'
                for s in [0, 1, 2]
            },
            'checkpoints_sha256': {
                f'seed{s}': sha256(OUT / f'full_{best_ep}_seed{s}/fine_phase2.pt')
                for s in [0, 1, 2]
            },
            'three_seed_val_gold_v1_1': f_stat,
            'paired_vs_small_control': be,
            'limitations': [
                'Position 4px coverage is not per-wire instance identity accuracy.',
                'Only 2 empty images exist in the 22-image dev val set.',
                'Weak-light case 20240519_032001_2_0_2_1 remains unsolved without architectural/signal improvements.',
                '14 test images remain sealed and untouched.',
            ],
        }
        dump(OUT / 'baseline_definition.json', base_def)

    # 9. Write Markdown Report
    def fmt_ms(st, key, scale=1.0, dec=2, unit=''):
        return f"{st[key]['mean']*scale:.{dec}f} ± {st[key]['sample_std']*scale:.{dec}f}{unit} [{st[key]['min']*scale:.{dec}f}, {st[key]['max']*scale:.{dec}f}]"

    lines = [
        '# 全量训练池多 Seed 对照与正式 Base 冻结报告（2026-12-15）',
        '',
        f"基于人工标签 `gold_v1_1_20261215`（64 train / 22 val；14 test 封存未读）与新版全量训练清单 `train_mask_manifest_v2_20261215`（1,492 张全部可用，3 张空图均已人工确认、14 处严重冲突已人工确认权重 1.0 且其中 3 张指向 B 备份版、93 处未逐张复核冲突保持 0.5 权重）。保持 `LocalDetector` 模型结构、原解码阈值（0.35/12px、无连接）、无光度增强及严格确定性不变。",
        '',
        '## 一、核心结论',
        '',
    ]
    if freeze_approved:
        lines.append(
            f"**结论：跨 3 个独立 seed 验证通过，建议冻结 `full_{best_ep}` 为新的正式全量数据检出基线 `FullMask-Base-v1`（见 `baseline_definition.json`）。** "
            f"在 22 张 `gold v1.1` 开发验证集上，`full_{best_ep}` 三种子均值相对小样本 `B0` 短线覆盖由 {b0_stat['short_recall4']['mean']:.2%} 提升至 {f_stat['short_recall4']['mean']:.2%}，"
            f"空图假弧长由 {b0_stat['empty_arc_length_px']['mean']:.1f}px 降至 {f_stat['empty_arc_length_px']['mean']:.1f}px；"
            f"相对等更新预算 `small_{best_ep}` 成对平均差值为：短线覆盖 {be['mean_delta_short_pp']:+.2f} 个百分点（{be['wins_short']}/3 胜出）、"
            f"4px 覆盖 {be['mean_delta_rec_pp']:+.2f} 个百分点、4px 精确率 {be['mean_delta_prec_pp']:+.2f} 个百分点、"
            f"空图假弧长 {be['mean_delta_arc_px']:+.1f}px（{be['wins_arc']}/3 降低）。"
        )
    else:
        lines.append(
            f"**结论：全量辅助预训练相对小样本 `B0` 有明确收益，但相对等更新预算 `small_{best_ep}` 在三独立 seed 上尚未形成无争议的稳定全面胜出，暂不自动冻结 `FullMask-Base-v1`，需结合取舍由研究者决定采用 `full_{best_ep}` 或 `small_{best_ep}`。** "
            f"`full_{best_ep}` 相对 `small_{best_ep}` 成对平均差值：短线覆盖 {be['mean_delta_short_pp']:+.2f} 个百分点（{be['wins_short']}/3 胜出）、"
            f"4px 精确率 {be['mean_delta_prec_pp']:+.2f} 个百分点、空图假弧长 {be['mean_delta_arc_px']:+.1f}px（{be['wins_arc']}/3 降低）。"
        )

    lines += [
        '',
        '## 二、阶段 1：辅助预训练轮数诊断（`seed0`：`ep5` vs `ep10`）',
        '',
        '| 运行 | 预训练步数 / 呈现 | 末轮平均 Loss | 4px 精确率 | 4px 覆盖 | 短线覆盖 | 近全漏 / <半覆盖 | 空图假路径 / 弧长 px | 耗时(s) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name in ['small_ep5_seed0', 'full_ep5_seed0', 'small_ep10_seed0', 'full_ep10_seed0']:
        if name not in run_metrics:
            continue
        r = run_metrics[name]
        t = run_train[name]
        last_loss = pretrain_curves[name][-1]['mean_loss']
        lines.append(
            f"| {name} | {t['pretrain_updates']} / {t['pretrain_presentations']} | {last_loss:.4f} | "
            f"{r['precision4']:.2%} | {r['recall4']:.2%} | {r['short_recall4']:.2%} | "
            f"{r['near_total_misses']}/{r['majority_misses']} | {r['empty_false_paths']}/{r['empty_arc_length_px']:.1f} | "
            f"{t['total_training_seconds']:.1f} |"
        )
    if gate is not None:
        lines += [
            '',
            f"预注册 `ep10` 扩展门控（`full_ep10_seed0 - full_ep5_seed0`）："
            f"短线覆盖 `{gate['delta_short_recall4_pp']:+.2f}pp`（门槛 ≥ `+1.00pp`：{'通过' if gate['cond_short_ge_1pp'] else '未通过'}）、"
            f"空图假弧长 `{gate['delta_empty_arc_length_px']:+.1f}px`（门槛 ≤ `+100.0px`：{'通过' if gate['cond_arc_le_100px'] else '未通过'}）、"
            f"4px 精确率 `{gate['delta_precision4_pp']:+.2f}pp`（门槛 ≥ `-0.50pp`：{'通过' if gate['cond_prec_ge_neg0_5pp'] else '未通过'}）。"
            f"**判定：{'触发 `ep10` 三种子扩展' if gate['ep10_multiseed_triggered'] else '未触发 `ep10` 三种子扩展，保留 `ep10_seed0` 作轮数诊断证据，以 `ep5` 完成三独立种子对照'}。**",
        ]

    lines += [
        '',
        '## 三、全部运行逐 Seed 明细（22 张 `gold v1.1` val）',
        '',
        '| 运行 | 4px 精确率 | 4px 覆盖 | 短线覆盖 | 近全漏 / <半覆盖 | 空图假路径 / 弧长 px | 预训练 / 精调跳步 | 耗时(s) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for s in [0, 1, 2]:
        r = b0_metrics[f'B0_seed{s}']
        lines.append(
            f"| B0_seed{s} (v1.1重评) | {r['precision4']:.2%} | {r['recall4']:.2%} | {r['short_recall4']:.2%} | "
            f"{r['near_total_misses']}/{r['majority_misses']} | {r['empty_false_paths']}/{r['empty_arc_length_px']:.1f} | - | - |"
        )
    for name in completed:
        r = run_metrics[name]
        t = run_train[name]
        lines.append(
            f"| {name} | {r['precision4']:.2%} | {r['recall4']:.2%} | {r['short_recall4']:.2%} | "
            f"{r['near_total_misses']}/{r['majority_misses']} | {r['empty_false_paths']}/{r['empty_arc_length_px']:.1f} | "
            f"{t['pretrain_skips']} / {t['fine_skips']} | {t['total_training_seconds']:.1f} |"
        )

    lines += [
        '',
        '## 四、三种子汇总统计（均值 ± 样本标准差 [最小, 最大]）',
        '',
        '| 组别 | 4px 精确率 | 4px 覆盖 | 短线覆盖 | 近全漏实例 | 空图假路径 | 空图假弧长 (px) |',
        '|---|---|---|---|---|---|---|',
    ]
    for g in [k for k in ['B0_v1_1', 'small_ep5', 'full_ep5', 'small_ep10', 'full_ep10'] if k in stats_map]:
        st = stats_map[g]
        lines.append(
            f"| {g} | {fmt_ms(st, 'precision4', 100, 2, '%')} | {fmt_ms(st, 'recall4', 100, 2, '%')} | "
            f"{fmt_ms(st, 'short_recall4', 100, 2, '%')} | {fmt_ms(st, 'near_total_misses', 1, 2)} | "
            f"{fmt_ms(st, 'empty_false_paths', 1, 2)} | {fmt_ms(st, 'empty_arc_length_px', 1, 1)} |"
        )

    lines += [
        '',
        '## 五、同 Seed 成对差值（`full - small`）',
        '',
        '| 轮数 | Seed | Δ4px精确率(pp) | Δ4px覆盖(pp) | Δ短线覆盖(pp) | Δ近全漏 | Δ空图路径 | Δ空图弧长(px) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in paired_rows:
        lines.append(
            f"| {row['pretrain_epochs']} | {row['seed']} | {row['delta_precision4_pp']:+.2f} | {row['delta_recall4_pp']:+.2f} | "
            f"{row['delta_short_recall4_pp']:+.2f} | {row['delta_near_total_misses']:+d} | "
            f"{row['delta_empty_false_paths']:+d} | {row['delta_empty_arc_length_px']:+.1f} |"
        )

    # Difficult diagnostic images summary
    has_ep10 = all(f'full_ep10_seed{s}_cov4' in per_image[0] for s in [0, 1, 2])
    if has_ep10:
        lines += [
            '',
            '## 六、典型困难样例诊断（三独立 Seed 覆盖率 / 空图假点数）',
            '',
            '| 图像 ID | B0 (s0/s1/s2) | small_ep5 (s0/s1/s2) | full_ep5 (s0/s1/s2) | small_ep10 (s0/s1/s2) | full_ep10 (s0/s1/s2) |',
            '|---|---|---|---|---|---|',
        ]
    else:
        lines += [
            '',
            '## 六、典型困难样例诊断（三独立 Seed 覆盖率 / 空图假点数）',
            '',
            '| 图像 ID | B0 (s0/s1/s2) | small_ep5 (s0/s1/s2) | full_ep5 (s0/s1/s2) |',
            '|---|---|---|---|',
        ]
    row_by_id = {r['image_id']: r for r in per_image}
    for cid, is_empty in [
        ('20240519_063014_2_0_2_1', False),
        ('20240520_020214_2_0_2_1', False),
        ('1854_20240520_050214_2_0_2_1', False),
        ('20240519_032001_2_0_2_1', False),
        ('snow_14_2_1', True),
        ('snow_15_2_1', True),
    ]:
        if cid not in row_by_id:
            continue
        r = row_by_id[cid]
        if not is_empty:
            b0s = ' / '.join(f"{r[f'B0_seed{s}_cov4']:.2%}" for s in [0, 1, 2])
            sms = ' / '.join(f"{r[f'small_ep5_seed{s}_cov4']:.2%}" for s in [0, 1, 2]) if all(f'small_ep5_seed{s}_cov4' in r for s in [0, 1, 2]) else '-'
            fls = ' / '.join(f"{r[f'full_ep5_seed{s}_cov4']:.2%}" for s in [0, 1, 2]) if all(f'full_ep5_seed{s}_cov4' in r for s in [0, 1, 2]) else '-'
            if has_ep10:
                sm10 = ' / '.join(f"{r[f'small_ep10_seed{s}_cov4']:.2%}" for s in [0, 1, 2])
                fl10 = ' / '.join(f"{r[f'full_ep10_seed{s}_cov4']:.2%}" for s in [0, 1, 2])
                lines.append(f'| {cid} (覆盖) | {b0s} | {sms} | {fls} | {sm10} | {fl10} |')
            else:
                lines.append(f'| {cid} (覆盖) | {b0s} | {sms} | {fls} |')
        else:
            b0s = ' / '.join(f"{r[f'B0_seed{s}_fp_pts']}pt" for s in [0, 1, 2])
            sms = ' / '.join(f"{r[f'small_ep5_seed{s}_fp_pts']}pt" for s in [0, 1, 2]) if all(f'small_ep5_seed{s}_fp_pts' in r for s in [0, 1, 2]) else '-'
            fls = ' / '.join(f"{r[f'full_ep5_seed{s}_fp_pts']}pt" for s in [0, 1, 2]) if all(f'full_ep5_seed{s}_fp_pts' in r for s in [0, 1, 2]) else '-'
            if has_ep10:
                sm10 = ' / '.join(f"{r[f'small_ep10_seed{s}_fp_pts']}pt" for s in [0, 1, 2])
                fl10 = ' / '.join(f"{r[f'full_ep10_seed{s}_fp_pts']}pt" for s in [0, 1, 2])
                lines.append(f'| {cid} (假点数) | {b0s} | {sms} | {fls} | {sm10} | {fl10} |')
            else:
                lines.append(f'| {cid} (假点数) | {b0s} | {sms} | {fls} |')

    lines += [
        '',
        '## 七、完整性审计、重载复核与解释边界',
        '',
        f'- **成对一致性**：同一 `(pretrain_epochs, seed)` 下 `small` 与 `full` 的初始权重哈希 `initial_state_sha256` 及 200 轮精调输入计划哈希 `fine_plan_sha256` 均逐字节一致（见 `audit_final.json`）。',
        f'- **独立重载复核**：全部 {len(completed)} 组最终权重（`fine_phase2.pt`）在普通图与空图共 {len(reload_checks)} 项独立重载检查全部通过（`atol=1e-5`，见 `reload_verification.json`）。',
        f'- **只读保护**：全部 {len(before)} 份受保护文件与 1,492 份原训练 RGB/选中 Mask 哈希前后一致；14 张 `test` 几何未读取。',
        '- **边界声明**：4px 覆盖率允许邻线顶替，不等于逐根物理实例准确率；开发验证集仅有 2 张空图，不能单独宣称全场景稳健误检率；弱光图 `20240519_032001_2_0_2_1` 若仍漏检，说明仅靠数据规模无法解决极低信噪比目标，留待下一阶段 P1 诊断与结构改进。',
        '',
    ]

    (OUT / '多seed全量规模实验与Base冻结报告.md').write_text('\n'.join(lines), encoding='utf-8')
    assert protected_hashes() == before
    print(json.dumps({
        'report_complete': True,
        'completed_runs': completed,
        'stage1_ep10_gate': gate,
        'ep_evals': ep_evals,
        'freeze_approved': freeze_approved,
        'best_ep': best_ep,
        'reload_checks': len(reload_checks),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
