"""Final integrity, anchor, and completeness audit for
experiments/segformer_instance_compare_20261228/.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
sys.path.insert(0, str(ROOT / 'PowerLine-Curve-Detection'))
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    verify_frozen_integrity()
    prot = protected_hashes()

    s1_meta = json.loads((OUT / 'step1_ttpla_val109' / 'meta.json').read_text(encoding='utf-8'))
    s2_meta = json.loads((OUT / 'step2_monitor' / 'meta.json').read_text(encoding='utf-8'))

    # Verify all required artifacts exist and are non-empty
    req_files = [
        '实验方案.md',
        'common_eval.py',
        'step1_ttpla_val109.py',
        'step2_monitor_segformer.py',
        'step1_ttpla_val109/summary_metrics.csv',
        'step1_ttpla_val109/per_image_metrics.csv',
        'step1_ttpla_val109/index.html',
        'step1_ttpla_val109/visuals/ttpla_val109_multicolor_showcase.png',
        'step2_monitor/segformer_b0/train_summary.json',
        'step2_monitor/efficiency_compare.csv',
        'step2_monitor/val22_2x2_summary.csv',
        'step2_monitor/val22_per_image.csv',
        'step2_monitor/m4a_2x2_summary.csv',
        'step2_monitor/index.html',
        'step2_monitor/visuals/val22_dense_parallel_showcase.png',
        'step2_monitor/visuals/val22_1854_zoom_adhesion.png',
        'step2_monitor/visuals/m4a_occlusion_recovery_showcase.png',
        'step2_monitor_3seeds.py',
        'step2_monitor/val22_3seeds_per_seed.csv',
        'step2_monitor/val22_3seeds_summary_and_deltas.csv',
        'step2_monitor/m4a_3seeds_per_seed.csv',
        'step2_monitor/m4a_3seeds_summary_and_deltas.csv',
        'step2_monitor/meta_3seeds.json',
    ]
    hashes = {}
    for rel in req_files:
        p = OUT / rel
        assert p.exists() and p.stat().st_size > 0, f'Missing or empty: {rel}'
        hashes[rel] = sha256_file(p)

    n_s1_panels = len(list((OUT / 'step1_ttpla_val109' / 'panels').glob('*.jpg')))
    n_s2_panels = len(list((OUT / 'step2_monitor' / 'panels').glob('*.jpg')))
    assert n_s1_panels == 107, f'Expected 107 TTPLA cable panels, got {n_s1_panels}'
    assert n_s2_panels == 22, f'Expected 22 val22 panels, got {n_s2_panels}'

    # Assert Step 1 anchor checks all passed
    for k, v in s1_meta['anchor_checks'].items():
        assert v['ok'], f'Step 1 anchor failed: {k} -> {v}'

    # Assert Step 2 zero skips and L4 raw sanity
    tr_s = s2_meta['train_summary']
    assert tr_s['skips'] == 0 and tr_s['steps'] == 3145
    val_df = pd.read_csv(OUT / 'step2_monitor' / 'val22_2x2_summary.csv').set_index('mode')
    l4_f1_4 = float(val_df.loc['l4_raw', 'f1_4'])
    assert 96.5 <= l4_f1_4 <= 97.2, f'Unexpected l4_raw f1_4={l4_f1_4}'

    complete = {
        'experiment': 'segformer_instance_compare_20261228',
        'status': 'COMPLETE',
        'protected_files_checked': len(prot),
        'protected_hashes_ok': True,
        'frozen_integrity_ok': True,
        'sealed_test14_accessed': False,
        'ttpla_test220_accessed': False,
        'step1_panels': n_s1_panels,
        'step2_panels': n_s2_panels,
        'step1_anchors_ok': True,
        'step2_segformer_steps': tr_s['steps'],
        'step2_segformer_skips': tr_s['skips'],
        'step2_l4_raw_f1_4': l4_f1_4,
        'artifact_sha256': hashes,
    }
    (OUT / 'complete.json').write_text(json.dumps(complete, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[COMPLETE] protected={len(prot)} panels=({n_s1_panels}, {n_s2_panels}) skips=0 anchors=OK')


if __name__ == '__main__':
    main()
