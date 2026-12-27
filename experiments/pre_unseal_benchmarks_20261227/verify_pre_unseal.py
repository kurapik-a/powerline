"""Phase 4: Pre-unseal integrity verification & frozen manifest generator.

Strictly verifies file-level SHA-256 of protected files (including sealed test14)
WITHOUT reading, parsing, or evaluating any sealed test ground-truth contents.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'
LHR_DIR = EX / 'light_hr_3seeds_v1_20261225'
V2_DIR = EX / 'l4_hn_ms_v2_3seeds_20261226'
MDV2_DIR = EX / 'mixed_domains_v2_20261226'
MDV3_DIR = EX / 'mixed_domains_v3_20261227'
TT_MANIFEST_RO = P / 'ttmanifest.json'

sys.path[:0] = [str(OUT), str(SRC), str(TOOLS)]
from b0_freeze import read
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _entry(role: str, arm: str, seed: int, ckpt: Path, state_sha: str | None, cal_path: Path | None = None, assoc_mode: str = 'anchored'):
    assert ckpt.exists(), f'Missing ckpt: {ckpt}'
    item = {
        'role': role, 'arm': arm, 'seed': seed,
        'ckpt_path': str(ckpt.relative_to(ROOT)).replace('\\', '/'),
        'ckpt_sha256': sha256_file(ckpt),
        'state_sha256': state_sha,
        'assoc_mode': assoc_mode,
        'decode_threshold': 0.35,
        'min_length_px': 12.0,
    }
    if cal_path is not None:
        assert cal_path.exists(), f'Missing calibrator: {cal_path}'
        item['calibrator_path'] = str(cal_path.relative_to(ROOT)).replace('\\', '/')
        item['calibrator_sha256'] = sha256_file(cal_path)
    return item


def main():
    # 1. File-level integrity checks (zero reading of sealed test14 contents)
    verify_frozen_integrity()
    prot_count = len(protected_hashes())

    tt = read(TT_MANIFEST_RO)
    assert [len(tt[s]) for s in ('train', 'val', 'test')] == [905, 109, 220]
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        assert not ({r['sha'] for r in tt[a]} & {r['sha'] for r in tt[b]})

    # 2. Verify all 4 new public baseline runs (skips == 0)
    pub_checks = []
    for dom, sub, fname in (
        ('monitor', 'monitor_baselines', 'val22_summary.json'),
        ('ttpla', 'ttpla_baselines', 'ttpla_summary.json'),
    ):
        for arch in ('lraspp_mnv3', 'deeplabv3_r50'):
            adir = OUT / sub / arch
            meta = read(adir / fname)
            logs = [json.loads(line) for line in (adir / 'train_log.jsonl').read_text(encoding='utf-8').splitlines()]
            assert not any(r['skip'] for r in logs), f'{dom}/{arch} had skipped steps!'
            assert meta['skips'] == 0
            assert sha256_file(adir / 'final.pt') == meta['weight_sha256']
            pub_checks.append({'domain': dom, 'arch': arch, 'steps': len(logs), 'skips': 0, 'weight_sha256': meta['weight_sha256']})

    # 3. Verify key CSVs exist
    for req in (
        'd1_ttpla_assoc_per_seed.csv',
        'd1_vs_d4b_ttpla_assoc_summary.csv',
        'public_baselines_val22.csv',
        'public_baselines_ttpla.csv',
        'runtime_benchmark.csv',
    ):
        assert (OUT / req).exists(), f'Missing output: {req}'

    # 4. Build frozen_manifest_pre_unseal.json (locks exact models & calibrators for future one-time test14 unseal)
    entries = []
    for s in (0, 1, 2):
        # Primary fixed-camera baseline: L4_thinline_hrnet (3 seeds)
        m_l4 = read(LHR_DIR / f'seed{s}/L4_thinline_hrnet/train_summary.json')
        entries.append(_entry(
            'primary_fixed_camera_base', 'L4_thinline_hrnet', s,
            LHR_DIR / f'seed{s}/L4_thinline_hrnet/fine_phase2.pt',
            m_l4['final_state_sha256'], P / f'cache/base{s}/fit.pkl', 'anchored',
        ))
        # Upgraded fixed-camera baseline: L4_hn_ms_v2 (3 seeds)
        m_v2 = read(V2_DIR / f'seed{s}/train_summary.json')
        entries.append(_entry(
            'primary_fixed_camera_v2', 'L4_hn_ms_v2', s,
            V2_DIR / f'seed{s}/fine_final.pt',
            m_v2['final_state_sha256'], P / f'cache/v2{s}/fit.pkl', 'anchored+adaptive',
        ))
        # Cross-view unified extension: D1_long_anchor (3 seeds)
        m_d1 = read(MDV2_DIR / f'D1_long_anchor/seed{s}/train_summary.json')
        entries.append(_entry(
            'cross_view_unified_extension', 'D1_long_anchor', s,
            MDV2_DIR / f'D1_long_anchor/seed{s}/final.pt',
            m_d1['final_state_sha256'], MDV2_DIR / f'D1_long_anchor/seed{s}/refit_fit.pkl', 'anchored+adaptive',
        ))
        # Empty-suppressed aerial control: D4b_tt_empty_ohem001 (3 seeds)
        m_d4b = read(MDV3_DIR / f'D4b_tt_empty_ohem001/seed{s}/train_summary.json')
        entries.append(_entry(
            'aerial_empty_control', 'D4b_tt_empty_ohem001', s,
            MDV3_DIR / f'D4b_tt_empty_ohem001/seed{s}/final.pt',
            m_d4b['final_state_sha256'], MDV3_DIR / f'D4b_tt_empty_ohem001/seed{s}/refit_fit.pkl', 'anchored+adaptive',
        ))
    # Public baselines (Seed 0, raw skeletonize decode)
    for arch in ('lraspp_mnv3', 'deeplabv3_r50'):
        meta = read(OUT / f'monitor_baselines/{arch}/val22_summary.json')
        entries.append(_entry(
            'public_baseline_monitor', arch, 0,
            OUT / f'monitor_baselines/{arch}/final.pt',
            meta['state_sha256'], None, 'skeletonize_raw',
        ))

    manifest = {
        'protocol_version': 'pre_unseal_v1_20261227',
        'commit': '337c723',
        'sealed_test_status': 'SEALED_NOT_ACCESSED',
        'sealed_test_count': 14,
        'requires_explicit_user_authorization_to_unseal': True,
        'metrics_locked': [
            'M0_formal: F1@2px, F1@4px, short_recall4 (all & ex-hardest), complete/total, splits, gaps, ep_hit/med/p90, empty_fp_paths/arc',
            'Association (anchored & adaptive, pre-assembly endpoint ownership): Inst F1@4, same/cross/unknown, CWSR (known-only), unknown_pct',
            'Aggregation: 3-seed mean ± sample std, per-seed paired deltas',
        ],
        'models': entries,
    }
    (OUT / 'frozen_manifest_pre_unseal.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')

    # Write checksums & complete.json
    track_files = sorted(
        p for p in OUT.rglob('*')
        if p.is_file() and p.suffix in ('.py', '.md', '.csv', '.json', '.jsonl') and p.name not in ('checksums.json', 'complete.json')
    )
    checksums = {str(p.relative_to(ROOT)).replace('\\', '/'): sha256_file(p) for p in track_files}
    (OUT / 'checksums.json').write_text(json.dumps(checksums, indent=2, ensure_ascii=False), encoding='utf-8')
    complete = {
        'commit': '337c723',
        'date': '2026-12-27',
        'phase1_d1_ttpla_assoc_3seeds': True,
        'phase2_public_baselines_verified': len(pub_checks),
        'phase2_total_skips': 0,
        'phase3_runtime_benchmark': True,
        'phase4_frozen_manifest_models': len(entries),
        'private_test14': 'SEALED_NOT_ACCESSED',
        'protected_files_verified': prot_count,
        'frozen_sources_verified': True,
        'ttpla_disjoint': True,
        'checksums_count': len(checksums),
        'checksums_sha256': sha256_file(OUT / 'checksums.json'),
    }
    (OUT / 'complete.json').write_text(json.dumps(complete, indent=2, ensure_ascii=False), encoding='utf-8')
    print('PRE-UNSEAL VERIFICATION COMPLETE:', json.dumps(complete, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
