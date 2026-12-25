"""Build versioned v2 train-only mask manifest incorporating human review of 14 conflicts and 2 empty masks.

Never overwrites original SegmentationClass masks, annotation_conflicts backups, or fullmask_20261109 artifacts.
"""
from pathlib import Path
import datetime
import hashlib
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'transmission_line_dataset_v1_20261024'
VOC = DATA / 'VOCdevkit/VOC2007'
OLD_AUDIT = ROOT / 'experiments/fullmask_20261109/audit_rows.json'
CONFIRMED_JSON = ROOT / 'experiments/fullmask_20261109/标签冲突14处复核/标签冲突14处_确认记录.json'
GOLD_V1_1_M2 = ROOT / 'experiments/gold_v1_1_20261215'
OUT = DATA / 'exports/train_mask_manifest_v2_20261215'

CONFIRMED_EMPTY_IDS = [
    '20240520_092900_1_0_2_1',      # previously confirmed in review100
    '20_20240518_210214_2_0_2_1',   # confirmed empty by user on 2026-12-15
    'snow_164_2_1',                 # confirmed empty by user on 2026-12-15
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remap_legacy_path(raw_path: str) -> Path:
    s = raw_path.replace('\\', '/')
    marker = 'transmission_line_dataset_v1_20261024/'
    idx = s.find(marker)
    assert idx != -1, f'Unexpected path format: {raw_path}'
    rel = s[idx:]
    p = ROOT / rel
    assert p.exists(), f'Remapped file not found: {p}'
    return p


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    assert not OUT.exists(), f'Refusing to overwrite existing manifest dir: {OUT}'
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))

    old_rows = json.loads(OLD_AUDIT.read_text(encoding='utf-8'))
    assert len(old_rows) == 1492
    confirmed = json.loads(CONFIRMED_JSON.read_text(encoding='utf-8'))
    items = confirmed['items']
    assert len(items) == 14

    decisions = {}
    for item in items:
        dec = item['decision']
        assert dec in ('A当前版更合适', 'B备份版更合适'), f'Unhandled decision: {item}'
        decisions[item['image_id']] = {
            'number': item['number'],
            'decision': dec,
            'selected_version': 'A' if dec.startswith('A') else 'B',
            'path_A': remap_legacy_path(item['source_A']),
            'path_B': remap_legacy_path(item['source_B']),
            'note': item.get('note', ''),
        }

    train64_ids = sorted((GOLD_V1_1_M2 / 'train.txt').read_text(encoding='utf-8-sig').split())
    assert len(train64_ids) == 64

    rows_v2 = []
    switched_to_B = []
    kept_A = []

    for r in old_rows:
        iid = r['image_id']
        ip = VOC / 'JPEGImages' / f'{iid}.jpg'
        default_mp = VOC / 'SegmentationClass' / f'{iid}.png'
        assert ip.exists() and default_mp.exists()

        # Verify original files unchanged vs historical audit
        assert sha256(ip) == r['image_sha256'], f'Image hash changed: {iid}'
        assert sha256(default_mp) == r['mask_sha256'], f'Default mask hash changed: {iid}'

        hist_conflict = bool(r['mask_conflict'])
        dec = decisions.get(iid)
        if dec is not None:
            selected_ver = dec['selected_version']
            mp = dec['path_B'] if selected_ver == 'B' else dec['path_A']
            human_confirmed_conflict = True
            sample_weight = 1.0
            if selected_ver == 'B':
                switched_to_B.append({
                    'number': dec['number'],
                    'image_id': iid,
                    'default_mask_relpath': str(default_mp.relative_to(ROOT)).replace('\\', '/'),
                    'selected_mask_relpath': str(mp.relative_to(ROOT)).replace('\\', '/'),
                })
            else:
                kept_A.append({'number': dec['number'], 'image_id': iid})
        else:
            selected_ver = None
            mp = default_mp
            human_confirmed_conflict = False
            sample_weight = 0.5 if hist_conflict else 1.0

        # Verify chosen mask decodes cleanly and matches image shape
        im_arr = np.asarray(Image.open(ip).convert('RGB'))
        m_arr = np.asarray(Image.open(mp))
        assert m_arr.ndim == 2 and m_arr.shape == im_arr.shape[:2], f'Mask shape mismatch: {iid}'
        vals = set(np.unique(m_arr).tolist())
        assert vals <= {0, 1}, f'Invalid mask values for {iid}: {vals}'
        fg_pixels = int((m_arr == 1).sum())
        is_empty = fg_pixels == 0
        if is_empty:
            assert iid in CONFIRMED_EMPTY_IDS, f'Unexpected unconfirmed empty mask: {iid}'

        rows_v2.append({
            'image_id': iid,
            'split': 'train',
            'image_relpath': str(ip.relative_to(ROOT)).replace('\\', '/'),
            'mask_relpath': str(mp.relative_to(ROOT)).replace('\\', '/'),
            'image_path': str(ip),
            'mask_path': str(mp),
            'image_sha256': sha256(ip),
            'mask_sha256': sha256(mp),
            'width': int(im_arr.shape[1]),
            'height': int(im_arr.shape[0]),
            'foreground_pixels': fg_pixels,
            'foreground_fraction': float(fg_pixels / (m_arr.shape[0] * m_arr.shape[1])),
            'empty': is_empty,
            'empty_human_confirmed': bool(is_empty and iid in CONFIRMED_EMPTY_IDS),
            'mask_conflict_historical': hist_conflict,
            'mask_conflict': bool(hist_conflict and not human_confirmed_conflict),
            'human_confirmed_conflict': human_confirmed_conflict,
            'selected_version': selected_ver,
            'sample_weight': sample_weight,
            'decode_valid': True,
        })

    assert len(rows_v2) == 1492
    assert len(switched_to_B) == 3 and len(kept_A) == 11
    empty_rows = [x for x in rows_v2 if x['empty']]
    assert sorted(x['image_id'] for x in empty_rows) == sorted(CONFIRMED_EMPTY_IDS)

    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT / 'train_mask_rows_v2.json', rows_v2)

    usage = {
        'version': 'train_mask_manifest_v2_20261215',
        'created_at': now.isoformat(),
        'all_training_split': 'train',
        'test_geometry_read': False,
        'original_masks_overwritten': False,
        'pool_count': len(rows_v2),
        'pool_ids': [x['image_id'] for x in rows_v2],
        'control_count': len(train64_ids),
        'control_ids': train64_ids,
        'confirmed_empty_ids': CONFIRMED_EMPTY_IDS,
        'deferred_empty_ids': [],
        'conflict_resolution': {
            'total_historical_train_conflicts': sum(x['mask_conflict_historical'] for x in rows_v2),
            'human_reviewed_severe_conflicts': 14,
            'kept_A_count': len(kept_A),
            'switched_to_B_count': len(switched_to_B),
            'switched_to_B': switched_to_B,
            'kept_A': kept_A,
            'remaining_unreviewed_conflicts_weight': 0.5,
            'human_confirmed_conflicts_weight': 1.0,
            'source_confirmation_json': str(CONFIRMED_JSON.relative_to(ROOT)).replace('\\', '/'),
            'source_confirmation_sha256': sha256(CONFIRMED_JSON),
        },
        'rows_file': 'train_mask_rows_v2.json',
    }
    dump(OUT / 'training_usage_v2.json', usage)

    (OUT / 'README.md').write_text(f'''# 全量训练池 Mask 使用清单 v2（2026-12-15）

基于 `experiments/fullmask_20261109` 审计结果与用户 2026-12-15 人工确认生成，**未覆盖任何 `VOCdevkit/VOC2007/SegmentationClass/` 原始 Mask 文件**。

- 训练池规模：**1,492 张**（原 `train` 全量；仅来自原 `train`，`val320`/`test320` 未混入）。
- **2 张原暂缓空 Mask 经人工确认无导线**（`20_20240518_210214_2_0_2_1`、`snow_164_2_1`），与已确认的 `20240520_092900_1_0_2_1` 共同作为 3 张确认无目标背景图纳入训练（`deferred_empty_ids = []`）。
- **14 处严重同图异标冲突（IoU < 0.5）已完成人工确认**：
  - 保留 A 当前版（11 张）：01, 03, 04, 06, 07, 08, 09, 10, 11, 13, 14。
  - 改用 B 备份版（3 张，清单直接指向 `annotation_conflicts/` 下备份文件）：
    - 02：`20240518_211514_2_0_2_1` → `81_20240518_211514_2_0_2_1.png`
    - 05：`20240519_024515_2_0_2_1` → `1467_20240519_024515_2_0_2_1.png`
    - 12：`20240520_034515_2_0_2_1` → `26_20240520_034515_2_0_2_1.png`
- 权重策略：14 处已人工确认样本 `sample_weight = 1.0`；其余 93 处未逐张人工复核的历史冲突保持 `sample_weight = 0.5`。
''', encoding='utf-8')

    summary = {
        'out': str(OUT),
        'pool_count': len(rows_v2),
        'confirmed_empty_count': len(empty_rows),
        'deferred_empty_count': 0,
        'switched_to_B': [x['image_id'] for x in switched_to_B],
        'kept_A_count': len(kept_A),
        'remaining_half_weight_conflicts': sum(x['sample_weight'] == 0.5 for x in rows_v2),
        'original_masks_overwritten': False,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
