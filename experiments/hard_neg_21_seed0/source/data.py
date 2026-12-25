"""Read versioned M2 exports with separate code and data roots."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
_ENV_PROJECT_ROOT = os.environ.get('POWERLINE_PROJECT_ROOT')
DATA_ROOT = ROOT
if _ENV_PROJECT_ROOT:
    DATA_ROOT = Path(_ENV_PROJECT_ROOT).expanduser().resolve()
elif not (ROOT / 'experiments/gold_v1_1_20261215/labels_train_val').is_dir():
    _locations_path = ROOT / 'source_locations.json'
    if _locations_path.is_file():
        _locations = json.loads(_locations_path.read_text(encoding='utf-8'))
        _original_root = _locations.get('original_project_root')
        if _original_root and Path(_original_root).is_dir():
            DATA_ROOT = Path(_original_root).resolve()
_ENV_LABELS = os.environ.get('POWERLINE_LABELS_DIR')
LABELS = Path(_ENV_LABELS).expanduser().resolve() if _ENV_LABELS else DATA_ROOT / 'experiments/gold_v1_1_20261215/labels_train_val'
TRAIN_MASK_MANIFEST_V2 = DATA_ROOT / 'transmission_line_dataset_v1_20261024/exports/train_mask_manifest_v2_20261215/train_mask_rows_v2.json'


def resolve_project_path(raw_path):
    """Resolve current, relative, or migrated paths using the code and data roots."""
    p = Path(raw_path)
    if p.exists():
        return p
    if not p.is_absolute():
        for project_root in (ROOT, DATA_ROOT):
            cand = project_root / p
            if cand.exists():
                return cand
    norm = str(raw_path).replace('\\', '/')
    for marker in ('transmission_line_dataset_v1_20261024/', 'experiments/', 'PowerLine-Curve-Detection/'):
        idx = norm.find(marker)
        if idx != -1:
            for project_root in (ROOT, DATA_ROOT):
                cand = project_root / norm[idx:]
                if cand.exists():
                    return cand
    return p


def sha256(path):
    return hashlib.sha256(resolve_project_path(path).read_bytes()).hexdigest()


def read_sample(image_id, representation='bezier_4', split='train', queries=64, slots=5):
    path = LABELS / f'{image_id}.json'
    d = json.loads(path.read_text(encoding='utf-8'))
    d['image_path'] = str(resolve_project_path(d['image_path']))
    if 'mask_path' in d:
        d['mask_path'] = str(resolve_project_path(d['mask_path']))
    if d['split'] != split or split not in ('train', 'val'):
        raise ValueError(f'Split violation: {image_id}: {d["split"]} != {split}')
    if d['unknown_or_ignored_regions']:
        raise ValueError('Ignore regions require an explicit masking implementation')
    if not d['all_target_instances_confirmed_by_annotator']:
        raise ValueError('Unconfirmed annotation')
    if len(d['instances']) > queries:
        raise ValueError('Instance query capacity exceeded')
    im = Image.open(d['image_path']).convert('RGB')
    w, h = im.size
    assert (w, h) == (d['width'], d['height'])
    rgb = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
    mean = torch.tensor([.485, .456, .406])[:, None, None]
    std = torch.tensor([.229, .224, .225])[:, None, None]
    ph, pw = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    rgb = F.pad((rgb - mean) / std, (0, pw-w, 0, ph-h))
    # Geometry uses original W-1,H-1. Padding never changes the coordinate frame.
    target = []
    for instance in d['instances']:
        if not 0 < len(instance['fragments']) <= slots:
            raise ValueError('Fragment capacity exceeded or empty physical instance')
        curves = []
        for frag in instance['fragments']:
            r = frag['representations'][representation]
            key = 'shared_points_normalized' if representation == 'bezier_4' else 'points_normalized'
            arr = np.asarray(r[key], dtype=np.float32)
            assert arr.shape == (13 if representation == 'bezier_4' else 16, 2)
            assert np.isfinite(arr).all()
            curves.append(torch.from_numpy(arr))
        target.append(torch.stack(curves))
    return {'image': rgb[None], 'target': target, 'doc': d, 'path': path,
            'shape': (h, w), 'padded_shape': (ph, pw), 'sha256': sha256(path)}


def sample_curves(points, representation, samples_per_segment=16):
    """Differentiable samples; reversing shared controls reverses a C0 curve."""
    if representation == 'polyline_16':
        a, b = points[..., :-1, :], points[..., 1:, :]
        t = torch.linspace(0, 1, 5, device=points.device, dtype=points.dtype)
        return (a[..., None, :] * (1-t)[..., None] + b[..., None, :] * t[..., None]).flatten(-3, -2)
    t = torch.linspace(0, 1, samples_per_segment, device=points.device, dtype=points.dtype)
    basis = torch.stack(((1-t)**3, 3*t*(1-t)**2, 3*t*t*(1-t), t**3), -1)
    seg = torch.stack([points[..., 3*k:3*k+4, :] for k in range(4)], -3)
    return torch.einsum('tc,...kcd->...ktd', basis, seg).flatten(-3, -2)
