"""Replay frozen validation encodings; not RGB inference or a model result."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'PowerLine-Curve-Detection'))
from detection_metrics import aggregate, score_image
from evaluate import to_polyline


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    output = Path(__file__).resolve().parent
    m2 = ROOT / 'experiments/m2_goldv1_20261025_v3'
    ids = (m2 / 'val.txt').read_text(encoding='utf-8').split()
    assert len(ids) == 22 and len(set(ids)) == 22
    paths = [m2 / 'labels_train_val' / f'{image_id}.json' for image_id in ids]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    docs = [json.loads(p.read_text(encoding='utf-8')) for p in paths]
    assert all(d['split'] == 'val' for d in docs)
    result = {
        'purpose': 'Frozen label encoding replay; known GT count, identity and fragments. Not model inference, detection accuracy, or an intrinsic optimal bound.',
        'test_geometry_read': False,
        'validation_images': len(docs),
        'labels_sha256': hashes,
        'source_sha256': {name: digest(ROOT / name) for name in [
            'PowerLine-Curve-Detection/detection_metrics.py',
            'PowerLine-Curve-Detection/evaluate.py',
            'tools/m2_representation_study.py',
        ]},
        'representations': {},
    }
    for representation in ['bezier_4', 'polyline_16']:
        rows = []
        for doc in docs:
            truth, pred = [], []
            for instance in doc['instances']:
                truth.append([np.asarray(f['polyline_xy'], dtype=float) for f in instance['fragments']])
                reconstructed = []
                for fragment in instance['fragments']:
                    rep = fragment['representations'][representation]
                    key = 'shared_points_xy' if representation == 'bezier_4' else 'points_xy'
                    reconstructed.append(to_polyline(np.asarray(rep[key], dtype=float), representation))
                pred.append(reconstructed)
            row = score_image(pred, truth, width=doc['width'], height=doc['height'])
            row['image_id'] = doc['image_id']
            rows.append(row)
        summary = aggregate(rows)
        result['representations'][representation] = {'summary': summary, 'per_image': rows}
        print(json.dumps({'representation': representation, 'images': len(rows),
                          'instance_replay_at4px': summary['detection']['4']['instance'],
                          'fragment_replay_at4px': summary['detection']['4']['fragment']}, ensure_ascii=False), flush=True)
    assert all(digest(p) == hashes[str(p.relative_to(ROOT))] for p in paths)
    result['label_hashes_unchanged'] = True
    (output / 'representation_replay.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
