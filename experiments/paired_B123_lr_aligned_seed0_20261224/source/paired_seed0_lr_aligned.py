"""LR-aligned B1/B2/B3 Seed 0 paired experiment + full offline comparison.

Fixes the cosine LR schedule denominator discrepancy in tools/paired_seed0.py so that:
- Phase 0 (weak pretrain, 5 epochs): factor = min(1, ep) * (0.1 + 0.9 * 0.5 * (1 + cos(pi * (ep - 1) / 4)))
- Phase 1 & 2 (manual fine-tuning, 100 epochs each): factor = min(1, ep / 5) * (0.1 + 0.9 * 0.5 * (1 + cos(pi * max(0, ep - 5) / 95)))

Hard-asserts that B1 Phase 0 reproduces historical B0-Full Seed 0 pretrain.pt bit-for-bit (SHA-256 & all 935 update logs).
Never modifies existing directories, labels, or reads test set.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import csv
import hashlib
import json
import math
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
SRC = ROOT / 'PowerLine-Curve-Detection'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(SRC))

from wire_audit import dump, ids, m, read, sha, voc, write
from wire_diagnose import rows

EX = ROOT / 'experiments'
DB = ROOT / 'review_records_v1'
BASE = EX / 'fullmask_reviewed_v1'
B0 = BASE / 'seed0/full_mask'
VAL = EX / 'b0_full_reeval_20261224'
V2 = EX / 'wire_continuous_20261220'
V1 = EX / 'wire_clean_20261219'
PREV_EXPLORE = EX / 'paired_B123_seed0_20261224'
OUT = EX / 'paired_B123_lr_aligned_seed0_20261224'
ARMS = ('B1', 'B2', 'B3')


def approvals():
    db = sqlite3.connect((DB / 'reviews.sqlite3').as_uri() + '?mode=ro', uri=True)
    db.execute('BEGIN')
    def latest(table):
        return {k: json.loads(b) for k, b in db.execute('select k,body from ' + table + ' order by rowid')}
    rec, ed = latest('journal'), latest('edits')
    db.close()
    result = {}
    pending = []
    for i in sorted(ids(m / 'train.txt')):
        key = 'fine-' + i
        a = rec.get(key, {})
        b = ed.get(key, {})
        original = m / 'labels_train_val' / (i + '.json')
        p = DB / b['file'] if b else original
        if b:
            assert p.resolve().is_relative_to((DB / 'revisions/fine/train' / i).resolve())
        if a.get('status') != '通过' or a.get('labelVersion') != b.get('id'):
            pending.append(i)
        assert a.get('sha') == sha(original)
        doc = read(p)
        assert doc['image_id'] == i and doc['split'] == 'train' and not doc.get('unknown_or_ignored_regions')
        result[i] = dict(
            image=i, split='train', path=str(p.relative_to(ROOT)), sha=sha(p),
            revision=b.get('id', 'original'), status=a.get('status'), confirmed=a.get('updated'),
        )
    assert len(result) == 64
    return result, pending


def plans():
    def get(name):
        with (B0 / (name + '_history.jsonl')).open(encoding='utf8') as f:
            return [json.loads(line)['inputs'] for line in f]
    weak, fine = get('pretrain'), get('fine')
    assert len(weak) == 5 and len(fine) == 200
    for a, group in [(weak, ids(voc / 'ImageSets/Segmentation/train.txt')), (fine, ids(m / 'train.txt'))]:
        assert all(len(x) == len(group) and {p['image_id'] for p in x} == group for x in a)
    h = hashlib.sha256()
    for epoch in fine:
        h.update(json.dumps(epoch, sort_keys=True).encode())
    assert h.hexdigest() == read(B0 / 'train_summary.json')['fine_plan_sha256']
    return weak, fine


def check():
    train, pending = approvals()
    pool = {r['image_id']: r for r in read(BASE / 'manifest.json')['pool']}
    assert len(pool) == 1492 and set(pool) == ids(voc / 'ImageSets/Segmentation/train.txt') and train.keys() <= pool.keys()
    val = rows(VAL / 'manifest.csv')
    assert len(val) == 22 and {r['image'] for r in val} == ids(m / 'val.txt') and not set(pool) & ids(m / 'val.txt')
    for x in val:
        assert x['status'] == '通过' and sha(VAL / 'new' / (x['image'] + '.json')) == x['new_sha']
    weak, fine = plans()
    for r in weak[0]:
        x = pool[r['image_id']]
        assert r['weight'] == (0.5 if x['mask_conflict'] and not x['reviewed'] else 1.0)
    sup = rows(V2 / 'supervision.csv')
    assert len(sup) == len(pool) and {r['image'] for r in sup} == pool.keys()
    for r in sup:
        i = r['image']
        x = pool[i]
        assert sha(Path(x['mask_path'])) == x['mask_sha256'] == r['mask_sha']
        assert sha(Path(x['image_path'])) == x['image_sha256'] == r['image_sha']
        assert sha(V2 / 'weak_targets' / (i + '.npz')) == r['target_sha']
        assert sha(V2 / 'centerlines' / (i + '.json')) == r['vector_sha']
        for suffix in ('_heat.npy', '_valid.npy'):
            assert (BASE / 'weak_targets' / (i + suffix)).is_file()
    for x in rows(V2 / 'shared_summary.csv'):
        if x['ignore_sha']:
            assert sha(V2 / 'ignore_shared' / (x['image'] + '.png')) == x['ignore_sha']
    print('Checked 1492 weak, 64 fine, 22 frozen val, 7460 + 12800 paired crops. Pending:', pending, flush=True)
    return train, pending, pool, val, weak, fine


def refresh(train):
    """Recompute V2 targets whose reference changed after V2 export into OUT/updated_targets."""
    import wire_conflict
    import wire_v2
    from continuous_targets import heatmap
    import numpy as np
    delta = OUT / 'updated_targets'
    before = {r['image']: r for r in rows(V1 / 'fine86.csv') if r['split'] == 'train'}
    v1 = {x['image']: x for x in rows(V1 / 'clean_train/release.csv')}
    changed = [i for i in train if train[i]['sha'] != before[i]['sha']]
    if not changed:
        return changed
    for sub in ('weak_targets', 'centerlines', 'ignore_shared'):
        (delta / sub).mkdir(parents=True)
    wire_v2.dest = wire_conflict.dest = delta
    sup = []
    shared = []
    for i in changed:
        f = train[i]
        r = v1[i]
        result, _, _ = wire_v2.process(r, f, True)
        doc = read(delta / 'centerlines' / (i + '.json'))
        paths = [np.array(a['xy'], float) for a in doc['paths']]
        heat = heatmap(paths, doc['height'], doc['width'])
        valid = np.load(BASE / 'weak_targets' / (i + '_valid.npy'))
        file = delta / 'weak_targets' / (i + '.npz')
        np.savez_compressed(file, heat=heat, valid=valid)
        x = next(a for a in rows(V2 / 'supervision.csv') if a['image'] == i)
        x.update(target_sha=sha(file), vector_sha=result['vector_sha'], max_heat=float(heat.max()), positive_pixels=int((heat > 0.8).sum()))
        sup.append(x)
        if result['reference']:
            _, b = wire_conflict.screen(r, f)
            shared.append(dict(image=i, ignore_sha=b['ignore_sha']))
        else:
            shared.append(dict(image=i, ignore_sha=''))
    write(delta / 'supervision.csv', sup)
    write(delta / 'shared_summary.csv', shared)
    return changed


def patch_at(target, spec, fm):
    x, y, w, h = spec['crop']
    a = target['heat']
    assert (h, w) == (min(256, a.shape[0] - y), min(256, a.shape[1] - x)) and min(x, y) >= 0
    z = fm.crop_at(target, x, y)
    z['crop'] = spec['crop']
    return z


def exact_b0_lr_factor(phase, ep):
    """Exact LR schedule from experiments/fullmask_reviewed_v1/source/fullmask_run.py lines 67 & 86."""
    if phase == 0:
        return min(1, ep) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (ep - 1) / 4)))
    return min(1, ep / 5) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, ep - 5) / 95)))


def run_arm(arm, docs, store, pool, weak, fine, changed, fm):
    from continuous_targets import ContinuousWeakStore
    torch = fm.torch
    folder = OUT / arm
    folder.mkdir()
    reader = ContinuousWeakStore(V2, ignore_shared=arm == 'B3')
    other = ContinuousWeakStore(OUT / 'updated_targets', ignore_shared=arm == 'B3') if changed else None

    def weak_target(i):
        if arm != 'B1':
            return (other if i in changed else reader).get(pool[i])
        return dict(
            rgb=fm.np.array(fm.Image.open(pool[i]['image_path']).convert('RGB')),
            heat=fm.np.load(BASE / 'weak_targets' / (i + '_heat.npy')),
            valid=fm.np.load(BASE / 'weak_targets' / (i + '_valid.npy')),
        )

    fm.set_seed(0)
    model = fm.LocalDetector(True).cuda()
    init = fm.state_digest(model.state_dict())
    assert init == read(B0 / 'train_summary.json')['initial_state_sha256']
    started = time.time()
    manual = {x['image_id']: x for x in docs['train']}
    steps = [0, 0, 0]
    skips = [0, 0, 0]
    b0_pre_updates = [s for line in (B0 / 'pretrain_history.jsonl').read_text(encoding='utf8').splitlines() for s in json.loads(line)['updates']]
    assert len(b0_pre_updates) == 935

    for phase, plan in enumerate((weak, fine[:100], fine[100:])):
        if phase:
            fm.set_seed(0)
        opt = fm.optimizer(model)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        with (folder / f'phase{phase}.jsonl').open('x', encoding='utf8') as log:
            for ep, specs in enumerate(plan, 1):
                factor = exact_b0_lr_factor(phase, ep)
                for g, lr in zip(opt.param_groups, [5e-5, 5e-4]):
                    g['lr'] = lr * factor
                stats = []
                for start in range(0, len(specs), 8):
                    batch = specs[start:start + 8]
                    pp = []
                    for spec in batch:
                        i = spec['image_id']
                        t = store.get(manual[i]) if phase else weak_target(i)
                        pp.append(patch_at(t, spec, fm))
                    weights = None if phase else [v['weight'] for v in batch]
                    st = fm.update(model, opt, scaler, pp, not phase, weights)
                    steps[phase] += 1
                    skips[phase] += int(st['skipped'])
                    stats.append(st)
                log.write(json.dumps(dict(epoch=ep, steps=stats, inputs=specs)) + '\n')
                log.flush()
                if not phase or ep % 25 == 0:
                    print(arm, f'phase={phase}', f'ep={ep}', steps, skips, flush=True)
        torch.save(model.state_dict(), folder / ('pretrain.pt' if not phase else f'fine_phase{phase}.pt'))
        if arm == 'B1' and not phase:
            old = torch.load(B0 / 'pretrain.pt', weights_only=True, map_location='cpu')
            exact_weights = fm.state_digest(old) == fm.state_digest(model.state_dict())
            b1_pre_updates = [s for line in (folder / 'phase0.jsonl').read_text(encoding='utf8').splitlines() for s in json.loads(line)['steps']]
            first_diff = next((j for j, (s, t) in enumerate(zip(b1_pre_updates, b0_pre_updates), 1) if s != t), None)
            print('B1 pretrain EXACT match with B0-Full:', exact_weights, 'first_diff_step:', first_diff, flush=True)
            assert exact_weights and first_diff is None, f'B1 pretrain mismatch! exact={exact_weights}, first_diff={first_diff}'

    assert steps == [935, 800, 800] and skips == [0, 0, 0]
    info = dict(
        seed=0, arm=arm, lr_schedule='exact_B0_Full_aligned',
        steps=steps, skips=skips, seconds=time.time() - started, initial=init,
        final=fm.state_digest(model.state_dict()), plan_sha=sha(OUT / 'crops.json'),
    )
    dump(folder / 'train_summary.json', info)
    score = fm.evaluate(model, docs['val'], store, folder / 'val')
    score['focused'] = fm.extra_metrics(folder / 'val')
    dump(folder / 'final_summary.json', score)
    print('FINISHED', arm, f"short4={100*score['short_recall4']:.2f}%", f"f1_4={100*score['f1_4']:.2f}%", flush=True)
    del model, opt
    torch.cuda.empty_cache()


def run_offline_comparison():
    """Offline comparison of B0-Full, B1_aligned, B2_aligned, B3_aligned (plus unaligned reference)."""
    from reeval_b0_full import extra, ig, integrity_summary, length, score_image
    from b0_freeze import state_digest, torch
    import numpy as np

    manifest = rows(VAL / 'manifest.csv')
    val_ids = {r['image'] for r in manifest}
    assert len(val_ids) == len(manifest) == 22

    weak_ref = [json.loads(l) for l in (B0 / 'pretrain_history.jsonl').read_text(encoding='utf8').splitlines()]
    fine_ref = [json.loads(l) for l in (B0 / 'fine_history.jsonl').read_text(encoding='utf8').splitlines()]
    orig_updates = [s for ep in weak_ref for s in ep['updates']]

    arms_map = {'B0-Full': B0, **{a: OUT / a for a in ARMS}}
    if (PREV_EXPLORE / 'complete.json').exists():
        for a in ARMS:
            arms_map[a + '_unaligned'] = PREV_EXPLORE / a

    tables = {'audit': [], 'predictions': [], 'detection': [], 'integrity': [], 'per_image': [],
              'short': [], 'fragments': [], 'endpoints': [], 'paired': []}
    ends = {}
    complete = {}

    for arm, folder in arms_map.items():
        info = read(folder / 'train_summary.json')
        item = dict(arm=arm, initial=info.get('initial_state_sha256', info.get('initial')))
        if folder == B0:
            item['first_different_update_vs_B0'] = ''
        else:
            p0 = [json.loads(l) for l in (folder / 'phase0.jsonl').read_text(encoding='utf8').splitlines()]
            st0 = [s for ep in p0 for s in ep['steps']]
            item['first_different_update_vs_B0'] = next((j for j, (s, t) in enumerate(zip(st0, orig_updates), 1) if s != t), '')
        for p in (0, 1, 2):
            name = f'fine_phase{p}' if p else 'pretrain'
            item[name] = state_digest(torch.load(folder / (name + '.pt'), map_location='cpu', weights_only=True))
        tables['audit'].append(item)

        data = []
        arc = 0.0
        regions = {}
        ig.fragments = []
        ig.images = []
        ig.endpoints = []
        ig.branches = []
        path = folder / 'val/predictions'
        for r in manifest:
            i = r['image']
            label = VAL / 'new' / (i + '.json')
            pred = path / (i + '.json')
            assert sha(label) == r['new_sha'] and r['status'] == '通过'
            tables['predictions'].append(dict(arm=arm, image=i, sha=sha(pred)))
            d = read(label)
            ps = read(pred)
            row, reg = score_image(d, ps)
            data.append(row)
            regions.update(reg)
            if not d['instances']:
                arc += sum(length(np.asarray(p)) for p in ps)
            elif '032001' not in i:
                with patch.object(ig, 'pred', return_value=ps):
                    ig.evaluate(d, 0)
            for f in row['fragments']:
                if f['length_px'] < 120:
                    ins = d['instances'][f['instance']]
                    tables['short'].append(dict(arm=arm, image=i, id=ins['instance_id'], **f, recall4=f['covered4'] / f['points']))
        a = dict(**extra(data), empty_arc_length_px=arc, **regions)
        b = integrity_summary(0)
        sub = extra([r for r in data if not r['image_id'].startswith('1854_')])
        a.update({'except1854_' + k: v for k, v in sub.items() if k.startswith('short_')})
        tables['detection'].append(dict(arm=arm, **a))
        tables['integrity'].append(dict(arm=arm, **b))
        for name, values in [('per_image', ig.images), ('fragments', ig.fragments), ('endpoints', ig.endpoints)]:
            tables[name].extend(dict(arm=arm, **x) for x in values)
        ends[arm] = {(e['image'], e['i'], e['j'], e['side']): e['error'] for e in ig.endpoints}
        complete[arm] = {(f['image'], f['i']) for f in ig.fragments} - {(f['image'], f['i']) for f in ig.fragments if f['best'] < 0.9}
        print(f"[COMPARE] {arm:14s} | F1@4={100*a['f1_4']:.2f}% | short4={100*a['short_recall4']:.2f}% (no1854={100*a['except1854_short_recall4']:.2f}%) "
              f"| comp={b['complete']}/{b['instances']} | multi={b['multi']} | gap={b['gap']} | ep_hit={b['hit']}/{2*b['fragments']} "
              f"| empty={a['empty_false_paths']}/{a['empty_arc_length_px']:.1f}", flush=True)

    # Assert B1 aligned pretrain digest equals B0-Full pretrain digest
    assert tables['audit'][1]['pretrain'] == tables['audit'][0]['pretrain']
    assert tables['audit'][1]['first_different_update_vs_B0'] == ''

    primary_arms = ['B0-Full', 'B1', 'B2', 'B3']
    common = set.intersection(*(set(ends[x]) for x in primary_arms))
    for arm in arms_map:
        avail = [ends[arm][k] for k in common if k in ends[arm]]
        err = np.array(avail)
        pairs = dict(common_n=len(err), median=float(np.median(err)), p90=float(np.percentile(err, 90)), hit=int(sum(err <= 4)))
        for ref in ('B0-Full', 'B1', 'B2'):
            pairs['gained_vs_' + ref] = len(complete[arm] - complete[ref])
            pairs['lost_vs_' + ref] = len(complete[ref] - complete[arm])
        tables['paired'].append(dict(arm=arm, **pairs))

    comp_dir = OUT / 'comparison'
    comp_dir.mkdir(exist_ok=False)
    for name, table in tables.items():
        write(comp_dir / (name + '.csv'), table)
    print('SAVED COMPARISON TABLES TO:', comp_dir, flush=True)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--compare-only', action='store_true')
    args = parser.parse_args()

    train, pending, pool, val, weak, fine = check()
    if args.compare_only:
        run_offline_comparison()
        return
    if not args.run:
        return
    if pending:
        raise SystemExit('Pending review, training blocked')

    import fullmask_run as fm
    from train import protected_hashes
    if not fm.torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    prot_before = protected_hashes()
    assert approvals() == (train, [])

    OUT.mkdir(exist_ok=True)
    if (OUT / 'complete.json').exists():
        raise RuntimeError('Experiment already completed in ' + str(OUT))
    (OUT / 'train').mkdir(exist_ok=False)
    (OUT / 'source').mkdir(exist_ok=False)
    for src in [*SRC.glob('*.py'), *TOOLS.glob('wire_*.py'), Path(__file__)]:
        shutil.copyfile(src, OUT / 'source' / src.name)
    if (OUT / '实验方案.md').exists():
        shutil.copyfile(OUT / '实验方案.md', OUT / 'source' / '实验方案.md')

    docs = dict(train=[], val=[read(VAL / 'new' / (x['image'] + '.json')) for x in val])
    for i, x in train.items():
        path = OUT / 'train' / (i + '.json')
        shutil.copyfile(ROOT / x['path'], path)
        assert sha(path) == x['sha']
        docs['train'].append(read(path))
    write(OUT / 'train.csv', list(train.values()))
    dump(OUT / 'crops.json', dict(weak=weak, fine=fine))
    changed = refresh(train)
    dump(OUT / 'plan.json', dict(
        arms=ARMS, seed=0, lr_schedule='exact_B0_Full_aligned', refresh=changed,
        val_sha=sha(VAL / 'manifest.csv'), pool_sha=sha(BASE / 'manifest.json'),
        pretrain_sha=sha(B0 / 'pretrain_history.jsonl'), fine_sha=sha(B0 / 'fine_history.jsonl'),
        v2_sha=sha(V2 / 'supervision.csv'), plan_md_sha=sha(OUT / '实验方案.md'),
    ))
    store = fm.LocalStore(docs, OUT / 'manual_cache')
    for arm in ARMS:
        assert approvals() == (train, [])
        run_arm(arm, docs, store, pool, weak, fine, changed, fm)
    assert approvals() == (train, [])
    assert protected_hashes() == prot_before
    dump(OUT / 'complete.json', dict(
        seed=0, lr_aligned=True, arms=ARMS,
        skips={a: read(OUT / a / 'train_summary.json')['skips'] for a in ARMS},
        protected_files_verified=len(prot_before),
    ))
    run_offline_comparison()
    assert protected_hashes() == prot_before
    print('LR-ALIGNED PAIRED SEED 0 COMPLETE AND VERIFIED!', flush=True)


if __name__ == '__main__':
    main()
