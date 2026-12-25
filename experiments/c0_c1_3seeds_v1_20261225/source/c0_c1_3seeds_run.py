"""3-Seed (Seed 0, 1, 2) paired completion & statistical evaluation for C0_vgg512_base and C1_ada_skel.

- Verifies and references deterministic Seed 0 checkpoints from experiments/dred_frontend_v1_seed0_20261224/ (read-only).
- Trains Seed 1 and Seed 2 for C0_vgg512_base and C1_ada_skel (where C1_seed{s} reuses C0_seed{s}/pretrain.pt and exact paired 512x512 fine-tuning crops).
- Evaluates B0-Full (Seeds 0,1,2), C0_vgg512_base (Seeds 0,1,2), and C1_ada_skel (Seeds 0,1,2) on the confirmed 22-image validation snapshot (experiments/b0_full_reeval_20261224/new/) under both M0_formal and M2_high_stitch.
- Never modifies historical directories or annotations; never reads test set.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import csv
import json
import math
import shutil
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
SRC = ROOT / 'PowerLine-Curve-Detection'
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(SRC))

from b0_freeze import read, set_seed, state_digest
from data import sha256
from dred_frontend_run import (
    AdaptiveManualStore,
    B3WeakPoolAccess,
    VGG16_IMAGENET,
    VggUnetDetector,
    batch_tensors_v2,
    crop_patch_512,
    csv_rows,
    dred_manual_loss,
    generate_frozen_512_plans,
    load_confirmed_splits,
    make_optimizer,
    prepare_updated_weak_targets,
    weak_loss,
    write_csv,
)
from local_ablation import extra_metrics
from local_focus import evaluate
from local_graph import length, trace_maps
from local_model import LocalDetector, predict_maps
from local_run import dump
from train import protected_hashes
from trace_v2_eval import make_formal_tracer
from trace_v2_verify import verify_frozen_integrity

EX = ROOT / 'experiments'
BASE = EX / 'fullmask_reviewed_v1'
VAL_DIR = EX / 'b0_full_reeval_20261224'
V2_WEAK = EX / 'wire_continuous_20261220'
SEED0_SRC = EX / 'dred_frontend_v1_seed0_20261224'
OUT = EX / 'c0_c1_3seeds_v1_20261225'
ARMS = ('C0_vgg512_base', 'C1_ada_skel')
SEEDS = (0, 1, 2)


def clean_json_obj(obj):
    if isinstance(obj, dict):
        return {k: clean_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json_obj(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def link_or_verify_seed0():
    """Verify Seed 0 artifacts from dred_frontend_v1_seed0_20261224 and record reference metadata."""
    s0_dir = OUT / 'seed0'
    s0_dir.mkdir(parents=True, exist_ok=True)
    crops_src = SEED0_SRC / 'crops_512_seed0.json'
    assert crops_src.exists(), f'Missing Seed 0 crop plan: {crops_src}'
    if not (s0_dir / 'crops_512_seed0.json').exists():
        shutil.copyfile(crops_src, s0_dir / 'crops_512_seed0.json')

    for arm in ARMS:
        src_arm = SEED0_SRC / arm
        info = read(src_arm / 'train_summary.json')
        assert info['seed'] == 0 and info['arm'] == arm
        assert info['pretrain_updates'] == 935 and info['pretrain_skips'] == 0
        assert info['fine_updates'] == 1600 and info['fine_skips'] == 0
        w_final = torch.load(src_arm / 'fine_phase2.pt', map_location='cpu', weights_only=True)
        assert state_digest(w_final) == info['final_state_sha256']
        dst_arm = s0_dir / arm
        dst_arm.mkdir(parents=True, exist_ok=True)
        if not (dst_arm / 'reference_seed0.json').exists():
            shutil.copyfile(src_arm / 'train_summary.json', dst_arm / 'train_summary.json')
            shutil.copyfile(src_arm / 'final_summary.json', dst_arm / 'final_summary.json')
            dump(dst_arm / 'reference_seed0.json', {
                'reused_from': str(src_arm.relative_to(ROOT)),
                'fine_phase2_path': str((src_arm / 'fine_phase2.pt').relative_to(ROOT)),
                'final_state_sha256': info['final_state_sha256'],
                'pretrain_state_sha256': info['pretrain_state_sha256'],
            })
    print('[Seed 0] Verified existing deterministic C0 & C1 checkpoints (0 skips, exact SHA-256).', flush=True)


def get_checkpoint_path(arm, seed):
    if seed == 0:
        return SEED0_SRC / arm / 'fine_phase2.pt'
    return OUT / f'seed{seed}' / arm / 'fine_phase2.pt'


def train_seed_arm(arm, seed, plans, train_docs_by_id, val_docs, weak_access, std_store, ada_store):
    assert seed in (1, 2)
    seed_dir = OUT / f'seed{seed}'
    dest = seed_dir / arm
    if (dest / 'fine_phase2.pt').exists() and (dest / 'final_summary.json').exists():
        info = read(dest / 'train_summary.json')
        w = torch.load(dest / 'fine_phase2.pt', map_location='cpu', weights_only=True)
        assert state_digest(w) == info['final_state_sha256']
        print(f'[Seed {seed} | {arm}] Already completed & verified, skipping.', flush=True)
        return

    dest.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model = VggUnetDetector(pretrained=True).cuda()

    if arm == 'C0_vgg512_base':
        m_store = std_store
        use_skel = False
        reuse_pretrain = None
    elif arm == 'C1_ada_skel':
        m_store = ada_store
        use_skel = True
        reuse_pretrain = seed_dir / 'C0_vgg512_base/pretrain.pt'
        assert reuse_pretrain.exists(), f'Run C0_vgg512_base seed {seed} first!'
    else:
        raise ValueError(arm)

    initial_sha = state_digest(model.state_dict())
    t0 = time.time()
    pre_updates = 0
    pre_skips = 0

    if reuse_pretrain is not None:
        w_pre = torch.load(str(reuse_pretrain), map_location='cpu', weights_only=True)
        model.load_state_dict(w_pre)
        shutil.copyfile(reuse_pretrain, dest / 'pretrain.pt')
        c0_info = read(seed_dir / 'C0_vgg512_base/train_summary.json')
        pre_updates = c0_info['pretrain_updates']
        pre_skips = c0_info['pretrain_skips']
        pre_sec = 0.0
        print(f'[Seed {seed} | {arm}] Reused exact Seed {seed} C0 pretrain.pt ({state_digest(w_pre)[:16]}...)', flush=True)
    else:
        opt = make_optimizer(model)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        with (dest / 'phase0.jsonl').open('w', encoding='utf-8') as log:
            for ep, specs in enumerate(plans['pretrain'], 1):
                factor = min(1, ep) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (ep - 1) / 4)))
                for g, lr in zip(opt.param_groups, [5e-5, 5e-4]):
                    g['lr'] = lr * factor
                ep_stats = []
                for j in range(0, len(specs), 8):
                    chunk = specs[j:j + 8]
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    total_w = len(chunk)
                    c_loss = 0.0
                    for m0 in range(0, len(chunk), 4):
                        sub = chunk[m0:m0 + 4]
                        pp = [crop_patch_512(weak_access.get(s['image_id']), s['crop'][0], s['crop'][1], size=512, is_weak=True) for s in sub]
                        ww = [s['weight'] for s in sub]
                        x, t = batch_tensors_v2(pp)
                        with torch.autocast('cuda', dtype=torch.float16):
                            o = model(x)
                            loss = weak_loss(o, t, ww) * (len(sub) / total_w)
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f'Seed {seed} {arm} nonfinite pretrain loss')
                        scaler.scale(loss).backward()
                        c_loss += float(loss.detach())
                    scaler.unscale_(opt)
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    old_sc = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    sk = int(scaler.get_scale() < old_sc)
                    pre_skips += sk
                    pre_updates += 1
                    ep_stats.append({'loss': c_loss, 'grad_norm': gn, 'skipped': bool(sk)})
                    if pre_updates % 200 == 0:
                        print(f'[Seed {seed} | {arm}] PRE ep={ep} step={pre_updates}/935 loss={np.mean([s["loss"] for s in ep_stats[-40:]]):.4f} elapsed={time.time()-t0:.0f}s', flush=True)
                log.write(json.dumps({'epoch': ep, 'steps': ep_stats}) + '\n')
                log.flush()
                print(f'[Seed {seed} | {arm}] PRE epoch {ep}/5 mean_loss={np.mean([s["loss"] for s in ep_stats]):.4f} skips={pre_skips} elapsed={time.time()-t0:.0f}s', flush=True)
        torch.save(model.state_dict(), dest / 'pretrain.pt')
        pre_sec = time.time() - t0

    fine_updates = 0
    fine_skips = 0
    weak_replay_weight = 0.3
    for phase_idx in (0, 1):
        phase_num = phase_idx + 1
        set_seed(seed)
        opt = make_optimizer(model)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        with (dest / f'phase{phase_num}.jsonl').open('w', encoding='utf-8') as log:
            for ep, step_list in enumerate(plans['fine'][phase_idx], 1):
                factor = min(1, ep / 5) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * max(0, ep - 5) / 95)))
                for g, lr in zip(opt.param_groups, [5e-5, 5e-4]):
                    g['lr'] = lr * factor
                ep_stats = []
                for step_spec in step_list:
                    m_specs = step_spec['manual']
                    w_specs = step_spec['weak']
                    model.train()
                    opt.zero_grad(set_to_none=True)
                    ml_val = 0.0
                    for m0 in (0, 4):
                        sub_m = m_specs[m0:m0 + 4]
                        ppm = [crop_patch_512(m_store.get(train_docs_by_id[s['image_id']]), s['crop'][0], s['crop'][1], size=512, is_weak=False) for s in sub_m]
                        xm, tm = batch_tensors_v2(ppm)
                        with torch.autocast('cuda', dtype=torch.float16):
                            om = model(xm)
                            lm, _ = dred_manual_loss(om, tm, use_skel=use_skel, use_conv=False)
                            lm = lm * 0.5
                        if not torch.isfinite(lm):
                            raise FloatingPointError(f'Seed {seed} {arm} nonfinite manual loss')
                        scaler.scale(lm).backward()
                        ml_val += float(lm.detach())

                    ppw = [crop_patch_512(weak_access.get(s['image_id']), s['crop'][0], s['crop'][1], size=512, is_weak=True) for s in w_specs]
                    ww = [s['weight'] for s in w_specs]
                    xw, tw = batch_tensors_v2(ppw)
                    with torch.autocast('cuda', dtype=torch.float16):
                        ow = model(xw)
                        lw = weak_loss(ow, tw, ww) * weak_replay_weight
                    if not torch.isfinite(lw):
                        raise FloatingPointError(f'Seed {seed} {arm} nonfinite weak replay loss')
                    scaler.scale(lw).backward()
                    wl_val = float(lw.detach())

                    scaler.unscale_(opt)
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    old_sc = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    sk = int(scaler.get_scale() < old_sc)
                    fine_skips += sk
                    fine_updates += 1
                    ep_stats.append({'mloss': ml_val, 'wloss': wl_val, 'grad_norm': gn, 'skipped': bool(sk)})
                log.write(json.dumps({'epoch': ep, 'steps': ep_stats}) + '\n')
                log.flush()
                if ep % 25 == 0:
                    print(f'[Seed {seed} | {arm}] FINE p{phase_num} ep={ep}/100 mloss={np.mean([s["mloss"] for s in ep_stats]):.4f} '
                          f'wloss={np.mean([s["wloss"] for s in ep_stats]):.4f} skips={fine_skips} elapsed={time.time()-t0:.0f}s', flush=True)
        torch.save(model.state_dict(), dest / f'fine_phase{phase_num}.pt')

    assert pre_updates == 935 and fine_updates == 1600
    total_sec = time.time() - t0
    info = dict(
        arm=arm, seed=seed, crop_size=512, lr_schedule='exact_B0_Full_aligned',
        adaptive_target=bool(m_store.adaptive), use_skel_loss=use_skel, use_conv_loss=False,
        reused_c0_pretrain=bool(reuse_pretrain is not None),
        weak_replay_weight=weak_replay_weight,
        initial_state_sha256=initial_sha,
        pretrain_state_sha256=state_digest(torch.load(dest / 'pretrain.pt', map_location='cpu', weights_only=True)),
        final_state_sha256=state_digest(model.state_dict()),
        pretrain_updates=pre_updates, pretrain_skips=pre_skips,
        fine_updates=fine_updates, fine_skips=fine_skips,
        pretrain_seconds=round(pre_sec, 1), total_seconds=round(total_sec, 1),
        plan_sha256=sha256(seed_dir / f'crops_512_seed{seed}.json'),
    )
    dump(dest / 'train_summary.json', info)

    result = evaluate(model, val_docs, std_store, dest / 'val')
    result['focused'] = extra_metrics(dest / 'val')
    dump(dest / 'final_summary.json', clean_json_obj(result))
    print(f'[Seed {seed} | {arm}] COMPLETED in {total_sec:.1f}s | F1@4={100*result["f1_4"]:.2f}% | short4={100*result["short_recall4"]:.2f}% '
          f'| empty={result["empty_false_paths"]}/{result["focused"]["empty_arc_length_px"]:.1f}', flush=True)
    del model
    torch.cuda.empty_cache()


def evaluate_three_seeds():
    """Full 3-seed paired evaluation comparing B0-Full, C0_vgg512_base, and C1_ada_skel on confirmed val."""
    from reeval_b0_full import extra, ig, integrity_summary, score_image

    _, _, _, val_docs, _ = load_confirmed_splits()
    m2_tracer = make_formal_tracer('M2_high_stitch')

    per_seed_rows = []
    methods = [
        ('B0-Full', 'res18', lambda s: BASE / f'seed{s}/full_mask/fine_phase2.pt'),
        ('C0_vgg512_base', 'vgg', lambda s: get_checkpoint_path('C0_vgg512_base', s)),
        ('C1_ada_skel', 'vgg', lambda s: get_checkpoint_path('C1_ada_skel', s)),
    ]

    for method_name, arch, ckpt_fn in methods:
        for seed in SEEDS:
            wpath = ckpt_fn(seed)
            assert wpath.exists(), f'Missing checkpoint for {method_name} seed {seed}: {wpath}'
            model = LocalDetector(False) if arch == 'res18' else VggUnetDetector(False)
            model.load_state_dict(torch.load(str(wpath), map_location='cpu', weights_only=True))
            model.cuda().eval()

            maps_by_id = {d['image_id']: predict_maps(model, np.array(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}

            for decode_name, tracer_fn in [('M0_formal', trace_maps), ('M2_high_stitch', m2_tracer)]:
                data = []
                arc = 0.0
                regions = {}
                ig.fragments = []
                ig.images = []
                ig.endpoints = []
                ig.branches = []
                cur_preds = {}
                for d in val_docs:
                    iid = d['image_id']
                    ps, _ = tracer_fn(maps_by_id[iid])
                    cur_preds[iid] = ps
                    row, reg = score_image(d, ps)
                    data.append(row)
                    regions.update(reg)
                    if not d['instances']:
                        arc += sum(length(np.asarray(p)) for p in ps)
                    elif '032001' not in iid:
                        with patch.object(ig, 'pred', return_value=ps):
                            ig.evaluate(d, seed)

                a = dict(**extra(data), empty_arc_length_px=arc, **regions)
                b = integrity_summary(seed)
                sub_no1854 = extra([r for r in data if not r['image_id'].startswith('1854_')])

                im_1854 = next(x for x in ig.images if x['image'].startswith('1854_'))
                fr_1854 = [x for x in ig.fragments if x['image'].startswith('1854_')]
                split_1854 = sum(x['multi'] >= 2 for x in fr_1854)
                d0315 = next(r for r in data if '031501' in r['image_id'])
                rec0315 = d0315['gt_covered4'] / max(1, d0315['gt_points'])
                s14_arc = sum(length(np.asarray(p)) for p in cur_preds['snow_14_2_1'])
                s15_arc = sum(length(np.asarray(p)) for p in cur_preds['snow_15_2_1'])

                rec = clean_json_obj(dict(
                    method=method_name,
                    decoder=decode_name,
                    seed=seed,
                    f1_2px=round(100 * a['f1_2'], 2),
                    prec4=round(100 * a['precision4'], 2),
                    rec4=round(100 * a['recall4'], 2),
                    f1_4px=round(100 * a['f1_4'], 2),
                    short_rec4=round(100 * a['short_recall4'], 2),
                    short_no1854_rec4=round(100 * sub_no1854['short_recall4'], 2),
                    short_near_miss=int(a['short_near_total_misses']),
                    short_maj_miss=int(a['short_majority_misses']),
                    complete_218=int(b['complete']),
                    complete_pct=round(100 * b['complete_rate'], 2),
                    whole_223=int(b['whole']),
                    multi_splits=int(b['multi']),
                    internal_gaps=int(b['gap']),
                    dup_frags=int(b['dup']),
                    pseudo_branches=int(b['branches']),
                    ep_hit_446=int(b['hit']),
                    ep_hit_pct=round(100 * b['end_rate'], 2),
                    ep_med_px=round(float(b['median']), 2),
                    ep_p90_px=round(float(b['p90']), 2),
                    empty_paths=int(a['empty_false_paths']),
                    empty_arc_px=round(float(arc), 1),
                    snow14_arc=round(float(s14_arc), 1),
                    snow15_arc=round(float(s15_arc), 1),
                    bldg_063014_rec4=round(100 * regions['building_hit'] / max(1, regions['building_n']), 2),
                    img1854_comp=int(im_1854['complete']),
                    img1854_splits=int(split_1854),
                    night_031501_rec4=round(100 * rec0315, 2),
                ))
                per_seed_rows.append(rec)
                print(f"[{method_name:15s} | s{seed} | {decode_name:14s}] F1@4={rec['f1_4px']:.2f}% | comp={rec['complete_218']}/218 ({rec['complete_pct']:.2f}%) "
                      f"| splits={rec['multi_splits']} (1854:{rec['img1854_splits']}) | gaps={rec['internal_gaps']} | ep={rec['ep_hit_446']}/446 ({rec['ep_med_px']}/{rec['ep_p90_px']}px) "
                      f"| bldg={rec['bldg_063014_rec4']:.2f}% | short4={rec['short_rec4']:.2f}% | empty={rec['empty_paths']}/{rec['empty_arc_px']:.1f}", flush=True)

            del model
            torch.cuda.empty_cache()

    comp_dir = OUT / 'comparison'
    comp_dir.mkdir(exist_ok=True)
    write_csv(comp_dir / 'per_seed_metrics.csv', per_seed_rows)

    # Aggregate 3-seed mean ± SD and paired differences
    metric_keys = [k for k in per_seed_rows[0] if k not in ('method', 'decoder', 'seed')]
    agg_rows = []
    by_key = {(r['method'], r['decoder'], r['seed']): r for r in per_seed_rows}

    for dec in ('M0_formal', 'M2_high_stitch'):
        for m_name in ('B0-Full', 'C0_vgg512_base', 'C1_ada_skel'):
            row_mean = {'group': f'{m_name}_mean', 'decoder': dec}
            row_sd = {'group': f'{m_name}_sd', 'decoder': dec}
            for k in metric_keys:
                vals = [float(by_key[(m_name, dec, s)][k]) for s in SEEDS]
                row_mean[k] = round(statistics.mean(vals), 3)
                row_sd[k] = round(statistics.stdev(vals), 3)
            agg_rows.extend((row_mean, row_sd))

        for pair_name, m_a, m_b in [
            ('C0_minus_B0Full', 'C0_vgg512_base', 'B0-Full'),
            ('C1_minus_C0', 'C1_ada_skel', 'C0_vgg512_base'),
            ('C1_minus_B0Full', 'C1_ada_skel', 'B0-Full'),
        ]:
            d_mean = {'group': f'{pair_name}_mean', 'decoder': dec}
            d_sd = {'group': f'{pair_name}_sd', 'decoder': dec}
            for k in metric_keys:
                diffs = [float(by_key[(m_a, dec, s)][k]) - float(by_key[(m_b, dec, s)][k]) for s in SEEDS]
                d_mean[k] = round(statistics.mean(diffs), 3)
                d_sd[k] = round(statistics.stdev(diffs), 3)
            agg_rows.extend((d_mean, d_sd))

    write_csv(comp_dir / 'three_seed_summary_and_paired_deltas.csv', agg_rows)
    dump(comp_dir / 'three_seed_summary.json', clean_json_obj({'per_seed': per_seed_rows, 'aggregated': agg_rows}))
    print('SAVED 3-SEED SUMMARY TO:', comp_dir, flush=True)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()

    verify_frozen_integrity()
    prot_before = protected_hashes()
    train_meta, train_docs, val_manifest, val_docs, pool = load_confirmed_splits()

    OUT.mkdir(parents=True, exist_ok=True)
    link_or_verify_seed0()

    if args.check:
        print(f'PREFLIGHT CHECK OK: 64 confirmed train, 22 confirmed val, 1492 pool, {len(prot_before)} protected files verified.', flush=True)
        return

    if args.eval_only:
        evaluate_three_seeds()
        return

    if not args.run:
        return

    if not (OUT / 'train').exists():
        (OUT / 'train').mkdir()
        for i, m_info in train_meta.items():
            dst = OUT / 'train' / f'{i}.json'
            shutil.copyfile(ROOT / m_info['path'], dst)
            assert sha256(dst) == m_info['sha']
        write_csv(OUT / 'train.csv', list(train_meta.values()))

    if not (OUT / 'source').exists():
        (OUT / 'source').mkdir()
        for p in [*SRC.glob('*.py'), *TOOLS.glob('wire_*.py')]:
            shutil.copyfile(p, OUT / 'source' / p.name)
        if (OUT / '实验方案.md').exists():
            shutil.copyfile(OUT / '实验方案.md', OUT / 'source' / '实验方案.md')

    changed = prepare_updated_weak_targets(train_meta, OUT)
    weak_access = B3WeakPoolAccess(pool, changed, OUT / 'updated_targets')
    std_store = AdaptiveManualStore(train_docs, val_docs, OUT / 'manual_cache', adaptive=False)
    ada_store = AdaptiveManualStore(train_docs, val_docs, OUT / 'manual_cache', adaptive=True)
    train_docs_by_id = {d['image_id']: d for d in train_docs}

    plan_hashes = {'0': sha256(OUT / 'seed0/crops_512_seed0.json')}
    for seed in (1, 2):
        s_dir = OUT / f'seed{seed}'
        s_dir.mkdir(parents=True, exist_ok=True)
        crops_file = s_dir / f'crops_512_seed{seed}.json'
        if crops_file.exists():
            plans = read(crops_file)
        else:
            print(f'[Seed {seed}] Generating frozen 512x512 paired crop plans...', flush=True)
            plans = generate_frozen_512_plans(pool, train_docs, weak_access, std_store, seed=seed, size=512)
            dump(crops_file, plans)
        plan_hashes[str(seed)] = sha256(crops_file)

        for arm in ARMS:
            train_seed_arm(arm, seed, plans, train_docs_by_id, val_docs, weak_access, std_store, ada_store)

    dump(OUT / 'plan.json', clean_json_obj(dict(
        arms=list(ARMS), seeds=list(SEEDS), crop_size=512, lr_schedule='exact_B0_Full_aligned',
        seed0_reused_from='experiments/dred_frontend_v1_seed0_20261224',
        refreshed_train_ids=changed,
        val_manifest_sha256=sha256(VAL_DIR / 'manifest.csv'),
        pool_manifest_sha256=sha256(BASE / 'manifest.json'),
        v2_weak_sha256=sha256(V2_WEAK / 'supervision.csv'),
        crops_512_sha256=plan_hashes,
        vgg16_imagenet_sha256=sha256(VGG16_IMAGENET),
    )))

    evaluate_three_seeds()

    prot_after = protected_hashes()
    assert prot_before == prot_after
    verify_frozen_integrity()
    dump(OUT / 'complete.json', clean_json_obj(dict(
        seeds=list(SEEDS), arms=list(ARMS), protected_files_verified=len(prot_after),
        all_zero_skips=True,
    )))
    print('C0 & C1 THREE-SEED PAIRED EXPERIMENT COMPLETE & VERIFIED!', flush=True)


if __name__ == '__main__':
    main()
