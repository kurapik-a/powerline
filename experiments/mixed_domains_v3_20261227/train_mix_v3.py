"""Part 2 training script for mixed_domains_v3_20261227.

Exact single-factor ablation over D1_long_anchor:
  - Monitoring side 100% identical to D1_long_anchor (train64 scale=1.0 local_loss W=0.50,
    train1492 scale=1.0 weak_loss W=0.25, no mon_empty oversampling, no monitoring OHEM).
  - TTPLA side: TT_EMPTY_PROB=0.10 (6 empty train images), non-empty fg_prob=0.65,
    per-sample Dice ONLY on foreground-bearing crops.
  - Only difference between arms:
      D4_tt_empty_no_ohem   : lam_ohem_tt = 0.0  (pure empty no-Dice, NO OHEM)
      D4b_tt_empty_ohem001  : lam_ohem_tt = 0.01 (1/3 of D3's 0.03)

Strictly shares identical base RNG streams with D1_long_anchor (mixed_domains_v2_20261226).
Strictly read-only on all historical directories and never touches sealed test14.
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
MDV2_DIR = EX / 'mixed_domains_v2_20261226'
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'

sys.path[:0] = [
    str(OUT),
    str(MDV2_DIR),
    str(SRC),
    str(TOOLS),
    str(EX / 'l4_hn_ms_seed0_20261226'),
]

import train_mix_v2 as tv2
assert Path(tv2.__file__).resolve().parent == MDV2_DIR

from b0_freeze import set_seed, state_digest
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes

ARM_LAM = {
    'D4_tt_empty_no_ohem': 0.0,
    'D4b_tt_empty_ohem001': 0.01,
}


def train_arm_v3(arm: str, seed: int):
    assert arm in ARM_LAM
    lam_ohem_tt = ARM_LAM[arm]
    adir = OUT / arm / f'seed{seed}'
    if (adir / 'final.pt').exists() and (adir / 'train_summary.json').exists():
        print(f'[{arm} s{seed}] Already trained, skipping.', flush=True)
        return

    t0 = time.time()
    verify_frozen_integrity()
    prot_before = protected_hashes()
    train_docs, val_docs, pool, weak_access, test_ids = tv2.verify_splits_and_load()
    tt_paths, tt_empty_paths, tt_empty_keys, _ = tv2._check_tt_splits()

    model, init_state_sha, init_file_sha, init_rel = tv2.load_v2_init(seed)
    ms_store = tv2.ScaledManualStore(tv2.MANUAL_CACHE_RO, tv2.V1_MS_CACHE_RO)
    for d in train_docs:
        _ = ms_store.get(d, 1.0)

    adir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model.cuda().train()
    bb_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    opt = torch.optim.AdamW(
        [
            {'params': bb_params, 'lr': tv2.LR_BB},
            {'params': [p for p in model.parameters() if id(p) not in bb_ids], 'lr': tv2.LR_DEC},
        ],
        weight_decay=tv2.WD,
    )
    scaler = torch.amp.GradScaler('cuda', init_scale=2048)

    mu = torch.tensor([0.485, 0.456, 0.406], device='cuda')[None, :, None, None]
    sd_t = torch.tensor([0.229, 0.224, 0.225], device='cuda')[None, :, None, None]

    # Exact same base RNG seeds as train_mix_v2.py so ordering matches D1_long_anchor
    rng_tt_id = np.random.default_rng(1100 + seed * 101)
    rng_tt_geo = np.random.default_rng(1200 + seed * 101)
    rng_tt_emp = np.random.default_rng(1300 + seed * 101)
    rng_m_id = np.random.default_rng(2100 + seed * 101)
    rng_m_aug = np.random.default_rng(2200 + seed * 101)
    rng_w_id = np.random.default_rng(3100 + seed * 101)
    rng_w_aug = np.random.default_rng(3200 + seed * 101)

    tt_order = np.concatenate([rng_tt_id.permutation(len(tt_paths)) for _ in range(2)])
    assert len(tt_order) == 1810
    tt_ptr = 0
    m_order, m_ptr = [], 0
    w_order, w_ptr = [], 0
    tt_empty_sampled = 0
    tt_total_crops = 0
    m_total_crops = 0
    w_total_crops = 0
    total_skips = 0
    plan_digest_h = hashlib.sha256()

    t_tr = time.time()
    with (adir / 'train_log.jsonl').open('w', encoding='utf-8') as log:
        for step in range(tv2.TOTAL_STEPS):
            if step < tv2.WARMUP_STEPS:
                mult = (step + 1) / float(tv2.WARMUP_STEPS)
            else:
                prog = (step - tv2.WARMUP_STEPS) / float(max(1, tv2.TOTAL_STEPS - tv2.WARMUP_STEPS))
                mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg, base_lr in zip(opt.param_groups, (tv2.LR_BB, tv2.LR_DEC)):
                pg['lr'] = mult * base_lr

            opt.zero_grad(set_to_none=True)

            # 1. TTPLA sub-batch (empty sampling + skip-Dice on empty + lam_ohem_tt)
            n_tt = 3 if (step % 2 == 0) else 2
            tt_crops = []
            for _ in range(n_tt):
                base_idx = int(tt_order[tt_ptr])
                tt_ptr += 1
                use_emp = bool(rng_tt_emp.random() < tv2.TT_EMPTY_PROB)
                if use_emp:
                    p = tt_empty_paths[int(rng_tt_emp.integers(0, len(tt_empty_paths)))]
                    tt_empty_sampled += 1
                else:
                    p = tt_paths[base_idx]
                b, geo = tv2._crop_tt(p, rng_tt_geo, fg_prob=0.65)
                tt_crops.append(b)
                plan_digest_h.update(f'tt:{p.stem}:{geo}:{int(use_emp)}|'.encode())
            tt_total_crops += n_tt

            u = torch.from_numpy(np.stack(tt_crops)).cuda().permute(0, 3, 1, 2).float()
            x_tt = u[:, :3] / 255.0
            c_jit = torch.empty(n_tt, 1, 1, 1, device='cuda').uniform_(0.8, 1.2)
            b_jit = torch.empty(n_tt, 1, 1, 1, device='cuda').uniform_(-0.09, 0.09)
            x_tt = ((x_tt - 0.5) * c_jit + 0.5 + b_jit).clamp(0.0, 1.0)
            gt_tt, valid_tt, sk_tt = u[:, 3:4], 1.0 - u[:, 4:5], u[:, 5:6]
            with torch.autocast('cuda', dtype=torch.float16):
                z_tt = model((x_tt - mu) / sd_t)['heat']
                l_tt, tt_parts = tv2._tt_loss(z_tt, gt_tt, valid_tt, sk_tt, tt_empty_ohem=True, lam_ohem_tt=lam_ohem_tt)
                l_tt_scaled = l_tt * tv2.W_TT
            if not torch.isfinite(l_tt_scaled):
                raise FloatingPointError(f'{arm} s{seed} non-finite TTPLA loss at step {step+1}')
            scaler.scale(l_tt_scaled).backward()

            # 2. Monitoring train64 (EXACTLY D1_long_anchor)
            if m_ptr >= len(m_order):
                m_order = [int(k) for k in rng_m_id.permutation(len(train_docs))]
                m_ptr = 0
            d_m = train_docs[m_order[m_ptr]]
            m_ptr += 1
            m_total_crops += 1
            p_m = tv2._manual_crop_safe(ms_store.get(d_m, 1.0), rng_m_aug, bool(d_m['instances']), fg_prob=0.75, size=512)
            p_m = tv2.finalize_patch(p_m, rng_m_aug, allow_osd=False)
            plan_digest_h.update(f'm:{d_m["image_id"]}:1.0|'.encode())
            xm, tm = tv2.batch_tensors_hn([p_m])
            with torch.autocast('cuda', dtype=torch.float16):
                om = model(xm)
                l_m, _ = tv2._manual_loss_empty_safe(om, tm, is_d2=False)
                l_m_scaled = l_m * tv2.W_MON_MANUAL
            if not torch.isfinite(l_m_scaled):
                raise FloatingPointError(f'{arm} s{seed} non-finite manual loss at step {step+1}')
            scaler.scale(l_m_scaled).backward()

            # 3. Monitoring train1492 weak replay (EXACTLY D1_long_anchor)
            w_patches, w_weights, w_emp_flags = [], [], []
            for _ in range(2):
                if w_ptr >= len(w_order):
                    w_order = [int(k) for k in rng_w_id.permutation(len(pool))]
                    w_ptr = 0
                r_base = pool[w_order[w_ptr]]
                w_ptr += 1
                p_w = tv2.crop_weak_scaled(weak_access.get(r_base['image_id']), None, None, 1.0, rng_w_aug, size=512)
                p_w = tv2.finalize_patch(p_w, rng_w_aug, allow_osd=False)
                w_patches.append(p_w)
                w_weights.append(0.5 if (r_base['mask_conflict'] and not r_base.get('reviewed')) else 1.0)
                w_emp_flags.append(bool(r_base.get('empty', False)))
                plan_digest_h.update(f'w:{r_base["image_id"]}:1.0|'.encode())
            w_total_crops += 2
            xw, tw = tv2.batch_tensors_hn(w_patches)
            with torch.autocast('cuda', dtype=torch.float16):
                ow = model(xw)
                l_w, _ = tv2._weak_loss_empty_safe(ow, tw, w_weights, w_emp_flags, is_d2=False)
                l_w_scaled = l_w * tv2.W_MON_WEAK
            if not torch.isfinite(l_w_scaled):
                raise FloatingPointError(f'{arm} s{seed} non-finite weak loss at step {step+1}')
            scaler.scale(l_w_scaled).backward()

            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tv2.GRAD_CLIP))
            prev_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            sk = bool(scaler.get_scale() < prev_scale)
            if sk:
                total_skips += 1

            log.write(json.dumps({
                'step': step + 1, 'lr_mult': round(mult, 6), 'n_tt': n_tt,
                'l_tt': round(float(l_tt.detach()), 5),
                'tt_ohem': round(tt_parts['ohem'], 5), 'tt_fg': tt_parts['fg_crops'],
                'l_m': round(float(l_m.detach()), 5), 'l_w': round(float(l_w.detach()), 5),
                'grad_norm': round(gn, 4), 'skip': sk,
            }) + '\n')
            if (step + 1) % 100 == 0 or step == 0 or (step + 1) == tv2.TOTAL_STEPS:
                print(
                    f'[{arm} s{seed} {step+1:3d}/{tv2.TOTAL_STEPS}] '
                    f'tt={float(l_tt.detach()):.4f}(ohem={tt_parts["ohem"]:.4f},lam={lam_ohem_tt}) '
                    f'm={float(l_m.detach()):.4f} w={float(l_w.detach()):.4f} '
                    f'gn={gn:.2f} skips={total_skips} t={time.time()-t_tr:.1f}s',
                    flush=True,
                )

    assert tt_total_crops == 1810 and m_total_crops == 724 and w_total_crops == 1448
    assert protected_hashes() == prot_before
    verify_frozen_integrity()

    dest = adir / 'final.pt'
    torch.save(model.state_dict(), dest)
    summary = {
        'arm': arm, 'seed': seed, 'lam_ohem_tt': lam_ohem_tt,
        'init_ckpt': init_rel, 'init_file_sha256': init_file_sha, 'init_state_sha256': init_state_sha,
        'final_weight_sha256': tv2.sha256_file(dest), 'final_state_sha256': state_digest(model.state_dict()),
        'steps': tv2.TOTAL_STEPS, 'skips': total_skips,
        'tt_total_crops': tt_total_crops, 'tt_empty_sampled': tt_empty_sampled,
        'm_total_crops': m_total_crops, 'w_total_crops': w_total_crops,
        'tt_empty_keys': tt_empty_keys,
        'plan_sha256': plan_digest_h.hexdigest(),
        'train_seconds': round(time.time() - t_tr, 1),
        'total_seconds': round(time.time() - t0, 1),
        'peak_mem_MB': round(torch.cuda.max_memory_allocated() / 1e6, 1),
        'protected_hashes_unchanged': True, 'test_sealed_disjoint': True,
    }
    (adir / 'train_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[{arm} s{seed} DONE] skips={total_skips} tt_emp={tt_empty_sampled} t={time.time()-t0:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=list(ARM_LAM.keys()), required=True)
    ap.add_argument('--seed', type=int, choices=[0, 1, 2], required=True)
    args = ap.parse_args()
    train_arm_v3(args.arm, args.seed)


if __name__ == '__main__':
    main()
