"""Part 2 evaluator for mixed_domains_v3_20261227.

Reuses verified eval_mix_v2.py helpers for val22 M0 + 19-img integrity, ext_val11, 01-12 OSD,
and TTPLA val109 / test220, AND fits/evaluates strict train64 5-fold `oof_risk` calibrator.
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
MDV2_DIR = EX / 'mixed_domains_v2_20261226'
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'

sys.path[:0] = [
    str(OUT),
    str(MDV2_DIR),
    str(P),
    str(SRC),
    str(TOOLS),
    str(EX / 'short_cross_20261226'),
    str(EX / 'c2f_corridor_img61_20261226'),
    str(EX / 'ext_val15_prep_20261226'),
    str(EX / 'ttpla_zeroshot_20261226'),
    str(P / 'ttcache' / 'vendor'),
]

import eval_mix_v2 as ev2
assert Path(ev2.__file__).resolve().parent == MDV2_DIR
import oof_risk_calibrator as orc
assert Path(orc.__file__).resolve().parent == OUT

from b0_freeze import read, set_seed, state_digest
from light_hr_frontend_run import ThinLineHRNetDetector


def load_v3_model(arm: str, seed: int):
    set_seed(seed)
    model = ThinLineHRNetDetector(pretrained=False)
    ckpt = OUT / arm / f'seed{seed}/final.pt'
    meta = read(OUT / arm / f'seed{seed}/train_summary.json')
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    assert state_digest(sd) == meta['final_state_sha256'], f'{arm} s{seed} digest mismatch!'
    model.load_state_dict(sd)
    return model.cuda().eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['D4_tt_empty_no_ohem', 'D4b_tt_empty_ohem001'], required=True)
    ap.add_argument('--seed', type=int, choices=[0, 1, 2], required=True)
    ap.add_argument('--mode', choices=['val_only', 'full'], required=True)
    args = ap.parse_args()

    out_dir = OUT / args.arm / f'seed{args.seed}'
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_v3_model(args.arm, args.seed)

    if args.mode in ('val_only', 'full'):
        tr_docs, va_docs = ev2.old.load_confirmed_docs()
        m4a_suite, _ = ev2.old.build_m4a_suite(va_docs)
        ev2.eval_monitor_and_ext(model, args.arm, args.seed, out_dir, tr_docs, va_docs, m4a_suite)
        ev2.eval_ttpla_split(model, args.arm, args.seed, 'val', out_dir)

        # Also fit & evaluate strict train64 OOF risk calibrator
        oof_csv = out_dir / 'oof_risk_eval.csv'
        if not oof_csv.exists():
            bundle = ev2.load(out_dir / 'refit_fit.pkl')
            risk_obj = orc.fit_and_save_oof_risk(args.arm, args.seed, tr_docs, model)
            ext_items = read(ev2.EXT_DIR / 'ext_val11_manifest.json')['items']
            df_d = orc.eval_strategies_on_suites(args.arm, args.seed, model, bundle, risk_obj, va_docs, m4a_suite, ext_items)
            df_d.to_csv(out_dir / 'oof_risk_detail.csv', index=False, encoding='utf-8-sig')
            df_agg = orc._agg_df(df_d)
            df_agg.to_csv(oof_csv, index=False, encoding='utf-8-sig')
            (out_dir / 'oof_risk_meta.json').write_text(json.dumps({
                'arm': args.arm, 'seed': args.seed, 'tau_safe': risk_obj['tau_safe'],
                'n_oof_total': risk_obj['n_oof_total'],
                'n_oof_same': risk_obj['n_oof_same'],
                'n_oof_cross': risk_obj['n_oof_cross'],
                'base_oof_cwsr': round(100.0 * risk_obj['base_oof_cwsr'], 2),
                'oof_stats': risk_obj['oof_stats'],
            }, indent=2, ensure_ascii=False), encoding='utf-8')
            print(f'[{args.arm} s{args.seed}] OOF risk eval saved.', flush=True)

    if args.mode == 'full':
        ev2.eval_ttpla_split(model, args.arm, args.seed, 'test', out_dir)

    del model
    torch.cuda.empty_cache()
    print(f'[{args.arm} s{args.seed} mode={args.mode}] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
