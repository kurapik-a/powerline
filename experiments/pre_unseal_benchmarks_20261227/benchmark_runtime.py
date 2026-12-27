"""Phase 3: Same-hardware (RTX 5060 Ti 16GB) measured Params, GFLOPs, Peak VRAM,
and staged end-to-end latency (frontend FP32/FP16, trace, C2F coarse corridor, BV-PhysCat assoc).

No estimates: every single timing uses warmup + torch.cuda.synchronize() wall-clock measurements.
Never touches sealed test14.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

OUT = Path(__file__).resolve().parent
EX = OUT.parent
ROOT = EX.parent
SRC = ROOT / 'PowerLine-Curve-Detection'
TOOLS = ROOT / 'tools'
P = EX / 'p0_transfer_20261226'
V2_DIR = EX / 'l4_hn_ms_v2_3seeds_20261226'
MDV2_DIR = EX / 'mixed_domains_v2_20261226'
C0_DIR = EX / 'c0_c1_3seeds_v1_20261225'
LHR_DIR = EX / 'light_hr_3seeds_v1_20261225'
B0_DIR = EX / 'fullmask_reviewed_v1'
EXT_DIR = EX / 'ext_val15_prep_20261226'
TT_CACHE_RO = P / 'ttcache'
TT_MANIFEST_RO = P / 'ttmanifest.json'

sys.path[:0] = [
    str(OUT),
    str(P),
    str(SRC),
    str(TOOLS),
    str(EX / 'short_cross_20261226'),
    str(EX / 'c2f_corridor_img61_20261226'),
    str(EX / 'ext_val15_prep_20261226'),
]

import paired_eval
assert Path(paired_eval.__file__).resolve().parent == P
import adaptive
assert Path(adaptive.__file__).resolve().parent == P
import inputs as p0_inputs
assert Path(p0_inputs.__file__).resolve().parent == P
import run_public_baselines as rpb
assert Path(rpb.__file__).resolve().parent == OUT

from b0_freeze import read, set_seed
from light_hr_3seeds_run import build_model_3s
from local_graph import trace_maps
from local_model import LocalDetector, predict_maps
from run_c2f61 import COARSE_SIDE, FLOOR_WEIGHT, build_global_corridor


def _load_custom(arch_key: str, ckpt_path: Path):
    set_seed(0)
    if arch_key == 'b0':
        m = LocalDetector(pretrained=False)
    elif arch_key == 'c0':
        from dred_frontend_run import VggUnetDetector
        m = VggUnetDetector(pretrained=False)
    elif arch_key == 'l2':
        m = build_model_3s('L2_hrnet_w18_hr', pretrained=False)
    elif arch_key == 'l4':
        m = build_model_3s('L4_thinline_hrnet', pretrained=False)
    else:
        raise ValueError(arch_key)
    m.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
    return m.cuda().eval()


def _measure_flops_params(model, hw=(512, 512), is_dict_out=False):
    h, w = hw
    ph, pw = (-h) % 32, (-w) % 32
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    x = torch.randn(1, 3, h + ph, w + pw, device='cuda')
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        _ = model(x)
    gflops = fc.get_total_flops() / 1e9
    return round(params_m, 3), round(gflops, 2)


@torch.no_grad()
def _timed_forward_ms(model, rgb: np.ndarray, fp16: bool = False):
    h, w = rgb.shape[:2]
    x = torch.from_numpy(np.asarray(rgb).copy()).cuda().permute(2, 0, 1)[None].float() / 255.0
    mu = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    sd = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    x = (x - mu) / sd
    ph, pw = (-h) % 32, (-w) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect')
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if fp16:
        with torch.autocast('cuda', dtype=torch.float16):
            o = model(x)
    else:
        o = model(x)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return ms, o


def _warmup(model, rgb: np.ndarray, n: int = 3):
    for _ in range(n):
        _timed_forward_ms(model, rgb, fp16=False)
        _timed_forward_ms(model, rgb, fp16=True)


def _find_ckpt(pattern_list):
    for p in pattern_list:
        if p.exists():
            return p
    raise FileNotFoundError(f'None found: {pattern_list}')


def bench_model_on_images(name: str, model, imgs: list[np.ndarray], is_public: bool, bundle=None, mode: str = 'raw', do_c2f: bool = False, suite_label: str = 'val22'):
    p_m, gf_512 = _measure_flops_params(model, (512, 512))
    _, gf_864 = _measure_flops_params(model, (648, 864))
    _warmup(model, imgs[0], n=3)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    fe32_list, fe16_list, c2f_list, tr_list, as_list = [], [], [], [], []
    for rgb in imgs:
        h, w = rgb.shape[:2]
        ms32, _ = _timed_forward_ms(model, rgb, fp16=False)
        ms16, _ = _timed_forward_ms(model, rgb, fp16=True)
        fe32_list.append(ms32)
        fe16_list.append(ms16)

        c2f_ms = 0.0
        scale = 1.0
        if is_public:
            prob = rpb.predict_prob(model, rgb)
            t0 = time.perf_counter()
            _ = rpb.trace_prob_skeleton(prob, 0.35, 12.0)
            tr_ms = (time.perf_counter() - t0) * 1000.0
            as_ms = 0.0
        else:
            m = predict_maps(model, rgb)
            if do_c2f and max(w, h) > 1000:
                torch.cuda.synchronize()
                tc0 = time.perf_counter()
                scale = max(w, h) / float(COARSE_SIDE)
                small = np.array(Image.fromarray(rgb).resize((round(w / scale), round(h / scale)), Image.Resampling.BICUBIC))
                corridor, _ = build_global_corridor(predict_maps(model, small)['heat'][0], (h, w))
                m['heat'] = (m['heat'] * (FLOOR_WEIGHT + (1.0 - FLOOR_WEIGHT) * corridor)[None]).astype(np.float32)
                torch.cuda.synchronize()
                c2f_ms = (time.perf_counter() - tc0) * 1000.0
            t0 = time.perf_counter()
            ps, _ = trace_maps(m, 0.35, 12.0 * min(scale, 2.0))
            tr_ms = (time.perf_counter() - t0) * 1000.0
            if mode == 'raw' or bundle is None:
                as_ms = 0.0
            else:
                ta0 = time.perf_counter()
                rec = paired_eval.build(m, scale, rgb, bundle) if scale > 1.0 else paired_eval.official(m, rgb, bundle)
                if mode == 'adaptive':
                    for e, x in rec[4].items():
                        x['near'], x['far'] = paired_eval.features_at(rec[0], e)
                        x['guided'] = (scale > 1.0)
                    _, ps_o, sel_o = next(adaptive.options(rec))
                    _ = paired_eval.assemble(ps_o, sel_o, rec[-1])
                else:
                    _ = paired_eval.assemble(rec[0], rec[3], rec[-1])
                as_ms = (time.perf_counter() - ta0) * 1000.0
        c2f_list.append(c2f_ms)
        tr_list.append(tr_ms)
        as_list.append(as_ms)

    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    fe32 = float(np.mean(fe32_list))
    fe16 = float(np.mean(fe16_list))
    c2f = float(np.mean(c2f_list))
    tr = float(np.mean(tr_list))
    as_ = float(np.mean(as_list))
    tot32 = fe32 + c2f + tr + as_
    tot16 = fe16 + c2f + tr + as_
    row = {
        'suite': suite_label, 'model': name, 'mode': mode, 'c2f': int(do_c2f),
        'n_images': len(imgs), 'params_M': p_m, 'gflops_512': gf_512, 'gflops_864x648': gf_864,
        'peak_vram_MB': round(peak_mb, 1),
        'frontend_fp32_ms': round(fe32, 2), 'frontend_fp16_ms': round(fe16, 2),
        'c2f_coarse_ms': round(c2f, 2), 'trace_ms': round(tr, 2), 'assoc_ms': round(as_, 2),
        'total_fp32_ms': round(tot32, 2), 'fps_fp32': round(1000.0 / max(1e-6, tot32), 2),
        'total_fp16_ms': round(tot16, 2), 'fps_fp16': round(1000.0 / max(1e-6, tot16), 2),
    }
    print(f'[{suite_label:10s}] {name:22s} {mode:8s} c2f={int(do_c2f)}  P={p_m:5.2f}M  G512={gf_512:6.2f}  VRAM={peak_mb:6.1f}MB  fe32/16={fe32:5.1f}/{fe16:4.1f}  c2f={c2f:5.1f}  tr={tr:5.1f}  as={as_:5.1f}  tot32={tot32:6.1f}ms ({row["fps_fp32"]:5.2f} FPS)', flush=True)
    return row


def main():
    _, va_docs = p0_inputs.old.load_confirmed_docs()
    val_imgs = [np.array(Image.open(d['image_path']).convert('RGB')) for d in va_docs]

    ext_items = read(EXT_DIR / 'ext_val11_manifest.json')['items']
    ext_imgs = [np.array(Image.open(ROOT / it['rgb_png']).convert('RGB')) for it in ext_items if it['id'] in ('04', '34')]

    tt_val_meta = read(TT_MANIFEST_RO)['val'][:20]
    tt_imgs = [np.ascontiguousarray(np.load(TT_CACHE_RO / f"{r['key']}.npy")[:, :, :3]) for r in tt_val_meta]

    # Locate frozen checkpoints (read-only)
    b0_ckpt = _find_ckpt([B0_DIR / 'seed0/full_mask/fine_phase2.pt', B0_DIR / 'seed0/fine_phase2.pt'])
    c0_ckpt = _find_ckpt([C0_DIR / 'seed0/C0_vgg512_base/fine_phase2.pt', EX / 'dred_frontend_v1_seed0_20261224/C0_vgg512_base/fine_phase2.pt'])
    l2_ckpt = _find_ckpt([LHR_DIR / 'seed0/L2_hrnet_w18_hr/fine_phase2.pt'])
    l4_ckpt = _find_ckpt([LHR_DIR / 'seed0/L4_thinline_hrnet/fine_phase2.pt'])
    l4v2_ckpt = V2_DIR / 'seed0/fine_final.pt'
    d1_ckpt = MDV2_DIR / 'D1_long_anchor/seed0/final.pt'

    b_v2 = p0_inputs.load(P / 'cache/v20/fit.pkl')
    b_d1 = p0_inputs.load(MDV2_DIR / 'D1_long_anchor/seed0/refit_fit.pkl')
    b_l4 = p0_inputs.load(P / 'cache/base0/fit.pkl')

    rows = []

    # 1. Monitor val22
    for arch in ('lraspp_mnv3', 'deeplabv3_r50'):
        ckpt = OUT / 'monitor_baselines' / arch / 'final.pt'
        if ckpt.exists():
            m = rpb.build_public_model(arch, pretrained=False)
            m.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
            m.cuda().eval()
            rows.append(bench_model_on_images(arch, m, val_imgs, True, suite_label='val22'))
            del m; torch.cuda.empty_cache()

    for nm, ak, cp, bn, modes in (
        ('B0-Full (R18-FPN)', 'b0', b0_ckpt, None, ('raw',)),
        ('C0 (VGG16-UNet)', 'c0', c0_ckpt, None, ('raw',)),
        ('L2 (HRNet-W18-HR)', 'l2', l2_ckpt, None, ('raw',)),
        ('L4 (ThinLine-HRNet)', 'l4', l4_ckpt, b_l4, ('raw', 'anchored')),
        ('L4_v2 (ThinLine)', 'l4', l4v2_ckpt, b_v2, ('raw', 'anchored', 'adaptive')),
        ('D1_long_anchor', 'l4', d1_ckpt, b_d1, ('raw', 'anchored', 'adaptive')),
    ):
        m = _load_custom(ak, cp)
        for md in modes:
            rows.append(bench_model_on_images(nm, m, val_imgs, False, bundle=bn, mode=md, suite_label='val22'))
        del m; torch.cuda.empty_cache()

    # 2. High-res ext_val11 (1920x1080: #04, #34)
    m_d1 = _load_custom('l4', d1_ckpt)
    rows.append(bench_model_on_images('D1_long_anchor', m_d1, ext_imgs, False, bundle=b_d1, mode='raw', do_c2f=False, suite_label='ext_1080p'))
    rows.append(bench_model_on_images('D1_long_anchor', m_d1, ext_imgs, False, bundle=b_d1, mode='adaptive', do_c2f=True, suite_label='ext_1080p'))
    del m_d1; torch.cuda.empty_cache()

    # 3. TTPLA 864x486 (20 val imgs)
    for arch in ('lraspp_mnv3', 'deeplabv3_r50'):
        ckpt = OUT / 'ttpla_baselines' / arch / 'final.pt'
        if ckpt.exists():
            m = rpb.build_public_model(arch, pretrained=False)
            m.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
            m.cuda().eval()
            rows.append(bench_model_on_images(arch, m, tt_imgs, True, suite_label='ttpla_864'))
            del m; torch.cuda.empty_cache()

    m_d1 = _load_custom('l4', d1_ckpt)
    rows.append(bench_model_on_images('D1_long_anchor', m_d1, tt_imgs, False, bundle=b_d1, mode='raw', suite_label='ttpla_864'))
    rows.append(bench_model_on_images('D1_long_anchor', m_d1, tt_imgs, False, bundle=b_d1, mode='anchored', suite_label='ttpla_864'))
    del m_d1; torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'runtime_benchmark.csv', index=False, encoding='utf-8-sig')
    print(f'GPU: {torch.cuda.get_device_name(0)} | saved runtime_benchmark.csv ({len(df)} rows)', flush=True)


if __name__ == '__main__':
    main()
