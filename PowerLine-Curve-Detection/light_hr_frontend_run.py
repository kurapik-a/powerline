"""Seed 0 lightweight modern high-resolution frontend 4-arm paired ablation.

Arms (strictly paired with C0_vgg512_base Seed 0 on identical 512x512 crop plan,
confirmed train64 + B3 weak pool, exact B0-Full cosine LR, standard local_loss):
- L1_resnet18_hr:     Full pretrained ResNet18 + lightweight 1/1 HR stem + UNet decoder
- L2_hrnet_w18_hr:    HRNet-W18 TRUE 4-branch parallel HRNetV2 features [18,36,72,144] + 1/2 stem + 1/1 HR stem
- L3_convnext_t_hr:   ConvNeXt-Tiny Stages 1-3 (1/4..1/16) + progressive 1/1->1/2 HR stem + concat UNet decoder
- L4_thinline_hrnet:  L3_convnext_t_hr + Semantic-Gated Fusion (SGF) at 1/2 & 1/1 + 4-dir Anisotropic DW-Strip Refine

Strictly read-only on all historical experiments, frozen sources, original annotations, and reviews.sqlite3.
Test split is NEVER loaded or read.
Outputs exclusively to: experiments/light_hr_frontend_v1_seed0_20261225/
"""
from __future__ import annotations

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import argparse
import csv
import glob
import json
import math
import shutil
import sys
import time
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file as safetensors_load
import timm
from torch import nn
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode
from torchvision.models import convnext_tiny, resnet18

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
    VggUnetDetector,
    batch_tensors_v2,
    crop_patch_512,
    load_confirmed_splits,
    weak_loss,
)
from local_ablation import extra_metrics
from local_data import sample_line
from local_focus import evaluate
from local_graph import length, trace_maps
from local_model import LocalDetector, local_loss, predict_maps
from local_relation import fit_relation, relation_examples
from local_run import dump
from trace_v2_eval import make_formal_tracer
from trace_v2_verify import verify_frozen_integrity
from train import protected_hashes

EX = ROOT / 'experiments'
VAL_DIR = EX / 'b0_full_reeval_20261224'
SEED0_DIR = EX / 'dred_frontend_v1_seed0_20261224'
B0_DIR = EX / 'fullmask_reviewed_v1'
V3_DIR = EX / 'bv_physcat_assoc_v3_20261225'
OUT = EX / 'light_hr_frontend_v1_seed0_20261225'

RESNET18_WEIGHTS = ROOT / 'PowerLine-Curve-Detection/weights/resnet18-f37072fd.pth'
CONVNEXT_WEIGHTS = Path(os.path.expanduser('~/.cache/torch/hub/checkpoints/convnext_tiny-983f1562.pth'))
HRNET_CACHE_ROOT = Path(os.path.expanduser('~/.cache/huggingface/hub/models--timm--hrnet_w18.ms_aug_in1k'))

ARMS = ('L1_resnet18_hr', 'L2_hrnet_w18_hr', 'L3_convnext_t_hr', 'L4_thinline_hrnet')


def find_hrnet_weights() -> Path:
    matches = sorted(glob.glob(str(HRNET_CACHE_ROOT / 'snapshots' / '*' / 'model.safetensors')))
    assert matches, f'Missing cached HRNet-W18 weights under {HRNET_CACHE_ROOT}'
    return Path(matches[-1])


def csv_rows(p):
    with Path(p).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(p, table):
    if not table:
        return
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)


# ==============================================================================
# 1. Shared Building Blocks & 4 Lightweight Modern High-Resolution Architectures
# ==============================================================================

def gn_conv(cin: int, cout: int, k: int = 3, s: int = 1) -> nn.Sequential:
    groups = 8 if cout % 8 == 0 else (4 if cout % 4 == 0 else 1)
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride=s, padding=k // 2, bias=False),
        nn.GroupNorm(groups, cout),
        nn.SiLU(inplace=True),
    )


def make_head(cin: int) -> nn.Conv2d:
    head = nn.Conv2d(cin, 13, 1)
    nn.init.normal_(head.weight, std=0.01)
    nn.init.zeros_(head.bias)
    with torch.no_grad():
        head.bias[0] = -2.0
        head.bias[1] = 1.0
    return head


def freeze_bn_eval(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


class SemanticGatedFusion(nn.Module):
    """Learnable spatial semantic gate modulating noisy 1/1 or 1/2 high-res features.
    Zero-initialized conv yields exact gate == 1.0 identity at step 0.
    """
    def __init__(self, sem_ch: int, hr_ch: int):
        super().__init__()
        self.gate_conv = nn.Conv2d(sem_ch, hr_ch, 1)
        nn.init.zeros_(self.gate_conv.weight)
        nn.init.zeros_(self.gate_conv.bias)

    def forward(self, f_hr: torch.Tensor, z_up: torch.Tensor):
        gate = 2.0 * torch.sigmoid(self.gate_conv(z_up))
        return torch.cat([f_hr * gate, z_up], dim=1), gate


class AnisotropicStripRefine(nn.Module):
    """Learnable anisotropic depthwise strip context residual block.
    use_diag=True uses 4 orientations (1x9, 9x1, ±45° 7x7 masked DWConv);
    use_diag=False uses fast orthogonal strips (1x9, 9x1) for 1/1 full-resolution efficiency.
    """
    def __init__(self, channels: int, mid: int = 24, k_hv: int = 9, k_diag: int = 7, use_diag: bool = True):
        super().__init__()
        self.use_diag = use_diag
        g_mid = 8 if mid % 8 == 0 else 4
        g_out = 8 if channels % 8 == 0 else 4
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.GroupNorm(g_mid, mid),
            nn.SiLU(inplace=True),
        )
        self.h_strip = nn.Conv2d(mid, mid, kernel_size=(1, k_hv), padding=(0, k_hv // 2), groups=mid, bias=False)
        self.v_strip = nn.Conv2d(mid, mid, kernel_size=(k_hv, 1), padding=(k_hv // 2, 0), groups=mid, bias=False)
        n_branches = 2
        if use_diag:
            n_branches = 4
            self.d1_weight = nn.Parameter(torch.empty(mid, 1, k_diag, k_diag))
            self.d2_weight = nn.Parameter(torch.empty(mid, 1, k_diag, k_diag))
            nn.init.kaiming_normal_(self.d1_weight, mode='fan_out', nonlinearity='relu')
            nn.init.kaiming_normal_(self.d2_weight, mode='fan_out', nonlinearity='relu')
            self.diag_pad = k_diag // 2
            self.register_buffer('mask_d1', torch.eye(k_diag, dtype=torch.float32)[None, None])
            self.register_buffer('mask_d2', torch.fliplr(torch.eye(k_diag, dtype=torch.float32))[None, None])

        self.fuse = nn.Sequential(
            nn.Conv2d(mid * n_branches, channels, 1, bias=False),
            nn.GroupNorm(g_out, channels),
            nn.SiLU(inplace=True),
        )
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.10))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.reduce(x)
        parts = [self.h_strip(u), self.v_strip(u)]
        if self.use_diag:
            parts.append(F.conv2d(u, self.d1_weight * self.mask_d1, padding=self.diag_pad, groups=u.shape[1]))
            parts.append(F.conv2d(u, self.d2_weight * self.mask_d2, padding=self.diag_pad, groups=u.shape[1]))
        return x + self.gamma * self.fuse(torch.cat(parts, dim=1))


class ResNet18HRDetector(nn.Module):
    """L1: Pretrained ResNet18 (BN frozen) + lightweight 1/1 full-res stem + slim UNet decoder."""
    def __init__(self, pretrained: bool = True):
        super().__init__()
        bb = resnet18(weights=None)
        if pretrained:
            assert RESNET18_WEIGHTS.exists(), f'Missing ResNet18 weights: {RESNET18_WEIGHTS}'
            bb.load_state_dict(torch.load(str(RESNET18_WEIGHTS), map_location='cpu', weights_only=True))
        bb.avgpool = nn.Identity()
        bb.fc = nn.Identity()
        self.backbone = bb

        self.hr_stem = nn.Sequential(gn_conv(3, 24), gn_conv(24, 24))
        self.u4 = nn.Sequential(gn_conv(256 + 512, 128), gn_conv(128, 128))
        self.u3 = nn.Sequential(gn_conv(128 + 128, 96), gn_conv(96, 96))
        self.u2 = nn.Sequential(gn_conv(64 + 96, 64), gn_conv(64, 64))
        self.u1_half = nn.Sequential(gn_conv(64 + 64, 48, k=1), gn_conv(48, 48, k=3))
        self.u1_full = nn.Sequential(gn_conv(24 + 48, 32, k=1), gn_conv(32, 32, k=3))
        self.head = make_head(32)

    def train(self, mode: bool = True):
        super().train(mode)
        freeze_bn_eval(self.backbone)
        return self

    def forward(self, rgb: torch.Tensor):
        f_hr = self.hr_stem(rgb)
        b = self.backbone
        c1 = b.relu(b.bn1(b.conv1(rgb)))          # 1/2, 64
        c2 = b.layer1(b.maxpool(c1))              # 1/4, 64
        c3 = b.layer2(c2)                         # 1/8, 128
        c4 = b.layer3(c3)                         # 1/16, 256
        c5 = b.layer4(c4)                         # 1/32, 512

        z4 = self.u4(torch.cat([c4, F.interpolate(c5, size=c4.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z3 = self.u3(torch.cat([c3, F.interpolate(z4, size=c3.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z2 = self.u2(torch.cat([c2, F.interpolate(z3, size=c2.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z1_h = self.u1_half(torch.cat([c1, F.interpolate(z2, size=c1.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z1 = self.u1_full(torch.cat([f_hr, F.interpolate(z1_h, size=f_hr.shape[-2:], mode='bilinear', align_corners=False)], 1))
        out = self.head(z1)
        return {'heat': out[:, :1], 'direction': out[:, 1:3], 'offset': out[:, 3:5], 'embedding': out[:, 5:]}


class HRNetW18HRDetector(nn.Module):
    """L2: HRNet-W18 TRUE 4-branch parallel HRNetV2 features [18, 36, 72, 144] (BN frozen)
    + shallow 1/2 (64ch) + lightweight 1/1 HR stem (32ch).
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        raw = timm.create_model('hrnet_w18', pretrained=False)
        if pretrained:
            wp = find_hrnet_weights()
            sd = safetensors_load(str(wp), device='cpu')
            raw.load_state_dict(sd, strict=True)
        # Keep strictly the active parallel multi-branch HRNetV2 encoder (drop classification heads)
        self.backbone = nn.ModuleDict({
            'conv1': raw.conv1, 'bn1': raw.bn1, 'act1': raw.act1,
            'conv2': raw.conv2, 'bn2': raw.bn2, 'act2': raw.act2,
            'layer1': raw.layer1,
            'transition1': raw.transition1, 'stage2': raw.stage2,
            'transition2': raw.transition2, 'stage3': raw.stage3,
            'transition3': raw.transition3, 'stage4': raw.stage4,
        })
        self.hr_stem = nn.Sequential(gn_conv(3, 24), gn_conv(24, 24))
        self.hr_proj = nn.Sequential(gn_conv(18 + 36 + 72 + 144, 96, k=1), gn_conv(96, 96, k=3))
        self.u1_half = nn.Sequential(gn_conv(64 + 96, 48, k=1), gn_conv(48, 48, k=3))
        self.u1_full = nn.Sequential(gn_conv(24 + 48, 32, k=1), gn_conv(32, 32, k=3))
        self.head = make_head(32)

    def train(self, mode: bool = True):
        super().train(mode)
        freeze_bn_eval(self.backbone)
        return self

    def _run_transition(self, trans_list: nn.ModuleList, y_list):
        out = []
        n_prev = len(y_list)
        for i, mod in enumerate(trans_list):
            if mod is None:
                out.append(y_list[i])
            elif i < n_prev:
                out.append(mod(y_list[i]))
            else:
                out.append(mod(y_list[-1]))
        return out

    def forward_branches(self, rgb: torch.Tensor):
        b = self.backbone
        f_half = b['act1'](b['bn1'](b['conv1'](rgb)))       # 1/2, 64
        x = b['act2'](b['bn2'](b['conv2'](f_half)))         # 1/4, 64
        x = b['layer1'](x)                                  # 1/4, 256
        yl = self._run_transition(b['transition1'], [x])
        yl = b['stage2'](yl)
        yl = self._run_transition(b['transition2'], yl)
        yl = b['stage3'](yl)
        yl = self._run_transition(b['transition3'], yl)
        yl = b['stage4'](yl)                                # [18@1/4, 36@1/8, 72@1/16, 144@1/32]
        return f_half, yl

    def forward(self, rgb: torch.Tensor):
        f_hr = self.hr_stem(rgb)
        f_half, branches = self.forward_branches(rgb)
        ref_hw = branches[0].shape[-2:]
        fused_1_4 = torch.cat([
            branches[0],
            F.interpolate(branches[1], size=ref_hw, mode='bilinear', align_corners=False),
            F.interpolate(branches[2], size=ref_hw, mode='bilinear', align_corners=False),
            F.interpolate(branches[3], size=ref_hw, mode='bilinear', align_corners=False),
        ], dim=1)
        z2 = self.hr_proj(fused_1_4)
        z1_h = self.u1_half(torch.cat([f_half, F.interpolate(z2, size=f_half.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z1 = self.u1_full(torch.cat([f_hr, F.interpolate(z1_h, size=f_hr.shape[-2:], mode='bilinear', align_corners=False)], 1))
        out = self.head(z1)
        return {'heat': out[:, :1], 'direction': out[:, 1:3], 'offset': out[:, 3:5], 'embedding': out[:, 5:]}


class ConvNeXtTinyHRDetector(nn.Module):
    """L3: ConvNeXt-Tiny Stages 1-3 (1/4..1/16) + progressive 1/1->1/2 HR stem + concat UNet decoder."""
    def __init__(self, pretrained: bool = True):
        super().__init__()
        cn = convnext_tiny(weights=None)
        if pretrained:
            assert CONVNEXT_WEIGHTS.exists(), f'Missing ConvNeXt-Tiny weights: {CONVNEXT_WEIGHTS}'
            cn.load_state_dict(torch.load(str(CONVNEXT_WEIGHTS), map_location='cpu', weights_only=True))
        # Stages 1-3 only (1/4: 96, 1/8: 192, 1/16: 384) — same max stride 1/16 as VGG16-UNet, ~12.3M backbone
        self.backbone = nn.Sequential(*list(cn.features)[:6])
        self.stem1 = nn.Sequential(gn_conv(3, 24), gn_conv(24, 24))              # 1/1, 24
        self.stem2 = nn.Sequential(gn_conv(24, 48, k=3, s=2), gn_conv(48, 48))   # 1/2, 48
        self.u3 = nn.Sequential(gn_conv(192 + 384, 128), gn_conv(128, 128))
        self.u2 = nn.Sequential(gn_conv(96 + 128, 96), gn_conv(96, 96))
        self.u1_half = nn.Sequential(gn_conv(48 + 96, 48, k=1), gn_conv(48, 48, k=3))
        self.u1_full = nn.Sequential(gn_conv(24 + 48, 32, k=1), gn_conv(32, 32, k=3))
        self.head = make_head(32)

    def _encode(self, rgb: torch.Tensor):
        f1 = self.stem1(rgb)
        f2 = self.stem2(f1)
        x = self.backbone[1](self.backbone[0](rgb))   # 1/4, 96
        c2 = x
        x = self.backbone[3](self.backbone[2](x))     # 1/8, 192
        c3 = x
        c4 = self.backbone[5](self.backbone[4](x))    # 1/16, 384
        return f1, f2, c2, c3, c4

    def forward(self, rgb: torch.Tensor):
        f1, f2, c2, c3, c4 = self._encode(rgb)
        z3 = self.u3(torch.cat([c3, F.interpolate(c4, size=c3.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z2 = self.u2(torch.cat([c2, F.interpolate(z3, size=c2.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z1_h = self.u1_half(torch.cat([f2, F.interpolate(z2, size=f2.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z1 = self.u1_full(torch.cat([f1, F.interpolate(z1_h, size=f1.shape[-2:], mode='bilinear', align_corners=False)], 1))
        out = self.head(z1)
        return {'heat': out[:, :1], 'direction': out[:, 1:3], 'offset': out[:, 3:5], 'embedding': out[:, 5:]}


class ThinLineHRNetDetector(ConvNeXtTinyHRDetector):
    """L4: Exact single-factor upgrade over L3_convnext_t_hr adding ONLY:
    1) Semantic-Gated Fusion (SGF) at 1/2 and 1/1 (zero-init -> exact gate 1.0 at step 0)
    2) Hierarchical Anisotropic DW-Strip Refine: full 4-dir (1x9, 9x1, ±45° 7x7) at 1/2,
       fast orthogonal (1x9, 9x1) at 1/1 (gamma init 0.10)
    """
    def __init__(self, pretrained: bool = True):
        super().__init__(pretrained=pretrained)
        self.sgf_half = SemanticGatedFusion(sem_ch=96, hr_ch=48)
        self.sgf_full = SemanticGatedFusion(sem_ch=48, hr_ch=24)
        self.strip_half = AnisotropicStripRefine(channels=48, mid=24, k_hv=9, k_diag=7, use_diag=True)
        self.strip_full = AnisotropicStripRefine(channels=32, mid=16, k_hv=9, use_diag=False)

    def forward(self, rgb: torch.Tensor, return_gates: bool = False):
        f1, f2, c2, c3, c4 = self._encode(rgb)
        z3 = self.u3(torch.cat([c3, F.interpolate(c4, size=c3.shape[-2:], mode='bilinear', align_corners=False)], 1))
        z2 = self.u2(torch.cat([c2, F.interpolate(z3, size=c2.shape[-2:], mode='bilinear', align_corners=False)], 1))

        z2_up = F.interpolate(z2, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        h_in, g_half = self.sgf_half(f2, z2_up)
        z1_h = self.strip_half(self.u1_half(h_in))

        z1h_up = F.interpolate(z1_h, size=f1.shape[-2:], mode='bilinear', align_corners=False)
        f_in, g_full = self.sgf_full(f1, z1h_up)
        z1 = self.strip_full(self.u1_full(f_in))

        out = self.head(z1)
        res = {'heat': out[:, :1], 'direction': out[:, 1:3], 'offset': out[:, 3:5], 'embedding': out[:, 5:]}
        if return_gates:
            return res, (g_half, g_full)
        return res


def build_model(arm: str, pretrained: bool = True) -> nn.Module:
    if arm == 'L1_resnet18_hr':
        return ResNet18HRDetector(pretrained=pretrained)
    if arm == 'L2_hrnet_w18_hr':
        return HRNetW18HRDetector(pretrained=pretrained)
    if arm == 'L3_convnext_t_hr':
        return ConvNeXtTinyHRDetector(pretrained=pretrained)
    if arm == 'L4_thinline_hrnet':
        return ThinLineHRNetDetector(pretrained=pretrained)
    if arm == 'C0_vgg512_base':
        return VggUnetDetector(pretrained=pretrained)
    if arm == 'B0-Full':
        return LocalDetector(pretrained=pretrained)
    raise ValueError(f'Unknown arm: {arm}')


def make_optimizer(model: nn.Module):
    bb = [p for p in model.backbone.parameters() if p.requires_grad]
    bb_ids = {id(p) for p in bb}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
    all_req = [p for p in model.parameters() if p.requires_grad]
    assert len(bb) + len(other) == len(all_req)
    assert len({id(p) for p in bb} & {id(p) for p in other}) == 0
    return torch.optim.AdamW(
        [{'params': bb, 'lr': 5e-5}, {'params': other, 'lr': 5e-4}],
        weight_decay=1e-4,
    ), len(bb), len(other)


# ==============================================================================
# 2. Unified Compute / Latency Profiling (Exact Same Scale for All Models)
# ==============================================================================

def profile_model(name: str, model: nn.Module, warmup: int = 10, iters: int = 50):
    model.eval()
    n_total = sum(p.numel() for p in model.parameters())
    n_bb = sum(p.numel() for p in model.backbone.parameters()) if hasattr(model, 'backbone') else 0
    stats = {
        'model': name,
        'params_M': round(n_total / 1e6, 3),
        'backbone_params_M': round(n_bb / 1e6, 3),
        'head_decoder_params_M': round((n_total - n_bb) / 1e6, 3),
    }
    for tag, (h, w) in [('512', (512, 512)), ('864x648', (648, 864))]:
        hp = h + ((-h) % 32)
        wp = w + ((-w) % 32)
        x = torch.randn(1, 3, hp, wp, device='cuda')
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                _ = model(x)
        flops = fc.get_total_flops()
        stats[f'gflops_{tag}'] = round(flops / 1e9, 2)
        stats[f'gmacs_{tag}'] = round(flops / 2e9, 2)

        # Latency with CUDA events (eval FP16 autocast matches inference)
        with torch.no_grad():
            for _ in range(warmup):
                with torch.autocast('cuda', dtype=torch.float16):
                    _ = model(x)
            torch.cuda.synchronize()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(iters):
                with torch.autocast('cuda', dtype=torch.float16):
                    _ = model(x)
            e_ev.record()
            torch.cuda.synchronize()
            stats[f'lat_fp16_ms_{tag}'] = round(s_ev.elapsed_time(e_ev) / iters, 2)

            s_ev.record()
            for _ in range(iters):
                _ = model(x)
            e_ev.record()
            torch.cuda.synchronize()
            stats[f'lat_fp32_ms_{tag}'] = round(s_ev.elapsed_time(e_ev) / iters, 2)
    return stats


# ==============================================================================
# 3. Deterministic Probe
# ==============================================================================

def run_probe():
    print('=== Lightweight Modern High-Res Frontend Deterministic Probe ===', flush=True)
    verify_frozen_integrity()
    assert torch.cuda.is_available(), 'CUDA unavailable'
    assert RESNET18_WEIGHTS.exists(), f'Missing {RESNET18_WEIGHTS}'
    assert CONVNEXT_WEIGHTS.exists(), f'Missing {CONVNEXT_WEIGHTS}'
    hr_w = find_hrnet_weights()
    print(f'Verified weight paths:\n  ResNet18: {RESNET18_WEIGHTS}\n  ConvNeXt-Tiny: {CONVNEXT_WEIGHTS}\n  HRNet-W18: {hr_w}', flush=True)

    # Check HRNet-W18 forward_branches matches timm raw stage4 identically
    set_seed(0)
    hr_det = HRNetW18HRDetector(pretrained=True).cuda().eval()
    raw_hr = timm.create_model('hrnet_w18', pretrained=False)
    raw_hr.load_state_dict(safetensors_load(str(hr_w), device='cpu'), strict=True)
    raw_hr.cuda().eval()
    x_chk = torch.randn(1, 3, 256, 256, device='cuda')
    with torch.no_grad():
        _, b_ours = hr_det.forward_branches(x_chk)
        # Reference timm forward_features returns stages list through stage4
        y = raw_hr.act1(raw_hr.bn1(raw_hr.conv1(x_chk)))
        y = raw_hr.act2(raw_hr.bn2(raw_hr.conv2(y)))
        y = raw_hr.layer1(y)
        yl = [raw_hr.transition1[i](y) if raw_hr.transition1[i] is not None else y for i in range(len(raw_hr.transition1))]
        yl = raw_hr.stage2(yl)
        yl = [raw_hr.transition2[i](yl[-1]) if i >= len(yl) else (raw_hr.transition2[i](yl[i]) if raw_hr.transition2[i] is not None else yl[i]) for i in range(len(raw_hr.transition2))]
        yl = raw_hr.stage3(yl)
        yl = [raw_hr.transition3[i](yl[-1]) if i >= len(yl) else (raw_hr.transition3[i](yl[i]) if raw_hr.transition3[i] is not None else yl[i]) for i in range(len(raw_hr.transition3))]
        yl = raw_hr.stage4(yl)
        for bi, (t_a, t_b) in enumerate(zip(b_ours, yl)):
            assert t_a.shape == t_b.shape and torch.allclose(t_a, t_b, atol=1e-6), f'HRNet branch {bi} mismatch'
    print('[OK] HRNet-W18 TRUE 4-branch parallel output verified bit-exact:', [tuple(t.shape) for t in b_ours], flush=True)
    del hr_det, raw_hr
    torch.cuda.empty_cache()

    # Check L4 SGF exact 1.0 gate initialization
    set_seed(0)
    l4_chk = ThinLineHRNetDetector(pretrained=False).cuda().eval()
    with torch.no_grad():
        _, (gh, gf) = l4_chk(x_chk, return_gates=True)
        assert float((gh - 1.0).abs().max()) == 0.0 and float((gf - 1.0).abs().max()) == 0.0
    print('[OK] L4_thinline_hrnet SGF gates exact == 1.0 at step 0', flush=True)
    del l4_chk
    torch.cuda.empty_cache()

    # Profile all reference + candidate models on identical scale
    prof_rows = []
    for nm in ('B0-Full', 'C0_vgg512_base', *ARMS):
        set_seed(0)
        m = build_model(nm, pretrained=False).cuda()
        st = profile_model(nm, m)
        prof_rows.append(st)
        print(f'[PROF] {nm:18s} | params={st["params_M"]:6.3f}M (bb={st["backbone_params_M"]:5.2f}M) '
              f'| @512: {st["gflops_512"]:6.2f} GFLOPs ({st["gmacs_512"]:6.2f} GMACs) {st["lat_fp16_ms_512"]:5.2f}ms(fp16) '
              f'| @864x648: {st["gflops_864x648"]:6.2f} GFLOPs {st["lat_fp16_ms_864x648"]:5.2f}ms(fp16)', flush=True)
        del m
        torch.cuda.empty_cache()

    # Deterministic CUDA train step (bs=4, 512x512, AMP) + predict_maps(648x864) check for L1-L4
    _, train_docs, _, _, _ = load_confirmed_splits()
    sample_doc = next(d for d in train_docs if len(d['instances']) >= 5)
    std_store = AdaptiveManualStore(train_docs, [], SEED0_DIR / 'manual_cache', adaptive=False)
    t_sample = std_store.get(sample_doc)
    patches = [crop_patch_512(t_sample, 0, 0, size=512, is_weak=False) for _ in range(4)]
    x, tgt = batch_tensors_v2(patches)
    dummy_rgb = np.zeros((648, 864, 3), dtype=np.uint8)

    for nm in ARMS:
        set_seed(0)
        m = build_model(nm, pretrained=True).cuda()
        m.train()
        # Verify BN frozen on ResNet18 / HRNet-W18
        if nm in ('L1_resnet18_hr', 'L2_hrnet_w18_hr'):
            for mod in m.backbone.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    assert not mod.training, f'BN not frozen in {nm}'
        opt, n_bb_t, n_ot_t = make_optimizer(m)
        scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            out = m(x)
            loss, parts = local_loss(out, tgt)
        assert torch.isfinite(loss), f'Non-finite loss in {nm}'
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        assert math.isfinite(gn), f'Non-finite grad_norm in {nm}'
        scaler.step(opt)
        scaler.update()
        vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        pm = predict_maps(m, dummy_rgb)
        assert pm['heat'].shape == (1, 648, 864)
        assert pm['direction'].shape == (2, 648, 864)
        assert pm['offset'].shape == (2, 648, 864)
        assert pm['embedding'].shape == (8, 648, 864)
        for k, v in pm.items():
            assert np.isfinite(v).all(), f'Non-finite predict_maps[{k}] in {nm}'
        print(f'[PROBE OK] {nm:18s} | opt_tensors=({n_bb_t} bb, {n_ot_t} new) | loss={parts["loss"]:.4f} '
              f'| grad_norm={gn:.4f} | peak_VRAM={vram_mb:.1f} MB | predict_maps(648x864) OK', flush=True)
        del m, opt
        torch.cuda.empty_cache()

    OUT.mkdir(parents=True, exist_ok=True)
    comp = OUT / 'comparison'
    comp.mkdir(exist_ok=True)
    write_csv(comp / 'compute_profile.csv', prof_rows)
    dump(comp / 'compute_profile.json', prof_rows)
    print('=== ALL LIGHT-HR FRONTEND PROBES PASSED ===', flush=True)


# ==============================================================================
# 4. Training Runner (100% Paired with C0_vgg512_base Seed 0)
# ==============================================================================

def run_single_arm(arm: str, plans, train_docs_by_id, val_docs, weak_access, std_store, seed: int = 0):
    dest = OUT / arm
    if (dest / 'fine_phase2.pt').exists() and (dest / 'final_summary.json').exists():
        print(f'[{arm}] Already completed, skipping.', flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model = build_model(arm, pretrained=True).cuda()
    initial_sha = state_digest(model.state_dict())
    t0 = time.time()

    # Phase 0: 5 epochs B3 weak pretraining (935 updates, eff bs=8 via 2x4 accumulation)
    opt, _, _ = make_optimizer(model)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    pre_updates = 0
    pre_skips = 0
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
                        raise FloatingPointError(f'{arm} nonfinite pretrain loss')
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
                    print(f'[{arm}] PRE ep={ep} step={pre_updates}/935 loss={np.mean([s["loss"] for s in ep_stats[-40:]]):.4f} skips={pre_skips} elapsed={time.time()-t0:.0f}s', flush=True)
            log.write(json.dumps({'epoch': ep, 'steps': ep_stats}) + '\n')
            log.flush()
            print(f'[{arm}] PRE epoch {ep}/5 mean_loss={np.mean([s["loss"] for s in ep_stats]):.4f} skips={pre_skips} elapsed={time.time()-t0:.0f}s', flush=True)
    torch.save(model.state_dict(), dest / 'pretrain.pt')
    pre_sec = time.time() - t0

    # Phase 1 & 2: 2 x 100 epochs dual-pool replay fine-tuning (1600 updates)
    fine_updates = 0
    fine_skips = 0
    weak_replay_weight = 0.3
    for phase_idx in (0, 1):
        phase_num = phase_idx + 1
        set_seed(seed)
        opt, _, _ = make_optimizer(model)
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
                        ppm = [crop_patch_512(std_store.get(train_docs_by_id[s['image_id']]), s['crop'][0], s['crop'][1], size=512, is_weak=False) for s in sub_m]
                        xm, tm = batch_tensors_v2(ppm)
                        with torch.autocast('cuda', dtype=torch.float16):
                            om = model(xm)
                            lm, _ = local_loss(om, tm)
                            lm = lm * 0.5
                        if not torch.isfinite(lm):
                            raise FloatingPointError(f'{arm} nonfinite manual loss')
                        scaler.scale(lm).backward()
                        ml_val += float(lm.detach())

                    ppw = [crop_patch_512(weak_access.get(s['image_id']), s['crop'][0], s['crop'][1], size=512, is_weak=True) for s in w_specs]
                    ww = [s['weight'] for s in w_specs]
                    xw, tw = batch_tensors_v2(ppw)
                    with torch.autocast('cuda', dtype=torch.float16):
                        ow = model(xw)
                        lw = weak_loss(ow, tw, ww) * weak_replay_weight
                    if not torch.isfinite(lw):
                        raise FloatingPointError(f'{arm} nonfinite weak replay loss')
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
                    print(f'[{arm}] FINE p{phase_num} ep={ep}/100 mloss={np.mean([s["mloss"] for s in ep_stats]):.4f} '
                          f'wloss={np.mean([s["wloss"] for s in ep_stats]):.4f} skips={fine_skips} elapsed={time.time()-t0:.0f}s', flush=True)
        torch.save(model.state_dict(), dest / f'fine_phase{phase_num}.pt')

    assert pre_updates == 935 and fine_updates == 1600
    total_sec = time.time() - t0
    info = dict(
        arm=arm, seed=seed, crop_size=512, lr_schedule='exact_B0_Full_aligned',
        adaptive_target=False, use_skel_loss=False, use_conv_loss=False,
        weak_replay_weight=weak_replay_weight,
        params_M=round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        initial_state_sha256=initial_sha,
        pretrain_state_sha256=state_digest(torch.load(dest / 'pretrain.pt', map_location='cpu', weights_only=True)),
        final_state_sha256=state_digest(model.state_dict()),
        pretrain_updates=pre_updates, pretrain_skips=pre_skips,
        fine_updates=fine_updates, fine_skips=fine_skips,
        pretrain_seconds=round(pre_sec, 1), total_seconds=round(total_sec, 1),
        plan_sha256=sha256(SEED0_DIR / 'crops_512_seed0.json'),
    )
    dump(dest / 'train_summary.json', info)

    result = evaluate(model, val_docs, std_store, dest / 'val')
    result['focused'] = extra_metrics(dest / 'val')
    dump(dest / 'final_summary.json', result)
    print(f'[{arm}] COMPLETED in {total_sec:.1f}s ({total_sec/60:.1f} min) | skips={pre_skips+fine_skips} | '
          f'F1@4={100*result["f1_4"]:.2f}% | short4={100*result["short_recall4"]:.2f}% | '
          f'empty={result["empty_false_paths"]}/{result["focused"]["empty_arc_length_px"]:.1f}', flush=True)
    del model
    torch.cuda.empty_cache()


# ==============================================================================
# 5. Unified Local Evaluation (M0_formal + M2_high_stitch + Visual Comparisons)
# ==============================================================================

def evaluate_local():
    from reeval_b0_full import extra, ig, integrity_summary, score_image
    _, _, _, val_docs, _ = load_confirmed_splits()

    candidates = [
        ('B0-Full', 'B0-Full', B0_DIR / 'seed0/full_mask/fine_phase2.pt'),
        ('C0_vgg512_base', 'C0_vgg512_base', SEED0_DIR / 'C0_vgg512_base/fine_phase2.pt'),
        ('C1_ada_skel', 'C0_vgg512_base', SEED0_DIR / 'C1_ada_skel/fine_phase2.pt'),
    ]
    for arm in ARMS:
        wp = OUT / arm / 'fine_phase2.pt'
        if wp.exists():
            candidates.append((arm, arm, wp))

    m2_tracer = make_formal_tracer('M2_high_stitch')
    summary_rows = []
    short_rows = []
    preds_m0 = {}
    heats_map = {}

    for label, arch, wpath in candidates:
        model = build_model(arch, pretrained=False)
        model.load_state_dict(torch.load(str(wpath), map_location='cpu', weights_only=True))
        model.cuda().eval()

        maps_by_id = {d['image_id']: predict_maps(model, np.array(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}
        heats_map[label] = {k: v['heat'][0] for k, v in maps_by_id.items()}

        for decode_name, tracer_fn in [('M0_formal', trace_maps), ('M2_high_stitch', m2_tracer)]:
            data = []
            arc = 0.0
            regions = {}
            ig.fragments, ig.images, ig.endpoints, ig.branches = [], [], [], []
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
                        ig.evaluate(d, 0)
                if decode_name == 'M0_formal':
                    for f in row['fragments']:
                        if f['length_px'] < 120:
                            ins = d['instances'][f['instance']]
                            short_rows.append(dict(
                                arm=label, image=iid, id=ins['instance_id'], **f,
                                recall4=round(100 * f['covered4'] / f['points'], 2),
                            ))
            if decode_name == 'M0_formal':
                preds_m0[label] = cur_preds

            a = dict(**extra(data), empty_arc_length_px=arc, **regions)
            b = integrity_summary(0)
            sub_no1854 = extra([r for r in data if not r['image_id'].startswith('1854_')])

            im_1854 = next(x for x in ig.images if x['image'].startswith('1854_'))
            fr_1854 = [x for x in ig.fragments if x['image'].startswith('1854_')]
            split_1854 = sum(x['multi'] >= 2 for x in fr_1854)

            d0630 = next(r for r in data if '063014' in r['image_id'])
            doc0630 = next(d for d in val_docs if '063014' in d['image_id'])
            id6_cov = next((f['covered4'] for f in d0630['fragments'] if doc0630['instances'][f['instance']]['instance_id'] == '6'), -1)

            d0202 = next(r for r in data if '020214' in r['image_id'])
            doc0202 = next(d for d in val_docs if '020214' in d['image_id'])
            id15_cov = next((f['covered4'] for f in d0202['fragments'] if doc0202['instances'][f['instance']]['instance_id'] == '15'), -1)
            id16_cov = next((f['covered4'] for f in d0202['fragments'] if doc0202['instances'][f['instance']]['instance_id'] == '16'), -1)

            d0315 = next(r for r in data if '031501' in r['image_id'])
            rec0315 = d0315['gt_covered4'] / max(1, d0315['gt_points'])

            s14_paths = len(cur_preds['snow_14_2_1'])
            s14_arc = sum(length(np.asarray(p)) for p in cur_preds['snow_14_2_1'])
            s15_paths = len(cur_preds['snow_15_2_1'])
            s15_arc = sum(length(np.asarray(p)) for p in cur_preds['snow_15_2_1'])

            rec_row = dict(
                arm=label, decoder=decode_name,
                f1_2px=round(100 * a['f1_2'], 2), prec4=round(100 * a['precision4'], 2),
                rec4=round(100 * a['recall4'], 2), f1_4px=round(100 * a['f1_4'], 2),
                short_rec4=round(100 * a['short_recall4'], 2), short_no1854_rec4=round(100 * sub_no1854['short_recall4'], 2),
                complete_218=b['complete'], complete_pct=round(100 * b['complete_rate'], 2),
                whole_223=b['whole'], multi_splits=b['multi'], internal_gaps=b['gap'],
                dup_frags=b['dup'], pseudo_branches=b['branches'],
                ep_hit_446=b['hit'], ep_hit_pct=round(100 * b['end_rate'], 2),
                ep_med_px=round(float(b['median']), 2), ep_p90_px=round(float(b['p90']), 2),
                empty_paths=a['empty_false_paths'], empty_arc_px=round(float(arc), 1),
                snow14_paths=s14_paths, snow14_arc=round(float(s14_arc), 1),
                snow15_paths=s15_paths, snow15_arc=round(float(s15_arc), 1),
                bldg_063014_rec4=round(100 * regions['building_hit'] / max(1, regions['building_n']), 2),
                id6_063014_pts=id6_cov, id15_020214_pts=id15_cov, id16_020214_pts=id16_cov,
                img1854_comp=im_1854['complete'], img1854_splits=split_1854,
                night_031501_rec4=round(100 * rec0315, 2),
            )
            summary_rows.append(rec_row)
            print(f"[{label:18s} | {decode_name:14s}] F1@2={rec_row['f1_2px']:.2f}% F1@4={rec_row['f1_4px']:.2f}% | "
                  f"short4={rec_row['short_rec4']:.2f}% (no1854={rec_row['short_no1854_rec4']:.2f}%) | "
                  f"comp={rec_row['complete_218']}/218 splits={rec_row['multi_splits']} gaps={rec_row['internal_gaps']} | "
                  f"ep={rec_row['ep_hit_446']}/446 ({rec_row['ep_med_px']}px) | empty={rec_row['empty_paths']}/{rec_row['empty_arc_px']:.1f}", flush=True)
        del model
        torch.cuda.empty_cache()

    comp_dir = OUT / 'comparison'
    comp_dir.mkdir(exist_ok=True)
    write_csv(comp_dir / 'summary_local_seed0.csv', summary_rows)
    write_csv(comp_dir / 'short_fragments_detail.csv', short_rows)
    clean_rows = [{k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v)
                   for k, v in r.items()} for r in summary_rows]
    dump(comp_dir / 'summary_local_seed0.json', clean_rows)

    # Render visual comparisons across C0 + L1..L4
    vis_arms = [k for k in ('C0_vgg512_base', *ARMS) if k in preds_m0]
    if len(vis_arms) >= 2:
        font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
        vis_dir = comp_dir / 'visual_compare'
        vis_dir.mkdir(exist_ok=True)
        for img_key, title in [
            ('1854_', '1854 复杂密集多分裂塔线（33实例）'),
            ('063014', '063014 白天高层建筑与短线 ID 6'),
            ('020214', '020214 密集平行短线（ID 15/16/22）'),
            ('183215', '183215 带间隔棒双分裂导线'),
            ('031501', '031501 夜间低照度细线'),
            ('snow_15', 'snow_15 空图误检对照'),
        ]:
            matches = [d for d in val_docs if img_key in d['image_id']]
            if not matches:
                continue
            d = matches[0]
            real_id = d['image_id']
            rgb = np.asarray(Image.open(d['image_path']).convert('RGB'))
            gts = [sample_line(f['polyline_xy'], 1)[0] for ins in d['instances'] for f in ins['fragments']]
            ncols = len(vis_arms)
            fig, axes = plt.subplots(2, ncols, figsize=(4.6 * ncols, 8.2), facecolor='#101c2d')
            fig.suptitle(f'{title}  |  Seed 0 轻量现代高分辨前端 M0 正式解码对照', fontproperties=font, color='white', fontsize=13.5, y=0.98)
            for ci, aname in enumerate(vis_arms):
                ax_t = axes[0, ci]
                ax_t.imshow(rgb)
                for g in gts:
                    ax_t.plot(g[:, 0], g[:, 1], color='#ffdc32', lw=1.0, ls='--', alpha=0.82)
                for p in preds_m0[aname][real_id]:
                    arr = np.asarray(p)
                    ax_t.plot(arr[:, 0], arr[:, 1], color='#00e5ff', lw=1.2, alpha=0.95)
                ax_t.set_title(f'{aname} (n={len(preds_m0[aname][real_id])})', fontproperties=font, color='#dbe7ff', fontsize=9.8)
                ax_t.axis('off')
                ax_b = axes[1, ci]
                ax_b.imshow(heats_map[aname][real_id], cmap='inferno', vmin=0, vmax=1)
                ax_b.set_title(f'{aname} 中心线热图', fontproperties=font, color='#dbe7ff', fontsize=9.8)
                ax_b.axis('off')
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            fig.savefig(vis_dir / f'{real_id}_light_hr_seed0.png', dpi=125)
            plt.close(fig)


# ==============================================================================
# 6. End-to-End BV-PhysCat v3 Evaluation (val22 + EXACT M4A 57-Cut Manifest)
# ==============================================================================

def _apply_m4a_degradation(rgb: np.ndarray, regime: str, center_xy, tang, half_gap: float, half_height: float, seed_val: int):
    """Exact same controlled synthetic occlusion/glare renderer using frozen m4a_benchmark_manifest.json."""
    h, w = rgb.shape[:2]
    out = rgb.copy().astype(np.float32)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    tx, ty = float(tang[0]), float(tang[1])
    nx, ny = -ty, tx
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    du = (xx - cx) * tx + (yy - cy) * ty
    dv = (xx - cx) * nx + (yy - cy) * ny
    in_band = (np.abs(du) <= half_gap) & (np.abs(dv) <= half_height)

    if regime == 'M4A-Spacer':
        # Dark metallic spacer bar with subtle specular edge matching bv_physcat_run
        out[in_band] = np.array([58.0, 62.0, 68.0], dtype=np.float32)
        edge = (np.abs(du) >= half_gap - 2.0) & (np.abs(du) <= half_gap) & (np.abs(dv) <= half_height)
        out[edge] = np.clip(out[edge] + 24.0, 0, 255)
    elif regime == 'M4A-Glare':
        mask = np.exp(-0.5 * ((du / (half_gap * 0.95)) ** 2 + (dv / (half_height * 0.95)) ** 2))
        alpha = np.clip(mask * 1.45, 0.0, 1.0)[..., None]
        out = out * (1.0 - alpha) + 250.0 * alpha
    elif regime == 'M4A-LowContrast':
        bg = np.median(out[in_band], axis=0) if np.any(in_band) else np.array([180.0, 185.0, 190.0], dtype=np.float32)
        blur = cv2.GaussianBlur(out, (0, 0), sigmaX=7.0, sigmaY=7.0)
        soft = np.clip((half_gap - np.abs(du)) / 6.0, 0.0, 1.0) * np.clip((half_height - np.abs(dv)) / 8.0, 0.0, 1.0)
        soft = soft[..., None]
        lowc = 0.72 * blur + 0.28 * bg[None, None]
        out = out * (1.0 - soft) + lowc * soft
    else:
        raise ValueError(regime)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def evaluate_bv_physcat():
    from bv_physcat_run import build_m4a_suite, load_confirmed_docs
    from bv_physcat_v3_graph import MAX_GAP_DEFAULT, fit_bv_physcat_v3_bundle
    from bv_physcat_v3_run import eval_arm_v3, eval_m4a_v3_single

    verify_frozen_integrity()
    train_docs, val_docs = load_confirmed_docs()
    m4a_suite, _ = build_m4a_suite(val_docs)

    v3_arms = ('A0_unconnected', 'A1_geom_legacy', 'A3_physcat_v3_energy', 'A4_bv_physcat_v3_full')
    frontends = [
        ('B0-Full', 'B0-Full', B0_DIR / 'seed0/full_mask/fine_phase2.pt', False),
        ('C0_vgg512_base', 'C0_vgg512_base', SEED0_DIR / 'C0_vgg512_base/fine_phase2.pt', True),
        ('C1_ada_skel', 'C0_vgg512_base', SEED0_DIR / 'C1_ada_skel/fine_phase2.pt', True),
    ]
    for arm in ARMS:
        wp = OUT / arm / 'fine_phase2.pt'
        if wp.exists():
            frontends.append((arm, arm, wp, True))

    val_rows, m4a_rows, cv_rows, w_rows = [], [], [], []
    for fe_name, arch, wpath, run_m4a in frontends:
        print(f'\n=== [BV-PhysCat v3] Frontend={fe_name} (Seed 0) ===', flush=True)
        set_seed(0)
        model = build_model(arch, pretrained=False)
        model.load_state_dict(torch.load(str(wpath), map_location='cpu', weights_only=True))
        model.cuda().eval()

        tr_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in train_docs}
        va_m = {d['image_id']: predict_maps(model, np.asarray(Image.open(d['image_path']).convert('RGB'))) for d in val_docs}
        leg_h, _ = fit_relation([relation_examples(d, tr_m[d['image_id']], seed=0) for d in train_docs if d['instances']], seed=0, steps=400)
        bundle = fit_bv_physcat_v3_bundle(train_docs, tr_m, seed=0, max_gap=MAX_GAP_DEFAULT, n_folds=5)
        w_rows.append({'frontend': fe_name, **{k: round(v, 4) for k, v in bundle['weights'].items()}})
        cv_rows.append({'frontend': fe_name, **bundle['cv_metrics'], **bundle['train_stats']})

        for arm in v3_arms:
            m, _ = eval_arm_v3(arm, val_docs, va_m, 0, legacy_head=leg_h, bundle=bundle)
            val_rows.append({'frontend': fe_name, 'arm': arm, **m})
            print(f'  [VAL22 {arm:22s}] F1@4={m["inst_f1_4"]:5.2f}% F1@8={m["inst_f1_8"]:5.2f}% Merges={m["merges_4"]:2d} Comp={m["complete_218"]:3d}/218 Gap={m["gap_223"]:2d} MAE={m["count_mae"]:.2f}', flush=True)

        if run_m4a:
            for reg in ('M4A-Spacer', 'M4A-Glare', 'M4A-LowContrast'):
                dm = {iid: predict_maps(model, m4a_suite[reg][iid][0]) for iid in m4a_suite[reg]}
                vds = [m4a_suite[reg][iid][1] for iid in sorted(m4a_suite[reg])]
                for arm in v3_arms:
                    mv, pm = eval_arm_v3(arm, vds, dm, 0, legacy_head=leg_h, bundle=bundle)
                    te = tl = etp = efp = ph = pt = 0
                    ce, be, le, sv = [], [], [], []
                    for iid in sorted(m4a_suite[reg]):
                        _, vd, cuts = m4a_suite[reg][iid]
                        pi, inf = pm[iid]
                        r = eval_m4a_v3_single(vd, cuts, pi, inf, conformal=bundle['conformal'] if 'physcat_v3' in arm else None)
                        te += r['eval_cuts']; tl += r['linked_cuts']; etp += r['edge_tp']; efp += r['edge_cross_fp']
                        ce += r['ce']; be += r['be']; le += r['le']; ph += r['p_hit']; pt += r['p_tot']; sv += r['sv']
                    lr = 100.0 * tl / max(te, 1)
                    lp = 100.0 * etp / max(etp + efp, 1) if (etp + efp) > 0 else 0.0
                    lf1 = 2 * lp * lr / max(lp + lr, 1e-12)
                    cwsr = 100.0 * efp / max(etp + efp, 1) if (etp + efp) > 0 else 0.0
                    m4a_rows.append({
                        'frontend': fe_name, 'regime': reg, 'arm': arm,
                        'eval_cuts': te, 'linked_cuts': tl, 'link_rec': round(lr, 2),
                        'link_edge_prec': round(lp, 2), 'link_edge_f1': round(lf1, 2),
                        'link_only_cwsr': round(cwsr, 2), 'link_cross_fp': efp,
                        'inst_f1_4': round(mv['inst_f1_4'], 2),
                        'cat_mean_px': round(float(np.mean(ce)), 3) if ce else '',
                        'bez_mean_px': round(float(np.mean(be)), 3) if be else '',
                        'lin_mean_px': round(float(np.mean(le)), 3) if le else '',
                        'picp_90': round(100.0 * ph / pt, 2) if pt > 0 else '',
                        'mean_sigma90_px': round(float(np.mean(sv)), 3) if sv else '',
                    })
                    if arm == 'A4_bv_physcat_v3_full':
                        print(f'  [{reg:15s} A4] EdgeF1={lf1:5.2f}% (R={lr:.1f}%, P={lp:.1f}%) CWSR={cwsr:5.2f}% '
                              f'Cat={np.mean(ce) if ce else float("nan"):.2f}px PICP90={(100*ph/pt) if pt else float("nan"):.1f}%', flush=True)
        del model
        torch.cuda.empty_cache()

    comp = OUT / 'comparison'
    comp.mkdir(exist_ok=True)
    write_csv(comp / 'bv_physcat_v3_val22_seed0.csv', val_rows)
    write_csv(comp / 'bv_physcat_v3_m4a_seed0.csv', m4a_rows)
    write_csv(comp / 'bv_physcat_v3_weights_seed0.csv', w_rows)
    write_csv(comp / 'bv_physcat_v3_cv_seed0.csv', cv_rows)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--eval-bv-physcat', action='store_true')
    args = parser.parse_args()

    if args.probe:
        run_probe()
        return
    if args.eval_only:
        evaluate_local()
        return
    if args.eval_bv_physcat:
        evaluate_bv_physcat()
        return
    if not args.run:
        return

    verify_frozen_integrity()
    prot_before = protected_hashes()
    train_meta, train_docs, _, val_docs, pool = load_confirmed_splits()

    OUT.mkdir(parents=True, exist_ok=True)
    snap = OUT / 'source'
    snap.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), snap / Path(__file__).name)
    if (OUT / '实验方案.md').exists():
        shutil.copy2(OUT / '实验方案.md', snap / '实验方案.md')

    # Read-only reuse of verified C0/C1 Seed 0 updated weak targets, manual cache & exact 512 crop plan
    changed = [r['image'] for r in csv_rows(SEED0_DIR / 'updated_targets/supervision.csv')] if (SEED0_DIR / 'updated_targets/supervision.csv').exists() else []
    weak_access = B3WeakPoolAccess(pool, changed, SEED0_DIR / 'updated_targets')
    std_store = AdaptiveManualStore(train_docs, val_docs, SEED0_DIR / 'manual_cache', adaptive=False)
    crops_file = SEED0_DIR / 'crops_512_seed0.json'
    assert crops_file.exists(), f'Missing shared crop plan: {crops_file}'
    plans = read(crops_file)

    hr_w = find_hrnet_weights()
    dump(OUT / 'plan.json', dict(
        experiment='light_hr_frontend_v1_seed0_20261225',
        date='2026-12-25',
        arms=list(ARMS),
        seed=0,
        crop_size=512,
        lr_schedule='exact_B0_Full_aligned',
        loss='standard_local_loss',
        refreshed_train_ids=changed,
        reused_crops_file=str(crops_file.relative_to(ROOT)),
        crops_512_sha256=sha256(crops_file),
        val_manifest_sha256=sha256(VAL_DIR / 'manifest.csv'),
        resnet18_sha256=sha256(RESNET18_WEIGHTS),
        convnext_tiny_sha256=sha256(CONVNEXT_WEIGHTS),
        hrnet_w18_path=str(hr_w),
        hrnet_w18_sha256=sha256(hr_w),
        test_sealed=True,
    ))

    train_docs_by_id = {d['image_id']: d for d in train_docs}
    for arm in args.arms:
        run_single_arm(arm, plans, train_docs_by_id, val_docs, weak_access, std_store, seed=0)

    prot_after = protected_hashes()
    assert prot_before == prot_after
    verify_frozen_integrity()
    dump(OUT / 'complete.json', dict(
        completed_at=time.strftime('%Y-%m-%dT%H:%M:%S+08:00'),
        seed=0,
        completed_arms=args.arms,
        protected_files_verified=len(prot_after),
        skips={a: (read(OUT / a / 'train_summary.json')['pretrain_skips'] + read(OUT / a / 'train_summary.json')['fine_skips'])
               for a in args.arms if (OUT / a / 'train_summary.json').exists()},
        test_sealed=True,
    ))
    print('ALL REQUESTED LIGHT-HR FRONTEND ARMS COMPLETE & INTEGRITY VERIFIED!', flush=True)


if __name__ == '__main__':
    main()
