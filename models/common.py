import contextlib
import math
import os

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, 'weights')

VIT_BACKBONES = {
    'dinov3_sp': ('vit_small_plus_patch16_dinov3', 'vit_small_plus_patch16_dinov3.lvd1689m', (2, 5, 8, 11)),
    'dinov2_s': ('vit_small_patch14_reg4_dinov2', 'vit_small_patch14_reg4_dinov2.lvd142m', (2, 5, 8, 11)),
}
CNN_BACKBONES = {
    'hrnet_w18': ('hrnet_w18', 'hrnet_w18.ms_aug_in1k', (1, 2, 3, 4)),
}


def wfile(stem):
    p = os.path.join(WEIGHTS, stem + '.safetensors')
    if not os.path.isfile(p):
        raise FileNotFoundError(f'pretrained weights {p} missing (see README.md)')
    return p


def timm_features(key):
    arch, stem, idx = CNN_BACKBONES[key]
    m = timm.create_model(arch, pretrained=True, pretrained_cfg_overlay=dict(file=wfile(stem)), features_only=True,
                          out_indices=idx)
    print(f'[WEIGHTS] {arch} <- weights/{stem}.safetensors; channels {m.feature_info.channels()}')
    return m


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1, d=1):
        super().__init__(nn.Conv2d(cin, cout, k, s, padding=d * (k // 2), dilation=d, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ViTFeatures(nn.Module):

    def __init__(self, key, tune=0):
        super().__init__()
        arch, stem, idx = VIT_BACKBONES[key]
        kw = {} if 'dinov3' in arch else dict(dynamic_img_size=True)
        self.vit = timm.create_model(arch, pretrained=True, pretrained_cfg_overlay=dict(file=wfile(stem)),
                                     num_classes=0, **kw)
        self.indices = list(idx)
        self.dim = self.vit.embed_dim
        ps = self.vit.patch_embed.patch_size
        self.patch = ps[0] if isinstance(ps, (tuple, list)) else int(ps)
        for p in self.vit.parameters():
            p.requires_grad_(False)
        if tune > 0:
            for blk in list(self.vit.blocks)[-tune:]:
                for p in blk.parameters():
                    p.requires_grad_(True)
        self.frozen = tune == 0
        n_tr = sum(p.numel() for p in self.vit.parameters() if p.requires_grad)
        print(f'[WEIGHTS] {arch} <- weights/{stem}.safetensors; dim {self.dim}, patch {self.patch}, '
              f'blocks {self.indices}, trainable backbone params {n_tr / 1e6:.2f}M')

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.vit.eval()
        return self

    def forward(self, x):
        H, W = x.shape[-2:]
        p = self.patch
        if H % p or W % p:
            x = F.interpolate(x, size=(math.ceil(H / p) * p, math.ceil(W / p) * p), mode='bilinear',
                              align_corners=False)
        ctx = torch.no_grad() if self.frozen else contextlib.nullcontext()
        with ctx:
            feats = self.vit.forward_intermediates(x, indices=self.indices, norm=False, output_fmt='NCHW',
                                                   intermediates_only=True)
        return list(feats)


def frozen_prefixes(model):
    return [n + '.vit.' if n else 'vit.' for n, m in model.named_modules() if isinstance(m, ViTFeatures) and m.frozen]


def up(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)
