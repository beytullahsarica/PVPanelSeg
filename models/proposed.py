import math

import torch
import torch.nn as nn

from .common import ConvBNReLU, ViTFeatures, up


class FiLM(nn.Module):
    def __init__(self, cdim, ch):
        super().__init__()
        self.lin = nn.Linear(cdim, 2 * ch)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x, e):
        g, b = self.lin(e).to(x.dtype).chunk(2, dim=1)
        return x * (1 + g[..., None, None]) + b[..., None, None]


class GSDNet(nn.Module):
    def __init__(self, backbone='dinov3_sp', film=1, stem=1, boundary=1, tune=0, dim=128, cdim=64):
        super().__init__()
        self.bb = ViTFeatures(backbone, tune=tune)
        C = self.bb.dim
        n = len(self.bb.indices)
        self.use_film, self.use_stem, self.use_boundary = bool(film), bool(stem), bool(boundary)
        self.proj = nn.ModuleList(ConvBNReLU(C, dim, 1) for _ in range(n))
        self.fuse16 = ConvBNReLU(dim * n, dim, 3)
        self.coarse = nn.Conv2d(dim, 1, 1)
        self.up8 = ConvBNReLU(dim, dim, 3)
        if self.use_stem:
            self.stem = nn.Sequential(ConvBNReLU(3, 32, 3, 2), ConvBNReLU(32, 32, 3),
                                      ConvBNReLU(32, 64, 3, 2), ConvBNReLU(64, 64, 3))
        self.up4 = nn.Sequential(ConvBNReLU(dim + (64 if self.use_stem else 0), 64, 3), ConvBNReLU(64, 64, 3))
        if self.use_film:
            self.cond_mlp = nn.Sequential(nn.Linear(2, cdim), nn.GELU(), nn.Linear(cdim, cdim), nn.GELU())
            self.film16, self.film8, self.film4 = FiLM(cdim, dim), FiLM(cdim, dim), FiLM(cdim, 64)
        if self.use_boundary:
            self.edge_head = nn.Sequential(ConvBNReLU(64, 32, 3), nn.Conv2d(32, 1, 1))
            self.refine = nn.Sequential(ConvBNReLU(128, 64, 3), ConvBNReLU(64, 64, 3))
        self.head = nn.Conv2d(64, 1, 1)
        self.cond_override = None

    def forward(self, x, cond=None):
        B, _, H, W = x.shape
        s8, s4 = (math.ceil(H / 8), math.ceil(W / 8)), (math.ceil(H / 4), math.ceil(W / 4))
        e = None
        if self.use_film:
            if cond is None:
                raise ValueError('GSDNet with film=1 needs cond')
            c = cond.float()
            if self.cond_override is not None:
                c = c.clone()
                c[:, 0] = float(self.cond_override)
            e = self.cond_mlp(c)
        fs = self.bb(x)
        f16 = self.fuse16(torch.cat([p(f) for p, f in zip(self.proj, fs)], 1))
        if e is not None:
            f16 = self.film16(f16, e)
        coarse = self.coarse(f16)
        f8 = self.up8(up(f16, s8))
        if e is not None:
            f8 = self.film8(f8, e)
        f4 = up(f8, s4)
        if self.use_stem:
            f4 = torch.cat([f4, self.stem(x)], 1)
        d4 = self.up4(f4)
        if e is not None:
            d4 = self.film4(d4, e)
        edge = None
        if self.use_boundary:
            edge = self.edge_head(d4)
            d4 = d4 + self.refine(torch.cat([d4, d4 * torch.sigmoid(edge)], 1))
        logit = self.head(d4)
        return dict(out=logit, deep=[logit, coarse], edge=edge, feat=d4)
