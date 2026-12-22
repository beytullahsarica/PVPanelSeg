import torch
import torch.nn as nn

from .common import ConvBNReLU, timm_features, up, wfile

TIMM_ENCODER_WEIGHTS = {'tu-resnet50': 'resnet50.a1_in1k', 'tu-convnext_tiny': 'convnext_tiny.fb_in22k_ft_in1k'}


class SMPModel(nn.Module):
    def __init__(self, arch, encoder):
        super().__init__()
        import segmentation_models_pytorch as smp
        cls = {'unet': smp.Unet, 'dlv3p': smp.DeepLabV3Plus, 'upernet': smp.UPerNet, 'segformer': smp.Segformer}[arch]
        kw = {}
        if encoder.startswith('tu-'):
            kw['pretrained_cfg_overlay'] = dict(file=wfile(TIMM_ENCODER_WEIGHTS[encoder]))
        self.net = cls(encoder_name=encoder, encoder_weights='imagenet', classes=1, **kw)
        print(f'[WEIGHTS] smp {arch} / {encoder} (imagenet, '
              f'{kw["pretrained_cfg_overlay"]["file"] if kw else "smp-hub home cache"})')

    def forward(self, x, cond=None):
        y = self.net(x)
        return dict(out=y, deep=[y])


class FPNModel(nn.Module):
    def __init__(self, key='hrnet_w18', d=64):
        super().__init__()
        self.bb = timm_features(key)
        chs = self.bb.feature_info.channels()
        self.lat = nn.ModuleList(ConvBNReLU(c, d, 1) for c in chs)
        self.smooth = nn.ModuleList(ConvBNReLU(d, d, 3) for _ in chs[:-1])
        self.fuse = ConvBNReLU(d * len(chs), d, 3)
        self.head = nn.Conv2d(d, 1, 1)
        self.aux = nn.Conv2d(d, 1, 1)

    def forward(self, x, cond=None):
        fs = self.bb(x)
        lat = [l(f) for l, f in zip(self.lat, fs)]
        p = lat[-1]
        outs = [p]
        for i in range(len(lat) - 2, -1, -1):
            p = self.smooth[i](lat[i] + up(p, lat[i].shape[-2:]))
            outs.append(p)
        s = outs[-1].shape[-2:]
        feat = self.fuse(torch.cat([up(o, s) for o in outs], 1))
        logit = self.head(feat)
        return dict(out=logit, deep=[logit, self.aux(lat[-1])], feat=feat)
