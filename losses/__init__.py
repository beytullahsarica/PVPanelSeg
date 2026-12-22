import torch
import torch.nn.functional as F


def _up(t, ref):
    if t.shape[-2:] != ref.shape[-2:]:
        t = F.interpolate(t, size=ref.shape[-2:], mode='bilinear', align_corners=False)
    return t.float()


def seg_loss(logit, y, valid):
    logit = _up(logit, y)
    bce = (F.binary_cross_entropy_with_logits(logit, y, reduction='none') * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logit) * valid
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * valid).sum() + 1)
    return bce + dice


def boundary_target(y, width=3):
    k = 2 * width + 1
    dil = F.max_pool2d(y, k, stride=1, padding=width)
    ero = -F.max_pool2d(-y, k, stride=1, padding=width)
    return (dil - ero).clamp(0, 1)


def edge_loss(edge_logit, y, valid):
    e = _up(edge_logit, y)
    t = boundary_target(y)
    bce = (F.binary_cross_entropy_with_logits(e, t, reduction='none') * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(e) * valid
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + (t * valid).sum() + 1)
    return bce + dice


def consistency(logit_clean, logit_sim, valid):
    a = torch.sigmoid(_up(logit_clean, valid)).detach()
    b = torch.sigmoid(_up(logit_sim, valid))
    return (((a - b) ** 2) * valid).sum() / valid.sum().clamp(min=1)


class Criterion:
    def __init__(self, lambda_edge=1.0, aux_weight=0.4):
        self.lambda_edge, self.aux_weight = lambda_edge, aux_weight

    def __call__(self, out, y, valid):
        deep = out['deep']
        seg = seg_loss(deep[0], y, valid)
        for d in deep[1:]:
            seg = seg + self.aux_weight * seg_loss(d, y, valid)
        parts = {'seg': seg.detach()}
        total = seg
        if out.get('edge') is not None and self.lambda_edge > 0:
            e = edge_loss(out['edge'], y, valid)
            total = total + self.lambda_edge * e
            parts['edge'] = e.detach()
        return total, parts
