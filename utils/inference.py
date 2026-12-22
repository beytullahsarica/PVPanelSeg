import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from utils.metrics import image_metrics

_WCACHE = {}


def _weight(win, device):
    key = (win, str(device))
    if key not in _WCACHE:
        t = torch.linspace(0, math.pi, win + 2, device=device)[1:-1]
        w1 = torch.sin(t) + 0.05
        _WCACHE[key] = (w1[:, None] * w1[None, :])[None, None]
    return _WCACHE[key]


@torch.no_grad()
def predict_tile(model, x, cond, device, win=512, amp=True, bs=8):
    _, H, W = x.shape
    Hp, Wp = max(H, win), max(W, win)
    xp = F.pad(x, (0, Wp - W, 0, Hp - H), value=0.0).to(device, non_blocking=True)
    stride = max(1, int(win * 0.75))
    ys = list(range(0, max(1, Hp - win) + 1, stride))
    xs = list(range(0, max(1, Wp - win) + 1, stride))
    if ys[-1] != Hp - win:
        ys.append(Hp - win)
    if xs[-1] != Wp - win:
        xs.append(Wp - win)
    pos = [(y, x_) for y in ys for x_ in xs]
    acc = torch.zeros(1, 1, Hp, Wp, device=device)
    den = torch.zeros(1, 1, Hp, Wp, device=device)
    w = _weight(win, device)
    c = cond.to(device).float()[None]
    for b in range(0, len(pos), bs):
        chunk = pos[b:b + bs]
        xb = torch.stack([xp[:, y:y + win, x_:x_ + win] for y, x_ in chunk])
        with torch.autocast('cuda', dtype=torch.float16, enabled=amp and str(device).startswith('cuda')):
            out = model(xb, c.expand(len(chunk), -1))
        lg = out['out'].float()
        if lg.shape[-2:] != (win, win):
            lg = F.interpolate(lg, size=(win, win), mode='bilinear', align_corners=False)
        pr = torch.sigmoid(lg)
        for k, (y, x_) in enumerate(chunk):
            acc[..., y:y + win, x_:x_ + win] += pr[k:k + 1] * w
            den[..., y:y + win, x_:x_ + win] += w
    return (acc / den.clamp(min=1e-6))[0, 0, :H, :W].cpu().numpy()


def to_native(prob, shape):
    if prob.shape != tuple(shape):
        prob = cv2.resize(prob, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return (np.clip(prob, 0, 1) * 255 + 0.5).astype(np.uint8)


def _metrics_job(a):
    p_u8, gt, gsd, thr, full, sweep = a
    return image_metrics(p_u8.astype(np.float32) / 255.0, gt, gsd, thr, full, sweep)


@torch.no_grad()
def predict_set(model, dataset, device, win=512, amp=True, pool=None, thr=0.5, full=True, sweep=False,
                keep_probs=True, workers=4):
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers,
                                         collate_fn=lambda b: b[0])
    ids, metas, probs, futs = [], [], [], []
    for it in loader:
        pr = predict_tile(model, it['x'], it['cond'], device, win, amp)
        p_u8 = to_native(pr, it['gt'].shape)
        gsd = float(2 ** it['cond'][0])
        a = (p_u8, it['gt'], gsd, thr, full, sweep)
        futs.append(pool.submit(_metrics_job, a) if pool else _metrics_job(a))
        ids.append(it['id'])
        metas.append(dict(id=it['id'], res=it['res'], site=it['site'], scene=it['scene'], category=it['category']))
        if keep_probs:
            probs.append(p_u8)
    rows = []
    for m, f in zip(metas, futs):
        r = f.result() if pool else f
        rows.append({**m, **r})
    return dict(ids=ids, rows=rows, probs=probs)


