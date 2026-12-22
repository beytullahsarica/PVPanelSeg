import numpy as np
from scipy import ndimage as ndi

SIZE_BINS_M2 = [0, 10, 50, 200, 1000, float('inf')]
SIZE_NAMES = ['<10', '10-50', '50-200', '200-1000', '>1000']
SWEEP = [round(0.30 + 0.05 * k, 2) for k in range(9)]
_EIGHT = np.ones((3, 3), bool)


def _boundary(m):
    return m & ~ndi.binary_erosion(m, structure=_EIGHT, border_value=0)


def boundary_counts(pred, gt, tol=2):
    bp, bg = _boundary(pred), _boundary(gt)
    if not bp.any() and not bg.any():
        return 0, 0, 0, 0
    dg = ndi.distance_transform_edt(~bg) if bg.any() else np.full(gt.shape, np.inf)
    dp = ndi.distance_transform_edt(~bp) if bp.any() else np.full(gt.shape, np.inf)
    return int((dg[bp] <= tol).sum()), int(bp.sum()), int((dp[bg] <= tol).sum()), int(bg.sum())


def object_counts(pred, gt, gsd, min_px=4):
    lg, ng = ndi.label(gt, structure=_EIGHT)
    lp, npred = ndi.label(pred, structure=_EIGHT)
    sg = np.bincount(lg.ravel(), minlength=ng + 1)
    sp = np.bincount(lp.ravel(), minlength=npred + 1)
    keep_g = [k for k in range(1, ng + 1) if sg[k] >= min_px]
    keep_p = [k for k in range(1, npred + 1) if sp[k] >= min_px]
    out = dict(obj_gt=len(keep_g), obj_pred=len(keep_p), obj_gt_hit=0, obj_pred_hit=0)
    for b in range(len(SIZE_NAMES)):
        out[f'objbin{b}_n'] = 0
        out[f'objbin{b}_hit'] = 0
    if keep_g and keep_p:
        both = (lg > 0) & (lp > 0)
        pairs = np.stack([lg[both], lp[both]], 1)
        if len(pairs):
            uniq, inter = np.unique(pairs, axis=0, return_counts=True)
        else:
            uniq, inter = np.zeros((0, 2), int), np.zeros(0, int)
        best_g, best_p = {}, {}
        for (a, b), n in zip(uniq, inter):
            iou = n / (sg[a] + sp[b] - n)
            best_g[a] = max(best_g.get(a, 0.0), iou)
            best_p[b] = max(best_p.get(b, 0.0), iou)
        hit_g = {a for a in keep_g if best_g.get(a, 0) >= 0.5}
        out['obj_gt_hit'] = len(hit_g)
        out['obj_pred_hit'] = sum(1 for b in keep_p if best_p.get(b, 0) >= 0.5)
    else:
        hit_g = set()
    area = gsd * gsd
    for a in keep_g:
        b = int(np.searchsorted(SIZE_BINS_M2, sg[a] * area, side='right') - 1)
        b = min(max(b, 0), len(SIZE_NAMES) - 1)
        out[f'objbin{b}_n'] += 1
        out[f'objbin{b}_hit'] += int(a in hit_g)
    return out


def image_metrics(prob, gt, gsd, thr=0.5, full=True, sweep=False):
    pb = prob >= thr
    tp = int((pb & gt).sum())
    fp = int((pb & ~gt).sum())
    fn = int((~pb & gt).sum())
    tn = int(gt.size - tp - fp - fn)
    out = dict(tp=tp, fp=fp, fn=fn, tn=tn,
               iou=tp / (tp + fp + fn) if tp + fp + fn else 1.0,
               f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
               precision=tp / (tp + fp) if tp + fp else float(fn == 0),
               recall=tp / (tp + fn) if tp + fn else 1.0,
               gt_frac=float(gt.mean()), pred_frac=float(pb.mean()))
    if sweep:
        for t in SWEEP:
            q = prob >= t
            out[f'thr_{t:.2f}_tp'] = int((q & gt).sum())
            out[f'thr_{t:.2f}_fp'] = int((q & ~gt).sum())
            out[f'thr_{t:.2f}_fn'] = int((~q & gt).sum())
    if full:
        pm, pn, gm, gn = boundary_counts(pb, gt)
        out.update(bnd_pm=pm, bnd_pn=pn, bnd_gm=gm, bnd_gn=gn)
        out.update(object_counts(pb, gt, gsd))
    return out


def pooled(rows):
    s = lambda k: float(sum(r[k] for r in rows))
    tp, fp, fn = s('tp'), s('fp'), s('fn')
    out = dict(n=len(rows), iou=tp / (tp + fp + fn) if tp + fp + fn else float('nan'),
               f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float('nan'),
               precision=tp / (tp + fp) if tp + fp else float('nan'),
               recall=tp / (tp + fn) if tp + fn else float('nan'),
               mean_image_iou=float(np.mean([r['iou'] for r in rows])) if rows else float('nan'))
    if rows and 'bnd_pn' in rows[0]:
        bp = s('bnd_pm') / max(s('bnd_pn'), 1)
        br = s('bnd_gm') / max(s('bnd_gn'), 1)
        out['boundary_f1'] = 2 * bp * br / (bp + br) if bp + br else 0.0
        op = s('obj_pred_hit') / max(s('obj_pred'), 1)
        orc = s('obj_gt_hit') / max(s('obj_gt'), 1)
        out['object_f1'] = 2 * op * orc / (op + orc) if op + orc else 0.0
        for b, nm in enumerate(SIZE_NAMES):
            n = s(f'objbin{b}_n')
            out[f'obj_recall_{nm}'] = s(f'objbin{b}_hit') / n if n else float('nan')
            out[f'obj_n_{nm}'] = int(n)
    return out


def best_threshold(rows):
    best, bt = -1.0, 0.5
    for t in SWEEP:
        tp = sum(r[f'thr_{t:.2f}_tp'] for r in rows)
        fp = sum(r[f'thr_{t:.2f}_fp'] for r in rows)
        fn = sum(r[f'thr_{t:.2f}_fn'] for r in rows)
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        if iou > best:
            best, bt = iou, t
    return bt, best


ROW_KEYS = (['tp', 'fp', 'fn', 'tn', 'iou', 'f1', 'precision', 'recall', 'gt_frac', 'pred_frac', 'bnd_pm', 'bnd_pn',
             'bnd_gm', 'bnd_gn', 'obj_gt', 'obj_pred', 'obj_gt_hit', 'obj_pred_hit']
            + [f'objbin{b}_{k}' for b in range(len(SIZE_NAMES)) for k in ('n', 'hit')])
