import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data import CONFIGS, GSD, HELD_OUT, RES, EvalSet, TrainSet, load_split
from losses import Criterion, consistency
from models import frozen_prefixes, get_model
from utils.complexity import model_complexity
from utils.inference import predict_set
from utils.metrics import ROW_KEYS, SWEEP, best_threshold, pooled


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--model_opts', default='')
    p.add_argument('--config', required=True, choices=sorted(CONFIGS))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tag', default='base')
    p.add_argument('--experiment', default='')
    p.add_argument('--split_file', default='splits/pv_spatial_v2.json')
    p.add_argument('--results', default='results')
    p.add_argument('--cache_dir', default='', help='optional copy of datasets_raw on a fast disk')
    p.add_argument('--crop', type=int, default=512, help='training crop = inference window (px)')
    p.add_argument('--canon_gsd', type=float, default=0.0, help='>0: resample every source to this GSD (m)')
    p.add_argument('--scale_min', type=float, default=0.5)
    p.add_argument('--scale_max', type=float, default=2.0)
    p.add_argument('--jitter', type=float, default=0.2)
    p.add_argument('--iters', type=int, default=10000, help='optimizer steps')
    p.add_argument('--val_every', type=int, default=1000)
    p.add_argument('--patience', type=int, default=4, help='stop after this many validations without a better val IoU')
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--accum', type=int, default=1, help='gradient accumulation (effective batch = bs x accum)')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--enc_lr_mult', type=float, default=1.0, help='lr multiplier for pretrained backbones')
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=500)
    p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--amp', type=int, default=1)
    p.add_argument('--lambda_edge', type=float, default=1.0)
    p.add_argument('--sim_p', type=float, default=0.0, help='probability of the GSD simulation per crop')
    p.add_argument('--sim_max_gsd', type=float, default=1.0)
    p.add_argument('--sim_part', default='full', choices=['full', 'degrade', 'photo'],
                   help='ablation: whole simulation, loss of detail only, or colour changes only')
    p.add_argument('--lambda_cons', type=float, default=0.0, help='>0: clean + simulated pair, consistency loss')
    p.add_argument('--gsd_sweep', action='store_true', help='FiLM models: test with the GSD input set to fixed values')
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--limit_batches', type=int, default=0, help='debug: total optimizer steps')
    p.add_argument('--limit_train', type=int, default=0, help='debug: train tiles')
    p.add_argument('--limit_eval', type=int, default=0, help='debug: val / test tiles per resolution')
    p.add_argument('--max_minutes', type=float, default=0, help='stop training after this (test still runs)')
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--eval_only', action='store_true')
    p.add_argument('--no_complexity', action='store_true')
    return p.parse_args()


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True


def is_backbone(name):
    return name.startswith(('bb.', 'net.encoder.'))


def build_optimizer(model, a):
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = (is_backbone(n), p.ndim <= 1 or n.endswith('.bias'))
        groups.setdefault(key, []).append(p)
    pg = []
    for (bb, no_wd), params in sorted(groups.items()):
        pg.append({'params': params, 'lr': a.lr * (a.enc_lr_mult if bb else 1.0), 'weight_decay': 0.0 if no_wd else a.wd})
        print(f"[OPT] {'backbone' if bb else 'decoder'}{' (no wd)' if no_wd else ''}: "
              f"{sum(p.numel() for p in params) / 1e6:.2f}M params, lr {pg[-1]['lr']:.1e}")
    return torch.optim.AdamW(pg)


def save_ckpt(model, path, extra):
    pre = frozen_prefixes(model)
    sd = {k: v for k, v in model.state_dict().items() if not any(k.startswith(p) for p in pre)}
    tmp = path + '.tmp'
    torch.save(dict(state_dict=sd, frozen_prefixes=pre, **extra), tmp)
    os.replace(tmp, path)


def load_ckpt(model, path):
    ck = torch.load(path, map_location='cpu')
    res = model.load_state_dict(ck['state_dict'], strict=False)
    pre = ck.get('frozen_prefixes', [])
    bad = [k for k in res.missing_keys if not any(k.startswith(p) for p in pre)]
    if bad or res.unexpected_keys:
        raise RuntimeError(f'checkpoint mismatch: missing {bad[:5]}, unexpected {res.unexpected_keys[:5]}')
    return ck


def write_csv(path, rows, cols):
    tmp = path + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def md5(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def split_out(out, B):
    def s(v, k):
        if v is None:
            return None
        if isinstance(v, list):
            return [t[k * B:(k + 1) * B] for t in v]
        return v[k * B:(k + 1) * B]
    return tuple({key: s(v, k) for key, v in out.items()} for k in (0, 1))


def thr_pooled(rows, t):
    tp = sum(r[f'thr_{t:.2f}_tp'] for r in rows)
    fp = sum(r[f'thr_{t:.2f}_fp'] for r in rows)
    fn = sum(r[f'thr_{t:.2f}_fn'] for r in rows)
    return dict(iou=tp / (tp + fp + fn) if tp + fp + fn else float('nan'),
                f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float('nan'))


def validate(model, va_by_res, a, device, amp, pool, full=False, sweep=False):
    out, rows_all = {}, []
    for res, rows in va_by_res.items():
        pv = predict_set(model, EvalSet(rows, a.canon_gsd, a.limit_eval), device, a.crop, amp, pool, full=full,
                         sweep=sweep, keep_probs=False, workers=min(4, a.num_workers))
        out[res] = pooled(pv['rows'])['iou']
        rows_all += pv['rows']
    return float(np.mean(list(out.values()))), out, rows_all


def main():
    a = get_args()
    name = a.experiment or f'pv_{a.model}_{a.tag}_{a.config}_s{a.seed}'
    out_dir = os.path.join(ROOT, a.results, name)
    res_path = os.path.join(out_dir, 'test_results.json')
    if os.path.isfile(res_path) and not (a.overwrite or a.eval_only):
        print(f'[SKIP] {res_path} exists (use --overwrite)')
        return
    os.makedirs(out_dir, exist_ok=True)
    set_seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = bool(a.amp) and device == 'cuda'
    print(f'[RUN] {name} | device {device} '
          f'{torch.cuda.get_device_name(0) if device == "cuda" else ""} | torch {torch.__version__}')
    if a.lambda_cons > 0 and a.sim_p <= 0:
        raise ValueError('--lambda_cons needs --sim_p > 0 (the consistency pairs come from the GSD simulation)')

    tr_rows, va_rows, te_rows, spec = load_split(ROOT, a.split_file, a.config, a.cache_dir)
    if a.limit_train:
        rng = random.Random(a.seed)
        tr_rows = rng.sample(tr_rows, min(a.limit_train, len(tr_rows)))
    va_by_res = {r: [x for x in va_rows if x['res'] == r] for r in RES if any(x['res'] == r for x in va_rows)}
    split_path = a.split_file if os.path.isabs(a.split_file) else os.path.join(ROOT, a.split_file)
    cfg = dict(vars(a), experiment=name, n_train=len(tr_rows), n_val=len(va_rows), split_md5=md5(split_path),
               sources=CONFIGS[a.config], held_out=HELD_OUT.get(a.config),
               torch=torch.__version__,
               effective_batch=a.batch_size * a.accum)
    if not a.eval_only:
        with open(os.path.join(out_dir, 'config.json'), 'w') as f:
            json.dump(cfg, f, indent=1)

    model = get_model(a.model, a.model_opts).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[MODEL] {a.model} {a.model_opts} | params {n_par / 1e6:.2f}M, trainable {n_tr / 1e6:.2f}M | '
          f'canon_gsd {a.canon_gsd or "native"} | sim_p {a.sim_p} ({a.sim_part}) | scale {a.scale_min}-{a.scale_max} | lambda_cons {a.lambda_cons}')
    ckpt_path = os.path.join(out_dir, 'best_model.pth')
    pool = ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) - 4)))

    history, best, best_it = [], -1.0, 0
    t_start = time.time()
    if not a.eval_only:
        pair = a.lambda_cons > 0
        train_ds = TrainSet(tr_rows, a.crop, a.canon_gsd, (a.scale_min, a.scale_max) if a.scale_max > 0 else None,
                            a.jitter, a.sim_p, a.sim_max_gsd, pair, a.seed, a.sim_part)
        total = a.limit_batches or a.iters
        g = torch.Generator()
        g.manual_seed(a.seed)
        sampler = torch.utils.data.WeightedRandomSampler(train_ds.sample_weights(), total * a.batch_size * a.accum,
                                                         replacement=True, generator=g)
        loader = torch.utils.data.DataLoader(train_ds, batch_size=a.batch_size, sampler=sampler, drop_last=True,
                                             num_workers=a.num_workers, pin_memory=True, generator=g,
                                             persistent_workers=a.num_workers > 0, prefetch_factor=4 if a.num_workers else None)
        opt = build_optimizer(model, a)
        warm = min(a.warmup, max(1, total // 10))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else
            0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
        crit = Criterion(a.lambda_edge)
        params = [p for p in model.parameters() if p.requires_grad]
        val_every = min(a.val_every, total)
        print(f'[TRAIN] {len(train_ds)} tiles (balanced over {sorted(set(r["res"] for r in tr_rows))}), {total} steps, '
              f'batch {a.batch_size} x accum {a.accum}, crop {a.crop}, val every {val_every}, patience {a.patience}')
        sums, n_it, n_bad, step, n_sim = {}, 0, 0, 0, 0.0
        t0 = time.time()
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        model.train()
        opt.zero_grad(set_to_none=True)
        stop = False
        for micro, b in enumerate(loader):
            x, y, valid, cond = (b[k].to(device, non_blocking=True) for k in ('x', 'y', 'valid', 'cond'))
            n_sim += float(b['sim'].float().mean())
            parts = {}
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                if pair:
                    B = x.shape[0]
                    x2, c2 = b['x2'].to(device, non_blocking=True), b['cond2'].to(device, non_blocking=True)
                    o1, o2 = split_out(model(torch.cat([x, x2]), torch.cat([cond, c2])), B)
                    l1, parts = crit(o1, y, valid)
                    l2, _ = crit(o2, y, valid)
                    c = consistency(o1['out'], o2['out'], valid)
                    loss = 0.5 * (l1 + l2) + a.lambda_cons * c
                    parts['cons'] = c.detach()
                else:
                    loss, parts = crit(model(x, cond), y, valid)
            if not torch.isfinite(loss):
                n_bad += 1
                print(f'[WARN] non-finite loss at micro-batch {micro} ({n_bad})')
                if n_bad > 10:
                    raise RuntimeError('FAILED: more than 10 non-finite losses')
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss / a.accum).backward()
            sums['loss'] = sums.get('loss', 0.0) + float(loss)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            n_it += 1
            if (micro + 1) % a.accum:
                continue
            scaler.unscale_(opt)
            if a.clip > 0:
                torch.nn.utils.clip_grad_norm_(params, a.clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % val_every == 0 or step == total:
                vm, vres, _ = validate(model, va_by_res, a, device, amp, pool)
                model.train()
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device == 'cuda' else 0.0
                row = dict(iter=step, lr=opt.param_groups[-1]['lr'], train_loss=sums.get('loss', 0) / max(1, n_it),
                           train_seg=sums.get('seg', 0) / max(1, n_it), train_edge=sums.get('edge', 0) / max(1, n_it),
                           train_cons=sums.get('cons', 0) / max(1, n_it), sim_share=n_sim / max(1, n_it),
                           val_iou=vm, **{f'val_iou_{r}': v for r, v in vres.items()},
                           round_time_s=time.time() - t0, peak_mem_gb=mem, best=0)
                if vm > best:
                    best, best_it = vm, step
                    row['best'] = 1
                    save_ckpt(model, ckpt_path, dict(iter=step, val_iou=vm, config=cfg))
                history.append(row)
                write_csv(os.path.join(out_dir, 'history.csv'), history, list(row.keys()))
                print(f'[VAL] it {step:6d} loss {row["train_loss"]:.4f} (seg {row["train_seg"]:.4f} edge '
                      f'{row["train_edge"]:.4f} cons {row["train_cons"]:.4f}) val IoU {vm:.4f} '
                      f'{ {r: round(v, 4) for r, v in vres.items()} } best {best:.4f}@{best_it} | '
                      f'{row["round_time_s"]:.0f}s | mem {mem:.2f} GB')
                sums, n_it, n_sim, t0 = {}, 0, 0.0, time.time()
                if device == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                if (step - best_it) >= a.patience * val_every:
                    print(f'[STOP] no better val IoU for {a.patience} validations')
                    stop = True
                if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
                    print(f'[STOP] time budget {a.max_minutes} min reached')
                    stop = True
            if stop or step >= total:
                break
        del loader, train_ds
    if not os.path.isfile(ckpt_path):
        raise RuntimeError(f'FAILED: no checkpoint written ({ckpt_path})')
    ck = load_ckpt(model, ckpt_path)
    best_it, best = ck.get('iter', best_it), ck.get('val_iou', best)
    print(f'[BEST] iteration {best_it}, val IoU {best:.4f}')

    per_image, summary, npz = [], {}, {}
    vm, vres, vrows = validate(model, va_by_res, a, device, amp, pool, full=True, sweep=True)
    thr_val, thr_val_iou = best_threshold(vrows)
    for r in vrows:
        per_image.append(dict(r, set='val'))
    summary['val'] = dict(mean_iou=vm, by_res=vres, thr_val=thr_val, thr_val_iou=thr_val_iou)
    print(f'[VAL] final {vm:.4f} {vres} | val-chosen threshold {thr_val} (pooled IoU {thr_val_iou:.4f})')
    is_film = getattr(model, 'use_film', False)
    tr_log2 = float(np.mean([math.log2(GSD[r['res']]) for r in tr_rows]))
    test = {}
    for res in RES:
        ds = EvalSet(te_rows[res], a.canon_gsd, a.limit_eval)
        pt = predict_set(model, ds, device, a.crop, amp, pool, full=True, sweep=True, keep_probs=True,
                         workers=min(4, a.num_workers))
        rows = pt['rows']
        for r in rows:
            per_image.append(dict(r, set='test'))
        t = pooled(rows)
        t.update({f'{k}_valthr': v for k, v in thr_pooled(rows, thr_val).items()})
        t['by_scene'] = {s: pooled([r for r in rows if r['scene'] == s]) for s in sorted({r['scene'] for r in rows})}
        t['by_category'] = {c: pooled([r for r in rows if r['category'] == c]) for c in sorted({r['category'] for r in rows})}
        if is_film:
            model.cond_override = tr_log2
            po = predict_set(model, ds, device, a.crop, amp, pool, full=False, keep_probs=False,
                             workers=min(4, a.num_workers))
            t['gsd_const'] = dict(value_gsd=2 ** tr_log2, **pooled(po['rows']))
            if a.gsd_sweep and res not in CONFIGS[a.config]:
                t['gsd_sweep'] = {}
                for gv in (0.1, 0.2, 0.3, 0.5, 0.8, 1.0):
                    model.cond_override = math.log2(gv)
                    po = predict_set(model, ds, device, a.crop, amp, pool, full=False, keep_probs=False,
                                     workers=min(4, a.num_workers))
                    t['gsd_sweep'][str(gv)] = pooled(po['rows'])['iou']
            model.cond_override = None
        test[res] = t
        npz[f'{res}__ids'] = np.array(pt['ids'])
        npz[f'{res}__probs'] = np.stack(pt['probs']) if pt['probs'] else np.zeros((0, 1, 1), np.uint8)
        print(f'[TEST] {res} n={t["n"]:4d} IoU {t["iou"]:.4f} F1 {t["f1"]:.4f} P {t["precision"]:.4f} '
              f'R {t["recall"]:.4f} bF1 {t["boundary_f1"]:.4f} objF1 {t["object_f1"]:.4f} | IoU@val-thr '
              f'{t["iou_valthr"]:.4f} | ' + ' '.join(f'{s} {v["iou"]:.4f}' for s, v in t['by_scene'].items())
              + (f' | GSD const {t["gsd_const"]["iou"]:.4f}' if 'gsd_const' in t else ''))
    src = CONFIGS[a.config]
    summary.update(test=test, sources=src, held_out=HELD_OUT.get(a.config),
                   in_domain_mean_iou=float(np.mean([test[r]['iou'] for r in src])),
                   transfer_iou={r: test[r]['iou'] for r in RES if r not in src})
    if HELD_OUT.get(a.config):
        summary['held_out_iou'] = test[HELD_OUT[a.config]]['iou']
        print(f'[TEST] held-out {HELD_OUT[a.config]} IoU {summary["held_out_iou"]:.4f} | in-domain mean '
              f'{summary["in_domain_mean_iou"]:.4f}')
    else:
        print(f'[TEST] in-domain mean IoU {summary["in_domain_mean_iou"]:.4f} | transfer {summary["transfer_iou"]}')
    if not a.no_complexity:
        summary['complexity'] = model_complexity(model, device, a.crop)
        print(f'[COMPLEXITY] {summary["complexity"]}')
    summary.update(experiment=name, model=a.model, model_opts=a.model_opts, tag=a.tag, config=a.config, seed=a.seed,
                   canon_gsd=a.canon_gsd, sim_p=a.sim_p, sim_part=a.sim_part, scale_min=a.scale_min, lambda_cons=a.lambda_cons, best_iter=best_it,
                   best_val_iou=best, val_rounds=len(history) or None, train_minutes=(time.time() - t_start) / 60,
                   n_train=len(tr_rows), n_val=len(va_rows), thr_sweep=SWEEP)
    np.savez_compressed(os.path.join(out_dir, 'probs.npz'), **npz)
    cols = ['set', 'id', 'res', 'site', 'scene', 'category'] + ROW_KEYS + \
        [f'thr_{t:.2f}_{k}' for t in SWEEP for k in ('tp', 'fp', 'fn')]
    write_csv(os.path.join(out_dir, 'test_per_image.csv'), per_image, cols)
    with open(res_path, 'w') as f:
        json.dump(summary, f, indent=1)
    pool.shutdown()
    if device == 'cuda':
        print(f'[MEM] peak during test {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB')
    print(f'[DONE] {name} -> {out_dir}')


if __name__ == '__main__':
    main()
