import csv
import json
import math
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.gsd_sim import simulate_coarser, simulate_photometric

RES = ['PV08', 'PV03', 'PV01']
GSD = {'PV08': 0.8, 'PV03': 0.3, 'PV01': 0.1}
CONFIGS = {'T08': ['PV08'], 'T03': ['PV03'], 'T01': ['PV01'],
           'L08': ['PV03', 'PV01'], 'L03': ['PV08', 'PV01'], 'L01': ['PV08', 'PV03'],
           'ALL': ['PV08', 'PV03', 'PV01']}
HELD_OUT = {'L08': 'PV08', 'L03': 'PV03', 'L01': 'PV01'}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
cv2.setNumThreads(1)


def read_manifest(root):
    path = os.path.join(root, 'datasets_prepared', 'manifest.csv')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'{path} missing: see README.md')
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ('img', 'mask'):
            if not os.path.isabs(r[k]):
                r[k] = os.path.join(root, r[k])
        r['gsd'] = float(r['gsd'])
        r['area_frac'] = float(r['area_frac'])
    return rows


def remap(rows, cache_dir):
    if not cache_dir:
        return rows
    out = []
    for r in rows:
        r = dict(r)
        for k in ('img', 'mask'):
            i = r[k].find('datasets_raw' + os.sep)
            p = os.path.join(cache_dir, r[k][i + len('datasets_raw') + 1:]) if i >= 0 else r[k]
            if not os.path.isfile(p):
                raise FileNotFoundError(f'cache copy {p} missing')
            r[k] = p
        out.append(r)
    return out


def load_split(root, split_file, config, cache_dir=''):
    if config not in CONFIGS:
        raise ValueError(f'config {config} not in {sorted(CONFIGS)}')
    rows = read_manifest(root)
    path = split_file if os.path.isabs(split_file) else os.path.join(root, split_file)
    if not os.path.isfile(path):
        raise FileNotFoundError(f'split file {path} missing')
    with open(path) as f:
        spec = json.load(f)
    ids = {sp: set(spec[sp]) for sp in ('train', 'val', 'test')}
    man = {r['id']: r for r in rows}
    if set(man) != ids['train'] | ids['val'] | ids['test'] or sum(len(v) for v in ids.values()) != len(man):
        raise ValueError('split file and manifest disagree')
    for r in rows:
        sp = next(s for s in ids if r['id'] in ids[s])
        if r['split'] != sp:
            raise ValueError(f'manifest split column disagrees with the split file for {r["id"]}')
    sites = {sp: {man[i]['site'] for i in ids[sp]} for sp in ids}
    if sites['train'] & sites['test'] or sites['val'] & sites['test'] or sites['train'] & sites['val']:
        raise ValueError('a site is in two splits')
    src = CONFIGS[config]
    tr = [r for r in rows if r['split'] == 'train' and r['res'] in src]
    va = [r for r in rows if r['split'] == 'val' and r['res'] in src]
    te = {res: [r for r in rows if r['split'] == 'test' and r['res'] == res] for res in RES}
    tr, va = remap(tr, cache_dir), remap(va, cache_dir)
    te = {k: remap(v, cache_dir) for k, v in te.items()}
    cnt = lambda rs: {res: sum(r['res'] == res for r in rs) for res in RES if any(r['res'] == res for r in rs)}
    print(f'[SPLIT] {path} ({spec.get("version")}) config {config} sources {src}: train {len(tr)} {cnt(tr)}, '
          f'val {len(va)} {cnt(va)}, test {({k: len(v) for k, v in te.items()})}')
    if not tr or not va:
        raise ValueError('empty train or val set')
    return tr, va, te, spec


def read_pair(r):
    im = cv2.imread(r['img'], cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f'cannot read {r["img"]}')
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    m = cv2.imread(r['mask'], cv2.IMREAD_UNCHANGED)
    if m is None:
        raise IOError(f'cannot read {r["mask"]}')
    if m.ndim == 3:
        m = m[..., 0]
    return im, (m > 0).astype(np.uint8)


def resize(a, size_hw, mask=False):
    h, w = size_hw
    if (a.shape[0], a.shape[1]) == (h, w):
        return a
    if mask:
        return (cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5).astype(np.uint8)
    down = h < a.shape[0]
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if down else cv2.INTER_LINEAR)


def to_tensor(img_u8):
    x = (img_u8.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def colour_jitter(img, rng, strength=0.2):
    x = img.astype(np.float32) / 255.0
    x = x * rng.uniform(1 - strength, 1 + strength)
    m = x.mean()
    x = (x - m) * rng.uniform(1 - strength, 1 + strength) + m
    g = x.mean(2, keepdims=True)
    x = (x - g) * rng.uniform(1 - strength, 1 + strength) + g
    x = np.clip(x, 0, 1) ** rng.uniform(0.8, 1.25)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


class TrainSet(Dataset):

    def __init__(self, rows, crop=512, canon_gsd=0.0, scale=(0.5, 2.0), jitter=0.2, sim_p=0.0, sim_max_gsd=1.0,
                 pair=False, seed=0, sim_part='full'):
        self.rows, self.crop, self.canon = rows, crop, canon_gsd
        self.scale, self.jitter = scale, jitter
        self.sim_p, self.sim_max, self.pair = sim_p, sim_max_gsd, pair
        self.sim_part = sim_part
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def sample_weights(self):
        n = {}
        for r in self.rows:
            n[r['res']] = n.get(r['res'], 0) + 1
        return [1.0 / n[r['res']] for r in self.rows]

    def _rng(self, i):
        wi = torch.utils.data.get_worker_info()
        return np.random.default_rng([self.seed, self.epoch, i, wi.id if wi else 0, int(torch.randint(1 << 30, (1,)))])

    def __getitem__(self, i):
        r = self.rows[i]
        rng = self._rng(i)
        img, msk = read_pair(r)
        g = r['gsd']
        s = math.exp(rng.uniform(math.log(self.scale[0]), math.log(self.scale[1]))) if self.scale else 1.0
        p = (self.canon if self.canon > 0 else g) / s
        f = g / p
        C = self.crop
        H, W = msk.shape
        wn = int(round(C / f))
        y0 = int(rng.integers(0, H - wn + 1)) if wn < H else 0
        x0 = int(rng.integers(0, W - wn + 1)) if wn < W else 0
        hn, wn_ = min(wn, H), min(wn, W)
        im_c = img[y0:y0 + hn, x0:x0 + wn_]
        m_c = msk[y0:y0 + hn, x0:x0 + wn_]
        oh, ow = min(C, max(1, int(round(hn * f)))), min(C, max(1, int(round(wn_ * f))))
        k = int(rng.integers(0, 4))
        flip = bool(rng.integers(0, 2))
        jit_seed = int(rng.integers(1 << 31))
        g_sim = g
        do_sim = self.sim_p > 0 and g < self.sim_max and (self.pair or rng.random() < self.sim_p)
        if do_sim:
            g_sim = math.exp(rng.uniform(math.log(g), math.log(self.sim_max)))
        def finish(im_native, g_eff):
            im_o = resize(im_native, (oh, ow))
            if self.jitter:
                im_o = colour_jitter(im_o, np.random.default_rng(jit_seed), self.jitter)
            return im_o, g_eff
        clean, g_clean = finish(im_c, g)
        m_o = resize(m_c, (oh, ow), mask=True)
        sim = None
        if do_sim:
            if self.sim_part == 'photo':
                g_sim = g
                sim, _ = finish(simulate_photometric(im_c, rng), g)
            else:
                sim, _ = finish(simulate_coarser(im_c, g_sim / g, rng, radiometry=self.sim_part == 'full'), g_sim)
        py = int(rng.integers(0, C - oh + 1))
        px = int(rng.integers(0, C - ow + 1))

        def canvas(a, fill):
            out = np.full((C, C) + a.shape[2:], fill, dtype=a.dtype)
            out[py:py + oh, px:px + ow] = a
            out = np.rot90(out, k)
            return np.ascontiguousarray(out[:, ::-1] if flip else out)
        mean_u8 = (MEAN * 255).astype(np.uint8)
        valid = np.zeros((oh, ow), np.uint8) + 1
        item = dict(y=torch.from_numpy(canvas(m_o, 0)).float()[None],
                    valid=torch.from_numpy(canvas(valid, 0)).float()[None],
                    res=r['res'], idx=i)
        cond_clean = torch.tensor([math.log2(g_clean), math.log2(p)], dtype=torch.float32)
        cond_sim = torch.tensor([math.log2(g_sim), math.log2(p)], dtype=torch.float32)
        if self.pair:
            item['x'], item['cond'] = to_tensor(canvas(clean, mean_u8)), cond_clean
            src2 = sim if sim is not None else clean
            item['x2'], item['cond2'] = to_tensor(canvas(src2, mean_u8)), cond_sim if sim is not None else cond_clean
        else:
            use = sim if sim is not None else clean
            item['x'] = to_tensor(canvas(use, mean_u8))
            item['cond'] = cond_sim if sim is not None else cond_clean
        item['sim'] = float(sim is not None)
        return item


class EvalSet(Dataset):

    def __init__(self, rows, canon_gsd=0.0, limit=0, sim_r=1.0, sim_seed=0):
        self.rows = rows[:limit] if limit else rows
        self.canon = canon_gsd
        self.sim_r, self.sim_seed = sim_r, sim_seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img, msk = read_pair(r)
        g = r['gsd']
        g_eff = g
        if self.sim_r > 1.0 + 1e-6:
            seed = self.sim_seed * 1000003 + sum(ord(ch) for ch in r['id'])
            img = simulate_coarser(img, self.sim_r, np.random.default_rng(seed), radiometry=False)
            g_eff = g * self.sim_r
        p = self.canon if self.canon > 0 else g
        f = g / p
        H, W = msk.shape
        im_o = resize(img, (max(1, int(round(H * f))), max(1, int(round(W * f)))))
        return dict(x=to_tensor(im_o), gt=msk.astype(bool), cond=torch.tensor([math.log2(g_eff), math.log2(p)]),
                    id=r['id'], res=r['res'], site=r['site'], scene=r['scene'], category=r['category'])


def eval_collate(batch):
    return batch
