from .baselines import FPNModel, SMPModel
from .common import frozen_prefixes
from .proposed import GSDNet

MODELS = {
    'unet_r34': lambda o: SMPModel('unet', 'resnet34'),
    'dlv3p_r50': lambda o: SMPModel('dlv3p', 'tu-resnet50'),
    'upernet_cnxt': lambda o: SMPModel('upernet', 'tu-convnext_tiny'),
    'segformer_b2': lambda o: SMPModel('segformer', 'mit_b2'),
    'hrnet_w18': lambda o: FPNModel('hrnet_w18'),
    'dino_v2s': lambda o: GSDNet('dinov2_s', film=0, stem=0, boundary=0, tune=o.get('tune', 0)),
    'dino_v3sp': lambda o: GSDNet('dinov3_sp', film=0, stem=0, boundary=0, tune=o.get('tune', 0)),
    'gsdnet': lambda o: GSDNet(backbone=o.get('backbone', 'dinov3_sp'), film=o.get('film', 1), stem=o.get('stem', 1),
                               boundary=o.get('boundary', 1), tune=o.get('tune', 0)),
}
ALLOWED_OPTS = {'gsdnet': {'backbone', 'film', 'stem', 'boundary', 'tune'}, 'dino_v2s': {'tune'}, 'dino_v3sp': {'tune'}}


def parse_opts(s):
    out = {}
    for kv in filter(None, (s or '').split(',')):
        k, v = kv.split('=')
        out[k.strip()] = int(v) if v.strip().lstrip('-').isdigit() else v.strip()
    return out


def get_model(name, opts=''):
    if name not in MODELS:
        raise ValueError(f'unknown model {name}; choose from {sorted(MODELS)}')
    o = parse_opts(opts)
    bad = set(o) - ALLOWED_OPTS.get(name, set())
    if bad:
        raise ValueError(f'model {name} does not take options {sorted(bad)}')
    return MODELS[name](o)
