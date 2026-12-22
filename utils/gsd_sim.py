import math

import cv2
import numpy as np


def photometric(x, rng):
    gain = rng.uniform(0.9, 1.1, size=3).astype(np.float32)
    x = np.clip(x * gain, 0, 1) ** rng.uniform(0.85, 1.18)
    hz = rng.uniform(0, 0.15)
    air = np.array([0.80, 0.84, 0.90], dtype=np.float32) * rng.uniform(0.9, 1.1)
    return x * (1 - hz) + hz * air


def simulate_photometric(img, rng):
    x = photometric(img.astype(np.float32) / 255.0, rng)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def simulate_coarser(img, r, rng, radiometry=True):
    if r <= 1.0 + 1e-6:
        return img
    H, W = img.shape[:2]
    x = img.astype(np.float32)
    sigma = rng.uniform(0.3, 0.7) * r
    k = int(2 * math.ceil(3 * sigma) + 1)
    x = cv2.GaussianBlur(x, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
    h, w = max(1, int(round(H / r))), max(1, int(round(W / r)))
    x = cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
    x = x + rng.normal(0, rng.uniform(0, 3.0), size=x.shape).astype(np.float32)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        ok, enc = cv2.imencode('.jpg', np.ascontiguousarray(x[..., ::-1]),
                               [int(cv2.IMWRITE_JPEG_QUALITY), int(rng.integers(60, 96))])
        if ok:
            x = np.ascontiguousarray(cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1])
    x = cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) / 255.0
    if not radiometry:
        return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    x = photometric(x, rng)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
