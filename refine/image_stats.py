"""Image measurements shared by the router: Lab conversion, edge spread (soft vs
crisp edges) and a noise estimate. They come from the former sub-pixel
pre-trace, removed 2026-11-30 (PLAN.md, Fase 2); all tracing is Inkvec's.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def rgb2lab(rgb: np.ndarray) -> np.ndarray:
    from skimage.color import rgb2lab as _r

    return _r(np.clip(rgb, 0, 255).astype(np.float64) / 255.0)


def lab2rgb(lab: np.ndarray) -> np.ndarray:
    from skimage.color import lab2rgb as _l

    return np.clip(_l(lab) * 255.0, 0, 255)


def edge_spread(img: Image.Image) -> float:
    from scipy import ndimage as ndi

    lum = np.asarray(img.convert("L"), dtype=np.float32)
    g = np.hypot(ndi.sobel(lum, 0), ndi.sobel(lum, 1)) / 8.0
    return float((g > 4).sum() / max(int((g > 20).sum()), 1))


def estimate_noise(img: Image.Image) -> float:
    """Noise std (0..255) measured on the flattest half of the image: residual
    against a 5x5 median. Tracks added Gaussian noise on PNGs; JPEG inputs read
    lower because the encoder already removed much of it."""
    a = np.asarray(img, np.float32)
    m = np.asarray(img.filter(ImageFilter.MedianFilter(5)), np.float32)
    gy, gx = np.gradient(m.mean(-1))
    g = np.hypot(gx, gy)
    flat = g <= np.percentile(g, 50)
    r = (a - m)[flat]
    return float(np.sqrt(np.mean(r ** 2))) if r.size else 0.0

