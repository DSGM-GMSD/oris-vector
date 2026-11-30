"""Colour clean-up model at inference (train/train_color_clean.py).

`clean_image(img)` returns the model's clean estimate at the same size. The model
was trained on 256 px degraded emoji; inputs much larger than that are passed
through unchanged (MAX_SIDE) rather than run at a scale it never saw.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "color-clean" / "best.pt"
MAX_SIDE = 320


@lru_cache(maxsize=2)
def _model(path: str):
    import torch

    from train.train_color_clean import ResidualUNet

    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = ResidualUNet(ck.get("base_ch", 24))
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def available(path: Path | None = None) -> bool:
    return Path(path or CKPT).exists()


def clean_image(img: Image.Image, path: Path | None = None) -> Image.Image:
    import torch

    img = img.convert("RGB")
    path = path or CKPT
    if max(img.size) > MAX_SIDE or not available(path):
        return img
    m = _model(str(path))
    a = np.asarray(img, np.float32) / 255.0
    h, w = a.shape[:2]
    ph, pw = (-h) % 8, (-w) % 8
    x = torch.from_numpy(a).permute(2, 0, 1)[None]
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate")
    with torch.no_grad():
        y = m(x)[0, :, :h, :w].permute(1, 2, 0).numpy()
    return Image.fromarray(np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8))
