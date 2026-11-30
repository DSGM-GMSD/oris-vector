"""On-demand DINOv2 structural similarity metric (Apache-2.0, Meta DINOv2 via timm).

Computes cosine similarity of L2-normalized DINOv2-Small CLS embeddings between a
rendered SVG and its ground-truth PNG on white paper. Captures semantic/shape
preservation (e.g. broken letters, missing facial features, distorted icons)
without SSIM's near-black (#000/#111) instability or half-pixel shift penalty.

Kept opt-in (lazy-loaded on first call) so everyday CPU benchmarks stay fast.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

_MODEL_CACHE: dict[str, Any] = {}
MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def _load():
    if "model" not in _MODEL_CACHE:
        import timm
        import torch

        m = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0, img_size=224).eval()
        _MODEL_CACHE["model"] = m
        _MODEL_CACHE["torch"] = torch
    return _MODEL_CACHE["model"], _MODEL_CACHE["torch"]


def _prep(im: Image.Image) -> np.ndarray:
    from score.compare import composite_on_bg

    rgb = composite_on_bg(im).convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (arr - _MEAN) / _STD


def dino_similarity(pred: Image.Image, gt: Image.Image) -> float:
    """Cosine similarity in [-1, 1] (higher is better; clean traces sit > 0.98)."""
    model, torch = _load()
    batch = torch.from_numpy(np.stack([_prep(pred), _prep(gt)], axis=0))
    with torch.no_grad():
        emb = model(batch)
        emb = torch.nn.functional.normalize(emb, dim=-1)
        return float((emb[0] * emb[1]).sum().item())
