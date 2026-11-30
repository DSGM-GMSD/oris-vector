"""Illumination-normalized pre-pass for photographed/scanned sketches & line drawings.

Camera photos or scans of pencil/ink drawings have uneven paper illumination
(shadows, gradients, warm tint) that breaks global thresholding. This module:
  1. Estimates the smooth paper illumination field via large-scale percentile/
     Gaussian filtering so dark ink lines do not pull the background estimate down.
  2. Divides luminance by the illumination field (flattening shadows to white).
  3. Applies a soft adaptive contrast stretch (preserving sub-pixel anti-aliasing
     instead of jagged 1-bit binarisation) before handing to Inkvec (`--bilevel`
     or `--strokes`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def normalize_sketch(img: Image.Image, *, ink_gain: float = 1.8, white_clip: float = 0.86) -> Image.Image:
    """Flatten uneven illumination and paper tint while preserving anti-aliased ink."""
    from scipy.ndimage import gaussian_filter, grey_closing, median_filter

    gray = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = gray.shape
    # Estimate smooth paper illumination at a scale wider than thick stroke junctions
    # by computing grey_closing on a 4x downsampled copy (fast + covers ~12% of image).
    ds = max(1, min(h, w) // 128)
    small = gray[::ds, ::ds]
    rad_s = max(11, min(small.shape) // 6)
    bg_s = gaussian_filter(grey_closing(small, size=(rad_s, rad_s)), sigma=max(6.0, rad_s * 0.6))
    bg = np.asarray(
        Image.fromarray(bg_s.astype(np.float32)).resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    # Illumination division: flat paper -> ~1.0, dark ink -> low values
    ratio = np.clip(gray / np.maximum(bg, 15.0), 0.0, 1.15)
    # Mild median denoise kills camera grain without staircasing stroke edges
    ratio = median_filter(ratio, size=3)
    paper = float(np.percentile(ratio, 90))
    hi = max(0.5, paper * white_clip)
    lo = max(0.0, hi - (1.0 / max(ink_gain, 0.5)))
    stretched = np.clip((ratio - lo) / max(hi - lo, 1e-3), 0.0, 1.0)
    out = np.clip((stretched ** 1.35) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="L").convert("RGB")


def sketch_vectorize(
    src: Path,
    out_svg: Path,
    *,
    strokes: bool = False,
    inkvec_extra: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Normalize a scanned/photographed sketch and trace with Inkvec."""
    import tempfile

    from refine.inkvec_trace import available, trace_full
    from score.compare import composite_on_bg

    if not available():
        raise RuntimeError("inkvec binary not found")
    im = composite_on_bg(Image.open(src))
    norm = normalize_sketch(im)
    with tempfile.TemporaryDirectory() as td:
        clean_png = Path(td) / "sketch_norm.png"
        norm.save(clean_png)
        mode_flags = ("--strokes",) if strokes else ("--bilevel",)
        svg = trace_full(clean_png, Path(td) / "out.svg", extra=(*mode_flags, *inkvec_extra))
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg, encoding="utf-8")
    return {"route": "sketch_strokes" if strokes else "sketch_bilevel", "size": list(im.size)}
