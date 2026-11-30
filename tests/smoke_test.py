#!/usr/bin/env python3
"""Self-contained smoke test for Oris Vector (imports, model shape, whole_shapes, CLI)."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Never trigger network downloads inside offline smoke tests unless already cached
os.environ.setdefault("ORIS_NO_DOWNLOAD", "1")


def test_imports_and_model() -> None:
    import refine.run_v2  # noqa: F401
    import refine.inkvec_trace  # noqa: F401
    import refine.restorer  # noqa: F401
    import refine.whole_shapes  # noqa: F401
    import refine.content_route  # noqa: F401
    import refine.subpixel_trace  # noqa: F401

    try:
        import torch
        from train.restorer_net import NAFNetRestorer

        m = NAFNetRestorer(width=48).eval()
        x = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            y = m(x)
        assert y.shape == x.shape, f"unexpected shape {y.shape}"
        print("[OK] NAFNetRestorer forward shape:", tuple(y.shape))
    except ImportError:
        print("[SKIP] torch not installed; skipped NAFNetRestorer forward check")


def test_whole_shapes() -> None:
    import math
    from refine.whole_shapes import fit_whole_shapes

    # 1) Concentric rounded rectangle frame (uniform 8px border: outer r=14, inner r=6 -> mid r=10, stroke-width=8)
    outer = "M 24 10 L 76 10 A 14 14 0 0 1 90 24 L 90 76 A 14 14 0 0 1 76 90 L 24 90 A 14 14 0 0 1 10 76 L 10 24 A 14 14 0 0 1 24 10 Z"
    inner = "M 24 18 L 76 18 A 6 6 0 0 1 82 24 L 82 76 A 6 6 0 0 1 76 82 L 24 82 A 6 6 0 0 1 18 76 L 18 24 A 6 6 0 0 1 24 18 Z"
    svg_frame = f'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"><path d="{outer} {inner}" fill="#111111" fill-rule="evenodd"/></svg>'
    out_frame, info_frame = fit_whole_shapes(svg_frame)
    assert "<rect" in out_frame and 'fill="none"' in out_frame and 'stroke="#111111"' in out_frame, f"expected stroked rect: {out_frame}"

    # 2) Rotated ellipse (30 deg)
    cx, cy, rx, ry, ang = 64.0, 64.0, 42.0, 20.0, math.radians(30.0)
    ca, sa = math.cos(ang), math.sin(ang)
    pts = []
    for k in range(32):
        t = 2.0 * math.pi * k / 32.0
        px, py = rx * math.cos(t), ry * math.sin(t)
        x = cx + px * ca - py * sa
        y = cy + px * sa + py * ca
        pts.append(f"{'M' if k == 0 else 'L'} {x:.2f} {y:.2f}")
    svg_ell = f'<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128"><path d="{" ".join(pts)} Z" fill="#2563eb"/></svg>'
    out_ell, info_ell = fit_whole_shapes(svg_ell)
    assert "<ellipse" in out_ell and "rotate(" in out_ell, f"expected rotated ellipse: {out_ell}"
    print("[OK] whole_shapes:", info_frame, info_ell)


def test_pipeline_cli() -> None:
    from refine.inkvec_trace import available as inkvec_ok
    from refine.run_v2 import run_v2

    if not inkvec_ok():
        print("[SKIP] inkvec binary not present (set INKVEC_BIN or place in bin/)")
        return

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # Clean synthetic geometric mark
        clean = Image.new("RGB", (192, 192), (255, 255, 255))
        d = ImageDraw.Draw(clean)
        d.rounded_rectangle([24, 24, 168, 168], radius=28, fill=(20, 90, 200))
        d.ellipse([56, 56, 136, 136], fill=(255, 255, 255))
        p_clean = tdp / "clean.png"
        clean.save(p_clean)
        out_clean = tdp / "clean.svg"
        m1 = run_v2(p_clean, out_clean)
        assert out_clean.exists() and "<svg" in out_clean.read_text(encoding="utf-8")

        # Degraded JPEG on pastel-teal background with white interior hole:
        # default whiten_paper=False preserves background color; whiten_paper=True whitens it.
        import numpy as np
        from degrade.rasterize import rasterize_svg
        from score.compare import composite_on_bg

        bg_col = (205, 232, 228)
        dirty = Image.new("RGB", (256, 256), bg_col)
        d2 = ImageDraw.Draw(dirty)
        d2.rounded_rectangle([40, 40, 216, 216], radius=32, fill=(30, 34, 42))
        d2.ellipse([92, 92, 164, 164], fill=(255, 255, 255))
        dirty = dirty.filter(ImageFilter.GaussianBlur(1.6))
        p_dirty = tdp / "dirty.jpg"
        dirty.save(p_dirty, quality=72)

        out_dirty = tdp / "dirty_preserve.svg"
        m2 = run_v2(p_dirty, out_dirty, whiten_paper=False)
        assert out_dirty.exists() and "<svg" in out_dirty.read_text(encoding="utf-8")
        r_keep = np.asarray(composite_on_bg(rasterize_svg(out_dirty, 256)).convert("RGB"))
        corner_keep = np.median(r_keep[:20, :20].reshape(-1, 3), axis=0)
        center_keep = np.median(r_keep[116:140, 116:140].reshape(-1, 3), axis=0)
        assert np.max(np.abs(corner_keep - np.array(bg_col))) <= 12, f"background not preserved: {corner_keep}"
        assert center_keep.min() >= 240, f"interior white degraded: {center_keep}"

        out_white = tdp / "dirty_whiten.svg"
        m3 = run_v2(p_dirty, out_white, whiten_paper=True)
        assert out_white.exists() and "<svg" in out_white.read_text(encoding="utf-8")
        r_white = np.asarray(composite_on_bg(rasterize_svg(out_white, 256)).convert("RGB"))
        corner_white = np.median(r_white[:20, :20].reshape(-1, 3), axis=0)
        assert corner_white.min() >= 245, f"expected whitened background with --whiten-paper: {corner_white}"

        print(
            f"[OK] end-to-end CLI: clean={m1['route']} ({m1['elapsed_sec']}s), "
            f"preserve_bg={m2['route']} corner={corner_keep.round(0).tolist()}, "
            f"whiten_paper={m3['route']} corner={corner_white.round(0).tolist()}"
        )


if __name__ == "__main__":
    test_imports_and_model()
    test_whole_shapes()
    test_pipeline_cli()
    print("ALL SMOKE CHECKS PASSED")
