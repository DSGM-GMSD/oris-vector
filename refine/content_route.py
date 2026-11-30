"""Content-based routing (2026-11-18).

The locked route() decides from filename/path fragments ("procedural", "fill",
"duotone"). A real upload named logo.png carries none of those, so it always
falls to the stroke route (or the chroma override). This module routes from
the pixels only.

Features (64..256 px analysis of the dirty raster):
  colorful_frac   share of saturated pixels (same test as is_near_monochrome)
  ink_frac        share of dark "ink" pixels after background removal
  gray_frac       share of mid-tone (duotone 20% tint) pixels
  width_med       median ink thickness (2 x distance-transform on the skeleton), px@256
  solid_frac      share of ink deeper than 6 px from any edge
  thick_frac      share of ink deeper than 14 px (ink thicker than 28 px@256: solid fills)

Measured on val90 (refine/bench_forced_routes_report.json): fill-init + the
duotone 3-colour palette beats the locked stroke route on stroke icons
(SSIM 0.979 vs 0.971, objects 5.4 vs 57.5, nodes 495 vs 1122), so the pixel
router only has to separate solid fills (B/W palette) from everything else.

Routes returned use the locked names so run_default can execute them unchanged.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _bg_color(rgb: np.ndarray) -> np.ndarray:
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    return np.median(border, axis=0)


def image_features(path: str | Path) -> dict[str, float]:
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize

    # Transparent pixels hold black under alpha 0: flatten onto white paper first,
    # or a transparent icon reads as "dark background" and is misrouted.
    from score.compare import composite_on_bg

    im = composite_on_bg(Image.open(path)).resize((256, 256), Image.Resampling.BILINEAR)
    rgb = np.asarray(im, dtype=np.float32)
    hsv = np.asarray(im.resize((64, 64)).convert("HSV"), dtype=np.float32) / 255.0
    colorful = float(np.mean((hsv[..., 1] > 0.25) & (hsv[..., 2] > 0.20)))

    bg = _bg_color(rgb)
    dist = np.abs(rgb - bg).sum(axis=2)  # 0..765
    lum = rgb.mean(axis=2)
    bg_l = float(bg.mean())
    ink = dist > 200  # strong contrast vs paper
    tint = (dist > 35) & (dist <= 200)
    ink = ndi.binary_opening(ink, iterations=1)
    tint = ndi.binary_opening(tint & ~ndi.binary_dilation(ink, iterations=3), iterations=2)

    dt = ndi.distance_transform_edt(ink)
    if ink.any():
        sk = skeletonize(ink)
        widths = 2.0 * dt[sk] if sk.any() else np.array([0.0])
        width_med = float(np.median(widths))
        width_p90 = float(np.percentile(widths, 90))
        solid_frac = float((dt > 6.0).sum() / ink.sum())
        thick_frac = float((dt > 14.0).sum() / ink.sum())  # ink thicker than 28 px@256
    else:
        width_med = width_p90 = solid_frac = thick_frac = 0.0
    from refine.subpixel_trace import interior_palette

    med = np.asarray(im.filter(__import__("PIL.ImageFilter", fromlist=["x"]).MedianFilter(3)), dtype=np.float32)
    n_pal = len(interior_palette(med)["lab"])
    # edge spread: area with a soft luminance gradient per unit of strong edge.
    # Clean renders (1 px anti-aliasing) stay <= 1.26; every degraded sample in
    # val90/hold120 is >= 1.36 (blur, down/up-scaling, JPEG).
    from scipy import ndimage as _ndi

    lum = np.asarray(im.convert("L"), dtype=np.float32)
    grad = np.hypot(_ndi.sobel(lum, 0), _ndi.sobel(lum, 1)) / 8.0
    edge_spread = float((grad > 4).sum() / max(int((grad > 20).sum()), 1))
    # tone structure of the drawing (relative to its non-paper area): line icons
    # are dark ink (+ a duotone tint); grey-scale art (a grey shark, a speaker
    # in blue-greys) has large mid-tone interiors and little dark ink.
    from refine.subpixel_trace import interior_mask as _inner

    med_rgb = np.asarray(im.filter(__import__("PIL.ImageFilter", fromlist=["x"]).MedianFilter(3)), dtype=np.float32)
    paper = np.median(np.concatenate([med_rgb[0], med_rgb[-1], med_rgb[:, 0], med_rgb[:, -1]]), axis=0)
    nonpaper = np.abs(med_rgb - paper).sum(2) > 45
    m_lum = med_rgb.mean(2)
    inner = _inner(med_rgb)
    npx = max(int(nonpaper.sum()), 1)
    dark_int = float((inner & nonpaper & (m_lum < 70)).sum() / npx)
    mid_int = float((inner & nonpaper & (m_lum >= 70)).sum() / npx)
    dark_all = float((nonpaper & (m_lum < 70)).sum() / npx)
    return {
        "dark_all": dark_all,
        "dark_int": dark_int,
        "mid_int": mid_int,
        "edge_spread": edge_spread,
        "n_palette": float(n_pal),
        "colorful_frac": colorful,
        "ink_frac": float(ink.mean()),
        "gray_frac": float(tint.mean()),
        "width_med": width_med,
        "width_p90": width_p90,
        "solid_frac": solid_frac,
        "thick_frac": thick_frac,
        "bg_lum": bg_l,
        "dark_bg": float(bg_l < 128),
        "mean_lum": float(lum.mean()),
    }


# Thresholds fitted on the router training set (refine/content_route_report.json);
# see fit_rules(). Kept here as constants so routing is deterministic.
RULES = {
    # colourful if any of: saturated share >= 2% (mono icons <= 0.1%, procedural
    # >= 5.9% on val90+logo10+hold120), dark background, or >= 4 interior colours
    # (mono icons never exceed 3: paper, ink, duotone tint). 0/220 misroutes.
    "colorful_frac": 0.02,
    "n_palette": 4,
    # near-mono but already sharp (a clean PNG/SVG export): the TinyUNet init is
    # trained on degraded input and loses to the sub-pixel trace on clean art
    # (transparent clean icons, n=160: 0.967 vs 0.995). Midpoint of 1.26..1.36.
    "edge_spread": 1.31,
    # grey-scale art with no dark ink (a grey shark, a speaker in blue-greys):
    # mid-tone interiors > 5% of the drawing and dark pixels < 11% of it. Every
    # line/fill/duotone icon in val90+hold120 has >= 16% dark ink, grey emoji
    # that the icon route destroys have <= 6%. Icons: 0 route changes.
    "mid_int": 0.05,
    "dark_all": 0.11,
    # Solid-fill icons (thick ink) need the B/W palette; everything else that is
    # near-mono (stroke, duotone, thin fills) scores best with fill-init + the
    # 3-colour duotone palette. Midpoint of the val90 gap 0.267..0.293.
    "thick_frac": 0.28,
}


def content_route(path: str | Path, feats: dict[str, float] | None = None) -> dict[str, Any]:
    """Pixel-only route decision. Returns {'route', 'kind', 'features'}."""
    f = feats or image_features(path)
    if (f["colorful_frac"] >= RULES["colorful_frac"] or f["dark_bg"] > 0.5
            or f["n_palette"] >= RULES["n_palette"]):
        # Colorful art (logos, procedural shapes): no TinyUNet init (trained on
        # near-mono phosphor). Engine choice for this family is in colorful_engine.
        return {"route": "colorful", "kind": "colorful", "features": f}
    if f["mid_int"] > RULES["mid_int"] and f["dark_all"] < RULES["dark_all"]:
        return {"route": "colorful", "kind": "grey_art", "features": f}
    if f["edge_spread"] < RULES["edge_spread"]:
        return {"route": "colorful", "kind": "sharp_mono", "features": f}
    if f["thick_frac"] >= RULES["thick_frac"]:
        return {"route": "init_fill_mosaic", "kind": "fill", "features": f}
    return {"route": "init_fill_mosaic", "kind": "duotone", "features": f}


def row_for_kind(dirty: Path, kind: str) -> dict[str, Any]:
    """Synthesise a manifest-like row that makes the locked route() pick `kind`."""
    stem = {"stroke": "input", "fill": "input-fill", "duotone": "input-duotone"}.get(kind, "input")
    return {"id": stem, "dirty_path": str(dirty), "source_pack": "", "source": "", "svg_path": "",
            "clean_output_path": ""}


# ---------------------------------------------------------------- bench engines

def _anon_copy(row: dict[str, Any], work: Path) -> Path:
    d = work / "anon"
    d.mkdir(parents=True, exist_ok=True)
    src = ROOT / row["dirty_path"]
    dst = d / ("input" + src.suffix)
    shutil.copy(src, dst)
    return dst


def _run_kind(dirty: Path, kind: str, work: Path) -> str:
    from refine.run_default import run_default

    out = work / "out.svg"
    run_default(dirty, out, gt=None, row=row_for_kind(dirty, kind), snap=False)
    return out.read_text(encoding="utf-8")


def eng_force_stroke(row: dict[str, Any], work: Path):
    return _run_kind(_anon_copy(row, work), "stroke", work), {"forced": "stroke"}


def eng_force_fill(row: dict[str, Any], work: Path):
    return _run_kind(_anon_copy(row, work), "fill", work), {"forced": "fill"}


def eng_force_duotone(row: dict[str, Any], work: Path):
    return _run_kind(_anon_copy(row, work), "duotone", work), {"forced": "duotone"}


def eng_force_v06(row: dict[str, Any], work: Path):
    from refine.run_mosaic_init_snap import run_vtracer06

    vt = run_vtracer06(_anon_copy(row, work), work / "out.svg")
    return vt["svg_text"], {"forced": "vtracer06"}


def eng_content(row: dict[str, Any], work: Path):
    """Full pixel-only pipeline: content_route -> locked engines."""
    from refine.run_mosaic_init_snap import run_vtracer06

    dirty = _anon_copy(row, work)
    dec = content_route(dirty)
    if dec["route"] == "colorful":
        vt = run_vtracer06(dirty, work / "out.svg")
        return vt["svg_text"], {"route": "colorful_v06", "kind": dec["kind"]}
    return _run_kind(dirty, dec["kind"], work), {"route": dec["route"], "kind": dec["kind"]}


try:
    from refine.bench_engines import register

    register("force_stroke", eng_force_stroke)
    register("force_fill", eng_force_fill)
    register("force_duotone", eng_force_duotone)
    register("force_v06", eng_force_v06)
    register("content", eng_content)
except Exception:  # noqa: BLE001
    pass
