"""Inkvec (logolabs/inkvec, Apache-2.0) as the tracing stage, in place of vtracer1.

Our front end decides the colours and the clean shapes (palette, denoise,
colour model, coverage fields); Inkvec only turns that clean map into curves:
sub-pixel boundaries, one fit per shared edge, MDL-chosen node counts and
<circle>/<rect>/arcs where the shape is one.

The clean map is written anti-aliased (an area-reduced copy of the hi-res
label map), because Inkvec reads edge position from anti-aliasing. Its fills
are then snapped back to our palette, so a colour we measured is never moved
by Inkvec's own ink merge.

Binary: $INKVEC_BIN, else ext/bin/inkvec(.exe) beside the project, else
/home/claude/ext/bin/inkvec.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
TRACE_SIDE = 256  # long side of the anti-aliased map Inkvec traces for small/256px inputs
ARGS: tuple[str, ...] = ("--lossy", "off", "--no-soft-intake", "--no-gradients", "--editability", "--minify")


def inkvec_bin() -> str | None:
    cands = [os.environ.get("INKVEC_BIN"),
             str(PROJECT / "bin" / "inkvec.exe"), str(PROJECT / "bin" / "inkvec"),
             "/home/claude/ext/bin/inkvec", shutil.which("inkvec")]
    for c in cands:
        if c and Path(c).exists():
            return c
    return None


def available() -> bool:
    return inkvec_bin() is not None


def _hex2rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def snap_fills(svg: str, palette: Sequence[str]) -> str:
    """Every fill/stop colour -> the nearest palette colour (Lab distance)."""
    if not palette:
        return svg
    from refine.subpixel_trace import rgb2lab

    plab = rgb2lab(np.array([[_hex2rgb(p) for p in palette]], dtype=np.float64))[0]

    def near(m: re.Match) -> str:
        c = rgb2lab(np.array([[_hex2rgb(m.group(2))]], dtype=np.float64))[0, 0]
        k = int(np.argmin(((plab - c) ** 2).sum(1)))
        return f'{m.group(1)}"{palette[k]}"'

    return re.sub(r'((?:fill|stop-color|stroke)=)"(#[0-9a-fA-F]{3,6})"', near, svg)


def clean_svg(svg: str) -> str:
    svg = re.sub(r"<metadata>.*?</metadata>", "", svg, flags=re.S)
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
    return svg


def aa_map(rgb_hi: np.ndarray, side: int = TRACE_SIDE) -> Image.Image:
    hi = Image.fromarray(rgb_hi)
    W, H = hi.size
    f = side / max(W, H)
    if f >= 1:
        return hi
    return hi.resize((max(1, round(W * f)), max(1, round(H * f))), Image.Resampling.BOX)


def trace_png(png: Path, out_svg: Path, *, palette: Sequence[str] | None = None,
              extra: Sequence[str] = ()) -> dict[str, Any]:
    exe = inkvec_bin()
    if exe is None:
        raise RuntimeError("inkvec binary not found (set INKVEC_BIN)")
    with tempfile.TemporaryDirectory() as td:
        raw = Path(td) / "raw.svg"
        p = subprocess.run([exe, str(png), "-o", str(raw), "-q", *ARGS, *extra],
                           capture_output=True, text=True, timeout=600)
        if p.returncode != 0 or not raw.exists():
            raise RuntimeError(f"inkvec failed ({p.returncode}): {p.stderr[-400:]}")
        svg = clean_svg(raw.read_text(encoding="utf-8"))
    if palette and "--monochrome" not in extra and "--bilevel" not in extra:
        svg = snap_fills(svg, palette)
    Path(out_svg).write_text(svg, encoding="utf-8")
    return {"tracer": "inkvec", "args": [*ARGS, *extra]}


# ---------------------------------------------------------------- clean-input route
# A sharp, noise-free input is already what our front end tries to rebuild, and
# our cleanup only costs it (logo10 clean 0.947 -> 0.995 SSIM with Inkvec on the
# input itself). Inkvec traces the input as it came; if its render explains the
# input almost exactly (self-SSIM >= CLEAN_SELF_SSIM), the input was clean and
# that trace is the answer. A degraded input never gets there (blur, noise and
# JPEG keep self-SSIM <= 0.986 on 670 bench inputs; clean ones sit >= 0.99).
CLEAN_SELF_SSIM = 0.985
SMALL_CLEAN_SSIM = 0.94
SMALL_MAX_SIDE = 192
PRESCREEN_SSIM = 0.96
LOSSY_PRESCREEN_SSIM = 0.988
EDITABILITY_MAX_SIDE = 300
GRAD_SELF_SSIM = 0.92
CLEAN_ALPHA_SSIM = 0.88
RESTORED_DIRECT_SSIM = 0.90
GRAD_FRAC_MIN = 0.11
CLEAN_OPAQUE_GRAD_MIN = 0.04
GRAD_MAX_SPREAD = 2.8
FULL_ARGS: tuple[str, ...] = ("--editability", "--simplify-faint", "--minify")
FULL_ARGS_LARGE: tuple[str, ...] = ("--simplify-faint", "--minify")
FAST_ARGS: tuple[str, ...] = ("--mode", "fast")


def gradient_fraction(png: Path, side: int = 256) -> float:
    """Share of pixels in smooth colour gradients (noticeable slope, low curvature).

    Measured on a canvas with long side capped at `side` (256 px) so large
    JPEG rasters (e.g. 736 px logos) do not inflate the fraction with halos.
    On bench_v6: clean/small/web gradient art (fluent_color) reads 0.116..0.264;
    flat art (emoji, flat logos) reads 0.005..0.109.
    """
    from scipy import ndimage as ndi
    from score.compare import composite_on_bg

    im = composite_on_bg(Image.open(png)).convert("RGB")
    W, H = im.size
    if max(W, H) > side:
        f = side / max(W, H)
        im = im.resize((max(1, round(W * f)), max(1, round(H * f))), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32)
    g = arr.mean(2)
    gx = ndi.sobel(g, 1) / 8.0
    gy = ndi.sobel(g, 0) / 8.0
    g1 = np.hypot(gx, gy)
    lap = np.abs(ndi.laplace(g))
    return float(((g1 > 0.5) & (g1 < 12.0) & (lap < 2.5)).mean())


def self_fidelity(svg_text: str, png: Path, side: int = 256) -> dict[str, float]:
    from skimage.metrics import structural_similarity

    from refine.snap import rasterize_svg_text
    from score.compare import composite_on_bg

    im = composite_on_bg(Image.open(png)).convert("RGB")
    W, H = im.size
    f = min(1.0, side / max(W, H))
    sz = (max(1, round(W * f)), max(1, round(H * f)))
    im = im.resize(sz, Image.Resampling.LANCZOS)
    r = composite_on_bg(rasterize_svg_text(svg_text, size=max(sz))).convert("RGB")
    if r.size != sz:
        r = r.resize(sz, Image.Resampling.LANCZOS)
    a = np.asarray(im, dtype=np.float64)
    b = np.asarray(r, dtype=np.float64)
    s = structural_similarity(a.mean(2), b.mean(2), data_range=255)
    return {"self_ssim": float(s), "self_l1": float(np.abs(a - b).mean())}


def trace_full(png: Path, out_svg: Path, extra: Sequence[str] = (), *, use_full_args: bool = True) -> str:
    exe = inkvec_bin()
    if exe is None:
        raise RuntimeError("inkvec binary not found (set INKVEC_BIN)")
    if use_full_args:
        with Image.open(png) as _im:
            max_side = max(_im.size)
        if max_side > EDITABILITY_MAX_SIDE and "--editability" not in extra:
            base = FULL_ARGS_LARGE
        else:
            base = FULL_ARGS
    else:
        base = ()
    p = subprocess.run([exe, str(png), "-o", str(out_svg), "-q", *base, *extra],
                       capture_output=True, text=True, timeout=600)
    if p.returncode != 0 or not Path(out_svg).exists():
        raise RuntimeError(f"inkvec failed ({p.returncode}): {p.stderr[-400:]}")
    svg = clean_svg(Path(out_svg).read_text(encoding="utf-8"))
    Path(out_svg).write_text(svg, encoding="utf-8")
    return svg


def try_clean_route(
    png: Path,
    work: Path,
    tau: float | None = None,
    *,
    allow_gradients: bool = True,
    orig_suffix: str | None = None,
    extra_args: Sequence[str] = (),
) -> tuple[str | None, dict[str, Any]] | None:
    """Tier 1: Inkvec directly on the input (preserving native 32-bit alpha on PNGs).

    Flat art uses a fast pre-screen (--mode fast, ~50 ms) before Quality mode.
    Because --mode fast disables gradient recovery, sharp lossless inputs with
    smooth gradients (grad_frac >= GRAD_FRAC_MIN, edge_spread < GRAD_MAX_SPREAD)
    bypass --mode fast and run Quality directly so real SVG gradients are kept.
    Lossy JPEG/WebP inputs require a stricter clean threshold (0.992) so mildly
    compressed web images go to Tier 2 (restorer -> Inkvec --lossy on).
    """
    if not available():
        return None
    try:
        from score.compare import composite_on_bg

        suf = (orig_suffix if orig_suffix is not None else png.suffix).lower()
        is_lossy = suf in (".jpg", ".jpeg", ".webp")
        im_orig = Image.open(png)
        max_side = max(im_orig.size)
        is_grad_candidate = False
        is_small_clean = False
        is_clean_alpha = False
        gf = 0.0
        es = 0.0
        ns = 0.0
        if not is_lossy:
            from refine.subpixel_trace import edge_spread, estimate_noise

            has_alpha = (
                im_orig.mode in ("RGBA", "LA", "PA")
                or (im_orig.mode == "P" and "transparency" in im_orig.info)
            )
            if has_alpha:
                rgba = im_orig if im_orig.mode == "RGBA" else im_orig.convert("RGBA")
                has_alpha = rgba.getextrema()[3][0] < 255

            im_flat = composite_on_bg(im_orig).convert("RGB")
            es = edge_spread(im_flat)
            if allow_gradients and es < GRAD_MAX_SPREAD:
                gf = gradient_fraction(png)
                is_grad_candidate = gf >= GRAD_FRAC_MIN
            # Clean lossless transparent PNG exports (logos, Fluent emoji, UI icons)
            # with sharp edges and near-zero noise bypass --mode fast (which disables
            # gradients) and trace directly in Quality mode with native 32-bit alpha.
            if has_alpha and es < 2.5:
                ns = estimate_noise(im_flat)
                if ns < 0.8:
                    is_clean_alpha = True
            elif not is_grad_candidate and allow_gradients and es < 2.3 and gf >= CLEAN_OPAQUE_GRAD_MIN:
                ns = estimate_noise(im_flat)
                if ns < 0.7:
                    arr = np.asarray(im_flat, dtype=np.float32)
                    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
                    bg_lum = float(np.median(border, axis=0).mean())
                    if bg_lum > 250.0 or bg_lum < 15.0:  # exclude tinted-paper degradations
                        is_grad_candidate = True
            # Clean lossless thumbnails (<=192 px): default --min-area 2.0 drops
            # small letters and thin outlines, causing false fall-through to
            # restorer.onnx (which destroys 1 px strokes). Use --min-area 0.5.
            if max_side <= SMALL_MAX_SIDE and es < GRAD_MAX_SPREAD:
                is_small_clean = True

        run_extra = tuple(extra_args)
        if is_small_clean and "--min-area" not in run_extra:
            run_extra = ("--min-area", "0.5", *run_extra)

        if is_grad_candidate or is_small_clean or is_clean_alpha:
            svg = trace_full(png, work / "clean_route_direct.svg", extra=run_extra)
            fid = self_fidelity(svg, png)
            has_grads = "Gradient" in svg
            fid.update({
                "grad_frac": round(gf, 4),
                "edge_spread": round(es, 3),
                "noise": round(ns, 3),
                "has_grads": has_grads,
                "clean_alpha": is_clean_alpha,
                "small_clean": is_small_clean,
            })
            if is_clean_alpha:
                need = CLEAN_ALPHA_SSIM if tau is None else min(tau, CLEAN_ALPHA_SSIM)
            elif has_grads:
                need = GRAD_SELF_SSIM
            elif is_small_clean:
                need = SMALL_CLEAN_SSIM if tau is None else min(tau, SMALL_CLEAN_SSIM)
            else:
                need = CLEAN_SELF_SSIM if tau is None else tau
            fid["clean"] = fid["self_ssim"] >= need
            return (svg, fid) if fid["clean"] else (None, fid)

        # Pre-screen with --mode fast (~50 ms) without Quality-only flags
        fast = trace_full(png, work / "clean_route_fast.svg", extra=FAST_ARGS, use_full_args=False)
        pre = self_fidelity(fast, png)["self_ssim"]
        pre_need = LOSSY_PRESCREEN_SSIM if (is_lossy and tau is None) else PRESCREEN_SSIM
        if pre < pre_need:
            return None, {"prescreen_ssim": pre, "clean": False}
        svg = trace_full(png, work / "clean_route.svg", extra=extra_args)
    except Exception:  # noqa: BLE001
        return None
    fid = self_fidelity(svg, png)
    fid["prescreen_ssim"] = pre
    base_tau = (0.992 if is_lossy else CLEAN_SELF_SSIM) if tau is None else tau
    fid["clean"] = fid["self_ssim"] >= base_tau
    return (svg, fid) if fid["clean"] else (None, fid)


def try_restored_direct(
    restored_png: Path,
    orig_edge_spread: float,
    work: Path,
    *,
    extra_args: Sequence[str] = (),
) -> tuple[str, dict[str, Any]] | None:
    """Tier 2: Direct Inkvec Quality (--lossy on) after restorer on crisp/recovered inputs.

    Skips subpixel_trace's MedianFilter/interior-dilation so fine typography, thin
    outlines (e.g. 736 px logos) and smooth gradients survive intact.
    With NAFNetRestorer v2 (which genuinely deblurs and whitens tinted paper), even
    heavily blurred inputs whose restored edge_spread drops below 2.6 and achieve
    self_ssim >= 0.92 qualify safely; remaining blurry or tinted-paper inputs stay
    on Tier 3 (subpixel_trace).
    """
    if not available():
        return None
    try:
        from refine.subpixel_trace import edge_spread

        im = Image.open(restored_png).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
        bg_lum = float(np.median(border, axis=0).mean())
        if 200.0 <= bg_lum <= 250.0:  # tinted paper needs subpixel_trace's paper whitening
            return None
        es = edge_spread(im)
        if orig_edge_spread < 3.5:
            if es >= 3.0:
                return None
            need_ssim = RESTORED_DIRECT_SSIM
        else:
            if es >= 2.6:
                return None
            need_ssim = 0.92
        svg = trace_full(restored_png, work / "restored_direct.svg", extra=("--lossy", "on", *extra_args))
        fid = self_fidelity(svg, restored_png)
        fid.update({"edge_spread": round(es, 3), "has_grads": "Gradient" in svg})
        if fid["self_ssim"] >= need_ssim:
            return svg, fid
    except Exception:  # noqa: BLE001
        return None
    return None


def try_gradient_route(restored_png: Path, orig_edge_spread: float, work: Path) -> tuple[str, dict[str, Any]] | None:
    """Alias kept for compatibility; superseded by Tier 2 try_restored_direct."""
    return try_restored_direct(restored_png, orig_edge_spread, work)
