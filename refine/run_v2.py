#!/usr/bin/env python3
"""Runner v2 (2026-11-18) — pixel-only routing, structure-first engines.

    dirty raster
      └─ content_route (pixels only, no filename hints)
           ├─ near-mono (stroke / fill / duotone icons)
           │     TinyUNet fill-init -> vtracer 1.0 cutout, duotone palette
           │     (+ measured duotone tint), --simplify 1.0, dark fills recoloured
           │     to the measured ink when it can be measured
           └─ colourful (logos, flat illustrations, geometric art)
                 sub-pixel trace: interior palette -> coverage fields ->
                 4x smooth label map -> vtracer 1.0 cutout + palette, --simplify 2
                 (+ optional differentiable refinement, CPU, gated)

Measured on val90 + logo10 + hold120: refine/V2_RESULTS.md.
The locked September runner (refine/run_default.py) is untouched and still
available as `vectorize.py --engine locked`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os  # noqa: E402

os.environ["PATH"] = os.pathsep.join(
    [str(ROOT / "vtracer1" / "bin"), str(Path.home() / ".cargo" / "bin"), os.environ.get("PATH", "")]
)


def finalize_svg(svg: str, orig_size: tuple[int, int]) -> str:
    """Engines work on a square 256 canvas; give the file the input's aspect back.

    The square viewBox is kept and stretched with preserveAspectRatio="none", so
    coordinates stay exactly as traced and the file opens at the input's size.
    """
    w, h = orig_size
    head = re.search(r"<svg\b[^>]*>", svg)
    if not head:
        return svg
    tag = head.group(0)
    vb = re.search(r'viewBox="([^"]+)"', tag)
    if not vb:
        wm = re.search(r'\bwidth="([\d.]+)"', tag)
        hm = re.search(r'\bheight="([\d.]+)"', tag)
        vbw, vbh = (wm.group(1) if wm else "256"), (hm.group(1) if hm else "256")
        vbs = f"0 0 {vbw} {vbh}"
    else:
        vbs = vb.group(1)
    new = (f'<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'viewBox="{vbs}" preserveAspectRatio="none">')
    return svg.replace(tag, new, 1)


def flatten_transparency(path: Path, work: Path) -> Path:
    """Return `path` itself if the image is opaque, else a copy flattened onto white.

    Transparent pixels are stored as black under alpha 0 (RGBA, LA, or palette
    images with a transparent index). Every stage — router, TinyUNet loader,
    palette, refinement — must see the same white paper the scorer uses.
    """
    from score.compare import composite_on_bg

    im = Image.open(path)
    has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
    if not has_alpha:
        return path
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    if im.getextrema()[3][0] == 255:  # alpha channel present but fully opaque
        return path
    out = work / (path.stem + "_flat.png")
    composite_on_bg(im).save(out)
    return out


# Clean input goes to Inkvec on the input itself when its trace explains the
# input (refine/inkvec_trace.py: try_clean_route). Off when inkvec is missing.
CLEAN_ROUTE = True
# Input that is not clean goes through Inkvec's restorer (refine/restorer.py,
# JPEG/WebP/VAE damage) before our cleanup. emoji_dev60 0.9626 -> 0.9701, logo10
# 0.9432 -> 0.9549 (refine/V2_RESULTS.md, v6). Off when onnxruntime or the
# weights are missing.
RESTORE = True


# After restorer.onnx, route near-mono icons through subpixel_trace (max_colors=3)
# instead of TinyUNet init-fill, avoiding the double-NN wavy-edge + #101010 artefact
# (bench_v6 heavy: simple-icons 0.743 -> 0.976, material 0.839 -> 0.985, lucide 0.957 -> 0.958).
MONO_POST_RESTORE_SP = True
# Optional 4x MambaIRv2 super-resolution pre-pass (refine/sr.py, Apache-2.0); off by
# default on CPU (~30-60s/image), enable via --sr for small/low-res logos.
SR = False
# MDL-gated whole-shape primitive post-pass (rounded rects, regular polygons, stars)
WHOLE_SHAPES = True


def _apply_whole_shapes(svg: str) -> tuple[str, dict[str, int]]:
    if not WHOLE_SHAPES:
        return svg, {}
    try:
        from refine.whole_shapes import fit_whole_shapes

        return fit_whole_shapes(svg)
    except Exception:  # noqa: BLE001
        return svg, {}


def _split_subpixel_extra(inkvec_extra: tuple[str, ...]) -> tuple[int | None, tuple[str, ...]]:
    """Extract `--colors N` as `max_colors` for subpixel_trace; forward remaining flags to Inkvec."""
    max_colors: int | None = None
    fwd: list[str] = []
    i = 0
    while i < len(inkvec_extra):
        tok = inkvec_extra[i]
        if tok == "--colors" and i + 1 < len(inkvec_extra):
            try:
                max_colors = max(2, int(inkvec_extra[i + 1]))
            except ValueError:
                pass
            i += 2
            continue
        fwd.append(tok)
        i += 1
    return max_colors, tuple(fwd)


def run_v2(
    dirty: Path,
    out_svg: Path,
    *,
    refine: bool = False,
    geometry: str = "sp",
    mono_simplify: float | None = 1.0,
    color_simplify: float | None = 2.0,
    color_hierarchical: str = "stacked",
    color_sigma: float = 1.4,
    keep_aspect: bool = True,
    clean_route: bool | None = None,
    restore: bool | None = None,
    sr: bool | None = None,
    sketch: bool = False,
    sketch_strokes: bool = False,
    whiten_paper: bool = False,
    inkvec_extra: tuple[str, ...] = (),
) -> dict[str, Any]:
    from refine.content_route import content_route
    from refine.subpixel_trace import edge_spread as _edge_spread, subpixel_trace

    t0 = time.time()
    raw_input = Path(dirty)
    orig_suffix = raw_input.suffix
    out_svg = Path(out_svg)
    orig_size = Image.open(raw_input).size
    if sketch or sketch_strokes:
        from refine.sketch import sketch_vectorize

        sk_meta = sketch_vectorize(raw_input, out_svg, strokes=sketch_strokes, inkvec_extra=inkvec_extra)
        svg = out_svg.read_text(encoding="utf-8")
        svg, ws = _apply_whole_shapes(svg)
        if keep_aspect:
            svg = finalize_svg(svg, orig_size)
        out_svg.write_text(svg, encoding="utf-8")
        from score.structure import svg_counts

        return {"engine": "v2", "kind": "sketch", "route": sk_meta["route"], "whole_shapes": ws,
                "svg": str(out_svg), "counts": svg_counts(svg), "elapsed_sec": round(time.time() - t0, 2)}
    flat_dir = tempfile.TemporaryDirectory()
    used_sr = False
    clean_input = raw_input
    if sr if sr is not None else SR:
        from refine.sr import available as _sr_ok, upscale_png

        if _sr_ok():
            flat_for_sr = flatten_transparency(raw_input, Path(flat_dir.name))
            clean_input = upscale_png(flat_for_sr, Path(flat_dir.name) / "sr.png", out_scale=2, recolour=True)
            used_sr = True
            orig_suffix = ".png"
    # Tier 1: clean lossless input goes directly to Inkvec with native 32-bit alpha
    # preserved (holes stay holes, translucent shadows/glows survive).
    if clean_route if clean_route is not None else CLEAN_ROUTE:
        from refine.inkvec_trace import try_clean_route

        cr = try_clean_route(clean_input, Path(flat_dir.name), orig_suffix=orig_suffix, extra_args=inkvec_extra)
        if cr is not None and cr[0] is not None:
            svg, ws = _apply_whole_shapes(cr[0])
            flat_dir.cleanup()
            if keep_aspect:
                svg = finalize_svg(svg, orig_size)
            out_svg.parent.mkdir(parents=True, exist_ok=True)
            out_svg.write_text(svg, encoding="utf-8")
            from score.structure import svg_counts

            return {"engine": "v2", "kind": "clean", "route": "clean_inkvec", "self_fidelity": cr[1],
                    "sr": used_sr, "whole_shapes": ws, "svg": str(out_svg), "counts": svg_counts(svg),
                    "elapsed_sec": round(time.time() - t0, 2)}
    else:
        cr = None
    dirty = flatten_transparency(clean_input, Path(flat_dir.name))
    orig_es = _edge_spread(Image.open(dirty))
    restored = False
    if restore if restore is not None else RESTORE:
        from refine.restorer import available as _rs_ok, restore_png

        if _rs_ok():
            dirty = restore_png(dirty, Path(flat_dir.name) / "restored.png", whiten_paper=whiten_paper)
            restored = True
    dec = content_route(dirty)
    is_mono_post_restore = restored and MONO_POST_RESTORE_SP and (
        dec["route"] != "colorful" or dec["kind"] == "sharp_mono"
    )
    # Tier 2: crisp/web inputs after restorer.onnx (not heavy blur, not tinted paper)
    # go directly to Inkvec Quality (--lossy on --editability --simplify-faint --minify)
    # at native resolution, preserving small typography, 1-2 px outlines and gradients.
    if restored and (clean_route if clean_route is not None else CLEAN_ROUTE):
        from refine.inkvec_trace import try_restored_direct

        rd = try_restored_direct(dirty, orig_es, Path(flat_dir.name), whiten_paper=whiten_paper, extra_args=inkvec_extra)
        if rd is not None:
            svg, ws = _apply_whole_shapes(rd[0])
            flat_dir.cleanup()
            if keep_aspect:
                svg = finalize_svg(svg, orig_size)
            out_svg.parent.mkdir(parents=True, exist_ok=True)
            out_svg.write_text(svg, encoding="utf-8")
            from score.structure import svg_counts

            rname = "near_mono_restored_inkvec" if is_mono_post_restore else "colorful_restored_inkvec"
            return {"engine": "v2", "kind": dec["kind"], "route": rname,
                    "restored": True, "sr": used_sr, "self_fidelity": rd[1], "whole_shapes": ws,
                    "svg": str(out_svg), "counts": svg_counts(svg),
                    "elapsed_sec": round(time.time() - t0, 2)}
    meta: dict[str, Any] = {"engine": "v2", "kind": dec["kind"],
                            "features": {k: round(v, 4) for k, v in dec["features"].items()}}
    if cr is not None:
        meta["clean_check"] = cr[1]
    meta["restored"] = restored
    meta["sr"] = used_sr
    sp_max_colors, sp_extra = _split_subpixel_extra(inkvec_extra)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "out.svg"
        if dec["route"] == "colorful" and not is_mono_post_restore:  # colourful art, or un-restored sharp mono
            if geometry == "openvec":
                from refine.engine_v2 import openvec_on_clean

                meta["trace"] = openvec_on_clean(dirty, tmp, size=256)
                meta["route"] = "colorful_openvec"
            else:
                import refine.subpixel_trace as _st

                # After the restorer our colour model adds nothing (bench_v6 heavy,
                # n=129: SSIM +0.001 [-0.000, +0.002] without it), so it only runs
                # when the restorer did not.
                _cm = _st.CLEAN_MODEL
                if restored:
                    _st.CLEAN_MODEL = "off"
                try:
                    meta["trace"] = subpixel_trace(dirty, tmp, simplify=color_simplify,
                                                   hierarchical=color_hierarchical, sigma=color_sigma,
                                                   max_colors=sp_max_colors, extra_args=sp_extra)
                finally:
                    _st.CLEAN_MODEL = _cm
                meta["route"] = "colorful_subpixel"
            svg = tmp.read_text(encoding="utf-8")
            if refine:
                from refine.diff_refine import refine_svg

                svg, meta["refine"] = refine_svg(svg, dirty)
        elif is_mono_post_restore:
            import refine.subpixel_trace as _st

            _cm = _st.CLEAN_MODEL
            _st.CLEAN_MODEL = "off"
            try:
                meta["trace"] = subpixel_trace(dirty, tmp, simplify=color_simplify,
                                               hierarchical=color_hierarchical, sigma=color_sigma,
                                               max_colors=sp_max_colors if sp_max_colors is not None else 3,
                                               extra_args=sp_extra)
            finally:
                _st.CLEAN_MODEL = _cm
            meta["route"] = "near_mono_subpixel"
            svg = tmp.read_text(encoding="utf-8")
        else:
            try:
                from refine.engine_v2 import near_mono_v2

                meta["trace"] = near_mono_v2(dirty, tmp, simplify=mono_simplify)
                meta["route"] = "near_mono_fillinit"
            except ImportError:
                import refine.subpixel_trace as _st

                _cm = _st.CLEAN_MODEL
                _st.CLEAN_MODEL = "off"
                try:
                    meta["trace"] = subpixel_trace(dirty, tmp, simplify=color_simplify,
                                                   hierarchical=color_hierarchical, sigma=color_sigma,
                                                   max_colors=sp_max_colors if sp_max_colors is not None else 3,
                                                   extra_args=sp_extra)
                finally:
                    _st.CLEAN_MODEL = _cm
                meta["route"] = "near_mono_subpixel"
            svg = tmp.read_text(encoding="utf-8")
    flat_dir.cleanup()
    svg, ws = _apply_whole_shapes(svg)
    meta["whole_shapes"] = ws
    if keep_aspect:
        svg = finalize_svg(svg, orig_size)
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    out_svg.write_text(svg, encoding="utf-8")
    from score.structure import svg_counts

    meta.update({"svg": str(out_svg), "counts": svg_counts(svg), "elapsed_sec": round(time.time() - t0, 2)})
    return meta


# ---------------------------------------------------------------- bench engines

def _mk(refine: bool, geometry: str = "sp", source: str = "dirty_path", sr: bool = False):
    def eng(row, work):
        import shutil

        src = ROOT / row[source]
        d = work / ("input" + src.suffix)
        shutil.copy(src, d)
        meta = run_v2(d, work / "out.svg", refine=refine, geometry=geometry, keep_aspect=False, sr=sr)
        return (work / "out.svg").read_text(encoding="utf-8"), {k: meta[k] for k in ("kind", "route")}
    return eng


try:
    from refine.bench_engines import register

    register("v2", _mk(False))
    register("v2_refine", _mk(True))
    register("v2_openvec", _mk(False, "openvec"))
    register("v2_sr", _mk(False, sr=True))
    # clean input: the transparent GT render itself (a sharp PNG export)
    register("v2_clean", _mk(False, source="gt_png"))
except Exception:  # noqa: BLE001
    pass


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Vectorize with runner v2")
    ap.add_argument("--dirty", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--sr", action="store_true", help="4x MambaIRv2 super-resolution pre-pass (slow on CPU)")
    ap.add_argument("--geometry", choices=["sp", "openvec"], default="sp")
    ap.add_argument("--meta-out", type=Path, default=None)
    a = ap.parse_args(argv)
    meta = run_v2(a.dirty, a.out, refine=a.refine, geometry=a.geometry, sr=a.sr)
    if a.meta_out:
        a.meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
