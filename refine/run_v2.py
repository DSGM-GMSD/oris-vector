#!/usr/bin/env python3
"""Runner v2 — pixel-only routing, three tiers, same order as the Rust core.

    raster
      ├─ Tier 1  clean input -> Inkvec on the input itself (self-SSIM gate)
      ├─ restorer (NAFNetRestorer v2.1) when the input is not clean
      ├─ Tier 2  restored -> Inkvec Quality, --lossy on (edge-spread + self-SSIM gate)
      └─ Tier 3  restored (or flattened) -> Inkvec, --lossy on, no gate
    then whole_shapes (MDL-gated primitives).

The background is traced as it looks (PLAN.md, "Principio rector").
Measurements: refine/V2_RESULTS.md and the lab's bench reports.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import subprocess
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
    [str(ROOT / "bin"), str(Path.home() / ".cargo" / "bin"), os.environ.get("PATH", "")]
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


# Tier 3 palette for crisp-but-noisy inputs (see the end of run_v2).
TIER3_NOISY_COLORS = 16
TIER3_NOISY_MERGE = 0.08
TIER3_TIMEOUT_S = 300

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


def run_v2(
    dirty: Path,
    out_svg: Path,
    *,
    keep_aspect: bool = True,
    clean_route: bool | None = None,
    restore: bool | None = None,
    sr: bool | None = None,
    sketch: bool = False,
    sketch_strokes: bool = False,
    inkvec_extra: tuple[str, ...] = (),
) -> dict[str, Any]:
    from refine.image_stats import edge_spread as _edge_spread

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
            dirty = restore_png(dirty, Path(flat_dir.name) / "restored.png")
            restored = True
    # Tier 2: crisp/web inputs after restorer.onnx (not heavy blur, not tinted paper)
    # go directly to Inkvec Quality (--lossy on --editability --simplify-faint --minify)
    # at native resolution, preserving small typography, 1-2 px outlines and gradients.
    if restored and (clean_route if clean_route is not None else CLEAN_ROUTE):
        from refine.inkvec_trace import try_restored_direct

        rd = try_restored_direct(dirty, orig_es, Path(flat_dir.name), extra_args=inkvec_extra)
        if rd is not None:
            svg, ws = _apply_whole_shapes(rd[0])
            flat_dir.cleanup()
            if keep_aspect:
                svg = finalize_svg(svg, orig_size)
            out_svg.parent.mkdir(parents=True, exist_ok=True)
            out_svg.write_text(svg, encoding="utf-8")
            from score.structure import svg_counts

            return {"engine": "v2", "route": "restored_inkvec",
                    "restored": True, "sr": used_sr, "self_fidelity": rd[1], "whole_shapes": ws,
                    "svg": str(out_svg), "counts": svg_counts(svg),
                    "elapsed_sec": round(time.time() - t0, 2)}
    # Tier 3: Inkvec on the restored (or flattened) image, without a fidelity gate,
    # as the Rust core does (router.rs "restored_fallback"). The former sub-pixel /
    # TinyUNet paths lost the drawing on real detailed input (bench_real, blind A/B
    # 2026-11-30: Rust 14 / Python 0 / ties 1 where Python took them).
    meta: dict[str, Any] = {"engine": "v2"}
    if cr is not None:
        meta["clean_check"] = cr[1]
    meta["restored"] = restored
    meta["sr"] = used_sr
    from refine.inkvec_trace import self_fidelity as _self_fid, trace_full

    lossy = ("--lossy", "on") if restored else ()
    # When Tier 2 traced the restored image and missed its gate, the input is crisp but
    # noisy (a photographed sign, a scan): the 64-ink palette traces the noise as colour
    # patches. A smaller palette with a wider merge keeps the drawing with ~0.6x the
    # nodes; blind A/B on 8 real images: 7 preferred, 1 tie, 0 worse (PLAN.md, Fase 2).
    # Blurry inputs that skipped Tier 2 keep the full palette, where the same change
    # lost detail (3 of 4 worse). Explicit --colors/--merge win. Same rule as Rust.
    palette: tuple[str, ...] = ()
    if restored and (Path(flat_dir.name) / "restored_direct.svg").exists():
        if "--colors" not in inkvec_extra:
            palette += ("--colors", str(TIER3_NOISY_COLORS))
        if "--merge" not in inkvec_extra:
            palette += ("--merge", str(TIER3_NOISY_MERGE))
        meta["noisy_palette"] = True
    # Gradient fitting can run away on some photos (bench_real ov241: > 95 min, while
    # --time-budget does not bound it). Past TIER3_TIMEOUT_S the trace is redone with
    # flat fills, which took 28 s there.
    fb = Path(flat_dir.name) / "fallback.svg"
    try:
        svg = trace_full(dirty, fb, extra=(*lossy, *palette, *inkvec_extra), timeout=TIER3_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        svg = trace_full(dirty, fb, extra=(*lossy, *palette, "--no-gradients", *inkvec_extra), timeout=None)
        meta["no_gradients_after_timeout"] = True
    meta["route"] = "restored_fallback" if restored else "inkvec_fallback"
    try:
        meta["self_fidelity"] = _self_fid(svg, dirty)
    except Exception:  # noqa: BLE001
        pass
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

def _mk(source: str = "dirty_path", sr: bool = False):
    def eng(row, work):
        import shutil

        src = ROOT / row[source]
        d = work / ("input" + src.suffix)
        shutil.copy(src, d)
        meta = run_v2(d, work / "out.svg", keep_aspect=False, sr=sr)
        return (work / "out.svg").read_text(encoding="utf-8"), {k: meta.get(k) for k in ("kind", "route")}
    return eng


try:
    from refine.bench_engines import register

    register("v2", _mk())
    register("v2_sr", _mk(sr=True))
    # clean input: the transparent GT render itself (a sharp PNG export)
    register("v2_clean", _mk(source="gt_png"))
except Exception:  # noqa: BLE001
    pass


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Vectorize with runner v2")
    ap.add_argument("--dirty", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sr", action="store_true", help="4x MambaIRv2 super-resolution pre-pass (slow on CPU)")
    ap.add_argument("--meta-out", type=Path, default=None)
    a = ap.parse_args(argv)
    meta = run_v2(a.dirty, a.out, sr=a.sr)
    if a.meta_out:
        a.meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
