#!/usr/bin/env python3
"""Oris Vector — High-precision raster-to-SVG vectorization CLI.

Usage:
  python oris_vector.py input.png -o output.svg
  python oris_vector.py input.jpg -o output.svg --colors 16 --no-background
  python oris_vector.py --download-weights
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Prefer local bin/ (and vtracer1/bin if present) on PATH
_path_parts = [str(ROOT / "bin"), str(ROOT / "vtracer1" / "bin"), str(Path.home() / ".cargo" / "bin")]
os.environ["PATH"] = os.pathsep.join(_path_parts) + os.pathsep + os.environ.get("PATH", "")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        prog="oris-vector",
        description="Oris Vector: 3-tier raster-to-SVG vectorizer with NAFNetRestorer v2.1 + Inkvec",
    )
    p.add_argument("input", nargs="?", type=Path, help="Input raster (PNG, JPEG, WebP)")
    p.add_argument("--dirty", type=Path, default=None, help="Alias for positional input path")
    p.add_argument("-o", "--out", type=Path, default=None, help="Output SVG path")
    p.add_argument("--meta-out", type=Path, default=None, help="Optional JSON metadata output path")
    p.add_argument("--colors", type=int, default=None, help="Palette color cap (e.g. 12 for logos, 32 for rich art)")
    p.add_argument("--no-background", action="store_true", help="Remove outer background face to transparency")
    p.add_argument("--hypotheses", action="store_true", help="Multi-hypothesis MDL search (~3.6x slower, lower dE00)")
    p.add_argument("--layers", action="store_true", help="Recover translucent overlapping shapes")
    p.add_argument("--corner-angle", type=float, default=None, help="Corner threshold in degrees (1..60, default 10)")
    p.add_argument("--use-symbols", action="store_true", help="Emit repeated harmonized shapes as SVG <defs>/<use>")
    p.add_argument("--monochrome", action="store_true", help="Pure black artwork on white/transparent ground")
    p.add_argument("--bilevel", action="store_true", help="Two-tone output by lightness (stamps, signatures, scans)")
    p.add_argument("--editability", action="store_true", help="Force Inkvec --editability pass even on >300 px inputs")
    p.add_argument("--sketch", action="store_true", help="Illumination-normalized mode for photographed sketches")
    p.add_argument("--sketch-strokes", action="store_true", help="Sketch mode emitting centreline strokes")
    p.add_argument("--sr", action="store_true", help="4x super-resolution pre-pass (when SR model is installed)")
    p.add_argument("--refine", action="store_true", help="Differentiable polish pass on Tier 3 colorful outputs")
    p.add_argument("--no-restore", action="store_true", help="Skip NAFNetRestorer pre-pass")
    p.add_argument(
        "--whiten-paper",
        action="store_true",
        help="Whiten uniform aged/tinted scan paper backgrounds to pure white (off by default; preserves original background color)",
    )
    p.add_argument("--download-weights", action="store_true", help="Download restorer_v2_1.onnx from GitHub Releases and exit")
    args = p.parse_args(argv)

    if args.download_weights:
        from refine.restorer import WEIGHTS_V2_1, ensure_weights

        old_no_dl = os.environ.pop("ORIS_NO_DOWNLOAD", None)
        try:
            path = ensure_weights()
        finally:
            if old_no_dl is not None:
                os.environ["ORIS_NO_DOWNLOAD"] = old_no_dl
        print(json.dumps({"weights": str(path), "exists": path.exists(), "default_target": str(WEIGHTS_V2_1)}, indent=2))
        if not args.input and not args.dirty:
            return

    src = args.dirty or args.input
    if src is None or args.out is None:
        p.error("both input raster and -o/--out SVG path are required (unless --download-weights is used alone)")

    from refine.run_v2 import run_v2

    extra: list[str] = []
    if args.colors is not None:
        extra += ["--colors", str(args.colors)]
    if args.no_background:
        extra += ["--no-background"]
    if args.hypotheses:
        extra += ["--hypotheses"]
    if args.layers:
        extra += ["--layers"]
    if args.corner_angle is not None:
        extra += ["--corner-angle", str(args.corner_angle)]
    if args.use_symbols:
        extra += ["--use-symbols"]
    if args.monochrome:
        extra += ["--monochrome"]
    if args.bilevel:
        extra += ["--bilevel"]
    if args.editability:
        extra += ["--editability"]

    meta = run_v2(
        src,
        args.out,
        refine=args.refine,
        sr=args.sr,
        restore=False if args.no_restore else None,
        sketch=args.sketch,
        sketch_strokes=args.sketch_strokes,
        whiten_paper=args.whiten_paper,
        inkvec_extra=tuple(extra),
    )
    if args.meta_out:
        args.meta_out.parent.mkdir(parents=True, exist_ok=True)
        args.meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
