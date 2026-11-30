"""Rasterize clean SVGs and apply degradation (down/upscale, JPEG, blur, posterize, noise)."""
from __future__ import annotations

import argparse
import re
import io
import random
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageFilter, ImageOps

RESVG = shutil.which("resvg") or str(Path.home() / ".cargo" / "bin" / "resvg")
DEFAULT_SIZE = 256


def resolve_current_color(svg_text: str, color: str = "#111111") -> str:
    """Replace currentColor so black strokes never inherit a dark canvas."""
    return re.sub(r"currentColor", color, svg_text, flags=re.I)


def _prepare_svg(svg_path: Path, color: str = "#111111") -> Path:
    import os

    text = svg_path.read_text(encoding="utf-8", errors="replace")
    if re.search(r"currentColor", text, flags=re.I):
        fd, name = tempfile.mkstemp(suffix=".svg")
        os.close(fd)
        tmp = Path(name)
        tmp.write_text(resolve_current_color(text, color), encoding="utf-8")
        return tmp
    return svg_path


def rasterize_svg(svg_path: Path | str, size: int = DEFAULT_SIZE) -> Image.Image:
    """Rasterize SVG to RGBA PIL image using resvg (preferred) or cairosvg."""
    svg_path = Path(svg_path)
    prepared = _prepare_svg(svg_path)
    unlink_prepared = prepared != svg_path
    try:
        return _rasterize_prepared(prepared, size)
    finally:
        if unlink_prepared:
            prepared.unlink(missing_ok=True)


def _rasterize_prepared(svg_path: Path, size: int) -> Image.Image:
    if Path(RESVG).exists():
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            out = Path(tmp.name)
        try:
            cmd = [
                RESVG,
                "-w", str(size),
                "-h", str(size),
                "--font-family", "DejaVu Sans",
                str(svg_path),
                str(out),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            img = Image.open(out).convert("RGBA")
        finally:
            out.unlink(missing_ok=True)
        return img

    import cairosvg

    png_bytes = cairosvg.svg2png(
        url=str(svg_path),
        output_width=size,
        output_height=size,
        background_color="white",
    )
    return Image.open(io.BytesIO(png_bytes)).convert("RGBA")


def _light_bg(rng: random.Random) -> tuple[int, int, int]:
    """Paper-like backgrounds only. Dark + currentColor/black ink goes to black."""
    if rng.random() < 0.55:
        return (255, 255, 255)
    return (
        rng.randint(220, 255),
        rng.randint(220, 255),
        rng.randint(220, 255),
    )


def _ensure_rgb_on_bg(img: Image.Image, bg: tuple[int, int, int] | None, rng: random.Random) -> tuple[Image.Image, tuple[int, int, int]]:
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    if bg is None:
        bg = _light_bg(rng)
    # refuse dark canvases (ink is usually #111 / currentColor)
    if 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2] < 200:
        bg = (255, 255, 255)
    base = Image.new("RGBA", img.size, (*bg, 255))
    rgb = Image.alpha_composite(base, img).convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    if float(arr.std()) < 6.0:
        bg = (255, 255, 255)
        base = Image.new("RGBA", img.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(base, img).convert("RGB")
    return rgb, bg


def degrade_image(
    img: Image.Image,
    seed: int,
    *,
    out_format: str | None = None,
    posterize: bool = True,
) -> tuple[Image.Image, dict]:
    """Apply seeded degradations. Returns RGB image and metadata.

    posterize=False draws the same random numbers but skips the posterize step,
    so blur/downscale/noise/JPEG/paper stay identical for a seed. Posterizing
    shifts every colour (white -> #e0e0e0 at 3 bits), which leaves no single right
    answer for "trace what is visible" (PLAN.md, "Principio rector").
    """
    rng = random.Random(seed)
    meta: dict = {"seed": seed}

    # optional bg flatten first
    use_custom_bg = rng.random() < 0.4
    bg = _light_bg(rng) if use_custom_bg else None
    rgb, bg = _ensure_rgb_on_bg(img, bg, rng)
    meta["bg"] = bg

    # downscale then up
    lo = rng.randint(48, 128)
    meta["downscale_px"] = lo
    small = rgb.resize((lo, lo), Image.Resampling.BILINEAR)
    rgb = small.resize(rgb.size, Image.Resampling.BILINEAR)

    # gaussian blur
    if rng.random() < 0.85:
        radius = rng.uniform(0.4, 1.8)
        rgb = rgb.filter(ImageFilter.GaussianBlur(radius=radius))
        meta["blur"] = round(radius, 3)
    else:
        meta["blur"] = 0.0

    # posterize
    if rng.random() < 0.55:
        bits = rng.randint(3, 6)
        if posterize:
            rgb = ImageOps.posterize(rgb, bits)
        meta["posterize_bits"] = bits if posterize else None
    else:
        meta["posterize_bits"] = None

    # light noise
    if rng.random() < 0.7:
        arr = np.asarray(rgb, dtype=np.float32)
        sigma = rng.uniform(2.0, 12.0)
        noise = rng.gauss(0, 1)  # just to advance RNG consistently... use numpy with seed
        rs = np.random.RandomState(seed ^ 0xA5A5)
        noise_arr = rs.normal(0, sigma, arr.shape).astype(np.float32)
        arr = np.clip(arr + noise_arr, 0, 255).astype(np.uint8)
        rgb = Image.fromarray(arr, mode="RGB")
        meta["noise_sigma"] = round(sigma, 3)
        _ = noise  # silence unused
    else:
        meta["noise_sigma"] = 0.0

    # JPEG / PNG choice
    if out_format is None:
        out_format = rng.choice(["JPEG", "JPEG", "PNG"])  # bias JPEG
    meta["format"] = out_format
    if out_format.upper() in ("JPEG", "JPG"):
        q = rng.randint(30, 80)
        meta["jpeg_quality"] = q
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        rgb = Image.open(buf).convert("RGB")
    else:
        meta["jpeg_quality"] = None

    return rgb, meta


def degrade_svg(
    svg_path: Path | str,
    out_path: Path | str,
    seed: int,
    size: int = DEFAULT_SIZE,
) -> dict:
    """Rasterize SVG then degrade; write dirty PNG/JPG. Returns metadata."""
    svg_path = Path(svg_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = rasterize_svg(svg_path, size=size)
    dirty, meta = degrade_image(clean, seed)
    fmt = meta["format"].upper()
    if fmt in ("JPEG", "JPG"):
        if out_path.suffix.lower() not in (".jpg", ".jpeg"):
            out_path = out_path.with_suffix(".jpg")
        dirty.save(out_path, format="JPEG", quality=meta["jpeg_quality"] or 60)
    else:
        if out_path.suffix.lower() != ".png":
            out_path = out_path.with_suffix(".png")
        dirty.save(out_path, format="PNG")
    meta["out_path"] = str(out_path)
    meta["svg_path"] = str(svg_path)
    meta["size"] = size
    return meta


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Degrade an SVG to dirty raster")
    ap.add_argument("svg", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=DEFAULT_SIZE)
    args = ap.parse_args(argv)
    meta = degrade_svg(args.svg, args.out, args.seed, args.size)
    print(meta)


if __name__ == "__main__":
    main()
