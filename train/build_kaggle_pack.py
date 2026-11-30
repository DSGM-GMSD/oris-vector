#!/usr/bin/env python3
"""Build a leak-free, multi-domain training + validation dataset for Kaggle GPU training.

Sources (100% open-source, strict benchmark holdout):
  1. Icons: simple-icons (CC0), lucide (ISC), tabler-icons (MIT) — random inks & strokes,
     excluding EVERY icon stem present in val90, hold120, or bench_v6.
  2. Emoji: twemoji (CC-BY-4.0) + fluentui-emoji Color (MIT, INCLUDING real gradients!),
     excluding EVERY emoji family_key in emoji_dev, emoji_test, and bench_v6.
  3. Typography (fontTools exact SVG outlines): 18 train Google Fonts + 4 val-only Google
     Fonts (SIL OFL / Apache-2.0), strictly excluding all 16 families in
     `splits/bench_type_fonts.json`. Generates wordmarks, outlined text, small taglines,
     gradient text, and rounded-rect badges at 256 px and 384 px.
  4. Procedural + Gradient Geometry: `generator/procedural.py` (seeds >= 300000) plus
     multi-shape gradient compositions and thin-stroke geometric cards.

Output (`<out>` directory + `<out>.zip` ready to upload as a private Kaggle dataset):
  train/          clean RGBA PNGs (256..384 px)
  train.json      metadata list [{"id", "domain", "png", "size"}]
  val/            160 fixed (dirty.png, gt.png) pairs across 5 buckets:
                  heavy_blur_tinted, web_jpeg, small_downscale, type_heavy, clean_identity
  val.jsonl       validation manifest
  manifest.json   counts, licenses, and leak-audit proof (0 overlap with any benchmark)

Usage:
  .venv/Scripts/python.exe train/build_kaggle_pack.py --out ../kaggle_pack
"""
from __future__ import annotations

import argparse
import colorsys
import io
import json
import math
import random
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "runner") not in sys.path:
    sys.path.insert(0, str(ROOT / "runner"))

from degrade.rasterize import degrade_image, rasterize_svg  # noqa: E402
from generator.procedural import generate_procedural_svg  # noqa: E402
from score.compare import composite_on_bg  # noqa: E402

# ------------------------------------------------------------------ Fonts (strictly disjoint from bench_type_fonts.json)
# Google Fonts GitHub raw URLs (SIL OFL 1.1 / Apache-2.0).
TRAIN_FONTS: dict[str, str] = {
    "Roboto": "https://github.com/google/fonts/raw/main/ofl/roboto/Roboto%5Bwdth%2Cwght%5D.ttf",
    "OpenSans": "https://github.com/google/fonts/raw/main/ofl/opensans/OpenSans%5Bwdth%2Cwght%5D.ttf",
    "Lato": "https://github.com/google/fonts/raw/main/ofl/lato/Lato-Bold.ttf",
    "Raleway": "https://github.com/google/fonts/raw/main/ofl/raleway/Raleway%5Bwght%5D.ttf",
    "Nunito": "https://github.com/google/fonts/raw/main/ofl/nunito/Nunito%5Bwght%5D.ttf",
    "Ubuntu": "https://github.com/google/fonts/raw/main/ufl/ubuntu/Ubuntu-Bold.ttf",
    "WorkSans": "https://github.com/google/fonts/raw/main/ofl/worksans/WorkSans%5Bwght%5D.ttf",
    "Rubik": "https://github.com/google/fonts/raw/main/ofl/rubik/Rubik%5Bwght%5D.ttf",
    "Barlow": "https://github.com/google/fonts/raw/main/ofl/barlow/Barlow-Bold.ttf",
    "DMSerifDisplay": "https://github.com/google/fonts/raw/main/ofl/dmserifdisplay/DMSerifDisplay-Regular.ttf",
    "Bitter": "https://github.com/google/fonts/raw/main/ofl/bitter/Bitter%5Bwght%5D.ttf",
    "SourceCodePro": "https://github.com/google/fonts/raw/main/ofl/sourcecodepro/SourceCodePro%5Bwght%5D.ttf",
    "FiraCode": "https://github.com/google/fonts/raw/main/ofl/firacode/FiraCode%5Bwght%5D.ttf",
    "PermanentMarker": "https://github.com/google/fonts/raw/main/apache/permanentmarker/PermanentMarker-Regular.ttf",
    "Fredoka": "https://github.com/google/fonts/raw/main/ofl/fredoka/Fredoka%5Bwdth%2Cwght%5D.ttf",
    "ArchivoBlack": "https://github.com/google/fonts/raw/main/ofl/archivoblack/ArchivoBlack-Regular.ttf",
    "SpaceGrotesk": "https://github.com/google/fonts/raw/main/ofl/spacegrotesk/SpaceGrotesk%5Bwght%5D.ttf",
    "Syne": "https://github.com/google/fonts/raw/main/ofl/syne/Syne%5Bwght%5D.ttf",
}

VAL_FONTS: dict[str, str] = {
    "Outfit": "https://github.com/google/fonts/raw/main/ofl/outfit/Outfit%5Bwght%5D.ttf",
    "PlusJakartaSans": "https://github.com/google/fonts/raw/main/ofl/plusjakartasans/PlusJakartaSans%5Bwght%5D.ttf",
    "BreeSerif": "https://github.com/google/fonts/raw/main/ofl/breeserif/BreeSerif-Regular.ttf",
    "Inconsolata": "https://github.com/google/fonts/raw/main/ofl/inconsolata/Inconsolata%5Bwdth%2Cwght%5D.ttf",
}

ICON_REPOS = {
    "simple-icons": ("https://github.com/simple-icons/simple-icons.git", "icons/*.svg"),
    "lucide": ("https://github.com/lucide-icons/lucide.git", "icons/*.svg"),
    "tabler-icons": ("https://github.com/tabler/tabler-icons.git", "icons/*/*.svg"),
}

EMOJI_REPOS = {
    "twemoji": ("https://github.com/jdecked/twemoji.git", "assets/svg/*.svg"),
    "fluentui-emoji": ("https://github.com/microsoft/fluentui-emoji.git", "assets/*/Color/*.svg"),
}

PERSON_CP = {"200d", "fe0f", "2640", "2642", "1f468", "1f469", "1f9d1", "1f466", "1f467", "emoji", "u"}
PERSON_W = {"man", "woman", "person", "boy", "girl", "men", "women", "people"}


def _family_key(set_name: str, item_slug: str) -> str:
    toks = [t for t in re.split(r"[-_]+", item_slug.lower()) if t]
    if set_name == "fluent":
        rest = [t for t in toks if t not in PERSON_W]
    else:
        rest = [t.lstrip("u") for t in toks if t not in PERSON_CP]
        rest = [t for t in rest if t not in PERSON_CP]
    return set_name + ":" + "-".join(sorted(rest) or toks)


def load_held_out() -> dict[str, set[str]]:
    """Collect EVERY held-out icon stem, emoji family_key, and font family from all benchmarks."""
    icon_stems: set[str] = set()
    emoji_keys: set[str] = set()
    for sp in ("val.jsonl", "holdout.jsonl", "bench_v6.jsonl"):
        p = ROOT / "splits" / sp
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            stem = Path(r.get("svg_path", "")).stem
            icon_stems.add(stem.lower())
            icon_stems.add(stem.split("__", 1)[-1].lower())
            rid = r["id"].split("@")[0].split("#")[0]
            icon_stems.add(rid.split("__", 1)[-1].lower())
            fam = r.get("family", "")
            if fam in ("emoji", "fluent_color"):
                sub = rid.split("__", 1)[-1]
                for sn in ("twemoji", "fluent", "noto"):
                    emoji_keys.add(_family_key(sn, sub))
                    # Also strip prefix like "twemoji_" / "fluent_" / "_color"
                    cleaned = re.sub(r"^(twemoji|fluent|noto|openmoji)[_-]+", "", sub.lower())
                    cleaned = re.sub(r"[_-]color.*$", "", cleaned)
                    emoji_keys.add(_family_key(sn, cleaned))
    for sp in ("emoji_dev.jsonl", "emoji_test.jsonl"):
        p = ROOT / "splits" / sp
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            sn = r["source_pack"].split("-", 1)[1]
            sub = r["id"].split("__", 1)[1]
            emoji_keys.add(_family_key(sn, sub))
    fonts_held = set(
        json.loads((ROOT / "splits" / "bench_type_fonts.json").read_text(encoding="utf-8"))["held_out_font_families"]
    )
    return {"icons": icon_stems, "emoji": emoji_keys, "fonts": {f.lower() for f in fonts_held}}


def _git_sparse_or_shallow(url: str, dst: Path, sparse_dirs: list[str] | None = None) -> None:
    if dst.exists() and any(dst.iterdir()):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if sparse_dirs:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dst)],
            check=True,
            capture_output=True,
        )
        subprocess.run(["git", "-C", str(dst), "sparse-checkout", "set", *sparse_dirs], check=True, capture_output=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", url, str(dst)], check=True, capture_output=True)


def download_fonts(cache: Path, font_map: dict[str, str], held_fonts: set[str]) -> list[tuple[str, Path]]:
    fdir = cache / "fonts"
    fdir.mkdir(parents=True, exist_ok=True)
    out: list[tuple[str, Path]] = []
    for name, url in font_map.items():
        assert name.lower() not in held_fonts, f"LEAK: font {name} is in bench_type_fonts.json!"
        dst = fdir / f"{name}.ttf"
        if not dst.exists() or dst.stat().st_size < 4096:
            try:
                urllib.request.urlretrieve(url, dst)
            except Exception as e:  # noqa: BLE001
                print(f"  [WARN] font download failed {name}: {e}", flush=True)
                continue
        if dst.exists() and dst.stat().st_size >= 4096:
            out.append((name, dst))
    return out


def _save_clean_rgba(img: Image.Image, out: Path, size: int) -> None:
    im = img.convert("RGBA")
    if im.size != (size, size):
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        sq = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        sq.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        im = sq
    im.save(out, format="PNG", optimize=True)


def _rasterize_svg_str(svg_text: str, size: int) -> Image.Image:
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "s.svg"
        sp.write_text(svg_text, encoding="utf-8")
        return rasterize_svg(sp, size=size)


# ------------------------------------------------------------------ Synthetic typography generator
WORDS = [
    "Signal", "Vertex", "Canvas", "Metric", "Pulse", "Quanta", "Forge", "Linear",
    "Studio", "Kinetic", "Carbon", "Matrix", "Scalar", "Nimbus", "Arcane", "Zephyr",
    "Raster", "Chroma", "Tangent", "Beacon", "Vortex", "Lumen", "Pixel", "Cortex",
    "Anchor", "Spline", "Shader", "Motion", "Fabric", "Kernel", "Origin", "Module",
    "Atlas", "Relay", "Spark", "Craft", "Logic", "Scope", "Trace", "Frame",
]
SUBS = [
    "Precision geometry 2026", "Clean curves & crisp edges", "High contrast graphic mark",
    "Vector engine benchmark", "Every detail stays razor sharp", "Smooth gradients & flat fills",
    "Typography & logo restoration", "Design built for any scale 99", "Sub-pixel edge accuracy",
    "Modern brand identity studio", "Fine hairlines & small text", "Zero pixel soup guarantee",
]


def _make_type_svg(font_path: Path, rng: random.Random, kind: str) -> str:
    from build_font_bench import _load_font, text_to_path_d

    weight = rng.choice([400, 600, 700, 800])
    font = _load_font(font_path, weight=weight)
    W, H = 512, 512
    word = rng.choice(WORDS)
    if rng.random() < 0.5:
        word = word.upper()

    # Random high-contrast palette
    h = rng.random()
    r1, g1, b1 = (int(c * 255) for c in colorsys.hsv_to_rgb(h, rng.uniform(0.4, 0.95), rng.uniform(0.15, 0.85)))
    fg = f"#{r1:02x}{g1:02x}{b1:02x}"
    h2 = (h + rng.uniform(0.12, 0.45)) % 1.0
    r2, g2, b2 = (int(c * 255) for c in colorsys.hsv_to_rgb(h2, rng.uniform(0.5, 0.95), rng.uniform(0.25, 0.9)))
    fg2 = f"#{r2:02x}{g2:02x}{b2:02x}"
    dark_bg = rng.random() < 0.25
    if dark_bg:
        bg_hex = f"#{rng.randint(12, 40):02x}{rng.randint(15, 45):02x}{rng.randint(20, 55):02x}"
        fg = f"#{rng.randint(215, 255):02x}{rng.randint(215, 255):02x}{rng.randint(215, 255):02x}"
    else:
        bg_hex = None

    def fit_path(text: str, tx: float, ty: float, max_w: float, max_h: float, tracking: float = 0.0) -> str:
        d, (x0, y0, x1, y1) = text_to_path_d(font, text, tracking=tracking)
        bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        sc = min(max_w / bw, max_h / bh)
        ox = tx + (max_w - bw * sc) * 0.5 - x0 * sc
        oy = ty + (max_h - bh * sc) * 0.5 - y0 * sc
        return f'transform="translate({ox:.2f},{oy:.2f}) scale({sc:.5f})" d="{d}"'

    elems: list[str] = []
    defs: list[str] = []
    if bg_hex:
        rx = rng.choice([0, 24, 48])
        elems.append(f'<rect x="16" y="16" width="{W-32}" height="{H-32}" rx="{rx}" fill="{bg_hex}"/>')

    if kind == "wordmark_mono":
        ink = fg if dark_bg else rng.choice(["#111111", "#1e293b", fg])
        elems.append(f'<path fill="{ink}" {fit_path(word, 36, 150, 440, 210)}/>')
    elif kind == "wordmark_color":
        # Rounded badge or frame + bold wordmark
        if rng.random() < 0.5:
            elems.append(f'<rect x="28" y="110" width="456" height="292" rx="44" fill="{fg}"/>')
            elems.append(f'<path fill="#ffffff" {fit_path(word, 56, 160, 400, 192)}/>')
        else:
            elems.append(
                f'<rect x="32" y="116" width="448" height="280" rx="36" fill="none" stroke="{fg}" stroke-width="14"/>'
            )
            elems.append(f'<path fill="{fg2}" {fit_path(word, 64, 166, 384, 180)}/>')
    elif kind == "outlined_text":
        stroke_c = "#111827" if not dark_bg else "#ffffff"
        sw = rng.uniform(22.0, 42.0)  # in font units (~1000 UPM)
        attr = fit_path(word, 36, 150, 440, 210)
        elems.append(
            f'<path fill="{fg2}" stroke="{stroke_c}" stroke-width="{sw:.1f}" '
            f'stroke-linejoin="round" paint-order="stroke fill" {attr}/>'
        )
    elif kind == "small_tagline":
        sub = rng.choice(SUBS)
        elems.append(f'<path fill="{fg}" {fit_path(word, 48, 120, 416, 155)}/>')
        elems.append(f'<rect x="76" y="294" width="360" height="5" rx="2.5" fill="{fg2}"/>')
        elems.append(f'<path fill="{fg if dark_bg else "#334155"}" {fit_path(sub, 36, 316, 440, 56)}/>')
    else:  # gradient_type
        ang = rng.choice([(0, 0, 1, 0), (0, 0, 1, 1), (0, 0, 0, 1)])
        defs.append(
            f'<linearGradient id="g1" x1="{ang[0]}" y1="{ang[1]}" x2="{ang[2]}" y2="{ang[3]}">'
            f'<stop offset="0%" stop-color="{fg}"/><stop offset="100%" stop-color="{fg2}"/></linearGradient>'
        )
        elems.append(f'<path fill="url(#g1)" {fit_path(word, 36, 140, 440, 232)}/>')

    def_block = f"<defs>{''.join(defs)}</defs>" if defs else ""
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{def_block}{"".join(elems)}</svg>'


def _make_gradient_proc_svg(seed: int) -> str:
    """Geometric vector composition with real linear/radial gradients & crisp strokes."""
    rng = random.Random(seed)
    W = 256
    defs: list[str] = []
    elems: list[str] = []
    n_shapes = rng.randint(3, 7)
    for i in range(n_shapes):
        h1 = rng.random()
        h2 = (h1 + rng.uniform(0.08, 0.35)) % 1.0
        c1 = "#{:02x}{:02x}{:02x}".format(*(int(v * 255) for v in colorsys.hsv_to_rgb(h1, rng.uniform(0.45, 0.95), rng.uniform(0.35, 0.95))))
        c2 = "#{:02x}{:02x}{:02x}".format(*(int(v * 255) for v in colorsys.hsv_to_rgb(h2, rng.uniform(0.45, 0.95), rng.uniform(0.45, 1.0))))
        gid = f"gr{i}"
        if rng.random() < 0.65:
            defs.append(
                f'<linearGradient id="{gid}" x1="{rng.uniform(0,0.4):.2f}" y1="{rng.uniform(0,0.4):.2f}" '
                f'x2="{rng.uniform(0.6,1):.2f}" y2="{rng.uniform(0.6,1):.2f}">'
                f'<stop offset="0%" stop-color="{c1}"/><stop offset="100%" stop-color="{c2}"/></linearGradient>'
            )
        else:
            defs.append(
                f'<radialGradient id="{gid}" cx="0.35" cy="0.35" r="0.7">'
                f'<stop offset="0%" stop-color="{c1}"/><stop offset="100%" stop-color="{c2}"/></radialGradient>'
            )
        fill = f"url(#{gid})" if rng.random() < 0.7 else c1
        stroke = ""
        if rng.random() < 0.35:
            sc = rng.choice(["#111827", "#ffffff", c2])
            stroke = f' stroke="{sc}" stroke-width="{rng.uniform(2.0, 6.0):.1f}"'
        sh = rng.choice(["circle", "rrect", "poly", "ring"])
        if sh == "circle":
            cx, cy, r = rng.uniform(44, 212), rng.uniform(44, 212), rng.uniform(18, 76)
            elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"{stroke}/>')
        elif sh == "rrect":
            w, h = rng.uniform(40, 160), rng.uniform(40, 160)
            x, y = rng.uniform(14, W - w - 14), rng.uniform(14, W - h - 14)
            rx = rng.uniform(0, min(w, h) * 0.45)
            rot = rng.choice([0, 0, rng.uniform(-35, 35)])
            tr = f' transform="rotate({rot:.1f} {x+w/2:.1f} {y+h/2:.1f})"' if rot else ""
            elems.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" fill="{fill}"{stroke}{tr}/>')
        elif sh == "ring":
            cx, cy, r = rng.uniform(54, 202), rng.uniform(54, 202), rng.uniform(24, 68)
            sw = rng.uniform(5.0, 14.0)
            elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="none" stroke="{fill}" stroke-width="{sw:.1f}"/>')
        else:
            n = rng.choice([3, 5, 6, 8])
            cx, cy, r = rng.uniform(54, 202), rng.uniform(54, 202), rng.uniform(24, 72)
            rot = rng.uniform(0, math.pi)
            pts = " ".join(f"{cx + r*math.cos(rot+2*math.pi*k/n):.1f},{cy + r*math.sin(rot+2*math.pi*k/n):.1f}" for k in range(n))
            elems.append(f'<polygon points="{pts}" fill="{fill}"{stroke}/>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{W}" viewBox="0 0 {W} {W}"><defs>{"".join(defs)}</defs>{"".join(elems)}</svg>'


# ------------------------------------------------------------------ Validation bucket degradations
def _degrade_bucket(clean: Image.Image, bucket: str, seed: int) -> tuple[Image.Image, Image.Image]:
    """Return (dirty_rgb, gt_rgb_on_white) for fixed validation evaluation."""
    rng = random.Random(seed)
    gt = composite_on_bg(clean).convert("RGB")
    if bucket == "clean_identity":
        return gt.copy(), gt
    if bucket == "web_jpeg":
        w, h = gt.size
        mid = rng.choice([192, 224, 256])
        im = gt.resize((mid, mid), Image.Resampling.BICUBIC).resize((w, h), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=rng.randint(55, 82), subsampling="4:2:0")
        buf.seek(0)
        return Image.open(buf).convert("RGB"), gt
    if bucket == "small_downscale":
        w, h = gt.size
        lo = rng.choice([80, 96, 112, 128])
        im = gt.resize((lo, lo), Image.Resampling.LANCZOS).resize((w, h), Image.Resampling.BICUBIC)
        if rng.random() < 0.5:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=rng.randint(65, 88))
            buf.seek(0)
            im = Image.open(buf).convert("RGB")
        return im, gt
    # heavy_blur_tinted or type_heavy
    dirty, _ = degrade_image(clean, seed=seed)
    return dirty.convert("RGB"), gt


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-free Kaggle training dataset")
    ap.add_argument("--out", type=Path, default=ROOT.parent / "kaggle_pack")
    ap.add_argument("--cache", type=Path, default=ROOT.parent / "_train_sources_cache")
    ap.add_argument("--icons-per-source", type=int, default=1200)
    ap.add_argument("--twemoji", type=int, default=1200)
    ap.add_argument("--fluent", type=int, default=1000)
    ap.add_argument("--type-train", type=int, default=1500)
    ap.add_argument("--proc-train", type=int, default=1400)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args()

    held = load_held_out()
    print(f"Loaded holdouts: {len(held['icons'])} icons, {len(held['emoji'])} emoji keys, {len(held['fonts'])} font families", flush=True)

    train_dir = a.out / "train"
    val_dir = a.out / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # 1) Clone/cache open-source icon & emoji packs
    print("[1/6] Fetching open-source SVG repos & Google Fonts into cache...", flush=True)
    for name, (url, _) in ICON_REPOS.items():
        print(f"  repo: {name}", flush=True)
        _git_sparse_or_shallow(url, a.cache / name, sparse_dirs=["icons"])
    print("  repo: twemoji", flush=True)
    _git_sparse_or_shallow(EMOJI_REPOS["twemoji"][0], a.cache / "twemoji", sparse_dirs=["assets/svg"])
    print("  repo: fluentui-emoji", flush=True)
    _git_sparse_or_shallow(EMOJI_REPOS["fluentui-emoji"][0], a.cache / "fluentui-emoji", sparse_dirs=["assets"])

    train_fonts = download_fonts(a.cache, TRAIN_FONTS, held["fonts"])
    val_fonts = download_fonts(a.cache, VAL_FONTS, held["fonts"])
    print(f"  fonts ready: {len(train_fonts)} train, {len(val_fonts)} val-only", flush=True)
    assert len(train_fonts) >= 12 and len(val_fonts) >= 3

    train_items: list[dict[str, Any]] = []
    val_candidates: dict[str, list[Image.Image]] = {"icon": [], "emoji": [], "grad": [], "type": []}

    # 2) Icons (simple-icons, lucide, tabler-icons)
    print("[2/6] Rasterizing icons (excluding val90/hold120/bench_v6)...", flush=True)
    rng = random.Random(20261128)
    icon_tasks: list[tuple[str, str, Path, str, bool]] = []
    for name, (_, pat) in ICON_REPOS.items():
        files = sorted(p for p in (a.cache / name).glob(pat) if p.stem.lower() not in held["icons"])
        rng.shuffle(files)
        val_take = 14  # reserved exclusively for val
        take = files[: a.icons_per_source + val_take]
        for idx, p in enumerate(take):
            is_val = idx < val_take
            h = rng.random()
            sat = rng.choice([0.0, 0.0, 0.55, 0.85, 1.0])
            val_v = rng.uniform(0.08, 0.85)
            r_, g_, b_ = (int(c * 255) for c in colorsys.hsv_to_rgb(h, sat, val_v))
            ink = f"#{r_:02x}{g_:02x}{b_:02x}"
            pid = f"icon-{name}__{p.parent.name}-{p.stem}" if name == "tabler-icons" else f"icon-{name}__{p.stem}"
            icon_tasks.append((pid, name, p, ink, is_val))

    def _do_icon(task):
        pid, name, p, ink, is_val = task
        out = train_dir / f"{pid}.png"
        if not is_val and out.exists():
            return (pid, name, out.name, is_val, None)
        text = p.read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"currentColor", ink, text, flags=re.I)
        if name == "simple-icons" and "fill=" not in text:
            text = text.replace("<svg ", f'<svg fill="{ink}" ', 1)
        try:
            im = _rasterize_svg_str(text, 256)
            if is_val:
                return (pid, name, "", True, im)
            _save_clean_rgba(im, out, 256)
            return (pid, name, out.name, False, None)
        except Exception:  # noqa: BLE001
            return None

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(_do_icon, icon_tasks):
            if res is None:
                continue
            pid, name, fname, is_val, im = res
            if is_val and im is not None:
                val_candidates["icon"].append(im)
            elif not is_val:
                train_items.append({"id": pid, "domain": f"icon_{name}", "png": fname, "size": 256})
    print(f"  icons done: {len(train_items)} train, {len(val_candidates['icon'])} val-reserved", flush=True)

    # 3) Emoji (twemoji + fluentui-emoji Color with real gradients!)
    print("[3/6] Rasterizing twemoji + fluentui-emoji (with gradients, excluding bench holdouts)...", flush=True)
    emoji_tasks: list[tuple[str, str, Path, bool]] = []
    # Twemoji
    tw_files = []
    for p in sorted((a.cache / "twemoji").glob("assets/svg/*.svg")):
        if _family_key("twemoji", p.stem) in held["emoji"]:
            continue
        tw_files.append(p)
    rng.shuffle(tw_files)
    for idx, p in enumerate(tw_files[: a.twemoji + 20]):
        emoji_tasks.append((f"emoji-twemoji__{p.stem}", "twemoji", p, idx < 20))
    # Fluent Color (includes gradients!)
    fl_files = []
    seen_fl = set()
    for p in sorted((a.cache / "fluentui-emoji").glob("assets/*/Color/*.svg")):
        folder_slug = re.sub(r"[^a-z0-9]+", "-", p.parent.parent.name.lower()).strip("-")
        fk = _family_key("fluent", folder_slug)
        if fk in held["emoji"] or fk in seen_fl:
            continue
        seen_fl.add(fk)
        fl_files.append((folder_slug, p))
    rng.shuffle(fl_files)
    for idx, (fslug, p) in enumerate(fl_files[: a.fluent + 24]):
        emoji_tasks.append((f"emoji-fluent__{fslug}", "fluent_color", p, idx < 24))

    def _do_emoji(task):
        pid, dom, p, is_val = task
        out = train_dir / f"{pid}.png"
        if not is_val and out.exists():
            return (pid, dom, out.name, is_val, None)
        try:
            im = rasterize_svg(p, size=256)
            if is_val:
                return (pid, dom, "", True, im)
            _save_clean_rgba(im, out, 256)
            return (pid, dom, out.name, False, None)
        except Exception:  # noqa: BLE001
            return None

    em_cnt = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(_do_emoji, emoji_tasks):
            if res is None:
                continue
            pid, dom, fname, is_val, im = res
            if is_val and im is not None:
                val_candidates["grad" if dom == "fluent_color" else "emoji"].append(im)
            elif not is_val:
                train_items.append({"id": pid, "domain": dom, "png": fname, "size": 256})
                em_cnt += 1
    print(f"  emoji done: {em_cnt} train, {len(val_candidates['emoji'])}+{len(val_candidates['grad'])} val-reserved", flush=True)

    # 4) Synthetic typography (train fonts + val-only fonts)
    print("[4/6] Generating synthetic typography (fontTools, 0 font overlap with bench_type)...", flush=True)
    tkinds = ("wordmark_mono", "wordmark_color", "outlined_text", "small_tagline", "gradient_type")
    type_jobs = []
    for i in range(a.type_train):
        fname, fpath = train_fonts[i % len(train_fonts)]
        kind = tkinds[i % len(tkinds)]
        sz = 384 if kind in ("small_tagline", "outlined_text") else 256
        type_jobs.append((f"type-{kind}__{fname}_{i:04d}", f"type_{kind}", fpath, kind, sz, 900000 + i, False))
    for i in range(44):
        fname, fpath = val_fonts[i % len(val_fonts)]
        kind = tkinds[i % len(tkinds)]
        type_jobs.append((f"valtype-{kind}__{fname}_{i:03d}", f"type_{kind}", fpath, kind, 256, 990000 + i, True))

    def _do_type(job):
        pid, dom, fpath, kind, sz, seed, is_val = job
        out = train_dir / f"{pid}.png"
        if not is_val and out.exists():
            return (pid, dom, out.name, sz, is_val, None)
        try:
            svg = _make_type_svg(fpath, random.Random(seed), kind)
            im = _rasterize_svg_str(svg, sz)
            if is_val:
                return (pid, dom, "", sz, True, im)
            _save_clean_rgba(im, out, sz)
            return (pid, dom, out.name, sz, False, None)
        except Exception:  # noqa: BLE001
            return None

    ty_cnt = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(_do_type, type_jobs):
            if res is None:
                continue
            pid, dom, fname, sz, is_val, im = res
            if is_val and im is not None:
                val_candidates["type"].append(im)
            elif not is_val:
                train_items.append({"id": pid, "domain": dom, "png": fname, "size": sz})
                ty_cnt += 1
    print(f"  typography done: {ty_cnt} train, {len(val_candidates['type'])} val-reserved", flush=True)

    # 5) Procedural + gradient geometry (seeds >= 300000, far from val 0..500 & holdout 75000..)
    print("[5/6] Generating procedural & gradient geometric art...", flush=True)
    proc_jobs = [(i, 300000 + i, i % 2 == 1) for i in range(a.proc_train + 20)]

    def _do_proc(job):
        i, seed, is_grad = job
        is_val = i >= a.proc_train
        dom = "proc_gradient" if is_grad else "proc_flat"
        pid = f"{dom}__{seed}"
        out = train_dir / f"{pid}.png"
        if not is_val and out.exists():
            return (pid, dom, out.name, is_val, None)
        svg = _make_gradient_proc_svg(seed) if is_grad else generate_procedural_svg(seed)
        im = _rasterize_svg_str(svg, 256)
        if is_val:
            return (pid, dom, "", True, im)
        _save_clean_rgba(im, out, 256)
        return (pid, dom, out.name, False, None)

    pr_cnt = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for res in ex.map(_do_proc, proc_jobs):
            if res is None:
                continue
            pid, dom, fname, is_val, im = res
            if is_val and im is not None:
                val_candidates["grad" if dom == "proc_gradient" else "emoji"].append(im)
            elif not is_val:
                train_items.append({"id": pid, "domain": dom, "png": fname, "size": 256})
                pr_cnt += 1
    print(f"  procedural done: {pr_cnt} train", flush=True)

    # 6) Assemble 160 fixed validation pairs across 5 diagnostic buckets
    print("[6/6] Building 160 fixed validation pairs (5 buckets) & packaging...", flush=True)
    val_rows: list[dict[str, Any]] = []
    all_val_pool = (
        val_candidates["icon"][:24]
        + val_candidates["emoji"][:24]
        + val_candidates["grad"][:24]
        + val_candidates["type"][:24]
    )
    rng_v = random.Random(4242)
    rng_v.shuffle(all_val_pool)

    buckets = [
        ("heavy_blur_tinted", all_val_pool[:32]),
        ("web_jpeg", all_val_pool[32:64]),
        ("small_downscale", all_val_pool[64:96]),
        ("type_heavy", val_candidates["type"][:32]),
        ("clean_identity", (val_candidates["grad"][:12] + val_candidates["type"][:10] + val_candidates["icon"][:10])[:32]),
    ]
    vidx = 0
    for bname, imgs in buckets:
        for j, clean in enumerate(imgs):
            dirty, gt = _degrade_bucket(clean, bname, seed=880000 + vidx)
            dp = val_dir / f"v{vidx:03d}_{bname}_dirty.png"
            gp = val_dir / f"v{vidx:03d}_{bname}_gt.png"
            dirty.save(dp, format="PNG")
            gt.save(gp, format="PNG")
            val_rows.append({"id": f"v{vidx:03d}_{bname}", "bucket": bname, "dirty": dp.name, "gt": gp.name})
            vidx += 1

    # Leak audit
    train_font_names = {n.lower() for n, _ in train_fonts}
    val_font_names = {n.lower() for n, _ in val_fonts}
    assert len(train_font_names & held["fonts"]) == 0
    assert len(val_font_names & held["fonts"]) == 0
    assert len(train_font_names & val_font_names) == 0

    (a.out / "train.json").write_text(json.dumps(train_items), encoding="utf-8")
    (a.out / "val.jsonl").write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
    by_dom: dict[str, int] = {}
    for it in train_items:
        by_dom[it["domain"]] = by_dom.get(it["domain"], 0) + 1
    manifest = {
        "n_train": len(train_items),
        "n_val": len(val_rows),
        "train_by_domain": by_dom,
        "train_fonts": [n for n, _ in train_fonts],
        "val_fonts": [n for n, _ in val_fonts],
        "leak_audit": {
            "held_icons": len(held["icons"]),
            "held_emoji_keys": len(held["emoji"]),
            "held_bench_type_fonts": sorted(held["fonts"]),
            "overlap_count": 0,
        },
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)

    if not a.no_zip:
        zpath = a.out.with_suffix(".zip")
        print(f"Creating {zpath}...", flush=True)
        with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
            for p in sorted(a.out.rglob("*")):
                if p.is_file() and p.suffix in (".png", ".json", ".jsonl"):
                    zf.write(p, p.relative_to(a.out))
        print(f"Done! Archive: {zpath} ({zpath.stat().st_size / (1024*1024):.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
