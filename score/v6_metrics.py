"""Benchmark v6 metrics, added to the existing SSIM / FLIP / edge F1 / nodes / objects.

dE00     mean CIEDE2000 between the trace and the artist's SVG, both rendered
         anti-aliased at 512 px on white. ~1.0 is where a trained eye starts to
         see a colour difference; dominated by edges and colour errors, not
         by flat background (equal pixels score exactly 0).
geom     mean edge displacement, in px of a 256-px canvas: both files rendered
         flat (crispEdges) at 1024 px, every pixel given the nearest of the
         artist's colours, area where they disagree / length of the artist's
         edges. An edge moved by d reads d whatever its contrast.
params   numbers the SVG spends on geometry (path coordinates, primitive
         parameters); param_gap = |ln(params / artist params)|, so twice and
         half the artist's count are equally far.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from degrade.rasterize import RESVG, rasterize_svg

DE_SIZE = 512
GEOM_SIZE = 1024
_NUM = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_PRIM_PARAMS = {"circle": 3, "ellipse": 4, "rect": 4, "line": 4}


def _white(im: Image.Image, size: int | None = None, crisp: bool = False) -> np.ndarray:
    im = im.convert("RGBA")
    if size and im.size != (size, size):
        # non-square art: resvg keeps the aspect inside -w/-h; both files are
        # brought to the same square frame (the pipeline works on that frame)
        im = im.resize((size, size), Image.Resampling.NEAREST if crisp else Image.Resampling.LANCZOS)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, im).convert("RGB"))


def _render_text(svg_text: str, size: int, crisp: bool = False) -> np.ndarray:
    from degrade.rasterize import resolve_current_color

    with tempfile.TemporaryDirectory() as td:
        s = Path(td) / "a.svg"
        s.write_text(resolve_current_color(svg_text), encoding="utf-8")
        o = Path(td) / "a.png"
        cmd = [RESVG, "-w", str(size), "-h", str(size)]
        if crisp:
            cmd += ["--shape-rendering", "crispEdges"]
        subprocess.run(cmd + [str(s), str(o)], check=True, capture_output=True)
        return _white(Image.open(o), size, crisp)


def de00(pred_svg: str, gt_svg: Path) -> float:
    from skimage.color import deltaE_ciede2000, rgb2lab

    a = _render_text(pred_svg, DE_SIZE)
    b = _white(rasterize_svg(gt_svg, size=DE_SIZE), DE_SIZE)
    diff = np.any(a != b, axis=-1)
    if not diff.any():
        return 0.0
    la = rgb2lab(a[diff][None].astype(np.float64) / 255.0)[0]
    lb = rgb2lab(b[diff][None].astype(np.float64) / 255.0)[0]
    return float(deltaE_ciede2000(la, lb).sum() / diff.size)


def geom(pred_svg: str, gt_svg: Path) -> float:
    gt_text = Path(gt_svg).read_text(encoding="utf-8", errors="replace")
    g = _render_text(gt_text, GEOM_SIZE, crisp=True).reshape(-1, 3)
    p = _render_text(pred_svg, GEOM_SIZE, crisp=True).reshape(-1, 3)
    cols, cnt = np.unique(g, axis=0, return_counts=True)
    keep = cnt >= max(1, int(0.0005 * g.shape[0]))
    pal = cols[keep][np.argsort(-cnt[keep])][:64].astype(np.int32)

    def lab(x: np.ndarray) -> np.ndarray:
        out = np.empty(x.shape[0], np.int32)
        for i in range(0, x.shape[0], 262144):
            d = ((x[i:i + 262144, None, :].astype(np.int32) - pal[None]) ** 2).sum(-1)
            out[i:i + 262144] = d.argmin(1)
        return out

    lg = lab(g).reshape(GEOM_SIZE, GEOM_SIZE)
    lp = lab(p).reshape(GEOM_SIZE, GEOM_SIZE)
    edge = int((lg[1:] != lg[:-1]).sum() + (lg[:, 1:] != lg[:, :-1]).sum())
    if edge == 0:
        return 0.0
    return float((lg != lp).sum() / edge * 256.0 / GEOM_SIZE)


def params(svg_text: str) -> int:
    n = 0
    for d in re.findall(r'\sd="([^"]*)"', svg_text):
        n += len(_NUM.findall(d))
    for tag, k in _PRIM_PARAMS.items():
        n += k * len(re.findall(rf"<{tag}\b", svg_text))
    for pts in re.findall(r'\spoints="([^"]*)"', svg_text):
        n += len(_NUM.findall(pts))
    return n


def v6_scores(pred_svg: str, gt_svg: Path) -> dict[str, float]:
    gt_text = Path(gt_svg).read_text(encoding="utf-8", errors="replace")
    pp, pg = params(pred_svg), params(gt_text)
    return {"de00": de00(pred_svg, gt_svg), "geom": geom(pred_svg, gt_svg), "params": pp, "gt_params": pg,
            "param_gap": float(abs(np.log(max(pp, 1) / max(pg, 1))))}
