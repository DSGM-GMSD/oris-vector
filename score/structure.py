"""Structural quality metrics (2026-11-18).

SSIM at 256 px is saturated: an SVG made of 1,700 slivers can score the same as
a 3-object icon. These metrics measure what a designer sees when they open the
file or zoom in:

  * objects / nodes, absolute and relative to the clean GT SVG
  * boundary fidelity at 1024 px (chamfer distance + F1 at a 1 px@256 tolerance),
    which exposes staircase / jagged edges that 256 px SSIM averages away
  * ink IoU at 1024 px (shape coverage)

All distances are reported in 256-px canvas units so they read like the
existing scorer. GT is rendered from gt.svg (vector), never from a PNG.

Stroke icons: GT is a stroked centre-line (1 segment for a line) while every
tracer emits filled outlines, so `node_ratio` can never reach 1.0 for them.
Use the ratio for A/B comparison between engines, not as an absolute target.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from degrade.rasterize import rasterize_svg  # noqa: E402
from score.compare import composite_on_bg, count_complexity  # noqa: E402

HI = 1024
UNIT = HI / 256.0  # px at HI per 256-canvas px

_PRIM_RE = re.compile(r"<(circle|ellipse|rect|polygon|polyline|line)\b", re.I)


def svg_counts(svg_text: str) -> dict[str, int]:
    c = count_complexity(svg_text)
    objects = c["path_count"] + c["primitive_count"]
    # nodes: path segments + 1 per primitive (a circle is one editable thing)
    nodes = c["segment_count"] + c["primitive_count"]
    return {
        "objects": objects,
        "nodes": nodes,
        "bytes": len(svg_text.encode("utf-8")),
        "primitives": c["primitive_count"],
    }


def _render(svg: Path | str, size: int = HI) -> np.ndarray:
    img = composite_on_bg(rasterize_svg(Path(svg), size=size))
    if img.size != (size, size):  # non-square viewBox: same square stretch as the 256 scorer
        img = img.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float32)


def _boundary(rgb: np.ndarray, thr: float = 40.0) -> np.ndarray:
    """Pixels where colour changes noticeably vs a 4-neighbour (anti-alias safe)."""
    d = np.zeros(rgb.shape[:2], dtype=np.float32)
    dx = np.abs(np.diff(rgb, axis=1)).sum(axis=2)
    dy = np.abs(np.diff(rgb, axis=0)).sum(axis=2)
    d[:, 1:] = np.maximum(d[:, 1:], dx)
    d[1:, :] = np.maximum(d[1:, :], dy)
    return d > thr


def _ink(rgb: np.ndarray, thr: float = 60.0) -> np.ndarray:
    return (255.0 * 3 - rgb.sum(axis=2)) > thr


def boundary_metrics(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> dict[str, float]:
    bp, bg = _boundary(pred_rgb), _boundary(gt_rgb)
    if not bg.any() or not bp.any():
        return {"chamfer": float("nan"), "edge_f1": 0.0, "edge_p": 0.0, "edge_r": 0.0}
    dt_g = ndi.distance_transform_edt(~bg)
    dt_p = ndi.distance_transform_edt(~bp)
    d_pg = dt_g[bp] / UNIT  # pred boundary -> nearest GT boundary
    d_gp = dt_p[bg] / UNIT
    tol = 1.0  # 1 px at 256
    p = float(np.mean(d_pg <= tol))
    r = float(np.mean(d_gp <= tol))
    f1 = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return {
        "chamfer": float(0.5 * (d_pg.mean() + d_gp.mean())),
        "edge_p": p,
        "edge_r": r,
        "edge_f1": f1,
    }


def ink_iou(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float:
    a, b = _ink(pred_rgb), _ink(gt_rgb)
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else float(np.logical_and(a, b).sum() / u)


def structure_score(pred_svg: Path | str, gt_svg: Path | str | None) -> dict[str, Any]:
    pred_svg = Path(pred_svg)
    text = pred_svg.read_text(encoding="utf-8", errors="replace")
    out: dict[str, Any] = {"pred": svg_counts(text)}
    if gt_svg is None or not Path(gt_svg).exists():
        return out
    gt_text = Path(gt_svg).read_text(encoding="utf-8", errors="replace")
    out["gt"] = svg_counts(gt_text)
    out["object_ratio"] = out["pred"]["objects"] / max(out["gt"]["objects"], 1)
    out["node_ratio"] = out["pred"]["nodes"] / max(out["gt"]["nodes"], 1)
    pr, gr = _render(pred_svg), _render(gt_svg)
    out.update(boundary_metrics(pr, gr))
    out["ink_iou"] = ink_iou(pr, gr)
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def m(key: str, sub: str | None = None) -> float | None:
        vals = []
        for r in rows:
            v = r.get(key) if sub is None else (r.get(key) or {}).get(sub)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                vals.append(float(v))
        return float(np.mean(vals)) if vals else None

    return {
        "n": len(rows),
        "objects": m("pred", "objects"),
        "nodes": m("pred", "nodes"),
        "bytes": m("pred", "bytes"),
        "gt_objects": m("gt", "objects"),
        "gt_nodes": m("gt", "nodes"),
        "object_ratio": m("object_ratio"),
        "node_ratio": m("node_ratio"),
        "chamfer": m("chamfer"),
        "edge_f1": m("edge_f1"),
        "ink_iou": m("ink_iou"),
    }


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("pred_svg")
    ap.add_argument("gt_svg", nargs="?")
    a = ap.parse_args()
    print(json.dumps(structure_score(a.pred_svg, a.gt_svg), indent=2))
