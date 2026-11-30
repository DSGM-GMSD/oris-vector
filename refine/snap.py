"""Fit geometric primitives to vtracer path outlines and snap when safe."""
from __future__ import annotations

import math
import re
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

# ---------------------------------------------------------------------------
# Path sampling
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
)
_TRANSLATE_RE = re.compile(
    r"translate\(\s*([-+.\deE]+)[,\s]+([-+.\deE]+)\s*\)"
)
_XMLNS_RE = re.compile(r'\sxmlns(?::\w+)?="[^"]*"')


def parse_svg_root(svg_text: str) -> ET.Element:
    """Parse SVG without xmlns so ElementTree does not emit ns0: prefixes."""
    cleaned = _XMLNS_RE.sub("", svg_text)
    return ET.fromstring(cleaned)


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag


def parse_transform_translate(transform: str | None) -> tuple[float, float]:
    if not transform:
        return 0.0, 0.0
    m = _TRANSLATE_RE.search(transform)
    if not m:
        return 0.0, 0.0
    return float(m.group(1)), float(m.group(2))


def sample_path_d(d: str, *, cubic_samples: int = 6) -> np.ndarray:
    """Sample an SVG path `d` into an Nx2 array of points (pre-translate)."""
    tokens = _TOKEN_RE.findall(d or "")
    if not tokens:
        return np.zeros((0, 2), dtype=np.float64)

    pts: list[tuple[float, float]] = []
    i = 0
    cx = cy = 0.0
    start_x = start_y = 0.0
    cmd = "M"

    def take() -> float:
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    def is_cmd(t: str) -> bool:
        return len(t) == 1 and t.isalpha()

    while i < len(tokens):
        if is_cmd(tokens[i]):
            cmd = tokens[i]
            i += 1

        if cmd in ("M", "m"):
            if i + 1 >= len(tokens):
                break
            x, y = take(), take()
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = x, y
            start_x, start_y = cx, cy
            pts.append((cx, cy))
            implicit = "l" if cmd == "m" else "L"
            while i + 1 < len(tokens) and not is_cmd(tokens[i]):
                x, y = take(), take()
                if implicit == "l":
                    x += cx
                    y += cy
                cx, cy = x, y
                pts.append((cx, cy))
            cmd = implicit
        elif cmd in ("L", "l"):
            while i + 1 < len(tokens) and not is_cmd(tokens[i]):
                x, y = take(), take()
                if cmd == "l":
                    x += cx
                    y += cy
                cx, cy = x, y
                pts.append((cx, cy))
        elif cmd in ("H", "h"):
            while i < len(tokens) and not is_cmd(tokens[i]):
                x = take()
                if cmd == "h":
                    x += cx
                cx = x
                pts.append((cx, cy))
        elif cmd in ("V", "v"):
            while i < len(tokens) and not is_cmd(tokens[i]):
                y = take()
                if cmd == "v":
                    y += cy
                cy = y
                pts.append((cx, cy))
        elif cmd in ("C", "c"):
            while i + 5 < len(tokens) and not is_cmd(tokens[i]):
                x1, y1 = take(), take()
                x2, y2 = take(), take()
                x, y = take(), take()
                if cmd == "c":
                    x1 += cx
                    y1 += cy
                    x2 += cx
                    y2 += cy
                    x += cx
                    y += cy
                p0 = np.array([cx, cy], dtype=np.float64)
                p1 = np.array([x1, y1], dtype=np.float64)
                p2 = np.array([x2, y2], dtype=np.float64)
                p3 = np.array([x, y], dtype=np.float64)
                for s in np.linspace(0.0, 1.0, cubic_samples + 2)[1:-1]:
                    pt = (
                        (1 - s) ** 3 * p0
                        + 3 * (1 - s) ** 2 * s * p1
                        + 3 * (1 - s) * s**2 * p2
                        + s**3 * p3
                    )
                    pts.append((float(pt[0]), float(pt[1])))
                cx, cy = x, y
                pts.append((cx, cy))
        elif cmd in ("S", "s"):
            while i + 3 < len(tokens) and not is_cmd(tokens[i]):
                _x2, _y2 = take(), take()
                x, y = take(), take()
                if cmd == "s":
                    x += cx
                    y += cy
                for s in np.linspace(0.0, 1.0, 4)[1:]:
                    pts.append((cx + (x - cx) * s, cy + (y - cy) * s))
                cx, cy = x, y
        elif cmd in ("Q", "q"):
            while i + 3 < len(tokens) and not is_cmd(tokens[i]):
                x1, y1 = take(), take()
                x, y = take(), take()
                if cmd == "q":
                    x1 += cx
                    y1 += cy
                    x += cx
                    y += cy
                p0 = np.array([cx, cy])
                p1 = np.array([x1, y1])
                p2 = np.array([x, y])
                for s in np.linspace(0.0, 1.0, 5)[1:-1]:
                    pt = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * p1 + s**2 * p2
                    pts.append((float(pt[0]), float(pt[1])))
                cx, cy = float(x), float(y)
                pts.append((cx, cy))
        elif cmd in ("T", "t"):
            while i + 1 < len(tokens) and not is_cmd(tokens[i]):
                x, y = take(), take()
                if cmd == "t":
                    x += cx
                    y += cy
                cx, cy = x, y
                pts.append((cx, cy))
        elif cmd in ("A", "a"):
            while i + 6 < len(tokens) and not is_cmd(tokens[i]):
                _rx, _ry, _rot = take(), take(), take()
                _laf, _sf = take(), take()
                x, y = take(), take()
                if cmd == "a":
                    x += cx
                    y += cy
                for s in np.linspace(0.0, 1.0, 6)[1:]:
                    pts.append((cx + (x - cx) * s, cy + (y - cy) * s))
                cx, cy = x, y
        elif cmd in ("Z", "z"):
            pts.append((start_x, start_y))
            cx, cy = start_x, start_y
        else:
            if i < len(tokens):
                i += 1

    if not pts:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def path_points(d: str, transform: str | None = None, **kwargs: Any) -> np.ndarray:
    pts = sample_path_d(d, **kwargs)
    if pts.size == 0:
        return pts
    tx, ty = parse_transform_translate(transform)
    if tx or ty:
        pts = pts + np.array([tx, ty], dtype=np.float64)
    return pts


# ---------------------------------------------------------------------------
# Primitive fits
# ---------------------------------------------------------------------------


@dataclass
class FitResult:
    kind: str
    rmse: float
    attrs: dict[str, float]
    tag: str
    svg_attrs: dict[str, str]

    @property
    def area(self) -> float:
        a = self.attrs
        if self.kind == "circle":
            return math.pi * a["r"] ** 2
        if self.kind == "ellipse":
            return math.pi * a["rx"] * a["ry"]
        if self.kind in ("rect", "rounded_rect", "rotated_rounded_rect"):
            return abs(a["w"] * a["h"])
        if self.kind == "line":
            return abs(a.get("length", 0.0))
        return 0.0


def _rmse(resid: np.ndarray) -> float:
    if resid.size == 0:
        return float("inf")
    return float(np.sqrt(np.mean(np.asarray(resid, dtype=np.float64) ** 2)))


def fit_circle(pts: np.ndarray) -> FitResult | None:
    if len(pts) < 8:
        return None
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([x, y, np.ones(len(pts))])
    b = -(x**2 + y**2)
    try:
        c, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3:
        return None
    cx, cy = -0.5 * c[0], -0.5 * c[1]
    r2 = cx**2 + cy**2 - c[2]
    if r2 <= 1.0:
        return None
    r = math.sqrt(r2)
    if r < 4.0 or r > 400.0:
        return None
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    rmse = _rmse(dist - r)
    if float(np.std(dist)) / max(r, 1e-6) > 0.15 and rmse > 1.5:
        return None
    return FitResult(
        kind="circle",
        rmse=rmse,
        attrs={"cx": cx, "cy": cy, "r": r},
        tag="circle",
        svg_attrs={"cx": f"{cx:.2f}", "cy": f"{cy:.2f}", "r": f"{r:.2f}"},
    )


def fit_ellipse(pts: np.ndarray) -> FitResult | None:
    if len(pts) < 10:
        return None
    mean = pts.mean(axis=0)
    centered = pts - mean
    try:
        _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if s.size < 2 or s[0] < 1e-6:
        return None
    rot = vt
    local = centered @ rot.T
    rx = float(np.max(np.abs(local[:, 0])))
    ry = float(np.max(np.abs(local[:, 1])))
    if rx < 4.0 or ry < 4.0:
        return None
    if max(rx, ry) / max(min(rx, ry), 1e-6) > 8.0:
        return None
    if abs(rx - ry) / max(rx, ry) < 0.05:
        return None  # let circle win
    nx = local[:, 0] / rx
    ny = local[:, 1] / ry
    rad = np.sqrt(nx**2 + ny**2)
    local_r = np.sqrt(local[:, 0] ** 2 + local[:, 1] ** 2)
    resid = (rad - 1.0) * np.maximum(local_r, 1e-6) / np.maximum(rad, 1e-6)
    rmse = _rmse(resid)
    angle = math.degrees(math.atan2(rot[0, 1], rot[0, 0]))
    cx, cy = float(mean[0]), float(mean[1])
    if abs(angle) < 3.0 or abs(abs(angle) - 180.0) < 3.0:
        return FitResult(
            kind="ellipse",
            rmse=rmse,
            attrs={"cx": cx, "cy": cy, "rx": rx, "ry": ry},
            tag="ellipse",
            svg_attrs={
                "cx": f"{cx:.2f}",
                "cy": f"{cy:.2f}",
                "rx": f"{rx:.2f}",
                "ry": f"{ry:.2f}",
            },
        )
    if abs(abs(angle) - 90.0) < 3.0:
        rx, ry = ry, rx
        return FitResult(
            kind="ellipse",
            rmse=rmse,
            attrs={"cx": cx, "cy": cy, "rx": rx, "ry": ry},
            tag="ellipse",
            svg_attrs={
                "cx": f"{cx:.2f}",
                "cy": f"{cy:.2f}",
                "rx": f"{rx:.2f}",
                "ry": f"{ry:.2f}",
            },
        )
    return FitResult(
        kind="ellipse",
        rmse=rmse,
        attrs={"cx": cx, "cy": cy, "rx": rx, "ry": ry, "angle": angle},
        tag="ellipse",
        svg_attrs={
            "cx": "0.00",
            "cy": "0.00",
            "rx": f"{rx:.2f}",
            "ry": f"{ry:.2f}",
            "transform": f"translate({cx:.2f} {cy:.2f}) rotate({angle:.2f})",
        },
    )


def _rect_boundary_distances(pts: np.ndarray, xmin, ymin, xmax, ymax) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    dx_out = np.maximum(np.maximum(xmin - x, x - xmax), 0.0)
    dy_out = np.maximum(np.maximum(ymin - y, y - ymax), 0.0)
    outside = (dx_out > 0) | (dy_out > 0)
    dist_out = np.hypot(dx_out, dy_out)
    dist_in = np.minimum(
        np.minimum(x - xmin, xmax - x),
        np.minimum(y - ymin, ymax - y),
    )
    return np.where(outside, dist_out, np.maximum(dist_in, 0.0))


def _estimate_corner_radius(pts: np.ndarray, xmin, ymin, xmax, ymax) -> float:
    w, h = xmax - xmin, ymax - ymin
    if w < 6 or h < 6:
        return 0.0
    corners = np.array(
        [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]], dtype=np.float64
    )
    radii = []
    band = min(w, h) * 0.35
    for c in corners:
        d = np.linalg.norm(pts - c, axis=1)
        near = d <= band
        if int(np.sum(near)) < 3:
            continue
        radii.append(float(np.median(d[near])))
    if not radii:
        return 0.0
    rx = float(np.median(radii))
    rx = max(0.0, min(rx, 0.5 * min(w, h)))
    if rx < 1.5:
        return 0.0
    return rx


def fit_aabb_rounded_rect(pts: np.ndarray) -> FitResult | None:
    if len(pts) < 8:
        return None
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    w, h = float(xmax - xmin), float(ymax - ymin)
    if w < 6.0 or h < 6.0:
        return None
    aspect = max(w, h) / max(min(w, h), 1e-6)
    dist = _rect_boundary_distances(pts, xmin, ymin, xmax, ymax)
    rmse = _rmse(dist)
    rx = _estimate_corner_radius(pts, xmin, ymin, xmax, ymax)
    if aspect < 1.15 and rx > 0.4 * min(w, h):
        return None
    # Full-frame / very large fills from vtracer are almost always sharp rects;
    # corner beziers inflate the radius heuristic.
    if w * h > 0.7 * 256 * 256:
        rx = 0.0
    # Require stronger evidence of rounding: many points far from sharp corners
    # already handled; also demand rx not tiny relative to box.
    if rx < 3.0 or rx < 0.08 * min(w, h):
        rx = 0.0
    kind = "rounded_rect" if rx >= 3.0 else "rect"
    attrs: dict[str, float] = {
        "x": float(xmin),
        "y": float(ymin),
        "w": w,
        "h": h,
        "rx": rx,
    }
    svg_attrs = {
        "x": f"{xmin:.2f}",
        "y": f"{ymin:.2f}",
        "width": f"{w:.2f}",
        "height": f"{h:.2f}",
    }
    if rx >= 1.5:
        svg_attrs["rx"] = f"{rx:.2f}"
        svg_attrs["ry"] = f"{rx:.2f}"
    return FitResult(kind=kind, rmse=rmse, attrs=attrs, tag="rect", svg_attrs=svg_attrs)


def fit_rotated_rounded_rect(pts: np.ndarray) -> FitResult | None:
    if len(pts) < 12:
        return None
    mean = pts.mean(axis=0)
    centered = pts - mean
    try:
        _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if s.size < 2:
        return None
    angle = math.degrees(math.atan2(vt[0, 1], vt[0, 0]))
    if abs(angle) < 4.0 or abs(abs(angle) - 90) < 4.0:
        return None
    local = centered @ vt.T
    xmin, ymin = local.min(axis=0)
    xmax, ymax = local.max(axis=0)
    w, h = float(xmax - xmin), float(ymax - ymin)
    if w < 8.0 or h < 8.0:
        return None
    dist = _rect_boundary_distances(local, xmin, ymin, xmax, ymax)
    rmse = _rmse(dist)
    if rmse > 4.0:
        return None
    rx = _estimate_corner_radius(local, xmin, ymin, xmax, ymax)
    local_c = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
    world_c = mean + local_c @ vt
    cx, cy = float(world_c[0]), float(world_c[1])
    svg_attrs = {
        "x": f"{(-w / 2):.2f}",
        "y": f"{(-h / 2):.2f}",
        "width": f"{w:.2f}",
        "height": f"{h:.2f}",
        "transform": f"translate({cx:.2f} {cy:.2f}) rotate({angle:.2f})",
    }
    if rx >= 1.5:
        svg_attrs["rx"] = f"{rx:.2f}"
        svg_attrs["ry"] = f"{rx:.2f}"
    return FitResult(
        kind="rotated_rounded_rect",
        rmse=rmse,
        attrs={"cx": cx, "cy": cy, "w": w, "h": h, "angle": angle, "rx": rx},
        tag="rect",
        svg_attrs=svg_attrs,
    )


def fit_line(pts: np.ndarray) -> FitResult | None:
    if len(pts) < 4:
        return None
    mean = pts.mean(axis=0)
    centered = pts - mean
    try:
        _u, s, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if s.size < 2 or s[0] < 1e-6:
        return None
    thinness = float(s[1] / s[0])
    if thinness > 0.08:
        return None
    direction = vt[0]
    proj = centered @ direction
    t0, t1 = float(proj.min()), float(proj.max())
    length = t1 - t0
    if length < 12.0:
        return None
    p0 = mean + t0 * direction
    p1 = mean + t1 * direction
    d = direction / (np.linalg.norm(direction) + 1e-12)
    resid = np.abs(centered[:, 0] * d[1] - centered[:, 1] * d[0])
    rmse = _rmse(resid)
    return FitResult(
        kind="line",
        rmse=rmse,
        attrs={
            "x1": float(p0[0]),
            "y1": float(p0[1]),
            "x2": float(p1[0]),
            "y2": float(p1[1]),
            "length": length,
        },
        tag="line",
        svg_attrs={
            "x1": f"{p0[0]:.2f}",
            "y1": f"{p0[1]:.2f}",
            "x2": f"{p1[0]:.2f}",
            "y2": f"{p1[1]:.2f}",
        },
    )


def fit_best_primitive(
    pts: np.ndarray,
    *,
    rmse_thresh: float = 2.5,
    min_area: float = 80.0,
    allow_line: bool = True,
) -> FitResult | None:
    if len(pts) < 6:
        return None
    if len(pts) >= 2:
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        keep = np.concatenate([[True], diffs > 1e-6])
        pts = pts[keep]
    if len(pts) < 6:
        return None

    bbox = pts.max(axis=0) - pts.min(axis=0)
    bbox_area = float(bbox[0] * bbox[1])
    if bbox_area < min_area and not (allow_line and max(bbox) > 20):
        return None

    candidates: list[FitResult] = []
    for fn in (fit_circle, fit_ellipse, fit_aabb_rounded_rect, fit_rotated_rounded_rect):
        fr = fn(pts)
        if fr is None:
            continue
        # Circles/ellipses need tighter RMSE than rects, but 1.15 was too strict
        # for stacked vtracer 0.6 shards (val procedural circle-RMSE p50≈1.52;
        # only ~8% passed 1.15). 1.65 still rejects vague blobs; gate is SSIM.
        thr = rmse_thresh
        if fr.kind == "circle":
            thr = min(rmse_thresh, 1.65)
        elif fr.kind == "ellipse":
            thr = min(rmse_thresh, 1.75)
        elif fr.kind in ("rect", "rounded_rect"):
            thr = min(rmse_thresh, 1.6)
        elif fr.kind == "rotated_rounded_rect":
            thr = min(rmse_thresh, 1.8)
        if fr.rmse <= thr:
            candidates.append(fr)
    if allow_line:
        fr = fit_line(pts)
        if fr is not None and fr.rmse <= rmse_thresh * 0.5:
            candidates.append(fr)
    if not candidates:
        return None

    def score(f: FitResult) -> tuple:
        kind_bias = {
            "circle": -0.15,
            "ellipse": -0.1,
            "rounded_rect": 0.0,
            "rect": 0.05,
            "rotated_rounded_rect": 0.05,
            "line": 0.1,
        }.get(f.kind, 0.0)
        return (f.rmse + kind_bias, -f.area)

    candidates.sort(key=score)
    best = candidates[0]
    if best.area < min_area and best.kind != "line":
        return None
    return best


# ---------------------------------------------------------------------------
# SVG rewrite
# ---------------------------------------------------------------------------


def _copy_paint(src: ET.Element, dst: ET.Element) -> None:
    for key in (
        "fill",
        "fill-opacity",
        "opacity",
        "stroke",
        "stroke-width",
        "stroke-opacity",
        "stroke-linecap",
        "stroke-linejoin",
    ):
        val = src.get(key)
        if val is not None:
            dst.set(key, val)
    if _strip_ns(dst.tag) == "line":
        if dst.get("stroke") is None and src.get("fill"):
            dst.set("stroke", src.get("fill", "#000"))
            dst.set("fill", "none")
            if dst.get("stroke-width") is None:
                dst.set("stroke-width", "2")


def _emit_primitive(fit: FitResult, src: ET.Element) -> ET.Element:
    el = ET.Element(fit.tag)
    for k, v in fit.svg_attrs.items():
        el.set(k, v)
    _copy_paint(src, el)
    return el


def _canvas_size(root: ET.Element) -> tuple[float, float]:
    w = root.get("width")
    h = root.get("height")
    try:
        wf = float(re.sub(r"[^0-9.+-eE]", "", w or "256") or 256)
        hf = float(re.sub(r"[^0-9.+-eE]", "", h or "256") or 256)
        return wf, hf
    except ValueError:
        return 256.0, 256.0


def _serialize(root: ET.Element) -> str:
    out = ET.tostring(root, encoding="unicode")
    if not out.lstrip().startswith("<?xml"):
        out = '<?xml version="1.0" encoding="UTF-8"?>\n' + out
    return out


@dataclass
class SnapStats:
    n_paths: int = 0
    n_snapped: int = 0
    candidates: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)


def _nms_overlaps(
    scored: list[tuple[float, FitResult, ET.Element]],
) -> list[tuple[float, FitResult, ET.Element]]:
    """Keep best (lowest RMSE) circle/ellipse per spatial cluster; keep rects/lines."""
    # Prefer better fits first for suppression
    order = sorted(
        enumerate(scored),
        key=lambda it: (
            0 if it[1][1].kind in ("rect", "rounded_rect", "rotated_rounded_rect") else 1,
            it[1][1].rmse,
            -it[1][0],
        ),
    )
    kept: list[tuple[float, FitResult, ET.Element] | None] = [None] * len(scored)
    centers: list[tuple[tuple[float, float], float]] = []
    for idx, (area, fit, el) in order:
        if fit.kind in ("circle", "ellipse"):
            cx = float(fit.attrs.get("cx", 0.0))
            cy = float(fit.attrs.get("cy", 0.0))
            r = float(
                fit.attrs.get("r")
                or max(fit.attrs.get("rx", 0.0), fit.attrs.get("ry", 0.0))
            )
            suppressed = False
            for (kc, kr) in centers:
                dist = ((cx - kc[0]) ** 2 + (cy - kc[1]) ** 2) ** 0.5
                if dist < 10.0 + 0.3 * (r + kr):
                    suppressed = True
                    break
            if suppressed:
                continue
            centers.append(((cx, cy), r))
        kept[idx] = (area, fit, el)
    return [k for k in kept if k is not None]



def _is_canvas_fill(fit: FitResult, cw: float, ch: float) -> bool:
    """Full-frame vtracer backdrop. Counting it as a snap is a noop win."""
    if fit.kind not in ("rect", "rounded_rect"):
        return False
    x = float(fit.attrs.get("x", 0.0))
    y = float(fit.attrs.get("y", 0.0))
    w = float(fit.attrs.get("w", 0.0))
    h = float(fit.attrs.get("h", 0.0))
    canvas = max(cw * ch, 1.0)
    if w * h < 0.70 * canvas:
        return False
    near_origin = x <= 0.08 * cw and y <= 0.08 * ch
    covers = w >= 0.85 * cw and h >= 0.85 * ch
    return near_origin or covers


def _collect_candidates(
    root: ET.Element,
    *,
    rmse_thresh: float,
    min_area: float,
    max_snaps: int,
) -> tuple[list[tuple[float, FitResult, ET.Element]], SnapStats]:
    paths = [el for el in root.iter() if _strip_ns(el.tag) == "path"]
    stats = SnapStats(n_paths=len(paths))
    scored: list[tuple[float, FitResult, ET.Element]] = []
    cw, ch = _canvas_size(root)
    for el in paths:
        pts = path_points(el.get("d") or "", el.get("transform"))
        fit = fit_best_primitive(pts, rmse_thresh=rmse_thresh, min_area=min_area)
        if fit is None:
            continue
        if fit.kind == "circle" and fit.area > 0.85 * cw * ch and fit.rmse > 1.0:
            continue
        if _is_canvas_fill(fit, cw, ch):
            continue
        stats.candidates += 1
        scored.append((fit.area, fit, el))
    scored = _nms_overlaps(scored)
    # Prefer clean circles/ellipses (enable suppress_near_primitives) over large
    # vague rects that fail the SSIM gate and zero out the whole prefix search.
    def _cand_key(t: tuple[float, FitResult, ET.Element]) -> tuple:
        _area, fit, _el = t
        kind_rank = 0 if fit.kind in ("circle", "ellipse") else (
            1 if fit.kind in ("rect", "rounded_rect", "rotated_rounded_rect") else 2
        )
        return (kind_rank, fit.rmse, -_area)

    scored.sort(key=_cand_key)
    return scored[:max_snaps], stats


def _apply_subset(
    svg_text: str,
    keep_ids: set[int],
    *,
    rmse_thresh: float,
    min_area: float,
    max_snaps: int,
) -> tuple[str, SnapStats]:
    """Re-fit and apply only candidates whose index-in-sorted-list is in keep_ids."""
    root = parse_svg_root(svg_text)
    parent_map = {c: p for p in root.iter() for c in p}
    scored, stats = _collect_candidates(
        root, rmse_thresh=rmse_thresh, min_area=min_area, max_snaps=max_snaps
    )
    applied = 0
    for i, (_area, fit, el) in enumerate(scored):
        if i not in keep_ids:
            continue
        parent = parent_map.get(el)
        if parent is None:
            continue
        children = list(parent)
        try:
            pos = children.index(el)
        except ValueError:
            continue
        new_el = _emit_primitive(fit, el)
        parent.remove(el)
        parent.insert(pos, new_el)
        applied += 1
        stats.by_kind[fit.kind] = stats.by_kind.get(fit.kind, 0) + 1
    stats.n_snapped = applied
    return _serialize(root), stats


def snap_svg(
    svg_text: str,
    *,
    rmse_thresh: float = 2.5,
    min_area: float = 100.0,
    max_snaps: int = 40,
) -> tuple[str, SnapStats]:
    """Replace well-fitting paths with primitives (no raster gate)."""
    try:
        root = parse_svg_root(svg_text)
    except ET.ParseError:
        return svg_text, SnapStats()
    parent_map = {c: p for p in root.iter() for c in p}
    scored, stats = _collect_candidates(
        root, rmse_thresh=rmse_thresh, min_area=min_area, max_snaps=max_snaps
    )
    applied = 0
    for _area, fit, el in scored:
        parent = parent_map.get(el)
        if parent is None:
            continue
        children = list(parent)
        try:
            pos = children.index(el)
        except ValueError:
            continue
        new_el = _emit_primitive(fit, el)
        parent.remove(el)
        parent.insert(pos, new_el)
        applied += 1
        stats.by_kind[fit.kind] = stats.by_kind.get(fit.kind, 0) + 1
    stats.n_snapped = applied
    return _serialize(root), stats



def suppress_near_primitives(
    svg_text: str,
    *,
    radial_tol: float = 5.0,
    min_frac_on_ring: float = 0.55,
) -> tuple[str, int]:
    """Drop leftover paths that hug a snapped circle/ellipse (stacked shards)."""
    try:
        root = parse_svg_root(svg_text)
    except ET.ParseError:
        return svg_text, 0

    prims = []
    for el in root.iter():
        tag = _strip_ns(el.tag)
        if tag == "circle":
            prims.append(
                (
                    "circle",
                    float(el.get("cx", 0)),
                    float(el.get("cy", 0)),
                    float(el.get("r", 0)),
                    None,
                )
            )
        elif tag == "ellipse" and "transform" not in el.attrib:
            prims.append(
                (
                    "ellipse",
                    float(el.get("cx", 0)),
                    float(el.get("cy", 0)),
                    float(el.get("rx", 0)),
                    float(el.get("ry", 0)),
                )
            )
    if not prims:
        return svg_text, 0

    parent_map = {c: p for p in root.iter() for c in p}
    dropped = 0
    for el in list(root.iter()):
        if _strip_ns(el.tag) != "path":
            continue
        pts = path_points(el.get("d") or "", el.get("transform"), cubic_samples=3)
        if len(pts) < 6:
            continue
        for kind, cx, cy, a, b in prims:
            if kind == "circle":
                r = a
                if r < 4:
                    continue
                dist = np.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2)
                on = np.abs(dist - r) <= radial_tol
                # also treat interior fill shards whose bbox is inside circle
                bbox = pts.max(0) - pts.min(0)
                center_dist = math.hypot(float(pts[:, 0].mean()) - cx, float(pts[:, 1].mean()) - cy)
                interior = center_dist < r * 0.85 and max(bbox) < 2.2 * r
                if float(np.mean(on)) >= min_frac_on_ring or (interior and float(np.mean(on)) > 0.35):
                    parent = parent_map.get(el)
                    if parent is not None and el in list(parent):
                        parent.remove(el)
                        dropped += 1
                    break
            else:
                rx, ry = a, b if b is not None else a
                if rx < 4 or ry < 4:
                    continue
                nx = (pts[:, 0] - cx) / rx
                ny = (pts[:, 1] - cy) / ry
                rad = np.sqrt(nx**2 + ny**2)
                on = np.abs(rad - 1.0) <= (radial_tol / max(rx, ry))
                if float(np.mean(on)) >= min_frac_on_ring:
                    parent = parent_map.get(el)
                    if parent is not None and el in list(parent):
                        parent.remove(el)
                        dropped += 1
                    break
    return _serialize(root), dropped


def snap_svg_gated(
    svg_text: str,
    gt_img: Any,
    rasterize_text: Callable[[str], Any],
    *,
    rmse_thresh: float = 2.5,
    min_area: float = 100.0,
    max_snaps: int = 40,
    fidelity_eps: float = 0.01,
) -> tuple[str, SnapStats, dict[str, Any]]:
    """Snap primitives; keep a largest-first prefix that does not drop fidelity > eps.

    Gates on SSIM not dropping (fidelity_eps slack). fidelity_score still recorded in meta.
    """
    from score.compare import fidelity_score, gap_heuristic, multi_scale_mse_ssim

    def _fid(img) -> tuple[float, float]:
        m = multi_scale_mse_ssim(img, gt_img)
        m["gap"] = gap_heuristic(img)
        m["lpips"] = None
        return float(fidelity_score(m)), float(m["ssim_mean"])

    base_img = rasterize_text(svg_text)
    base_fid, base_ssim = _fid(base_img)

    try:
        root0 = parse_svg_root(svg_text)
    except ET.ParseError:
        return svg_text, SnapStats(), {
            "base_fidelity": base_fid,
            "base_ssim": base_ssim,
            "final_fidelity": base_fid,
            "final_ssim": base_ssim,
        }

    scored, _stats0 = _collect_candidates(
        root0, rmse_thresh=rmse_thresh, min_area=min_area, max_snaps=max_snaps
    )
    n = len(scored)
    if n == 0:
        return svg_text, SnapStats(n_paths=_stats0.n_paths), {
            "base_fidelity": base_fid,
            "base_ssim": base_ssim,
            "final_fidelity": base_fid,
            "final_ssim": base_ssim,
        }

    def try_k(k: int) -> tuple[str, SnapStats, float, float]:
        text, st = _apply_subset(
            svg_text,
            set(range(k)),
            rmse_thresh=rmse_thresh,
            min_area=min_area,
            max_snaps=max_snaps,
        )
        # Suppress stacked shards near accepted circles/ellipses
        text2, ndrop = suppress_near_primitives(text)
        if ndrop:
            # recount snapped unchanged; note drops in stats via by_kind hook
            st.by_kind["suppressed_paths"] = st.by_kind.get("suppressed_paths", 0) + ndrop
        img = rasterize_text(text2)
        fid, ssim = _fid(img)
        return text2, st, fid, ssim

    # Accept a prefix only if SSIM does not drop (beyond fidelity_eps slack).
    # fidelity_score alone previously rejected SSIM-neutral circle+suppress wins
    # and largest-first area order made the binary search latch onto bad rects.
    def _ok(ssim: float, fid: float) -> bool:
        return ssim + 1e-12 >= base_ssim - fidelity_eps

    text_n, st_n, fid_n, ssim_n = try_k(n)
    if _ok(ssim_n, fid_n):
        return text_n, st_n, {
            "base_fidelity": base_fid,
            "base_ssim": base_ssim,
            "final_fidelity": fid_n,
            "final_ssim": ssim_n,
            "fidelity_eps": fidelity_eps,
            "gate": "ssim_no_drop",
            "prefix_k": n,
        }

    lo, hi = 0, n - 1
    best_text = svg_text
    best_st = SnapStats(n_paths=st_n.n_paths)
    best_fid, best_ssim, best_k = base_fid, base_ssim, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        text_m, st_m, fid_m, ssim_m = try_k(mid)
        if _ok(ssim_m, fid_m):
            best_text, best_st, best_fid, best_ssim, best_k = text_m, st_m, fid_m, ssim_m, mid
            lo = mid + 1
        else:
            hi = mid - 1

    return best_text, best_st, {
        "base_fidelity": base_fid,
        "base_ssim": base_ssim,
        "final_fidelity": best_fid,
        "final_ssim": best_ssim,
        "fidelity_eps": fidelity_eps,
        "gate": "ssim_no_drop",
        "prefix_k": best_k,
    }


def rasterize_svg_text(svg_text: str, size: int = 256):
    """Helper: write temp SVG and rasterize via degrade.rasterize."""
    from degrade.rasterize import rasterize_svg

    with tempfile.NamedTemporaryFile(suffix=".svg", mode="w", encoding="utf-8", delete=False) as f:
        f.write(svg_text)
        path = Path(f.name)
    try:
        return rasterize_svg(path, size=size)
    finally:
        path.unlink(missing_ok=True)



# ---------------------------------------------------------------------------
# Shard-union candidates (near-color + spatial adjacency)
# Stacked vtracer 0.6 paints GT circles as many tiny paths with almost-unique
# fills; exact-color union fails. Cluster by small Lab ΔE + bbox adjacency,
# fit primitives to the union outline, SSIM-gate replacements.
# ---------------------------------------------------------------------------


def _parse_svg_color(fill: str | None) -> np.ndarray | None:
    """Parse #RGB / #RRGGBB / rgb() to float RGB in [0,1]. None if unusable."""
    if not fill:
        return None
    s = fill.strip().lower()
    if s in ("none", "transparent"):
        return None
    if s.startswith("url("):
        return None
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) >= 6:
            try:
                r = int(h[0:2], 16) / 255.0
                g = int(h[2:4], 16) / 255.0
                b = int(h[4:6], 16) / 255.0
                return np.array([r, g, b], dtype=np.float64)
            except ValueError:
                return None
    m = re.match(r"rgb\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\)", s)
    if m:
        vals = [float(m.group(i)) for i in range(1, 4)]
        if max(vals) > 1.0:
            vals = [v / 255.0 for v in vals]
        return np.array(vals, dtype=np.float64)
    return None


def _rgb_to_lab(rgb01: np.ndarray) -> np.ndarray:
    from skimage.color import rgb2lab

    return rgb2lab(rgb01.reshape(1, 1, 3)).reshape(3)


def _delta_e(lab_a: np.ndarray, lab_b: np.ndarray) -> float:
    """CIE76 ΔE (fast). Good enough for near-color shard clustering."""
    return float(np.linalg.norm(lab_a - lab_b))


def _bbox_of_pts(pts: np.ndarray) -> tuple[float, float, float, float]:
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    return float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1])


def _bboxes_adjacent(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    *,
    pad: float = 6.0,
) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 + pad < bx0 or bx1 + pad < ax0 or ay1 + pad < by0 or by1 + pad < ay0)


def _median_fill_attrs(els: list[ET.Element]) -> dict[str, str]:
    """Median RGB fill + median opacities from cluster members."""
    rgbs = []
    opacities = []
    fill_opacities = []
    for el in els:
        rgb = _parse_svg_color(el.get("fill"))
        if rgb is not None:
            rgbs.append(rgb)
        try:
            opacities.append(float(el.get("opacity") or "1"))
        except ValueError:
            opacities.append(1.0)
        try:
            fill_opacities.append(float(el.get("fill-opacity") or "1"))
        except ValueError:
            fill_opacities.append(1.0)
    out: dict[str, str] = {}
    if rgbs:
        med = np.median(np.stack(rgbs, axis=0), axis=0)
        out["fill"] = "#{:02x}{:02x}{:02x}".format(
            int(round(float(med[0]) * 255)),
            int(round(float(med[1]) * 255)),
            int(round(float(med[2]) * 255)),
        )
    else:
        # fall back to first element's fill
        out["fill"] = els[0].get("fill") or "#000000"
    if opacities:
        out["opacity"] = f"{float(np.median(opacities)):.3f}"
    if fill_opacities:
        out["fill-opacity"] = f"{float(np.median(fill_opacities)):.3f}"
    return out


def _union_outline_points(pts_list: list[np.ndarray], *, max_pts: int = 400) -> np.ndarray:
    """Convex-hull outline of stacked shard point clouds (proxy for outer contour)."""
    from scipy.spatial import ConvexHull

    all_pts = np.vstack(pts_list)
    if len(all_pts) < 8:
        return all_pts
    # Dedup near-duplicates
    scale = 2.0
    keys = np.round(all_pts * scale).astype(np.int32)
    _, uniq_idx = np.unique(keys, axis=0, return_index=True)
    all_pts = all_pts[np.sort(uniq_idx)]
    if len(all_pts) < 8:
        return all_pts
    try:
        hull = ConvexHull(all_pts)
        outline = all_pts[hull.vertices]
    except Exception:
        outline = all_pts
    if len(outline) > max_pts:
        idx = np.linspace(0, len(outline) - 1, max_pts).astype(int)
        outline = outline[idx]
    return outline


@dataclass
class ShardUnionCandidate:
    """One near-color+adjacent cluster proposed as a single primitive."""

    indices: list[int]
    fit: FitResult
    fill_attrs: dict[str, str]
    n_paths: int
    mean_delta_e: float


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            self.p[ra] = rb
        elif self.r[ra] > self.r[rb]:
            self.p[rb] = ra
        else:
            self.p[rb] = ra
            self.r[ra] += 1


def collect_shard_union_candidates(
    svg_text: str,
    *,
    delta_e_max: float = 10.0,
    bbox_pad: float = 4.0,
    centroid_max: float = 22.0,
    min_cluster_paths: int = 4,
    max_cluster_paths: int = 40,
    min_area: float = 400.0,
    rmse_thresh: float = 3.5,
    max_candidates: int = 20,
    circle_rmse: float = 2.8,
    ellipse_rmse: float = 3.0,
    rect_rmse: float = 2.5,
) -> tuple[list[ShardUnionCandidate], dict[str, Any]]:
    """Cluster near-color + adjacent paths; fit circle/ellipse/rect to union outline.

    Exact-color union fails on stacked 0.6 (≈1 fill/path). Use Lab ΔE + bbox
    adjacency + centroid distance cap so transitive mega-clusters do not form.
    """
    try:
        root = parse_svg_root(svg_text)
    except ET.ParseError:
        return [], {"error": "parse_failed"}

    paths = [el for el in root.iter() if _strip_ns(el.tag) == "path"]
    meta: dict[str, Any] = {"n_paths": len(paths)}
    if len(paths) < min_cluster_paths:
        return [], meta

    labs: list[np.ndarray | None] = []
    bboxes: list[tuple[float, float, float, float] | None] = []
    pts_list: list[np.ndarray | None] = []
    cents: list[np.ndarray | None] = []
    for el in paths:
        rgb = _parse_svg_color(el.get("fill"))
        pts = path_points(el.get("d") or "", el.get("transform"), cubic_samples=3)
        if rgb is None or len(pts) < 4:
            labs.append(None)
            bboxes.append(None)
            pts_list.append(None)
            cents.append(None)
            continue
        labs.append(_rgb_to_lab(rgb))
        bboxes.append(_bbox_of_pts(pts))
        pts_list.append(pts)
        cents.append(pts.mean(axis=0))

    uf = _UF(len(paths))
    n_links = 0
    for i in range(len(paths)):
        if labs[i] is None:
            continue
        for j in range(i + 1, len(paths)):
            if labs[j] is None:
                continue
            if _delta_e(labs[i], labs[j]) > delta_e_max:
                continue
            if not _bboxes_adjacent(bboxes[i], bboxes[j], pad=bbox_pad):
                continue
            if float(np.linalg.norm(cents[i] - cents[j])) > centroid_max:
                continue
            uf.union(i, j)
            n_links += 1

    clusters: dict[int, list[int]] = {}
    for i in range(len(paths)):
        if labs[i] is None:
            continue
        root_i = uf.find(i)
        clusters.setdefault(root_i, []).append(i)
    meta["n_color_adj_links"] = n_links
    meta["n_clusters_raw"] = len(clusters)
    meta["params"] = {
        "delta_e_max": delta_e_max,
        "bbox_pad": bbox_pad,
        "centroid_max": centroid_max,
        "min_cluster_paths": min_cluster_paths,
        "max_cluster_paths": max_cluster_paths,
    }

    cw, ch = _canvas_size(root)
    cands: list[ShardUnionCandidate] = []
    n_skipped_huge = 0
    for idxs in clusters.values():
        if len(idxs) < min_cluster_paths:
            continue
        if len(idxs) > max_cluster_paths:
            n_skipped_huge += 1
            continue
        cluster_pts = [pts_list[i] for i in idxs if pts_list[i] is not None]
        if len(cluster_pts) < min_cluster_paths:
            continue
        outline = _union_outline_points(cluster_pts)
        if len(outline) < 8:
            continue

        fit: FitResult | None = None
        best_score = float("inf")
        for fn, thr in (
            (fit_circle, circle_rmse),
            (fit_ellipse, ellipse_rmse),
            (fit_aabb_rounded_rect, rect_rmse),
        ):
            fr = fn(outline)
            if fr is None:
                continue
            if fr.rmse > thr:
                continue
            if fr.area < min_area:
                continue
            if _is_canvas_fill(fr, cw, ch):
                continue
            if fr.kind == "circle" and fr.area > 0.90 * cw * ch:
                continue
            # Fit radius should be consistent with cluster spatial extent
            bb = _bbox_of_pts(np.vstack(cluster_pts))
            extent = max(bb[2] - bb[0], bb[3] - bb[1])
            if fr.kind == "circle":
                r = float(fr.attrs["r"])
                if r > 1.35 * extent or r < 0.25 * extent:
                    continue
            score = fr.rmse + (
                -0.2 if fr.kind == "circle" else (-0.1 if fr.kind == "ellipse" else 0.0)
            )
            if score < best_score:
                best_score = score
                fit = fr
        if fit is None or fit.rmse > rmse_thresh:
            continue

        els = [paths[i] for i in idxs]
        fill_attrs = _median_fill_attrs(els)
        lab_arr = [labs[i] for i in idxs if labs[i] is not None]
        des = []
        for a in range(len(lab_arr)):
            for b in range(a + 1, min(a + 8, len(lab_arr))):
                des.append(_delta_e(lab_arr[a], lab_arr[b]))
        mean_de = float(np.mean(des)) if des else 0.0
        cands.append(
            ShardUnionCandidate(
                indices=list(idxs),
                fit=fit,
                fill_attrs=fill_attrs,
                n_paths=len(idxs),
                mean_delta_e=mean_de,
            )
        )

    meta["n_skipped_huge_clusters"] = n_skipped_huge
    cands.sort(
        key=lambda c: (
            0 if c.fit.kind == "circle" else (1 if c.fit.kind == "ellipse" else 2),
            c.fit.rmse,
            -c.n_paths,
            -c.fit.area,
        )
    )
    kept: list[ShardUnionCandidate] = []
    centers: list[tuple[tuple[float, float], float]] = []
    for c in cands:
        if c.fit.kind in ("circle", "ellipse"):
            cx = float(c.fit.attrs.get("cx", 0.0))
            cy = float(c.fit.attrs.get("cy", 0.0))
            r = float(
                c.fit.attrs.get("r")
                or max(c.fit.attrs.get("rx", 0.0), c.fit.attrs.get("ry", 0.0))
            )
            suppressed = False
            for (kc, kr) in centers:
                dist = math.hypot(cx - kc[0], cy - kc[1])
                if dist < 8.0 + 0.35 * (r + kr):
                    suppressed = True
                    break
            if suppressed:
                continue
            centers.append(((cx, cy), r))
        kept.append(c)
        if len(kept) >= max_candidates:
            break

    meta["n_candidates"] = len(kept)
    meta["candidate_kinds"] = {}
    for c in kept:
        meta["candidate_kinds"][c.fit.kind] = meta["candidate_kinds"].get(c.fit.kind, 0) + 1
    return kept, meta


def apply_shard_unions_gated(
    svg_text: str,
    gt_img: Any,
    *,
    ssim_slack: float = 1e-4,
    delta_e_max: float = 10.0,
    bbox_pad: float = 4.0,
    centroid_max: float = 22.0,
    min_cluster_paths: int = 4,
    min_area: float = 400.0,
    max_unions: int = 12,
    raster_size: int = 256,
) -> tuple[str, dict[str, Any]]:
    """Greedily apply shard-union primitives; keep only if SSIM does not drop."""
    from score.compare import multi_scale_mse_ssim

    def _ssim(text: str) -> float:
        img = rasterize_svg_text(text, size=raster_size)
        return float(multi_scale_mse_ssim(img, gt_img)["ssim_mean"])

    base_ssim = _ssim(svg_text)
    cands, collect_meta = collect_shard_union_candidates(
        svg_text,
        delta_e_max=delta_e_max,
        bbox_pad=bbox_pad,
        centroid_max=centroid_max,
        min_cluster_paths=min_cluster_paths,
        min_area=min_area,
        max_candidates=max_unions * 2,
    )

    current = svg_text
    accepted: list[dict[str, Any]] = []
    rejected = 0
    used_ds: set[str] = set()

    for cand in cands:
        if len(accepted) >= max_unions:
            break
        # Re-parse current; find surviving paths matching candidate by original d
        try:
            root0 = parse_svg_root(svg_text)
            paths0 = [el for el in root0.iter() if _strip_ns(el.tag) == "path"]
        except ET.ParseError:
            break
        target_ds = []
        for i in cand.indices:
            if i >= len(paths0):
                continue
            d = paths0[i].get("d") or ""
            if d and d not in used_ds:
                target_ds.append(d)
        if len(target_ds) < max(2, min_cluster_paths // 2):
            continue

        try:
            root = parse_svg_root(current)
        except ET.ParseError:
            break
        parent_map = {c: p for p in root.iter() for c in p}
        survivors = []
        for el in list(root.iter()):
            if _strip_ns(el.tag) != "path":
                continue
            if (el.get("d") or "") in target_ds:
                survivors.append(el)
        if len(survivors) < 2:
            continue

        # Remove survivors; insert primitive at first survivor's position
        first = survivors[0]
        parent = parent_map.get(first)
        if parent is None:
            continue
        try:
            pos = list(parent).index(first)
        except ValueError:
            continue
        for el in survivors:
            p = parent_map.get(el)
            if p is not None and el in list(p):
                p.remove(el)

        prim = ET.Element(cand.fit.tag)
        for k, v in cand.fit.svg_attrs.items():
            prim.set(k, v)
        for k, v in cand.fill_attrs.items():
            prim.set(k, v)
        # Ensure no stroke leftovers
        if prim.get("stroke") is None:
            pass
        parent.insert(pos, prim)
        trial = _serialize(root)

        # Drop leftover shards hugging the new circle/ellipse
        if cand.fit.kind in ("circle", "ellipse"):
            trial2, ndrop = suppress_near_primitives(trial)
        else:
            trial2, ndrop = trial, 0

        ssim = _ssim(trial2)
        if ssim + 1e-12 >= base_ssim - ssim_slack:
            current = trial2
            for d in target_ds:
                used_ds.add(d)
            accepted.append(
                {
                    "kind": cand.fit.kind,
                    "rmse": cand.fit.rmse,
                    "n_paths_replaced": len(survivors),
                    "n_suppressed_after": int(ndrop),
                    "area": cand.fit.area,
                    "mean_delta_e": cand.mean_delta_e,
                    "ssim_after": ssim,
                    "attrs": {k: float(v) if isinstance(v, (int, float)) else v for k, v in cand.fit.attrs.items()},
                }
            )
        else:
            rejected += 1

    final_ssim = _ssim(current)
    stats = {
        "base_ssim": base_ssim,
        "final_ssim": final_ssim,
        "delta_ssim": final_ssim - base_ssim,
        "n_candidates": collect_meta.get("n_candidates", 0),
        "n_accepted": len(accepted),
        "n_rejected_ssim": rejected,
        "n_noop": int(collect_meta.get("n_candidates", 0) == 0 or (len(accepted) == 0 and rejected == 0)),
        "accepted": accepted,
        "collect": collect_meta,
        "by_kind": {},
    }
    for a in accepted:
        stats["by_kind"][a["kind"]] = stats["by_kind"].get(a["kind"], 0) + 1
    return current, stats
