"""MDL-gated Whole-Shape primitive fitter (rounded rects, regular polygons, stars).

Post-pass on a finished SVG that replaces simple closed `<path>` outlines with
exact SVG primitives when the geometric fit is within strict tolerance AND
strictly reduces parameter count:
  - Axis-aligned or rotated sharp/rounded rectangles (`<rect x y width height [rx] [transform]>`)
  - Regular polygons (`k = 3..12`) and regular stars (`k = 4..12`) as `<polygon>`

Circles, ellipses, lines and arcs are already fitted by Inkvec; this fills the
remaining "Whole Shapes" gap without touching paths with holes or multi-subpath
geometry.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

_NUM_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_TOK_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def _sample_closed_subpaths(d: str, max_subpaths: int = 2, seg_samples: int = 8) -> list[np.ndarray] | None:
    """Sample 1..max_subpaths closed subpaths in `d` into (N, 2) arrays; None if open or >max_subpaths."""
    toks = _TOK_RE.findall(d or "")
    if not toks:
        return None
    m_count = sum(1 for t in toks if t in ("M", "m"))
    if m_count < 1 or m_count > max_subpaths:
        return None
    z_count = sum(1 for t in toks if t in ("Z", "z"))
    if z_count < m_count:
        return None

    subpaths: list[list[tuple[float, float]]] = []
    pts: list[tuple[float, float]] = []
    i = 0
    cx = cy = 0.0
    sx = sy = 0.0
    prev_ctrl: tuple[float, float] | None = None
    prev_cmd = ""
    cmd = "M"

    def take() -> float:
        nonlocal i
        v = float(toks[i])
        i += 1
        return v

    def take_flag() -> int:
        """SVG spec allows arc flags (0/1) to be concatenated with each other or the next number."""
        nonlocal i
        tok = toks[i]
        if tok in ("0", "1"):
            i += 1
            return int(tok)
        if tok and tok[0] in ("0", "1"):
            toks[i] = tok[1:]
            return int(tok[0])
        raise ValueError(f"invalid arc flag: {tok!r}")

    def is_cmd(t: str) -> bool:
        return len(t) == 1 and t.isalpha()

    while i < len(toks):
        if is_cmd(toks[i]):
            cmd = toks[i]
            i += 1
            if cmd in ("Z", "z"):
                if pts and (abs(cx - sx) > 1e-6 or abs(cy - sy) > 1e-6):
                    for k in range(1, 5):
                        t = k / 4.0
                        pts.append((cx + (sx - cx) * t, cy + (sy - cy) * t))
                if pts:
                    subpaths.append(pts)
                    pts = []
                cx, cy = sx, sy
                prev_ctrl = None
                prev_cmd = cmd
                continue

        if cmd in ("M", "m"):
            if i + 1 >= len(toks):
                break
            if pts:
                return None  # previous subpath was not closed with Z
            x, y = take(), take()
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = x, y
            sx, sy = x, y
            pts.append((x, y))
            prev_ctrl = None
            prev_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            if i + 1 >= len(toks):
                break
            x, y = take(), take()
            if cmd == "l":
                x += cx
                y += cy
            for k in range(1, 5):
                t = k / 4.0
                pts.append((cx + (x - cx) * t, cy + (y - cy) * t))
            cx, cy = x, y
            prev_ctrl = None
            prev_cmd = cmd
        elif cmd in ("H", "h"):
            x = take() + (cx if cmd == "h" else 0.0)
            for k in range(1, 5):
                pts.append((cx + (x - cx) * (k / 4.0), cy))
            cx = x
            prev_ctrl = None
            prev_cmd = cmd
        elif cmd in ("V", "v"):
            y = take() + (cy if cmd == "v" else 0.0)
            for k in range(1, 5):
                pts.append((cx, cy + (y - cy) * (k / 4.0)))
            cy = y
            prev_ctrl = None
            prev_cmd = cmd
        elif cmd in ("C", "c"):
            if i + 5 >= len(toks):
                break
            x1, y1, x2, y2, x, y = take(), take(), take(), take(), take(), take()
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; x += cx; y += cy
            for k in range(1, seg_samples + 1):
                t = k / seg_samples
                mt = 1.0 - t
                px = mt**3 * cx + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x
                py = mt**3 * cy + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y
                pts.append((px, py))
            prev_ctrl = (x2, y2)
            cx, cy = x, y
            prev_cmd = cmd
        elif cmd in ("S", "s"):
            if i + 3 >= len(toks):
                break
            x2, y2, x, y = take(), take(), take(), take()
            if cmd == "s":
                x2 += cx; y2 += cy; x += cx; y += cy
            if prev_cmd in ("C", "c", "S", "s") and prev_ctrl is not None:
                x1, y1 = 2 * cx - prev_ctrl[0], 2 * cy - prev_ctrl[1]
            else:
                x1, y1 = cx, cy
            for k in range(1, seg_samples + 1):
                t = k / seg_samples
                mt = 1.0 - t
                px = mt**3 * cx + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x
                py = mt**3 * cy + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y
                pts.append((px, py))
            prev_ctrl = (x2, y2)
            cx, cy = x, y
            prev_cmd = cmd
        elif cmd in ("Q", "q"):
            if i + 3 >= len(toks):
                break
            x1, y1, x, y = take(), take(), take(), take()
            if cmd == "q":
                x1 += cx; y1 += cy; x += cx; y += cy
            for k in range(1, seg_samples + 1):
                t = k / seg_samples
                mt = 1.0 - t
                pts.append((mt**2 * cx + 2 * mt * t * x1 + t**2 * x, mt**2 * cy + 2 * mt * t * y1 + t**2 * y))
            prev_ctrl = (x1, y1)
            cx, cy = x, y
            prev_cmd = cmd
        elif cmd in ("T", "t"):
            if i + 1 >= len(toks):
                break
            x, y = take(), take()
            if cmd == "t":
                x += cx; y += cy
            if prev_cmd in ("Q", "q", "T", "t") and prev_ctrl is not None:
                x1, y1 = 2 * cx - prev_ctrl[0], 2 * cy - prev_ctrl[1]
            else:
                x1, y1 = cx, cy
            for k in range(1, seg_samples + 1):
                t = k / seg_samples
                mt = 1.0 - t
                pts.append((mt**2 * cx + 2 * mt * t * x1 + t**2 * x, mt**2 * cy + 2 * mt * t * y1 + t**2 * y))
            prev_ctrl = (x1, y1)
            cx, cy = x, y
            prev_cmd = cmd
        elif cmd in ("A", "a"):
            try:
                rx, ry, rot = take(), take(), take()
                laf, sf = take_flag(), take_flag()
                x, y = take(), take()
            except (IndexError, ValueError):
                return None
            if cmd == "a":
                x += cx; y += cy
            arc_pts = _sample_arc(cx, cy, rx, ry, rot, laf, sf, x, y, seg_samples)
            pts.extend(arc_pts)
            cx, cy = x, y
            prev_ctrl = None
            prev_cmd = cmd
        else:
            return None

    if pts or len(subpaths) != m_count:
        return None
    out: list[np.ndarray] = []
    for sp in subpaths:
        if len(sp) < 12:
            return None
        arr = np.asarray(sp, dtype=np.float64)
        keep = np.ones(len(arr), bool)
        keep[1:] = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1])) > 1e-6
        arr = arr[keep]
        if len(arr) < 12:
            return None
        out.append(arr)
    return out


def _sample_single_closed_path(d: str, seg_samples: int = 8) -> np.ndarray | None:
    """Sample a single closed subpath `d` into (N, 2) points; None if multi-subpath or open."""
    sps = _sample_closed_subpaths(d, max_subpaths=1, seg_samples=seg_samples)
    return sps[0] if sps else None


def _sample_arc(x0, y0, rx, ry, phi_deg, large_arc, sweep, x1, y1, n=8) -> list[tuple[float, float]]:
    """SVG endpoint-to-center elliptical arc sampling."""
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-6 or ry < 1e-6 or (abs(x0 - x1) < 1e-6 and abs(y0 - y1) < 1e-6):
        return [(x1, y1)]
    phi = math.radians(phi_deg % 360.0)
    cp, sp = math.cos(phi), math.sin(phi)
    dx2, dy2 = (x0 - x1) / 2.0, (y0 - y1) / 2.0
    x1p = cp * dx2 + sp * dy2
    y1p = -sp * dx2 + cp * dy2
    lam = (x1p**2) / (rx**2) + (y1p**2) / (ry**2)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s
    num = max(0.0, rx**2 * ry**2 - rx**2 * y1p**2 - ry**2 * x1p**2)
    den = max(1e-12, rx**2 * y1p**2 + ry**2 * x1p**2)
    coef = math.sqrt(num / den) * (-1.0 if large_arc == sweep else 1.0)
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)
    cx = cp * cxp - sp * cyp + (x0 + x1) / 2.0
    cy = sp * cxp + cp * cyp + (y0 + y1) / 2.0

    def ang(ux, uy, vx, vy):
        dot = ux * vx + uy * vy
        mag = max(1e-12, math.hypot(ux, uy) * math.hypot(vx, vy))
        a = math.acos(max(-1.0, min(1.0, dot / mag)))
        return -a if (ux * vy - uy * vx) < 0 else a

    t1 = ang(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dt = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi
    steps = max(n, int(math.ceil(abs(dt) / (math.pi / 12.0))))
    out = []
    for k in range(1, steps + 1):
        t = t1 + dt * (k / steps)
        ex, ey = rx * math.cos(t), ry * math.sin(t)
        out.append((cp * ex - sp * ey + cx, sp * ex + cp * ey + cy))
    return out


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _poly_area(pts: np.ndarray) -> float:
    return abs(_signed_area(pts))


def _fit_circle(pts: np.ndarray) -> dict[str, float] | None:
    """Fit an exact circle to `pts` via algebraic least squares; None if residual exceeds tol."""
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(pts))])
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:  # noqa: BLE001
        return None
    cx, cy = float(sol[0]), float(sol[1])
    r2 = float(sol[2]) + cx * cx + cy * cy
    if r2 <= 4.0:
        return None
    r = math.sqrt(r2)
    dists = np.abs(np.hypot(x - cx, y - cy) - r)
    tol = max(0.55, 0.0075 * 2.0 * r)
    if float(dists.max()) > tol or float(dists.mean()) > tol * 0.4:
        return None
    area = _poly_area(pts)
    if abs(area - math.pi * r * r) / max(math.pi * r * r, 1.0) > 0.035:
        return None
    return {"cx": cx, "cy": cy, "r": r, "max_err": float(dists.max())}


def _fit_concentric_frame(p_a: np.ndarray, p_b: np.ndarray, fill_rule: str) -> dict[str, Any] | None:
    """Fit a concentric stroked `<rect [rx]>` or `<circle>` ring from a 2-subpath hollow `<path>`."""
    sa_a, sa_b = _signed_area(p_a), _signed_area(p_b)
    aa, ab = abs(sa_a), abs(sa_b)
    if min(aa, ab) < 16.0 or max(aa, ab) < 1.02 * min(aa, ab):
        return None
    # Non-zero winding requires opposite signs for a cutout; evenodd always punches a hole.
    if fill_rule != "evenodd" and (sa_a * sa_b > 0):
        return None
    p_out, p_in = (p_a, p_b) if aa > ab else (p_b, p_a)
    # Inner bbox must sit strictly inside outer bbox.
    if (p_in[:, 0].min() <= p_out[:, 0].min() + 0.4 or p_in[:, 0].max() >= p_out[:, 0].max() - 0.4
            or p_in[:, 1].min() <= p_out[:, 1].min() + 0.4 or p_in[:, 1].max() >= p_out[:, 1].max() - 0.4):
        return None

    # 1) Concentric circle ring (donut) -> <circle fill="none" stroke="..." stroke-width="..."/>
    c_out, c_in = _fit_circle(p_out), _fit_circle(p_in)
    if c_out is not None and c_in is not None:
        sw = c_out["r"] - c_in["r"]
        if sw >= 0.8 and math.hypot(c_out["cx"] - c_in["cx"], c_out["cy"] - c_in["cy"]) <= max(0.65, 0.015 * c_out["r"]):
            return {
                "kind": "ring",
                "cx": 0.5 * (c_out["cx"] + c_in["cx"]),
                "cy": 0.5 * (c_out["cy"] + c_in["cy"]),
                "r": 0.5 * (c_out["r"] + c_in["r"]),
                "sw": sw,
                "params": 4,
            }

    # 2) Concentric rounded-rectangle frame -> <rect fill="none" stroke="..." stroke-width="..."/>
    r_out, r_in = _fit_rounded_rect(p_out), _fit_rounded_rect(p_in)
    if r_out is None or r_in is None:
        return None
    adiff = abs(((r_out["deg"] - r_in["deg"] + 90.0) % 180.0) - 90.0)
    if adiff > 1.5:
        return None
    ctol = max(0.75, 0.01 * max(r_out["w"], r_out["h"]))
    if math.hypot(r_out["cx"] - r_in["cx"], r_out["cy"] - r_in["cy"]) > ctol:
        return None
    sw_x = 0.5 * (r_out["w"] - r_in["w"])
    sw_y = 0.5 * (r_out["h"] - r_in["h"])
    if sw_x < 0.8 or sw_y < 0.8:
        return None
    if abs(sw_x - sw_y) > max(0.65, 0.08 * min(sw_x, sw_y)):
        return None
    sw = 0.5 * (sw_x + sw_y)
    if r_out["r"] == 0.0 and r_in["r"] == 0.0:
        rc = 0.0
    elif r_out["r"] > 0.0:
        exp_in = max(0.0, r_out["r"] - sw)
        if abs(r_in["r"] - exp_in) > max(0.85, 0.12 * r_out["r"]):
            return None
        rc = max(0.0, r_out["r"] - 0.5 * sw)
        if rc < 0.4:
            rc = 0.0
    else:
        return None
    cx = 0.5 * (r_out["cx"] + r_in["cx"])
    cy = 0.5 * (r_out["cy"] + r_in["cy"])
    wc = r_out["w"] - sw
    hc = r_out["h"] - sw
    deg = r_out["deg"]
    params = 5 + (1 if rc > 0 else 0) + (3 if deg != 0.0 else 0)
    return {
        "kind": "stroked_rect",
        "x": cx - 0.5 * wc, "y": cy - 0.5 * hc, "w": wc, "h": hc, "r": rc,
        "cx": cx, "cy": cy, "deg": deg, "sw": sw, "params": params,
    }


def _rbox_sdf_abs(local_pts: np.ndarray, w: float, h: float, r: float) -> np.ndarray:
    """Unsigned distance from points in centered OBB frame to a rounded rectangle."""
    bx, by = max(w * 0.5 - r, 0.0), max(h * 0.5 - r, 0.0)
    qx = np.abs(local_pts[:, 0]) - bx
    qy = np.abs(local_pts[:, 1]) - by
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return np.abs(outside + inside - r)


def _fit_rounded_rect(pts: np.ndarray) -> dict[str, Any] | None:
    """Try fitting an axis-aligned or rotated rounded rectangle to `pts`."""
    from scipy.spatial import ConvexHull

    area_pts = _poly_area(pts)
    if area_pts < 16.0:
        return None
    try:
        hull = ConvexHull(pts)
    except Exception:  # noqa: BLE001
        return None
    hpts = pts[hull.vertices]
    # Candidate angles: 0 deg + convex hull edge directions
    edges = np.roll(hpts, -1, axis=0) - hpts
    angs = [0.0] + [math.atan2(e[1], e[0]) for e in edges if math.hypot(e[0], e[1]) > 1e-4]

    best_obb = None
    for a in angs:
        ca, sa = math.cos(-a), math.sin(-a)
        rx = pts[:, 0] * ca - pts[:, 1] * sa
        ry = pts[:, 0] * sa + pts[:, 1] * ca
        minx, maxx = float(rx.min()), float(rx.max())
        miny, maxy = float(ry.min()), float(ry.max())
        w, h = maxx - minx, maxy - miny
        if w < 4.0 or h < 4.0:
            continue
        box_a = w * h
        if best_obb is None or box_a < best_obb[0]:
            best_obb = (box_a, a, minx, miny, w, h)
    if best_obb is None:
        return None

    _, angle, minx, miny, w, h = best_obb
    # Snap near-axis-aligned angles to exact 0
    deg = math.degrees(angle) % 90.0
    if deg < 1.5 or deg > 88.5:
        angle = 0.0
        minx, maxx = float(pts[:, 0].min()), float(pts[:, 0].max())
        miny, maxy = float(pts[:, 1].min()), float(pts[:, 1].max())
        w, h = maxx - minx, maxy - miny

    ca, sa = math.cos(-angle), math.sin(-angle)
    rx = pts[:, 0] * ca - pts[:, 1] * sa
    ry = pts[:, 0] * sa + pts[:, 1] * ca
    cx_loc, cy_loc = (rx.min() + rx.max()) * 0.5, (ry.min() + ry.max()) * 0.5
    local = np.column_stack([rx - cx_loc, ry - cy_loc])

    r_max = 0.5 * min(w, h)
    # Don't turn a circle/ellipse (r ~= w/2 == h/2) into a <rect rx>; Inkvec already fits circles
    # Coarse-to-fine 1D search over corner radius r in [0, r_max]
    grid = np.linspace(0.0, r_max, 41)
    best_r = 0.0
    best_err = 1e9
    for r in grid:
        d = _rbox_sdf_abs(local, w, h, float(r))
        score = float(d.max() + 0.5 * d.mean())
        if score < best_err:
            best_err = score
            best_r = float(r)
    # Refine around best_r
    lo, hi = max(0.0, best_r - r_max / 20.0), min(r_max, best_r + r_max / 20.0)
    for r in np.linspace(lo, hi, 25):
        d = _rbox_sdf_abs(local, w, h, float(r))
        score = float(d.max() + 0.5 * d.mean())
        if score < best_err:
            best_err = score
            best_r = float(r)

    # Skip near-circles (aspect ~1 and r ~ min(w,h)/2)
    if abs(w - h) / max(w, h) < 0.05 and best_r > 0.45 * min(w, h):
        return None
    if best_r < 0.5:
        best_r = 0.0

    d = _rbox_sdf_abs(local, w, h, best_r)
    tol = max(0.55, 0.0075 * max(w, h))
    if float(d.max()) > tol or float(d.mean()) > tol * 0.4:
        return None

    # Area consistency check (prevents fitting half-shapes / C-shapes / notched rects)
    rbox_area = w * h - (4.0 - math.pi) * (best_r ** 2)
    if abs(area_pts - rbox_area) / max(rbox_area, 1.0) > 0.025:
        return None

    # Map center back to SVG world coords
    cw, sw = math.cos(angle), math.sin(angle)
    cx_w = cx_loc * cw - cy_loc * sw
    cy_w = cx_loc * sw + cy_loc * cw
    x0, y0 = cx_w - w * 0.5, cy_w - h * 0.5
    deg_out = math.degrees(angle) % 180.0
    if deg_out > 90.0:
        deg_out -= 180.0
    if abs(deg_out) < 1.5:
        deg_out = 0.0

    params = 4 + (1 if best_r > 0 else 0) + (3 if deg_out != 0.0 else 0)
    return {
        "kind": "rounded_rect" if best_r > 0 else "rect",
        "x": x0, "y": y0, "w": w, "h": h, "r": best_r,
        "cx": cx_w, "cy": cy_w, "deg": deg_out,
        "params": params, "max_err": float(d.max()),
    }


def _extract_corners(pts: np.ndarray, angle_deg: float = 20.0) -> np.ndarray:
    """Extract sharp corner vertices from a dense closed polyline."""
    # Subsample slightly to avoid micro-jitter
    n = len(pts)
    if n < 6:
        return pts
    # Douglas-Peucker simplification at tight tolerance
    tol = max(0.35, 0.004 * max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))))
    # Iterative RDP on closed ring split at farthest point from pts[0]
    d0 = np.hypot(pts[:, 0] - pts[0, 0], pts[:, 1] - pts[0, 1])
    mid = int(np.argmax(d0))

    def rdp(seg: np.ndarray) -> list[np.ndarray]:
        if len(seg) <= 2:
            return [seg[0], seg[-1]]
        a, b = seg[0], seg[-1]
        ab = b - a
        lab = math.hypot(ab[0], ab[1])
        if lab < 1e-9:
            dists = np.hypot(seg[:, 0] - a[0], seg[:, 1] - a[1])
        else:
            dists = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / lab
        idx = int(np.argmax(dists))
        if dists[idx] > tol:
            left = rdp(seg[: idx + 1])
            right = rdp(seg[idx:])
            return left[:-1] + right
        return [a, b]

    p1 = rdp(pts[: mid + 1])
    p2 = rdp(np.vstack([pts[mid:], pts[0:1]]))
    verts = np.asarray(p1[:-1] + p2[:-1], dtype=np.float64)
    if len(verts) < 3:
        return verts
    # Filter nearly-collinear vertices
    keep = []
    m = len(verts)
    for k in range(m):
        u = verts[k] - verts[(k - 1) % m]
        v = verts[(k + 1) % m] - verts[k]
        lu, lv = math.hypot(u[0], u[1]), math.hypot(v[0], v[1])
        if lu < 1e-6 or lv < 1e-6:
            continue
        cos_a = max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / (lu * lv)))
        if math.degrees(math.acos(cos_a)) >= angle_deg:
            keep.append(verts[k])
    return np.asarray(keep, dtype=np.float64) if len(keep) >= 3 else verts


def _point_to_poly_dist(pts: np.ndarray, verts: np.ndarray) -> float:
    """Max unsigned distance from sampled `pts` to edges of closed polygon `verts`."""
    m = len(verts)
    best = np.full(len(pts), np.inf, dtype=np.float64)
    for k in range(m):
        a, b = verts[k], verts[(k + 1) % m]
        ab = b - a
        denom = float(ab[0] * ab[0] + ab[1] * ab[1])
        if denom < 1e-12:
            d = np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])
        else:
            t = np.clip(((pts[:, 0] - a[0]) * ab[0] + (pts[:, 1] - a[1]) * ab[1]) / denom, 0.0, 1.0)
            px = a[0] + t * ab[0]
            py = a[1] + t * ab[1]
            d = np.hypot(pts[:, 0] - px, pts[:, 1] - py)
        best = np.minimum(best, d)
    return float(best.max())


def _fit_ellipse(pts: np.ndarray) -> dict[str, Any] | None:
    """Fit an axis-aligned or rotated exact `<ellipse>` via normalized algebraic LS + geometric check."""
    area_pts = _poly_area(pts)
    if area_pts < 25.0:
        return None
    mu = pts.mean(axis=0)
    sc = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 1.0) * 0.5
    u = (pts - mu) / sc
    ux, uy = u[:, 0], u[:, 1]
    D = np.column_stack([ux * ux, ux * uy, uy * uy, ux, uy])
    try:
        sol, *_ = np.linalg.lstsq(D, np.ones(len(pts)), rcond=None)
    except Exception:  # noqa: BLE001
        return None
    A, B, C, Dv, Ev = (float(v) for v in sol)
    if A < 0:
        A, B, C, Dv, Ev = -A, -B, -C, -Dv, -Ev
        rhs = -1.0
    else:
        rhs = 1.0
    det = 4.0 * A * C - B * B
    if det <= 1e-6 or A <= 0.0 or C <= 0.0:
        return None
    xc = (B * Ev - 2.0 * C * Dv) / det
    yc = (B * Dv - 2.0 * A * Ev) / det
    val = rhs + A * xc * xc + B * xc * yc + C * yc * yc
    if val <= 1e-6:
        return None
    theta = 0.5 * math.atan2(B, A - C)
    ct, st = math.cos(theta), math.sin(theta)
    Ap = A * ct * ct + B * ct * st + C * st * st
    Cp = A * st * st - B * ct * st + C * ct * ct
    if Ap <= 1e-6 or Cp <= 1e-6:
        return None
    rx = math.sqrt(val / Ap) * sc
    ry = math.sqrt(val / Cp) * sc
    if rx < ry:
        rx, ry = ry, rx
        theta += math.pi * 0.5
    if ry < 3.0 or rx < 4.0:
        return None
    if ry / rx > 0.94:
        return None

    cx = mu[0] + xc * sc
    cy = mu[1] + yc * sc
    deg = math.degrees(theta) % 180.0
    if deg > 90.0:
        deg -= 180.0
    if abs(deg) < 1.5:
        deg = 0.0
        theta = 0.0
    elif abs(abs(deg) - 90.0) < 1.5:
        deg = 0.0
        theta = 0.0
        rx, ry = ry, rx

    ca, sa = math.cos(-theta), math.sin(-theta)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    lx = dx * ca - dy * sa
    ly = dx * sa + dy * ca
    t = np.arctan2(ly / ry, lx / rx)
    for _ in range(2):
        ct_v, st_v = np.cos(t), np.sin(t)
        ex, ey = rx * ct_v - lx, ry * st_v - ly
        f1 = -rx * st_v * ex + ry * ct_v * ey
        f2 = -rx * ct_v * ex + rx * rx * st_v * st_v - ry * st_v * ey + ry * ry * ct_v * ct_v
        t = t - f1 / np.maximum(np.abs(f2), 1e-6) * np.sign(f2)
    dists = np.hypot(rx * np.cos(t) - lx, ry * np.sin(t) - ly)
    tol = max(0.55, 0.0075 * 2.0 * max(rx, ry))
    if float(dists.max()) > tol or float(dists.mean()) > tol * 0.4:
        return None
    el_area = math.pi * rx * ry
    if abs(area_pts - el_area) / max(el_area, 1.0) > 0.025:
        return None

    params = 4 + (3 if deg != 0.0 else 0)
    return {"kind": "ellipse", "cx": cx, "cy": cy, "rx": rx, "ry": ry, "deg": deg, "params": params, "max_err": float(dists.max())}


def _fit_regular_poly_or_star(pts: np.ndarray) -> dict[str, Any] | None:
    """Fit an exact regular polygon (3..12 sides) or regular star (4..12 points)."""
    verts = _extract_corners(pts)
    n = len(verts)
    if n < 3 or n > 24:
        return None
    extent = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])))
    if extent < 8.0:
        return None
    tol = max(0.55, 0.0075 * extent)
    c = verts.mean(axis=0)
    dx, dy = verts[:, 0] - c[0], verts[:, 1] - c[1]
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    order = np.argsort(ang)
    r, ang = r[order], ang[order]

    # Case 1: regular polygon (n in 3..12, skipping 4 since rects cover squares)
    if 3 <= n <= 12 and n != 4:
        rm = float(r.mean())
        if rm > 2.0 and float(r.std()) / rm < 0.03:
            # Fit ideal regular n-gon phase
            step = 2.0 * math.pi / n
            offsets = np.angle(np.exp(1j * (ang - np.arange(n) * step)))
            theta0 = float(np.angle(np.mean(np.exp(1j * offsets))))
            ideal_a = theta0 + np.arange(n) * step
            ideal = np.column_stack([c[0] + rm * np.cos(ideal_a), c[1] + rm * np.sin(ideal_a)])
            err = _point_to_poly_dist(pts, ideal)
            if err <= tol:
                return {"kind": "polygon", "verts": ideal, "params": 2 * n, "max_err": err}

    # Case 2: regular star (even n in 8..24 -> k = n//2 points)
    if n >= 8 and n % 2 == 0:
        k = n // 2
        r0, r1 = r[0::2], r[1::2]
        m0, m1 = float(r0.mean()), float(r1.mean())
        outer_first = m0 > m1
        r_out, r_in = (r0, r1) if outer_first else (r1, r0)
        mo, mi = float(r_out.mean()), float(r_in.mean())
        if mo > 3.0 and mi < 0.85 * mo and float(r_out.std()) / mo < 0.035 and float(r_in.std()) / max(mi, 1.0) < 0.04:
            step = math.pi / k
            offsets = np.angle(np.exp(1j * (ang - np.arange(n) * step)))
            theta0 = float(np.angle(np.mean(np.exp(1j * offsets))))
            ideal_a = theta0 + np.arange(n) * step
            ideal_r = np.where((np.arange(n) % 2 == 0) == outer_first, mo, mi)
            ideal = np.column_stack([c[0] + ideal_r * np.cos(ideal_a), c[1] + ideal_r * np.sin(ideal_a)])
            err = _point_to_poly_dist(pts, ideal)
            if err <= tol:
                return {"kind": "star", "verts": ideal, "params": 2 * n, "max_err": err}
    return None


def fit_whole_shapes(svg_text: str) -> tuple[str, dict[str, int]]:
    """Replace qualifying closed `<path>` elements with exact SVG primitives."""
    stats = {"rounded_rects": 0, "rects": 0, "ellipses": 0, "stroked_rects": 0, "rings": 0, "polygons": 0, "stars": 0, "params_saved": 0}
    try:
        ET.register_namespace("", "http://www.w3.org/2000/svg")
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return svg_text, stats

    ns = ""
    if root.tag.startswith("{"):
        ns = root.tag.split("}", 1)[0] + "}"

    def _walk(parent: ET.Element) -> None:
        for idx, el in enumerate(list(parent)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "path" and "d" in el.attrib and "transform" not in el.attrib:
                d = el.attrib["d"]
                orig_params = len(_NUM_RE.findall(d))
                if orig_params > 10:
                    sps = _sample_closed_subpaths(d, max_subpaths=2)
                    if sps is not None and len(sps) == 2:
                        fill = el.attrib.get("fill", "")
                        stroke = el.attrib.get("stroke", "none")
                        if fill and fill != "none" and not fill.startswith("url(") and stroke in ("", "none"):
                            frame = _fit_concentric_frame(sps[0], sps[1], el.attrib.get("fill-rule", "nonzero"))
                            if frame is not None and frame["params"] < orig_params:
                                attrs = {k: v for k, v in el.attrib.items() if k not in ("d", "fill", "fill-rule", "fill-opacity")}
                                attrs["fill"] = "none"
                                attrs["stroke"] = fill
                                attrs["stroke-width"] = f"{frame['sw']:.2f}"
                                if "fill-opacity" in el.attrib:
                                    attrs["stroke-opacity"] = el.attrib["fill-opacity"]
                                if frame["kind"] == "ring":
                                    attrs["cx"] = f"{frame['cx']:.2f}"
                                    attrs["cy"] = f"{frame['cy']:.2f}"
                                    attrs["r"] = f"{frame['r']:.2f}"
                                    new_el = ET.Element(f"{ns}circle", attrs)
                                    stats["rings"] += 1
                                else:
                                    attrs["x"] = f"{frame['x']:.2f}"
                                    attrs["y"] = f"{frame['y']:.2f}"
                                    attrs["width"] = f"{frame['w']:.2f}"
                                    attrs["height"] = f"{frame['h']:.2f}"
                                    if frame["r"] > 0:
                                        attrs["rx"] = f"{frame['r']:.2f}"
                                    if frame["deg"] != 0.0:
                                        attrs["transform"] = f"rotate({frame['deg']:.2f} {frame['cx']:.2f} {frame['cy']:.2f})"
                                    new_el = ET.Element(f"{ns}rect", attrs)
                                    stats["stroked_rects"] += 1
                                new_el.tail = el.tail
                                parent[idx] = new_el
                                stats["params_saved"] += orig_params - frame["params"]
                                continue
                    elif sps is not None and len(sps) == 1:
                        pts = sps[0]
                        cand = _fit_rounded_rect(pts)
                        if cand is not None and cand["params"] < orig_params:
                            attrs = {k: v for k, v in el.attrib.items() if k != "d"}
                            attrs["x"] = f"{cand['x']:.2f}"
                            attrs["y"] = f"{cand['y']:.2f}"
                            attrs["width"] = f"{cand['w']:.2f}"
                            attrs["height"] = f"{cand['h']:.2f}"
                            if cand["r"] > 0:
                                attrs["rx"] = f"{cand['r']:.2f}"
                            if cand["deg"] != 0.0:
                                attrs["transform"] = f"rotate({cand['deg']:.2f} {cand['cx']:.2f} {cand['cy']:.2f})"
                            new_el = ET.Element(f"{ns}rect", attrs)
                            new_el.tail = el.tail
                            parent[idx] = new_el
                            stats["rounded_rects" if cand["r"] > 0 else "rects"] += 1
                            stats["params_saved"] += orig_params - cand["params"]
                            continue
                        cand_el = _fit_ellipse(pts)
                        if cand_el is not None and cand_el["params"] < orig_params:
                            attrs = {k: v for k, v in el.attrib.items() if k != "d"}
                            attrs["cx"] = f"{cand_el['cx']:.2f}"
                            attrs["cy"] = f"{cand_el['cy']:.2f}"
                            attrs["rx"] = f"{cand_el['rx']:.2f}"
                            attrs["ry"] = f"{cand_el['ry']:.2f}"
                            if cand_el["deg"] != 0.0:
                                attrs["transform"] = f"rotate({cand_el['deg']:.2f} {cand_el['cx']:.2f} {cand_el['cy']:.2f})"
                            new_el = ET.Element(f"{ns}ellipse", attrs)
                            new_el.tail = el.tail
                            parent[idx] = new_el
                            stats["ellipses"] += 1
                            stats["params_saved"] += orig_params - cand_el["params"]
                            continue
                        cand2 = _fit_regular_poly_or_star(pts)
                        if cand2 is not None and cand2["params"] < orig_params:
                            attrs = {k: v for k, v in el.attrib.items() if k != "d"}
                            attrs["points"] = " ".join(f"{x:.2f},{y:.2f}" for x, y in cand2["verts"])
                            new_el = ET.Element(f"{ns}polygon", attrs)
                            new_el.tail = el.tail
                            parent[idx] = new_el
                            stats["stars" if cand2["kind"] == "star" else "polygons"] += 1
                            stats["params_saved"] += orig_params - cand2["params"]
                            continue
            _walk(el)

    _walk(root)
    if sum(stats[k] for k in ("rounded_rects", "rects", "ellipses", "stroked_rects", "rings", "polygons", "stars")) == 0:
        return svg_text, stats
    return ET.tostring(root, encoding="unicode"), stats
