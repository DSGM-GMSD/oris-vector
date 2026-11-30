"""Corner-aware curve refit of a traced SVG (2026-11-19).

The tracer's own `--simplify` re-fits between the corners it found, but on a
degraded input (blurred, re-sampled) a sharp corner arrives rounded: the tracer
sees a run of moderate turns instead of one corner and leaves a cluster of short
segments there, and a straight edge carries a few anchors where it wobbles. The
reference SVGs draw the same shapes with lines, sharp corners and a few long
curves (emoji_dev: 290 nodes traced vs 106 reference).

Per closed sub-path (stacked output, so sub-paths are independent and a small
deviation cannot open a seam):

1. Sample the traced outline every `h` input px.
2. Corner regions: short stretches (<= CORNER_SPAN px of arc) that turn by
   >= CORNER_DEG in total and at a rate above CORNER_RATE deg/px. A long gentle
   bend (a rounded-rect corner, a circle) never qualifies.
3. Sharp corner restored: the corner point is where the tangent lines of the two
   neighbouring runs meet, if that is within SNAP px of the region.
4. Each run between corners: a line if it stays within LINE_TOL of its chord,
   otherwise the fewest cubics (Schneider) within FIT_TOL.

All tolerances are in input pixels; `up` converts to the traced coordinates.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

H_STEP = 0.25      # sampling step (input px)
CORNER_DEG = 50.0  # min total turn of a corner region
CORNER_RATE = 30.0 # deg per input px: turning faster than this is "corner-ish"
CORNER_SPAN = 3.0  # max arc length of a corner region (input px)
SNAP = 3.5         # max distance of the restored corner from the region (input px)
FIT_TOL = 0.6      # cubic fit tolerance (input px)
LINE_TOL = 0.35    # max deviation from the chord for a straight run (input px)
TAN_LEN = 1.5      # arc length used to estimate a run's end tangent (input px)
CORNER_LS = (2.0, 3.0, 4.5, 6.0)  # chord half-lengths tried for corners (input px)
CORNER_MAX = 140.0  # turns beyond this are round caps
CONC = 1.25        # turn at 1.5*CORNER_L may exceed the turn at CORNER_L by at most this
CORNER_R = 0.7     # rounding zone dropped around a corner, x the corner's scale L


# ---------------------------------------------------------------- parse / sample

_TOK = re.compile(r"([MmCcLlZzHhVvSsQqTtAa])|(-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def parse_path(d: str) -> list[list[np.ndarray]]:
    """Sub-paths as lists of cubic segments (4x2 arrays, absolute). M/L/C/Z only
    (the tracer's output); anything else raises."""
    seq = [a if a else float(b) for a, b in _TOK.findall(d)]
    subs: list[list[np.ndarray]] = []
    cur: list[np.ndarray] = []
    x = y = 0.0
    start = (0.0, 0.0)
    cmd = None
    i = 0
    while i < len(seq):
        t = seq[i]
        if isinstance(t, str):
            cmd = t
            i += 1
            if cmd in "Zz":
                if cur:
                    if abs(x - start[0]) > 1e-9 or abs(y - start[1]) > 1e-9:
                        p0, p1 = np.array([x, y]), np.array(start)
                        cur.append(np.array([p0, p0 + (p1 - p0) / 3, p0 + 2 * (p1 - p0) / 3, p1]))
                    subs.append(cur)
                    cur = []
                x, y = start
            continue
        if cmd in ("M", "m"):
            nx, ny = seq[i], seq[i + 1]
            i += 2
            if cmd == "m":
                nx, ny = x + nx, y + ny
            if cur:
                subs.append(cur)
                cur = []
            x, y = nx, ny
            start = (x, y)
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            nx, ny = seq[i], seq[i + 1]
            i += 2
            if cmd == "l":
                nx, ny = x + nx, y + ny
            p0, p1 = np.array([x, y]), np.array([nx, ny])
            cur.append(np.array([p0, p0 + (p1 - p0) / 3, p0 + 2 * (p1 - p0) / 3, p1]))
            x, y = nx, ny
        elif cmd in ("C", "c"):
            v = seq[i:i + 6]
            i += 6
            if cmd == "c":
                v = [v[0] + x, v[1] + y, v[2] + x, v[3] + y, v[4] + x, v[5] + y]
            cur.append(np.array([[x, y], [v[0], v[1]], [v[2], v[3]], [v[4], v[5]]]))
            x, y = v[4], v[5]
        else:
            raise ValueError(f"unsupported path command {cmd}")
    if cur:
        subs.append(cur)
    return subs


def _bez(seg: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = t[:, None]
    mt = 1 - t
    return mt ** 3 * seg[0] + 3 * mt ** 2 * t * seg[1] + 3 * mt * t ** 2 * seg[2] + t ** 3 * seg[3]


def sample_closed(segs: list[np.ndarray], step: float) -> np.ndarray:
    """Points every ~step along a closed sub-path (last point != first)."""
    dense = []
    for s in segs:
        L = np.linalg.norm(np.diff(s, axis=0), axis=1).sum()
        n = max(2, int(np.ceil(L / (step * 0.25))))
        dense.append(_bez(s, np.linspace(0, 1, n, endpoint=False)))
    P = np.concatenate(dense)
    P = np.vstack([P, P[:1]])
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(d)])
    tot = s[-1]
    if tot < step * 4:
        return P[:-1]
    m = max(4, int(round(tot / step)))
    u = np.linspace(0, tot, m, endpoint=False)
    return np.stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])], 1)


# ---------------------------------------------------------------- corners

def _turn(P: np.ndarray, k: int) -> np.ndarray:
    """Signed turn (rad) at each point between chords over k samples (cyclic)."""
    a = P - np.roll(P, k, 0)
    b = np.roll(P, -k, 0) - P
    ang = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
    return ang


def find_corners(P: np.ndarray, h: float) -> list[tuple[int, int]]:
    """Corners (cyclic) as (index, scale in samples), multi-scale.

    The turn across chords of half-length L is measured at every point. At a
    corner with straight-ish arms (sharp, or rounded by blur) the turn is
    complete once L clears the rounding and barely grows at 1.5 L; on a curve
    (circle of radius r) it grows in proportion to L. A corner is a local
    maximum of the turn at some L in CORNER_LS whose turn is in
    [CORNER_DEG, CORNER_MAX] and grows by < CONC at 1.5 L. The smallest such L
    wins (it also sets how much rounding is cut away). A turn near 180 deg is a
    round cap (a leg, a clock hand), not a corner.
    """
    n = len(P)
    taken = np.zeros(n, bool)
    out: list[tuple[int, int]] = []
    ks = max(1, int(round(0.5 / h)))
    tshort = np.abs(_turn(P, ks))
    for L in CORNER_LS:
        kL = int(round(L / h))
        if n < 8 * kL:
            break
        t1 = np.degrees(np.abs(_turn(P, kL)))
        t2 = np.degrees(np.abs(_turn(P, int(round(1.5 * kL)))))
        cand = (t1 >= CORNER_DEG) & (t1 <= CORNER_MAX) & (t2 <= CONC * t1) & ~taken
        idx = np.where(cand)[0]
        for i in idx[np.argsort(-t1[idx])]:
            if taken[i]:
                continue
            w = np.arange(i - kL, i + kL + 1) % n
            if t1[i] < t1[w].max() - 1e-9:  # not the local maximum
                continue
            apex = int(w[np.argmax(tshort[w])])
            out.append((apex, kL))
            taken[np.arange(apex - 2 * kL, apex + 2 * kL + 1) % n] = True
    return sorted(out)


# ---------------------------------------------------------------- fitting

def _tangent(pts: np.ndarray, at_start: bool, n: int) -> np.ndarray:
    n = max(1, min(n, len(pts) - 1))
    v = (pts[n] - pts[0]) if at_start else (pts[-1 - n] - pts[-1])
    nv = np.linalg.norm(v)
    return v / nv if nv > 1e-12 else np.array([1.0, 0.0])


def _chord_params(pts: np.ndarray) -> np.ndarray:
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(pts))


def _gen_bezier(pts, u, t1, t2):
    p0, p3 = pts[0], pts[-1]
    b0 = (1 - u) ** 3
    b1 = 3 * u * (1 - u) ** 2
    b2 = 3 * u ** 2 * (1 - u)
    b3 = u ** 3
    A1 = t1[None] * b1[:, None]
    A2 = t2[None] * b2[:, None]
    C = np.array([[(A1 * A1).sum(), (A1 * A2).sum()], [(A1 * A2).sum(), (A2 * A2).sum()]])
    tmp = pts - (np.outer(b0 + b1, p0) + np.outer(b2 + b3, p3))
    X = np.array([(A1 * tmp).sum(), (A2 * tmp).sum()])
    det = C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
    seg_len = np.linalg.norm(p3 - p0)
    if abs(det) > 1e-12:
        a1 = (X[0] * C[1, 1] - X[1] * C[0, 1]) / det
        a2 = (C[0, 0] * X[1] - C[1, 0] * X[0]) / det
    else:
        a1 = a2 = seg_len / 3
    eps = 1e-6 * seg_len
    if a1 < eps or a2 < eps:
        a1 = a2 = seg_len / 3
    return np.array([p0, p0 + t1 * a1, p3 + t2 * a2, p3])


def _max_err(seg, pts, u):
    d = np.linalg.norm(_bez(seg, u) - pts, axis=1)
    i = int(np.argmax(d))
    return float(d[i]), i


def _reparam(seg, pts, u):
    q = _bez(seg, u)
    d1 = 3 * ((1 - u)[:, None] ** 2 * (seg[1] - seg[0]) + 2 * ((1 - u) * u)[:, None] * (seg[2] - seg[1])
              + u[:, None] ** 2 * (seg[3] - seg[2]))
    d2 = 6 * ((1 - u)[:, None] * (seg[2] - 2 * seg[1] + seg[0]) + u[:, None] * (seg[3] - 2 * seg[2] + seg[1]))
    num = ((q - pts) * d1).sum(1)
    den = (d1 * d1).sum(1) + ((q - pts) * d2).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        un = np.where(np.abs(den) > 1e-12, u - num / den, u)
    return np.clip(un, 0, 1)


def fit_cubics(pts: np.ndarray, t1: np.ndarray, t2: np.ndarray, tol: float, depth: int = 0) -> list[np.ndarray]:
    if len(pts) == 2 or depth > 12:
        p0, p3 = pts[0], pts[-1]
        dist = np.linalg.norm(p3 - p0) / 3
        return [np.array([p0, p0 + t1 * dist, p3 + t2 * dist, p3])]
    u = _chord_params(pts)
    seg = _gen_bezier(pts, u, t1, t2)
    err, split = _max_err(seg, pts, u)
    if err < tol:
        return [seg]
    if err < tol * 4:
        for _ in range(6):
            u = _reparam(seg, pts, u)
            seg = _gen_bezier(pts, u, t1, t2)
            err, split = _max_err(seg, pts, u)
            if err < tol:
                return [seg]
    split = min(max(split, 1), len(pts) - 2)
    tc = pts[split - 1] - pts[split + 1]
    nc = np.linalg.norm(tc)
    tc = tc / nc if nc > 1e-12 else -t2
    return (fit_cubics(pts[: split + 1], t1, tc, tol, depth + 1)
            + fit_cubics(pts[split:], -tc, t2, tol, depth + 1))


def _line_ok(pts: np.ndarray, tol: float) -> bool:
    a, b = pts[0], pts[-1]
    v = b - a
    L = np.linalg.norm(v)
    if L < 1e-9:
        return False
    d = np.abs((pts[:, 0] - a[0]) * v[1] - (pts[:, 1] - a[1]) * v[0]) / L
    return float(d.max()) <= tol


def _intersect(p, d, q, e):
    den = d[0] * e[1] - d[1] * e[0]
    if abs(den) < 1e-9:
        return None
    t = ((q[0] - p[0]) * e[1] - (q[1] - p[1]) * e[0]) / den
    return p + t * d


# ---------------------------------------------------------------- per sub-path

def refit_subpath(segs: list[np.ndarray], up: float) -> list[tuple[str, np.ndarray]] | None:
    """Returns [(kind, ctrl)] with kind 'L' (ctrl = [p0, p1]) or 'C' (4 points),
    or None to keep the original sub-path."""
    h = H_STEP * up
    P = sample_closed(segs, h)
    n = len(P)
    if n < 16:
        return None
    corners = find_corners(P, H_STEP)
    tol = FIT_TOL * up
    ltol = LINE_TOL * up
    tn = max(2, int(round(TAN_LEN / H_STEP)))
    out: list[tuple[str, np.ndarray]] = []
    if not corners:
        # smooth closed loop: seam at the point of largest turn, tangent shared
        k = max(1, int(round(0.5 / H_STEP)))
        s0 = int(np.argmax(np.abs(_turn(P, k))))
        Q = np.vstack([np.roll(P, -s0, 0), np.roll(P, -s0, 0)[:1]])
        t = Q[1] - Q[-2]
        t = t / max(np.linalg.norm(t), 1e-12)
        for c in fit_cubics(Q, t, -t, tol):
            out.append(("C", c))
        return out
    # runs between consecutive corners (cyclic), minus the blur-rounded zone
    m = len(corners)
    runs = []
    for a in range(m):
        (i0, k0), (i1, k1) = corners[a], corners[(a + 1) % m]
        idx = np.arange(i0, i1 + (n if i1 <= i0 else 0) + 1) % n
        r = P[idx]
        c0, c1 = int(round(CORNER_R * k0)), int(round(CORNER_R * k1))
        if len(r) > c0 + c1 + 4:
            r = r[c0: len(r) - c1]
        runs.append(r)
    # corner points: where the arms' tangent lines meet
    cpts = []
    for a in range(m):
        prev, nxt = runs[a - 1], runs[a]
        apex = P[corners[a][0]]
        din = -_tangent(prev, False, tn)    # direction travelling into the corner
        dout = _tangent(nxt, True, tn)
        q = _intersect(prev[-1], din, nxt[0], dout)
        cpts.append(q if q is not None and np.linalg.norm(q - apex) <= SNAP * up else apex)
    for a in range(m):
        pts = np.vstack([cpts[a], runs[a], cpts[(a + 1) % m]])
        if _line_ok(pts, ltol):
            out.append(("L", np.array([pts[0], pts[-1]])))
            continue
        t1 = _tangent(pts, True, tn)
        t2 = _tangent(pts, False, tn)
        for c in fit_cubics(pts, t1, t2, tol):
            out.append(("C", c))
    return out


def _fmt(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _emit(parts: list[tuple[str, np.ndarray]]) -> str:
    p0 = parts[0][1][0]
    out = [f"M{_fmt(p0[0])},{_fmt(p0[1])}"]
    for kind, c in parts:
        if kind == "L":
            out.append(f"L{_fmt(c[1][0])},{_fmt(c[1][1])}")
        else:
            out.append("C" + " ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in c[1:]))
    out.append("Z")
    return "".join(out)


def _emit_orig(segs: list[np.ndarray]) -> str:
    p0 = segs[0][0]
    out = [f"M{_fmt(p0[0])},{_fmt(p0[1])}"]
    for c in segs:
        out.append("C" + " ".join(f"{_fmt(x)},{_fmt(y)}" for x, y in c[1:]))
    out.append("Z")
    return "".join(out)


def refit_svg(svg: str, up: float) -> tuple[str, dict[str, Any]]:
    """Refit every <path d> of a traced SVG. `up` = traced units per input px."""
    stats = {"subpaths": 0, "segs_in": 0, "segs_out": 0, "kept": 0}

    def rep(m: re.Match) -> str:
        d = m.group(2)
        try:
            subs = parse_path(d)
        except Exception:  # noqa: BLE001
            return m.group(0)
        parts = []
        for segs in subs:
            stats["subpaths"] += 1
            stats["segs_in"] += len(segs)
            r = None
            try:
                r = refit_subpath(segs, up)
            except Exception:  # noqa: BLE001
                r = None
            if r is None or len(r) >= len(segs):
                stats["kept"] += 1
                stats["segs_out"] += len(segs)
                parts.append(_emit_orig(segs))
            else:
                stats["segs_out"] += len(r)
                parts.append(_emit(r))
        return f'{m.group(1)}{"".join(parts)}{m.group(3)}'

    out = re.sub(r'(<path[^>]*?\sd=")([^"]+)(")', rep, svg)
    return out, stats
