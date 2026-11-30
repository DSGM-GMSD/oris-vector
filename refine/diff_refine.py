"""Differentiable refinement of a *simplified* SVG — pure PyTorch, CPU (2026-11-18).

DiffVG has no wheel and Bézier Splatting (NeurIPS 2025) needs its CUDA gsplat
fork compiled (`pip install .` of a CUDA extension), which breaks the
"no source compile on Dante's machines" rule. This is a small soft rasteriser
instead, good enough for what is left to do after the sub-pixel trace: nudge
control points of a few dozen curves so the rendered SVG matches the input.

Renderer: each path's cubic segments are sampled into a polygon; per pixel the
distance to the nearest edge is differentiable w.r.t. the control points, the
inside/outside sign (even-odd crossing number) is computed without gradient,
coverage = sigmoid(signed_distance / softness). Paths are composited in paint
order over white with their fixed fill colours. `softness` is learned (it soaks
up the unknown blur of the degraded input).

Loss: MSE(render, median-filtered dirty) + anchor (stay near the start) +
smoothness (second difference of the control polygon). Gate without GT: keep
the refined SVG only if the image loss drops by >= MIN_GAIN.

Only meant to run on outputs with <= MAX_SEGMENTS segments (the sub-pixel
trace). Running it on 1,700-path mosaics is pointless and slow.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

R = 256
SAMPLES = 8
MAX_SEGMENTS = 1500
MIN_GAIN = 0.02  # relative image-loss reduction required to accept


def _hex2rgb(h: str) -> np.ndarray:
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32) / 255.0


def parse_svg(svg_text: str) -> dict[str, Any]:
    """Parse vtracer-style SVG: <path d fill [transform=translate]> in paint order."""
    from svgpathtools import CubicBezier, Line, QuadraticBezier, parse_path

    vb = re.search(r'viewBox="\s*([-\d.]+)[ ,]+([-\d.]+)[ ,]+([-\d.]+)[ ,]+([-\d.]+)"', svg_text)
    wm = re.search(r'<svg[^>]*\bwidth="([\d.]+)', svg_text)
    hm = re.search(r'<svg[^>]*\bheight="([\d.]+)', svg_text)
    if vb:
        vbw, vbh = float(vb.group(3)), float(vb.group(4))
    elif wm and hm:
        vbw, vbh = float(wm.group(1)), float(hm.group(1))
    else:
        vbw = vbh = float(R)
    # canvas: long side R, aspect kept
    scale = R / max(vbw, vbh)
    gw, gh = max(1, round(vbw * scale)), max(1, round(vbh * scale))
    paths = []
    for m in re.finditer(r"<path\b([^>]*)/?>", svg_text):
        attrs = m.group(1)
        d = re.search(r'\bd="([^"]+)"', attrs)
        f = re.search(r'\bfill="([^"]+)"', attrs)
        if not d or not f or not f.group(1).startswith("#"):
            continue
        tx = ty = 0.0
        t = re.search(r'transform="translate\(\s*([-\d.]+)[ ,]+([-\d.]+)\s*\)"', attrs)
        if t:
            tx, ty = float(t.group(1)), float(t.group(2))
        p = parse_path(d.group(1))
        subs = []
        for sp in p.continuous_subpaths():
            segs = []
            for s in sp:
                if isinstance(s, Line):
                    a, b = s.start, s.end
                    pts = [a, a + (b - a) / 3, a + 2 * (b - a) / 3, b]
                elif isinstance(s, QuadraticBezier):
                    a, c, b = s.start, s.control, s.end
                    pts = [a, a + 2 / 3 * (c - a), b + 2 / 3 * (c - b), b]
                elif isinstance(s, CubicBezier):
                    pts = [s.start, s.control1, s.control2, s.end]
                else:  # arcs: not emitted by vtracer
                    a, b = s.start, s.end
                    pts = [a, a + (b - a) / 3, a + 2 * (b - a) / 3, b]
                segs.append([[(z.real + tx) * scale, (z.imag + ty) * scale] for z in pts])
            if segs:
                subs.append(np.array(segs, dtype=np.float32))
        if subs:
            paths.append({"fill": f.group(1), "subpaths": subs})
    return {"paths": paths, "size": (gw, gh)}


def write_svg(paths: list[dict[str, Any]], ctrl: list[list[np.ndarray]], size: tuple[int, int] = (R, R)) -> str:
    w, h = size
    out = [f'<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
    for p, subs in zip(paths, ctrl):
        parts = []
        for s in subs:
            parts.append(f"M{s[0,0,0]:.2f},{s[0,0,1]:.2f}")
            for seg in s:
                parts.append("C" + " ".join(f"{x:.2f},{y:.2f}" for x, y in seg[1:]))
            parts.append("Z")
        out.append(f'<path d="{"".join(parts)}" fill="{p["fill"]}"/>')
    out.append("</svg>")
    return "\n".join(out)


def _bez(ctrl, ts):
    import torch

    # ctrl (S,4,2), ts (K,) -> (S*K, 2)
    t = ts[None, :, None]
    p0, p1, p2, p3 = (ctrl[:, i:i + 1, :] for i in range(4))
    pts = ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t * t * p2 + (t ** 3) * p3
    return pts.reshape(-1, 2)


def render(ctrl_list, fills, boxes, softness, grid, bg, cache=None, refresh=True):
    """Composite all paths in order. ctrl_list[i] is a list of (S,4,2) tensors."""
    import torch

    img = bg.clone()  # (W*H,3)
    ts = torch.linspace(0, 1, SAMPLES + 1)[:-1]
    if cache is None:
        cache = {}
    for pi, (subs, col, (x0, y0, x1, y1)) in enumerate(zip(ctrl_list, fills, boxes)):
        gx, gy = grid
        sel = ((gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)).nonzero().squeeze(1)
        if sel.numel() == 0:
            continue
        P = torch.stack([gx[sel], gy[sel]], 1)  # (N,2)
        As, Bs = [], []
        for c in subs:
            poly = _bez(c, ts)
            As.append(poly)
            Bs.append(torch.roll(poly, -1, 0))
        A, B = torch.cat(As), torch.cat(Bs)
        if refresh or pi not in cache:
            with torch.no_grad():
                Ad, Bd = A.detach(), B.detach()
                ABd = Bd - Ad
                ab2 = (ABd * ABd).sum(1).clamp_min(1e-9)
                dl, il, cl = [], [], []
                step = max(256, 1_000_000 // max(A.shape[0], 1))
                for s0 in range(0, P.shape[0], step):
                    Pc = P[s0:s0 + step]
                    AP = Pc[:, None, :] - Ad[None]
                    t = ((AP * ABd[None]).sum(-1) / ab2[None]).clamp(0, 1)
                    proj = Ad[None] + t[..., None] * ABd[None]
                    dd = ((Pc[:, None, :] - proj) ** 2).sum(-1)
                    v, ix = dd.min(1)
                    dl.append(v.sqrt())
                    il.append(ix)
                    ay, by_ = Ad[None, :, 1], Bd[None, :, 1]
                    py, px = Pc[:, None, 1], Pc[:, None, 0]
                    cond = (ay > py) != (by_ > py)
                    xint = Ad[None, :, 0] + (py - ay) * (Bd[None, :, 0] - Ad[None, :, 0]) / (by_ - ay + 1e-12)
                    cl.append((cond & (px < xint)).sum(1))
                cache[pi] = (torch.cat(dl), torch.cat(il), torch.cat(cl))
        dmin0, eidx, crossings = cache[pi]
        # gradients only in a narrow band around the outline (sigmoid saturates elsewhere)
        band = (dmin0 < 3.0).nonzero().squeeze(1)
        dmin = dmin0.clone()
        if band.numel():
            e = eidx[band]
            a_, b_ = A[e], B[e]
            ab = b_ - a_
            pb = P[band]
            tt = (((pb - a_) * ab).sum(1) / (ab * ab).sum(1).clamp_min(1e-9)).clamp(0, 1)
            dband = ((pb - (a_ + tt[:, None] * ab)) ** 2).sum(1).add(1e-9).sqrt()
            dmin = dmin.index_put((band,), dband)
        inside = (crossings % 2 == 1).float()
        sd = dmin * (2 * inside - 1)
        a = torch.sigmoid(sd / softness)[:, None]
        cur = img[sel]
        img = img.index_put((sel,), cur * (1 - a) + col[None] * a)
    return img


def refine_svg(svg_text: str, dirty: Path, *, iters: int = 30, lr: float = 0.12) -> tuple[str, dict[str, Any]]:
    import torch

    parsed = parse_svg(svg_text)
    paths = parsed["paths"]
    nseg = sum(len(s) for p in paths for s in p["subpaths"])
    if not paths or nseg > MAX_SEGMENTS:
        return svg_text, {"applied": False, "reason": f"segments={nseg}"}
    gw, gh = parsed["size"]
    from score.compare import composite_on_bg

    # target on white paper, like the trace and the scorer (transparent input
    # would otherwise be a black page the curves get pulled toward)
    im = composite_on_bg(Image.open(dirty)).resize((gw, gh), Image.Resampling.LANCZOS).filter(ImageFilter.MedianFilter(3))
    target = torch.tensor(np.asarray(im, dtype=np.float32) / 255.0).reshape(-1, 3)
    ys, xs = torch.meshgrid(torch.arange(gh) + 0.5, torch.arange(gw) + 0.5, indexing="ij")
    grid = (xs.reshape(-1), ys.reshape(-1))
    bg = torch.ones(gw * gh, 3)
    params = [[torch.tensor(s, requires_grad=True) for s in p["subpaths"]] for p in paths]
    init = [[q.detach().clone() for q in p] for p in params]
    fills = [torch.tensor(_hex2rgb(p["fill"])) for p in paths]
    boxes = []
    for p in paths:
        allp = np.concatenate([s.reshape(-1, 2) for s in p["subpaths"]])
        boxes.append((allp[:, 0].min() - 3, allp[:, 1].min() - 3, allp[:, 0].max() + 3, allp[:, 1].max() + 3))
    log_soft = torch.tensor(np.log(0.6), requires_grad=True)
    flat = [q for p in params for q in p]
    opt = torch.optim.Adam([{"params": flat, "lr": lr}, {"params": [log_soft], "lr": 0.05}])

    cache: dict = {}

    def image_loss(refresh: bool = True):
        out = render(params, fills, boxes, log_soft.exp(), grid, bg, cache, refresh)
        return ((out - target) ** 2).mean()

    with torch.no_grad():
        l0 = float(image_loss())
    best = (l0, None)
    for it in range(iters):
        opt.zero_grad()
        li = image_loss(refresh=(it % 10 == 0))
        anchor = sum(((q - q0) ** 2).mean() for q, q0 in zip(flat, (x for p in init for x in p))) / len(flat)
        smooth = 0.0
        for q in flat:
            poly = q[:, :3, :].reshape(-1, 2)
            smooth = smooth + ((torch.roll(poly, -1, 0) - 2 * poly + torch.roll(poly, 1, 0)) ** 2).mean()
        smooth = smooth / len(flat)
        loss = li + 1e-4 * anchor + 1e-5 * smooth
        loss.backward()
        opt.step()
        if float(li.detach()) < best[0]:
            best = (float(li.detach()), [[q.detach().numpy().copy() for q in p] for p in params])
    if best[1] is not None:  # exact re-check of the kept solution (fresh inside/edge cache)
        keep = [[torch.tensor(x) for x in p] for p in best[1]]
        with torch.no_grad():
            out = render(keep, fills, boxes, log_soft.exp(), grid, bg, {}, True)
            best = (float(((out - target) ** 2).mean()), best[1])
    gain = (l0 - best[0]) / max(l0, 1e-12)
    meta = {"applied": False, "loss0": l0, "loss": best[0], "gain": gain, "segments": nseg,
            "softness": float(log_soft.detach().exp())}
    if best[1] is None or gain < MIN_GAIN:
        return svg_text, meta
    meta["applied"] = True
    return write_svg(paths, best[1], (gw, gh)), meta


# ---------------------------------------------------------------- bench engines

def _mk(base: str):
    def eng(row: dict[str, Any], work: Path):
        from refine.bench_engines import get_engines

        svg, meta = get_engines()[base](row, work)
        dirty = work / ("dref" + Path(row["dirty_path"]).suffix)
        shutil.copy(ROOT / row["dirty_path"], dirty)
        out, rm = refine_svg(svg, dirty)
        return out, {**(meta or {}), "refine": rm}
    return eng


try:
    from refine.bench_engines import register

    register("sp_refine", _mk("sp"))
except Exception:  # noqa: BLE001
    pass
