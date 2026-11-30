"""Sub-pixel pre-trace (2026-11-18).

Problem (refine/colorful_ceiling_gap.json): the mosaic is traced straight from
the 256 px dirty JPEG, so outlines follow the pixel staircase ("M80,87l1-4c..."),
and every anti-aliased blend becomes its own sliver. Two fixes, both before
tracing, both cheap:

1. Interior palette. Colours are measured only on flat interior pixels (low local
   variance after a median filter), clustered in Lab and merged (dE < MERGE_DE).
   Edge blends never get a palette slot, so they cannot become slivers. The ink
   colour is measured, not assumed (#000 vs #111 matters: SSIM's luminance term
   is unstable near black, see HANDOFF 2026-11-18).

2. Smooth label upsampling. Every pixel gets its nearest palette label; each
   label's mask is upsampled 4x (bilinear) and Gaussian-smoothed, and the 1024 px
   label map is the per-pixel argmax. Boundaries become sub-pixel smooth curves
   instead of staircases; one-pixel noise islands disappear. The clean 1024 px
   map (exact palette colours) is traced with vtracer 1.0 cutout + the same
   palette and `--simplify`, then the SVG is put back on a 256 px viewport.

Optional `source="init"`: label assignment from the TinyUNet fill-init output
(denoised) instead of the dirty pixels; colours are still measured on the dirty.

2026-11-19 (emoji benchmark, refine/V2_RESULTS.md):
- run_v2 traces this map `stacked` (each shape over the one below, like the
  reference SVGs) instead of `cutout`: no hairline seams between neighbours,
  every visible edge drawn once. Smoothing sigma 1.4.
- Noise-adaptive non-local-means denoise before the palette (DENOISE_K).
- Wide blur bands: a palette colour that is a blend of the two sides can no
  longer fill the band (FAR_AVAIL); it used to leave beads along every edge.
- Colours re-measured on the colour clean-up model's output (CLEAN_MODEL).

2026-11-19 (later): palette merging by intermix (MERGE_MODE "mixed"): close
colours that form their own regions are no longer merged. Clean emoji_dev
SSIM 0.980 -> 0.991. Colour model round 3 (emoji + procedural random colours).
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCALE = 4
MIN_WORK = 384
MERGE_DE = 12.0
# Palette merging (2026-11-19). Two clusters closer than MERGE_DE used to merge
# always, which erased real colours a few units apart (a #e0e0e0 body into white
# paper, a lantern's two reds, a skull's pale blue). Now they merge only if
# closer than MERGE_ALWAYS, or if their interior pixels are intermixed (noise or
# posterisation splitting one colour: many interior pixels of one have an
# interior neighbour of the other). Distinct regions meet only through edge
# pixels, which are not interior, so they stay apart. MERGE_MODE="always"
# restores the old behaviour.
MERGE_MODE = "mixed"
MERGE_ALWAYS = 3.0
MERGE_MIX = 0.15
SPECKLE_PX = 12       # pieces this small (interior px, work resolution) are speckle
SPECKLE_FRAC = 0.0    # speckle test off: on degraded dev it stopped merging real noise (objects 10.8 -> 21.7)
PAPER_BORDER = 0.02   # share of the image border a paper-coloured cluster must cover
MIN_PX = 30           # in "mixed" mode a colour with this many interior px is kept
                      # whatever its share (a flag's blue border: 144 px = 0.12 %)
MIN_SHARE = 0.0015  # palette entries below 0.15% of interior pixels are dropped
MAX_COLORS = 12
# Palette colours that sit between two others (grey between ink and paper) need a
# wider flat window to count as interior: in a wide blur band the ramp is flat
# enough at 5x5 and the band would otherwise turn into beads of the middle colour
# along every edge (each bead is an extra object and a wobble in the outline).
BLEND_WIN = 0
FAR_AVAIL = True
# Noise-adaptive denoise (non-local means) before the palette, strength DENOISE_K x
# the measured noise; inputs measuring below NOISE_MIN are left alone.
DENOISE_K = 1.0
NOISE_MIN = 2.0
# Corner-aware refit of the traced curves (refine/refit.py).
REFIT = False
# Tracing stage for the clean map: "vtracer" (vtracer1 stacked) or "inkvec"
# (refine/inkvec_trace.py: sub-pixel boundaries, MDL node counts, primitives).
TRACER = "inkvec"  # falls back to vtracer when the inkvec binary is missing
# Colour clean-up model (refine/color_clean.py): "off", "labels" (model output
# decides the boundaries, colours still measured on the denoised input),
# "recolor" (boundaries as without the model, each colour re-measured on the
# model output), "labels+recolor", or "full" (model output replaces the input).
CLEAN_MODEL = "recolor"
# The model was trained on degraded input only and shifts colours a little on a
# clean export; it runs only when the input's edges are soft: edge spread (pixels
# with gradient > 4 per pixel with gradient > 20) >= MODEL_MIN_SPREAD. Emoji
# dev+test: clean renders 1.6..3 (95%), degraded median 10.6.
MODEL_MIN_SPREAD = 2.5
RECOLOR_MIN_DE = 4.0  # re-measured colours closer than this (Lab dE) keep the original


# ---------------------------------------------------------------- colour utils

def rgb2lab(rgb: np.ndarray) -> np.ndarray:
    from skimage.color import rgb2lab as _r

    return _r(np.clip(rgb, 0, 255).astype(np.float64) / 255.0)


def lab2rgb(lab: np.ndarray) -> np.ndarray:
    from skimage.color import lab2rgb as _l

    return np.clip(_l(lab) * 255.0, 0, 255)


def _hex(c: np.ndarray) -> str:
    r, g, b = (int(round(float(v))) for v in c)
    return f"#{r:02x}{g:02x}{b:02x}"


def _kmeans(x: np.ndarray, k: int, iters: int = 15, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # k-means++ init
    c = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d = np.min(((x[:, None, :] - np.array(c)[None]) ** 2).sum(-1), axis=1)
        if d.sum() <= 0:
            break
        c.append(x[rng.choice(len(x), p=d / d.sum())])
    c = np.array(c)
    for _ in range(iters):
        lab = np.argmin(((x[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        for j in range(len(c)):
            m = lab == j
            if m.any():
                c[j] = x[m].mean(0)
    lab = np.argmin(((x[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
    return c, lab


def interior_mask(rgb: np.ndarray, thr: float = 3.5, win: int = 5) -> np.ndarray:
    """Flat pixels: local Lab std (win x win) below thr on every channel-sum."""
    from scipy.ndimage import uniform_filter

    lab = rgb2lab(rgb)
    var = np.zeros(rgb.shape[:2])
    for ch in range(3):
        m = uniform_filter(lab[..., ch], win)
        m2 = uniform_filter(lab[..., ch] ** 2, win)
        var += np.maximum(m2 - m * m, 0)
    return np.sqrt(var) < thr


def _merge_always(centers: np.ndarray, w: np.ndarray) -> tuple[list, list]:
    cs = [c for c in centers]
    ws = [x for x in w]
    while len(cs) > 1:
        best = None
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                d = float(np.linalg.norm(cs[i] - cs[j]))
                if best is None or d < best[0]:
                    best = (d, i, j)
        if best[0] >= MERGE_DE:
            break
        _, i, j = best
        tot = ws[i] + ws[j]
        cs[i] = (cs[i] * ws[i] + cs[j] * ws[j]) / max(tot, 1e-9)
        ws[i] = tot
        del cs[j], ws[j]
    return cs, ws


def _merge_mixed(centers: np.ndarray, lab_img: np.ndarray, inner: np.ndarray) -> tuple[list, list]:
    """Agglomerative merge of k-means centres over ALL interior pixels.

    A pair closer than MERGE_DE merges if closer than MERGE_ALWAYS, or if it is
    one colour split by noise: the smaller cluster lies mostly in speckles
    (connected pieces of <= SPECKLE_PX interior pixels) that touch the other
    (adjacency / its size > MERGE_MIX). A real feature of a close colour (grains
    of rice, a window, a stripe) forms solid pieces and stays, even where heavy
    blur makes its interior pixels touch the neighbour's. Then paper: a cluster
    closer than MERGE_DE to the background (the cluster most frequent on the
    image border) that itself covers >= PAPER_BORDER of the border is paper too
    (JPEG blocks of a tinted page)."""
    from scipy.ndimage import label as cc_label

    K = len(centers)
    li = lab_img[inner]
    lbl = np.argmin(((li[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
    full = np.full(inner.shape, -1, np.int32)
    full[inner] = lbl
    cnt = np.bincount(lbl, minlength=K).astype(float)
    sums = np.zeros((K, 3))
    np.add.at(sums, lbl, li)
    adj = np.zeros((K, K))
    for a, b in ((full[:, :-1], full[:, 1:]), (full[:-1, :], full[1:, :])):
        m = (a >= 0) & (b >= 0) & (a != b)
        np.add.at(adj, (a[m], b[m]), 1.0)
    adj = adj + adj.T
    alive = [k for k in range(K) if cnt[k] > 0]
    cen = {k: sums[k] / cnt[k] for k in alive}
    speck: dict[int, float] = {}

    def speckle_frac(k: int) -> float:
        if k not in speck:
            lab_cc, n = cc_label(full == k)
            if n == 0:
                speck[k] = 0.0
            else:
                sizes = np.bincount(lab_cc.ravel())[1:]
                speck[k] = float(sizes[sizes <= SPECKLE_PX].sum() / max(sizes.sum(), 1))
        return speck[k]

    def do_merge(i: int, j: int) -> None:
        sums[i] += sums[j]
        cnt[i] += cnt[j]
        adj[i, :] += adj[j, :]
        adj[:, i] += adj[:, j]
        adj[i, i] = 0
        adj[j, :] = 0
        adj[:, j] = 0
        cen[i] = sums[i] / cnt[i]
        full[full == j] = i
        speck.pop(i, None)
        alive.remove(j)

    while len(alive) > 1:
        best = None
        for x in range(len(alive)):
            for y in range(x + 1, len(alive)):
                i, j = alive[x], alive[y]
                d = float(np.linalg.norm(cen[i] - cen[j]))
                if d >= MERGE_DE:
                    continue
                ok = d < MERGE_ALWAYS
                if not ok:
                    small = i if cnt[i] <= cnt[j] else j
                    mix = adj[i, j] / max(cnt[small], 1.0)
                    ok = mix > MERGE_MIX and speckle_frac(small) > SPECKLE_FRAC
                if ok and (best is None or d < best[0]):
                    best = (d, i, j)
        if best is None:
            break
        _, i, j = best
        do_merge(i, j)
    # paper split into blocks
    border = np.concatenate([full[0], full[-1], full[:, 0], full[:, -1]])
    border = border[border >= 0]
    if border.size:
        bc = np.bincount(border, minlength=K).astype(float) / border.size
        bg = int(np.argmax(bc))
        for k in list(alive):
            if k != bg and k in alive and bc[k] >= PAPER_BORDER and np.linalg.norm(cen[k] - cen[bg]) < MERGE_DE:
                do_merge(bg, k)
    return [cen[k] for k in alive], [cnt[k] for k in alive]


def interior_palette(rgb: np.ndarray, *, max_colors: int = MAX_COLORS) -> dict[str, Any]:
    """Palette of the colours a designer used, from interior pixels only."""
    inner = interior_mask(rgb)
    if inner.sum() < 200:  # extremely busy image: fall back to everything
        inner = np.ones(rgb.shape[:2], bool)
    lab_img = rgb2lab(rgb)
    lab = lab_img[inner]
    rng = np.random.default_rng(0)
    sub = lab[rng.choice(len(lab), size=min(len(lab), 6000), replace=False)]
    centers, lbl = _kmeans(sub, min(16, max(2, len(sub) // 50)))
    if MERGE_MODE == "mixed":
        cs, ws = _merge_mixed(np.asarray(centers), lab_img, inner)
    else:
        cs, ws = _merge_always(centers, np.bincount(lbl, minlength=len(centers)).astype(float))
    ws_arr = np.array(ws)
    keep = ws_arr / ws_arr.sum() >= MIN_SHARE
    if MERGE_MODE == "mixed":
        # small but real colours survive; a blur band between two colours (pink
        # between red and white) does not, however many pixels it has
        # (tested in RGB: blur mixes RGB, and an RGB mix of red and white is not
        # on the Lab segment between them)
        small_ok = ws_arr >= MIN_PX
        if small_ok.any() and len(cs) >= 3:
            crgb = lab2rgb(np.array(cs)[None])[0]
            blend = np.zeros(len(cs), bool)
            for c in np.where(small_ok & (ws_arr / ws_arr.sum() < MIN_SHARE))[0]:
                for a in range(len(cs)):
                    for b in range(a + 1, len(cs)):
                        if c in (a, b) or ws_arr[a] <= ws_arr[c] or ws_arr[b] <= ws_arr[c]:
                            continue
                        ab = crgb[b] - crgb[a]
                        t = float(np.dot(crgb[c] - crgb[a], ab) / max(np.dot(ab, ab), 1e-9))
                        if 0.05 < t < 0.95 and np.linalg.norm(crgb[a] + t * ab - crgb[c]) < 14.0:
                            blend[c] = True
            small_ok &= ~blend
        keep |= small_ok
    cs = [c for c, k in zip(cs, keep) if k]
    ws_arr = ws_arr[keep]
    order = np.argsort(-ws_arr)[:max_colors]
    cs_lab = np.array([cs[i] for i in order])
    share = ws_arr[order] / ws_arr.sum()
    keep = drop_phantom_blends(rgb, cs_lab, share)
    cs_lab, share = cs_lab[keep], share[keep] / share[keep].sum()
    return {"lab": cs_lab, "rgb": lab2rgb(cs_lab[None])[0], "share": share.tolist()}


def drop_phantom_blends(rgb: np.ndarray, lab_pal: np.ndarray, share: np.ndarray,
                        blend_de: float = 8.0, thin_keep: float = 0.15) -> np.ndarray:
    """Drop palette entries that are an edge blend of two others AND only occur
    as thin bands (blur halos between two real colours). Legit in-between colours
    (an orange next to red and yellow) form solid regions and survive."""
    from scipy.ndimage import binary_erosion

    n = len(lab_pal)
    keep = np.ones(n, bool)
    if n < 3:
        return keep
    lab = rgb2lab(rgb)
    lbl = np.argmin(((lab[:, :, None, :] - lab_pal[None, None]) ** 2).sum(-1), axis=2)
    for c in range(n):
        is_blend = False
        for a in range(n):
            for b in range(a + 1, n):
                if c in (a, b) or share[a] < share[c] or share[b] < share[c]:
                    continue
                ab = lab_pal[b] - lab_pal[a]
                t = float(np.dot(lab_pal[c] - lab_pal[a], ab) / max(np.dot(ab, ab), 1e-9))
                if 0.08 < t < 0.92 and np.linalg.norm(lab_pal[a] + t * ab - lab_pal[c]) < blend_de:
                    is_blend = True
        if not is_blend:
            continue
        m = lbl == c
        if m.sum() == 0 or binary_erosion(m, iterations=2).sum() / m.sum() < thin_keep:
            keep[c] = False
    return keep


def blend_triples(plab: np.ndarray, blend_de: float = 8.0) -> list[tuple[int, int, int]]:
    """(c, a, b): palette entry c lies on the Lab segment between a and b."""
    n = len(plab)
    out = []
    for c in range(n):
        for a in range(n):
            for b in range(a + 1, n):
                if c in (a, b):
                    continue
                ab = plab[b] - plab[a]
                t = float(np.dot(plab[c] - plab[a], ab) / max(np.dot(ab, ab), 1e-9))
                if 0.08 < t < 0.92 and np.linalg.norm(plab[a] + t * ab - plab[c]) < blend_de:
                    out.append((c, a, b))
    return out


def blend_colours(plab: np.ndarray, blend_de: float = 8.0) -> np.ndarray:
    """Palette entries that lie on the Lab segment between two other entries."""
    n = len(plab)
    out = np.zeros(n, bool)
    for c in range(n):
        for a in range(n):
            for b in range(a + 1, n):
                if c in (a, b):
                    continue
                ab = plab[b] - plab[a]
                t = float(np.dot(plab[c] - plab[a], ab) / max(np.dot(ab, ab), 1e-9))
                if 0.08 < t < 0.92 and np.linalg.norm(plab[a] + t * ab - plab[c]) < blend_de:
                    out[c] = True
    return out


def _blend_aware_interior(colour_ref: np.ndarray, plab: np.ndarray, base: np.ndarray) -> np.ndarray:
    inner = interior_mask(colour_ref)
    if BLEND_WIN and len(plab) >= 3:
        bl = blend_colours(plab)
        if bl.any():
            wide = interior_mask(colour_ref, win=BLEND_WIN)
            is_bl = bl[base]
            inner = np.where(is_bl, inner & wide, inner)
    return inner


def edge_spread(img: Image.Image) -> float:
    from scipy import ndimage as ndi

    lum = np.asarray(img.convert("L"), dtype=np.float32)
    g = np.hypot(ndi.sobel(lum, 0), ndi.sobel(lum, 1)) / 8.0
    return float((g > 4).sum() / max(int((g > 20).sum()), 1))


def estimate_noise(img: Image.Image) -> float:
    """Noise std (0..255) measured on the flattest half of the image: residual
    against a 5x5 median. Tracks added Gaussian noise on PNGs; JPEG inputs read
    lower because the encoder already removed much of it."""
    a = np.asarray(img, np.float32)
    m = np.asarray(img.filter(ImageFilter.MedianFilter(5)), np.float32)
    gy, gx = np.gradient(m.mean(-1))
    g = np.hypot(gx, gy)
    flat = g <= np.percentile(g, 50)
    r = (a - m)[flat]
    return float(np.sqrt(np.mean(r ** 2))) if r.size else 0.0


def denoise(img: Image.Image, k: float | None = None) -> tuple[Image.Image, float]:
    from skimage.restoration import denoise_nl_means

    k = DENOISE_K if k is None else k
    sig = estimate_noise(img)
    if k <= 0 or sig < NOISE_MIN:
        return img, sig
    a = np.asarray(img, np.float32) / 255.0
    d = denoise_nl_means(a, h=k * sig / 255.0, sigma=sig / 255.0, patch_size=5, patch_distance=6,
                         fast_mode=True, channel_axis=-1)
    return Image.fromarray(np.clip(d * 255.0 + 0.5, 0, 255).astype(np.uint8)), sig


def recolour(labels: np.ndarray, prgb: np.ndarray, ref: Image.Image, erode: int = 2) -> np.ndarray:
    """Each label's colour re-measured as the median of `ref` over the label's
    interior (eroded so edge blends do not count). Degradations shift colours
    (a yellow hand reads olive); the clean-up model restores them."""
    from scipy.ndimage import binary_erosion

    a = np.asarray(ref.convert("RGB"), np.float32)
    out = prgb.copy()
    for k in range(len(prgb)):
        m = labels == k
        mi = binary_erosion(m, iterations=erode)
        if mi.sum() >= 12:
            m = mi
        if m.sum() >= 4:
            c = np.median(a[m], axis=0)
            # small shifts are noise, not a correction; near black they also
            # trip SSIM's unstable luminance term (#010101 vs #010202: -0.018)
            if np.linalg.norm(rgb2lab(c[None])[0] - rgb2lab(prgb[k][None])[0]) >= RECOLOR_MIN_DE:
                out[k] = c
    return out


def _border_label(labels: np.ndarray) -> int:
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return int(np.bincount(border).argmax())


# ---------------------------------------------------------------- label map

def smooth_label_upsample(labels: np.ndarray, n: int, scale: int = SCALE, sigma: float = 1.0) -> np.ndarray:
    """Upsample a label map with smooth (sub-pixel) boundaries.

    sigma is in source pixels; each label's indicator is bilinearly upsampled,
    blurred, and the argmax taken at the target resolution.
    """
    from scipy.ndimage import gaussian_filter

    h, w = labels.shape
    H, W = h * scale, w * scale
    best = np.full((H, W), -1.0, dtype=np.float32)
    out = np.zeros((H, W), dtype=np.int32)
    for k in range(n):
        m = (labels == k).astype(np.float32)
        if not m.any():
            continue
        up = np.asarray(Image.fromarray(m).resize((W, H), Image.Resampling.BILINEAR), dtype=np.float32)
        up = gaussian_filter(up, sigma * scale)
        better = up > best
        best[better] = up[better]
        out[better] = k
    return out


def assign_labels(src: np.ndarray, plab: np.ndarray, colour_ref: np.ndarray, radius: int = 3) -> np.ndarray:
    """Nearest-palette labels, but an edge pixel may only take a label that occurs
    on interior pixels within `radius` px. An anti-aliased blend between yellow
    and pink can then never become a white seam just because white is nearer in
    Lab than either neighbour."""
    from scipy.ndimage import binary_dilation

    lab = rgb2lab(src)
    d = ((lab[:, :, None, :] - plab[None, None]) ** 2).sum(-1)
    base = np.argmin(d, axis=2)
    inner = interior_mask(colour_ref)
    avail = np.zeros(d.shape, bool)
    st = np.ones((2 * radius + 1, 2 * radius + 1), bool)
    for k in range(len(plab)):
        avail[..., k] = binary_dilation(inner & (base == k), structure=st)
    none = ~avail.any(-1)
    d = np.where(avail, d, np.inf)
    lbl = np.argmin(d, axis=2)
    lbl[none] = base[none]
    return lbl


def coverage_fields(src: np.ndarray, plab: np.ndarray, colour_ref: np.ndarray, radius: int = 3) -> np.ndarray:
    """Per-pixel coverage of each palette colour (H, W, K), summing to 1.

    Interior pixels belong 100% to their colour. An edge pixel is explained as a
    mix of the two palette colours (available nearby) whose connecting segment in
    Lab passes closest to it; the position along the segment is the coverage.
    A purple/green anti-alias blend is therefore split between purple and green
    instead of being mislabelled as the pink or teal that happens to be closest.
    """
    from scipy.ndimage import binary_dilation

    lab = rgb2lab(src)
    H, W, _ = lab.shape
    K = len(plab)
    d1 = ((lab[:, :, None, :] - plab[None, None]) ** 2).sum(-1)
    base = np.argmin(d1, axis=2)
    inner = _blend_aware_interior(colour_ref, plab, base)
    avail = np.zeros((H, W, K), bool)
    st = np.ones((2 * radius + 1, 2 * radius + 1), bool)
    for k in range(K):
        avail[..., k] = binary_dilation(inner & (base == k), structure=st)
    none = ~avail.any(-1)
    if FAR_AVAIL and none.any():
        # Wide blur band (heavier than 2*radius): the middle of the band is far
        # from every interior, so every colour used to be allowed there, and the
        # band turned into beads of whatever palette colour sits between its two
        # sides (grey between ink and paper). Thin features have no interior
        # either (a white stripe between red and blue, a dark line on green) and
        # must stay possible, so only a colour that is a Lab blend of two colours
        # whose interiors are near (A, B within `radius` of the nearest
        # interior), while its own interior is not, is ruled out.
        from scipy.ndimage import distance_transform_edt

        dist = np.stack([distance_transform_edt(~(inner & (base == k))) if (inner & (base == k)).any()
                         else np.full((H, W), np.inf) for k in range(K)], -1)
        near = dist <= dist.min(-1, keepdims=True) + radius
        avail[none] = True
        for c, a, b in blend_triples(plab):
            bad = none & near[..., a] & near[..., b] & ~near[..., c]
            avail[bad, c] = False
        none = np.zeros((H, W), bool)
    avail[none] = True  # isolated pixel: every colour allowed
    best_d = np.where(avail, d1, np.inf)
    fa = np.argmin(best_d, axis=2)
    fb = fa.copy()
    ft = np.zeros((H, W))
    best = np.min(best_d, axis=2)
    for a in range(K):
        for b in range(a + 1, K):
            v = plab[b] - plab[a]
            vv = float(np.dot(v, v))
            if vv < 1e-9:
                continue
            t = np.clip(((lab - plab[a]) @ v) / vv, 0.0, 1.0)
            dist = ((lab - (plab[a] + t[..., None] * v)) ** 2).sum(-1)
            ok = avail[..., a] & avail[..., b] & (dist < best - 1e-6)
            best = np.where(ok, dist, best)
            fa = np.where(ok, a, fa)
            fb = np.where(ok, b, fb)
            ft = np.where(ok, t, ft)
    fields = np.zeros((H, W, K), np.float32)
    ii, jj = np.indices((H, W))
    fields[ii, jj, fa] += (1.0 - ft).astype(np.float32)
    fields[ii, jj, fb] += ft.astype(np.float32)
    interior = inner & ~none
    fields[interior] = 0.0
    fields[interior, base[interior]] = 1.0
    return fields


def upsample_fields(fields: np.ndarray, scale: int = SCALE, sigma: float = 0.6) -> np.ndarray:
    """Bilinear-upsample coverage fields, light blur, argmax -> hi-res label map.
    The 0.5-coverage iso-line becomes the boundary, at sub-pixel precision."""
    from scipy.ndimage import gaussian_filter

    H, W, K = fields.shape
    best = np.full((H * scale, W * scale), -1.0, np.float32)
    out = np.zeros((H * scale, W * scale), np.int32)
    for k in range(K):
        f = fields[..., k]
        if f.max() <= 0:
            continue
        up = np.asarray(Image.fromarray(f).resize((W * scale, H * scale), Image.Resampling.BILINEAR), np.float32)
        if sigma > 0:
            up = gaussian_filter(up, sigma * scale)
        m = up > best
        best[m] = up[m]
        out[m] = k
    return out


def build_clean_map(
    dirty: Path,
    *,
    mono_bg_white: bool = True,
    label_source: Path | None = None,
    sigma: float = 1.0,
    scale: int | None = None,
    max_colors: int | None = None,
) -> dict[str, Any]:
    """Return clean high-res RGB (exact palette colours) + palette hex list.

    Works at the input's own resolution and aspect (long side clamped to
    256..1024 px): a 736 px logo keeps its 4 px outlines and its lettering
    instead of being squeezed to 256 px, where they turn into blends that never
    get a palette slot. Inputs smaller than MIN_WORK are upsampled to it.
    `scale` (auto) brings the traced map to >= ~1024 px.
    """
    # Transparent pixels are stored as black under a zero alpha. convert("RGB")
    # turns that into a black page and a dark fringe, and the tracer then draws
    # both. Scoring already flattens the same files onto white paper
    # (score.compare.composite_on_bg); do it here too, before the palette.
    from score.compare import composite_on_bg

    img = composite_on_bg(Image.open(dirty))
    model_img = None
    if CLEAN_MODEL != "off" and label_source is None:
        from refine.color_clean import MAX_SIDE, available, clean_image

        if available() and max(img.size) <= MAX_SIDE and edge_spread(img) >= MODEL_MIN_SPREAD:
            model_img = clean_image(img)
    recolor_img = model_img if CLEAN_MODEL in ("recolor", "labels+recolor") else None
    if CLEAN_MODEL == "recolor":
        model_img = None
    # The palette is measured on the input as it came (non-local means wipes the
    # interior of thin lines: a flag's blue border, a grey outline, and their
    # colour then never gets a palette slot); the denoised copy only decides
    # which colour each pixel takes.
    pal_img = img
    if CLEAN_MODEL == "full" and model_img is not None:
        img, noise = model_img, 0.0
        pal_img = img
        model_img = None
    else:
        img, noise = denoise(img)
    W0, H0 = img.size
    m = max(W0, H0)
    # small inputs are upsampled to a 384 px long side first: interior-pixel
    # statistics and coverage fields need a few pixels per feature
    # (logo10 SSIM 0.908 at 256 -> 0.925 at 384; 512 adds nothing)
    f = MIN_WORK / m if m < MIN_WORK else (1024.0 / m if m > 1024 else 1.0)
    work = (max(1, round(W0 * f)), max(1, round(H0 * f)))
    if work != img.size:
        img = img.resize(work, Image.Resampling.LANCZOS)
        pal_img = pal_img.resize(work, Image.Resampling.LANCZOS)
    if scale is None:
        scale = max(2, int(np.ceil(1024.0 / max(work))))
    den = img.filter(ImageFilter.MedianFilter(3))
    rgb = np.asarray(den, dtype=np.float32)
    rgb_pal = rgb if pal_img is img else np.asarray(pal_img.filter(ImageFilter.MedianFilter(3)), dtype=np.float32)
    pal = interior_palette(rgb_pal, max_colors=MAX_COLORS if max_colors is None else max_colors)
    plab, prgb = pal["lab"], pal["rgb"].copy()
    src = rgb
    if label_source is not None or model_img is not None:
        s = Image.open(label_source).convert("RGB") if label_source is not None else model_img
        if s.size != work:
            s = s.resize(work, Image.Resampling.LANCZOS)
        src = np.asarray(s, dtype=np.float32)
    fields = coverage_fields(src, plab, rgb)
    labels = np.argmax(fields, axis=2)
    bg = _border_label(labels)
    if recolor_img is not None:
        prgb = recolour(labels, prgb, recolor_img.resize(work, Image.Resampling.LANCZOS))
    # paper -> white when the background is light (training degradations tint
    # the paper; GT is transparent). Dark backgrounds are kept.
    if mono_bg_white and lab2rgb(plab[bg][None])[0].mean() > 190:
        prgb[bg] = np.array([255.0, 255.0, 255.0])
    hi = upsample_fields(fields, scale=scale, sigma=sigma * 0.6)
    out = prgb[hi].astype(np.uint8)
    hexes = []
    for c in prgb:
        hx = _hex(c)
        if hx not in hexes:
            hexes.append(hx)
    return {"rgb_hi": out, "palette": hexes, "share": pal["share"], "bg_index": bg, "n_colors": len(hexes),
            "work_size": work, "scale": scale, "noise": round(noise, 2),
            "model": CLEAN_MODEL if (recolor_img is not None or model_img is not None) else "off"}


def _to_viewport(svg_text: str, work: tuple[int, int], scale: int) -> str:
    """Hi-res traced coordinates on a viewport of the working size (aspect kept)."""
    import re

    w, h = work
    return re.sub(
        r'<svg([^>]*?)width="\d+(?:\.\d+)?"\s+height="\d+(?:\.\d+)?"',
        rf'<svg\1width="{w}" height="{h}" viewBox="0 0 {w * scale} {h * scale}"',
        svg_text,
        count=1,
    )


def subpixel_trace(
    dirty: Path,
    out_svg: Path,
    *,
    label_source: Path | None = None,
    sigma: float = 1.0,
    simplify: float | None = 2.0,
    filter_speckle: int | None = None,
    hierarchical: str = "cutout",
    refit: bool | None = None,
    max_colors: int | None = None,
    extra_args: tuple[str, ...] = (),
) -> dict[str, Any]:
    from refine.run_vtracer1_whitebg import VTRACER1

    import subprocess

    cm = build_clean_map(dirty, label_source=label_source, sigma=sigma, max_colors=max_colors)
    # Speckle and simplify tolerances are defined in pixels of the ORIGINAL input
    # (noise islands and JPEG wobble live at that scale): speckle 4 px, simplify
    # 0.5 px for the default 2.0. A 736 px logo keeps 2-3 px letter strokes; a
    # 256 px icon upsampled to the 384 px work size gets the same relative cleanup.
    up = max(cm["work_size"]) / max(Image.open(dirty).size) * cm["scale"]  # hi px per input px
    if filter_speckle is None:
        filter_speckle = max(4, round(4 * up))
    if simplify:
        simplify = simplify / 4.0 * up
    from refine.inkvec_trace import available as _iv_ok

    if TRACER == "inkvec" and _iv_ok():
        from refine.inkvec_trace import TRACE_SIDE, aa_map, trace_png

        orig_long = max(Image.open(dirty).size)
        trace_side = TRACE_SIDE if orig_long <= 384 else min(512, orig_long)
        with tempfile.TemporaryDirectory() as td:
            png = Path(td) / "clean_aa.png"
            aa = aa_map(cm["rgb_hi"], side=trace_side)
            aa.save(png)
            tr = trace_png(png, Path(td) / "iv.svg", palette=cm["palette"], extra=extra_args)
            svg = (Path(td) / "iv.svg").read_text(encoding="utf-8")
        w, h = cm["work_size"]
        svg = re.sub(r'(<svg[^>]*?)\swidth="[^"]*"\s+height="[^"]*"', rf'\1 width="{w}" height="{h}"', svg, count=1)
        Path(out_svg).write_text(svg, encoding="utf-8")
        return {"palette": cm["palette"], "n_colors": cm["n_colors"], "work_size": list(cm["work_size"]),
                "scale": cm["scale"], "noise": cm["noise"], "model": cm["model"], "tracer": "inkvec",
                "trace_size": list(aa.size)}
    with tempfile.TemporaryDirectory() as td:
        png = Path(td) / "clean_hi.png"
        Image.fromarray(cm["rgb_hi"]).save(png)
        raw = Path(td) / "raw.svg"
        cmd = [VTRACER1, "--input", str(png), "--output", str(raw), "--hierarchical", hierarchical,
               "--mode", "spline", "--filter-speckle", str(filter_speckle), "--color-precision", "8",
               "--path-precision", "2", "--palette", ",".join(cm["palette"])]
        if simplify:
            cmd += ["--simplify", str(simplify)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not raw.exists():
            raise RuntimeError(f"vtracer1 failed: {p.stderr[-300:]}")
        traced = raw.read_text(encoding="utf-8")
        refit_stats = None
        if REFIT if refit is None else refit:
            from refine.refit import refit_svg

            traced, refit_stats = refit_svg(traced, up)
        svg = _to_viewport(traced, cm["work_size"], cm["scale"])
    Path(out_svg).write_text(svg, encoding="utf-8")
    return {"palette": cm["palette"], "n_colors": cm["n_colors"], "work_size": list(cm["work_size"]),
            "scale": cm["scale"], "noise": cm["noise"], "model": cm["model"], "refit": refit_stats}


# ---------------------------------------------------------------- bench engines

def _anon(row: dict[str, Any], work: Path) -> Path:
    src = ROOT / row["dirty_path"]
    dst = work / ("input" + src.suffix)
    shutil.copy(src, dst)
    return dst


def _init_png(dirty: Path, work: Path, native: bool = False) -> Path:
    import torch

    from refine.run_init_then_trace import _load_init_model, init_clean_png

    dev = torch.device("cpu")
    model, msize = _load_init_model(ROOT / "checkpoints" / "init-fill" / "best.pt", dev)
    out = work / "init.png"
    init_clean_png(model, dirty, out, model_size=256 if native else msize, out_size=256, device=dev)
    return out


def _mk(sigma: float, simplify: float | None, use_init: bool = False, native: bool = False):
    def eng(row: dict[str, Any], work: Path):
        d = _anon(row, work)
        src = _init_png(d, work, native) if use_init else None
        meta = subpixel_trace(d, work / "out.svg", label_source=src, sigma=sigma, simplify=simplify)
        return (work / "out.svg").read_text(encoding="utf-8"), meta
    return eng


try:
    from refine.bench_engines import register

    register("sp", _mk(1.0, 2.0))
    register("sp_simp1", _mk(1.0, 1.0))
    register("sp_simp3", _mk(1.0, 3.0))
    register("sp_nosimp", _mk(1.0, None))
    register("sp_s07", _mk(0.7, 2.0))
    register("sp_s14", _mk(1.4, 2.0))
    register("sp_simp4", _mk(1.0, 4.0))
    register("sp_init", _mk(1.0, 2.0, use_init=True))
    register("sp_init_native", _mk(1.0, 2.0, use_init=True, native=True))
except Exception:  # noqa: BLE001
    pass
