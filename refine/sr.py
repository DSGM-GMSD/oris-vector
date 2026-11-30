"""Inkvec 4x Super-Resolution pre-pass (Logolabs/inkvec-sr-001, Apache-2.0).

MambaIRv2-Small (9.77M params) fine-tuned by LogoLabs on logos/icons/flat art.
Includes a pure-PyTorch Hillis-Steele associative selective scan fallback
(adapted from logolabs/inkvec tools/inkvec_sr/scan.py, Apache-2.0) so it runs
on CPU or non-CUDA environments without `mamba-ssm`.

Weights + arch: checkpoints/inkvec-sr/{logo_sr_x4.pt, mambairv2_arch.py}.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "checkpoints" / "inkvec-sr"
WEIGHTS = PKG_DIR / "logo_sr_x4.pt"
ARCH_PY = PKG_DIR / "mambairv2_arch.py"
ROUTING_SEED = 0x5641_4331
_SCAN_CHUNK = 256
_LOADED: dict[str, Any] = {}


def available() -> bool:
    try:
        import einops  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return WEIGHTS.exists() and ARCH_PY.exists()


def _install_scan() -> str:
    """Install pure-PyTorch Hillis-Steele selective scan if mamba_ssm is absent."""
    if "mamba_ssm.ops.selective_scan_interface" in sys.modules:
        return "already bound"
    try:
        import importlib
        import importlib.util

        spec = importlib.util.find_spec("mamba_ssm")
        if spec is not None and spec.submodule_search_locations:
            pkg = types.ModuleType("mamba_ssm")
            pkg.__path__ = list(spec.submodule_search_locations)
            pkg.__package__ = "mamba_ssm"
            pkg.__spec__ = spec
            sys.modules["mamba_ssm"] = pkg
            importlib.import_module("mamba_ssm.ops.selective_scan_interface")
            return "mamba-ssm CUDA kernel"
    except Exception:  # noqa: BLE001
        sys.modules.pop("mamba_ssm", None)

    import torch
    import torch.nn.functional as F

    def _scan_chunk(a: torch.Tensor, b: torch.Tensor, carry: torch.Tensor):
        b = b.clone()
        b[..., 0, :] = b[..., 0, :] + a[..., 0, :] * carry
        a = a.clone()
        L = a.shape[-2]
        d = 1
        while d < L:
            a_lo, b_lo = a[..., :-d, :], b[..., :-d, :]
            a_hi = a[..., d:, :]
            b[..., d:, :] = b[..., d:, :] + a_hi * b_lo
            a[..., d:, :] = a_hi * a_lo
            d *= 2
        return b, b[..., -1, :]

    def selective_scan_fn(
        u, delta, A, B, C, D=None, z=None, delta_bias=None,
        delta_softplus=False, return_last_state=False,
    ):
        dtype_in = u.dtype
        u = u.float()
        delta = delta.float()
        if delta_bias is not None:
            delta = delta + delta_bias[..., None].float()
        if delta_softplus:
            delta = F.softplus(delta)
        bsz, dim, L = u.shape
        N = A.shape[1]

        def expand(t: torch.Tensor) -> torch.Tensor:
            g = t.shape[1]
            t = t.float().unsqueeze(2).expand(bsz, g, dim // g, N, L)
            return t.reshape(bsz, dim, N, L).permute(0, 1, 3, 2)

        Bx = expand(B)
        Cx = expand(C)
        A = A.float()
        x = A.new_zeros((bsz, dim, N))
        ys = []
        for s in range(0, L, _SCAN_CHUNK):
            e = min(s + _SCAN_CHUNK, L)
            d_ = delta[:, :, s:e]
            a = torch.exp(d_.unsqueeze(-1) * A[None, :, None, :])
            b = d_.unsqueeze(-1) * Bx[:, :, s:e] * u[:, :, s:e].unsqueeze(-1)
            xs, x = _scan_chunk(a, b, x)
            ys.append((xs * Cx[:, :, s:e]).sum(-1))
        y = torch.cat(ys, dim=-1)
        if D is not None:
            y = y + u * D.float()[:, None]
        if z is not None:
            y = y * F.silu(z.float())
        out = y.to(dtype_in)
        return (out, x) if return_last_state else out

    root = types.ModuleType("mamba_ssm")
    ops = types.ModuleType("mamba_ssm.ops")
    iface = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    iface.selective_scan_fn = selective_scan_fn
    iface.selective_scan_ref = selective_scan_fn
    ops.selective_scan_interface = iface
    root.ops = ops
    sys.modules.update({
        "mamba_ssm": root,
        "mamba_ssm.ops": ops,
        "mamba_ssm.ops.selective_scan_interface": iface,
    })
    return "pure-pytorch parallel scan"


def _load(device: str | None = None) -> dict[str, Any]:
    import importlib.util
    import torch

    dev = device or os.environ.get("INKVEC_SR_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev in _LOADED:
        return _LOADED[dev]

    backend = _install_scan()
    spec = importlib.util.spec_from_file_location("mambairv2_arch", ARCH_PY)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    blob = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    net = mod.MambaIRv2(**blob["arch_kwargs"])
    missing, _ = net.load_state_dict({k: v.float() for k, v in blob["state_dict"].items()}, strict=False)
    if missing:
        raise RuntimeError(f"inkvec-sr-001 missing {len(missing)} tensors")
    net = net.to(dev).eval()
    entry = {"net": net, "scale": int(blob["scale"]), "device": dev, "backend": backend}
    _LOADED[dev] = entry
    return entry


def _box_downsample(a: np.ndarray, factor: int = 2) -> np.ndarray:
    f = factor
    h, w = a.shape[0] // f * f, a.shape[1] // f * f
    return a[:h, :w].reshape(h // f, f, w // f, f, -1).mean(axis=(1, 3))


def _flat_mask(img: np.ndarray, tol: float) -> np.ndarray:
    g = img.mean(axis=2)
    lo = hi = g
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            r = np.roll(np.roll(g, dy, 0), dx, 1)
            lo, hi = np.minimum(lo, r), np.maximum(hi, r)
    flat = (hi - lo) < tol
    flat[:1, :] = flat[-1:, :] = flat[:, :1] = flat[:, -1:] = False
    return flat


def _match_flats(hi: np.ndarray, src: np.ndarray, tol: float = 3.0 / 255.0) -> np.ndarray:
    """Restore flat-region source colours safely without blowing up on unimodal backgrounds.

    An unconstrained least-squares affine fit blows up when 90% of flat pixels share
    one background colour (e.g. pale yellow background + dark navy text -> maroon text).
    Clamp slope/offset tightly, and fall back to a small median offset when dynamic
    range across flat pixels is narrow.
    """
    bi = np.asarray(
        Image.fromarray((src.clip(0, 1) * 255).astype(np.uint8)).resize(
            (hi.shape[1], hi.shape[0]), Image.Resampling.BICUBIC
        ),
        np.float64,
    ) / 255.0
    flat = _flat_mask(bi, tol)
    if flat.mean() < 0.01:
        flat = np.ones(bi.shape[:2], bool)
    out = hi.astype(np.float64).copy()
    for c in range(3):
        x, y = hi[..., c][flat], bi[..., c][flat]
        if x.size < 16:
            continue
        p05, p95 = np.percentile(x, [5, 95])
        if p95 - p05 < 0.15 or x.std() < 0.06:
            # Mostly one background tone: apply only a small bounded shift, never extrapolate slope.
            shift = float(np.clip(np.median(y - x), -0.025, 0.025))
            out[..., c] = hi[..., c] + shift
            continue
        A = np.stack([x, np.ones_like(x)], axis=1)
        a, b = np.linalg.lstsq(A, y, rcond=None)[0]
        a = float(np.clip(a, 0.92, 1.08))
        b = float(np.clip(b, -0.04, 0.04))
        out[..., c] = hi[..., c] * a + b
    return out.clip(0, 1).astype(np.float32)


def upscale_array(
    rgb01: np.ndarray,
    *,
    out_scale: int = 2,
    recolour: bool = True,
    tile: int = 128,
    overlap: int = 16,
    device: str | None = None,
) -> np.ndarray:
    """float32 HxWx3 in [0,1] -> upscaled by out_scale (2 or 4, or 1 via box_downsample)."""
    import torch

    entry = _load(device)
    net, s, dev = entry["net"], entry["scale"], entry["device"]
    h, w, _ = rgb01.shape
    pad = 16
    out = np.zeros((h * s, w * s, 3), np.float32)
    acc = np.zeros((h * s, w * s, 1), np.float32)
    step = max(1, tile - overlap)
    ys = list(range(0, max(1, h - overlap), step)) or [0]
    xs = list(range(0, max(1, w - overlap), step)) or [0]

    with torch.no_grad():
        for y in ys:
            for x in xs:
                y1, x1 = min(y + tile, h), min(x + tile, w)
                y0, x0 = max(0, y1 - tile), max(0, x1 - tile)
                patch = torch.from_numpy(
                    np.ascontiguousarray(rgb01[y0:y1, x0:x1], np.float32)
                ).permute(2, 0, 1)[None].to(dev)
                ph_, pw_ = patch.shape[-2:]
                py, px = (-ph_) % pad, (-pw_) % pad
                if py or px:
                    patch = torch.nn.functional.pad(patch, (0, px, 0, py), mode="reflect")
                rng_state = torch.random.get_rng_state()
                cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                try:
                    torch.manual_seed(ROUTING_SEED)
                    pred = net(patch)
                finally:
                    torch.random.set_rng_state(rng_state)
                    if cuda_states is not None:
                        torch.cuda.set_rng_state_all(cuda_states)
                pred = pred.float().clamp(0, 1)[..., : ph_ * s, : pw_ * s]
                pred = pred[0].permute(1, 2, 0).cpu().numpy()
                ph, pw = pred.shape[:2]
                wy = np.minimum(np.arange(ph), ph - 1 - np.arange(ph)) + 1.0
                wx = np.minimum(np.arange(pw), pw - 1 - np.arange(pw)) + 1.0
                wgt = np.minimum(wy[:, None], wx[None, :])[..., None].astype(np.float32)
                out[y0 * s : y0 * s + ph, x0 * s : x0 * s + pw] += pred * wgt
                acc[y0 * s : y0 * s + ph, x0 * s : x0 * s + pw] += wgt

    hi = np.clip(out / np.maximum(acc, 1e-6), 0.0, 1.0)
    factor = s // out_scale
    if factor > 1:
        hi = _box_downsample(hi, factor)
    if recolour:
        hi = _match_flats(hi, rgb01)
    return hi.clip(0, 1).astype(np.float32)


def upscale_image(img: Image.Image, *, out_scale: int = 2, recolour: bool = True, **kw) -> Image.Image:
    from score.compare import composite_on_bg

    rgb = np.asarray(composite_on_bg(img).convert("RGB"), dtype=np.float32) / 255.0
    hi = upscale_array(rgb, out_scale=out_scale, recolour=recolour, **kw)
    return Image.fromarray((hi * 255.0 + 0.5).astype(np.uint8))


def upscale_png(src: Path, dst: Path, *, out_scale: int = 2, recolour: bool = True, **kw) -> Path:
    upscale_image(Image.open(src), out_scale=out_scale, recolour=recolour, **kw).save(dst)
    return dst
