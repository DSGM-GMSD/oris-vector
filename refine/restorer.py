"""Image restorer pre-pass (default: NAFNetRestorer v2.1, 6.9M params, trained on blur+tinted+JPEG+type).

Default weights: checkpoints/restorer-v2/restorer_v2_1.onnx (fallback:
checkpoints/restorer-v2/restorer_v2.onnx, then Inkvec's 19.7M ConvNeXt U-Net at
checkpoints/inkvec-restorer/restorer.onnx). Override with env var
RESTORER_WEIGHTS=/path/to/model.onnx.

ONNX contract: input "image" float32 [1,3,H,W] in [0,1], output "restored" same shape.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_V2_1 = ROOT / "checkpoints" / "restorer-v2" / "restorer_v2_1.onnx"
WEIGHTS_V2 = ROOT / "checkpoints" / "restorer-v2" / "restorer_v2.onnx"
WEIGHTS_INKVEC = ROOT / "checkpoints" / "inkvec-restorer" / "restorer.onnx"
WEIGHTS_URL = (
    "https://github.com/DSGM-GMSD/oris-vector/releases/download/v0.1.0/restorer_v2_1.onnx"
)
WEIGHTS = (
    WEIGHTS_V2_1 if WEIGHTS_V2_1.exists()
    else (WEIGHTS_V2 if WEIGHTS_V2.exists() else WEIGHTS_INKVEC)
)
TILE, OVERLAP, SNAP = 128, 32, 6 / 255.0
_SESS_CACHE: dict[str, object] = {}


def ensure_weights(url: str = WEIGHTS_URL, dst: Path = WEIGHTS_V2_1) -> Path:
    """Download restorer_v2_1.onnx on demand if missing and downloads are allowed."""
    import os
    import urllib.request

    if dst.exists():
        return dst
    if os.environ.get("ORIS_NO_DOWNLOAD", "").strip().lower() in ("1", "true", "yes"):
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".onnx.part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)
    return dst


def _weights_path() -> Path:
    import os

    env = os.environ.get("RESTORER_WEIGHTS", "").strip()
    if env:
        return Path(env)
    if WEIGHTS_V2_1.exists():
        return WEIGHTS_V2_1
    if WEIGHTS_V2.exists():
        return WEIGHTS_V2
    if WEIGHTS_INKVEC.exists():
        return WEIGHTS_INKVEC
    try:
        return ensure_weights()
    except Exception:  # noqa: BLE001
        return WEIGHTS_V2_1


def available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return _weights_path().exists()


def _pick_provider(large: bool) -> str:
    import os
    import onnxruntime as ort

    req = os.environ.get("RESTORER_PROVIDER", "auto").strip().lower()
    avail = set(ort.get_available_providers())
    if req == "cpu":
        return "cpu"
    if req == "cuda" and "CUDAExecutionProvider" in avail:
        return "cuda"
    if req == "dml" and "DmlExecutionProvider" in avail:
        return "dml"
    if req == "auto":
        if "CUDAExecutionProvider" in avail:
            return "cuda"
        # Measured on Windows iGPU: 6.9M NAFNetRestorer is faster on CPU across all sizes
        # (400-1024px) and avoids multi-worker DirectML contention; only the legacy 19.7M
        # Inkvec ConvNeXt U-Net benefits from DirectML on large rasters.
        if large and _weights_path() == WEIGHTS_INKVEC and "DmlExecutionProvider" in avail:
            return "dml"
    return "cpu"


def _session(provider_key: str = "cpu"):
    wpath = _weights_path()
    cache_key = f"{provider_key}:{wpath}"
    if cache_key not in _SESS_CACHE:
        import os
        import onnxruntime as ort

        so = ort.SessionOptions()
        if provider_key == "cuda":
            provs = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif provider_key == "dml":
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            provs = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            so.intra_op_num_threads = int(os.environ.get("RESTORER_THREADS", "0"))  # 0 = all cores
            provs = ["CPUExecutionProvider"]
        _SESS_CACHE[cache_key] = ort.InferenceSession(str(wpath), so, providers=provs)
    return _SESS_CACHE[cache_key]


def _pick_tile(h: int, w: int) -> int:
    import os

    env = os.environ.get("RESTORER_TILE", "auto").strip().lower()
    if env.isdigit():
        return max(128, int(env))
    m = max(h, w)
    if m <= 256:
        return 256
    if m <= 512:
        return 512
    if m <= 768:
        return 384
    return 512


def _starts(n: int, tile: int) -> list[int]:
    if n <= tile:
        return [0]
    step = tile - OVERLAP
    s = list(range(0, n - tile + 1, step))
    if s[-1] != n - tile:
        s.append(n - tile)
    return s


def _axis_w(start: int, n: int, tile: int) -> np.ndarray:
    """1 inside, a linear ramp over the overlap on sides that have a neighbour."""
    w = np.ones(tile, dtype=np.float32)
    r = np.linspace(0.0, 1.0, OVERLAP + 2, dtype=np.float32)[1:-1]
    if start > 0:
        w[:OVERLAP] = r
    if start + tile < n:
        w[-OVERLAP:] = np.minimum(w[-OVERLAP:], r[::-1])
    return w


def _preserve_background(inp01: np.ndarray, out01: np.ndarray) -> np.ndarray:
    """Restore uniform non-white backgrounds when the neural restorer bleached them.

    By default, Oris Vector preserves the input's background color faithfully instead of
    forcing tinted/colored grounds to white (use whiten_paper=True for aged paper scans).
    """
    from scipy import ndimage as ndi

    border_in = np.concatenate([inp01[0], inp01[-1], inp01[:, 0], inp01[:, -1]], axis=0)
    border_out = np.concatenate([out01[0], out01[-1], out01[:, 0], out01[:, -1]], axis=0)
    bg_in = np.median(border_in, axis=0)
    bg_out = np.median(border_out, axis=0)
    mad_in = float(np.median(np.abs(border_in - bg_in)))
    if mad_in > 0.04 or float(bg_out.min()) < 0.95 or float(np.max(bg_out - bg_in)) < 0.03:
        return out01

    near_white_out = out01.min(axis=2) >= 0.90
    dist_bg = np.max(np.abs(inp01 - bg_in), axis=2)
    dist_wh = np.max(np.abs(1.0 - inp01), axis=2)
    seed = near_white_out & (dist_bg <= 0.16) & (dist_bg < dist_wh * 0.85)
    lbl, n = ndi.label(seed)
    if n == 0:
        return out01
    edge_lbls = set(np.unique(np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]))) - {0}
    if not edge_lbls:
        return out01

    zone = ndi.binary_dilation(seed, iterations=2)
    bg_rgb = bg_in[None, None, :]
    tinted = np.where(seed[..., None] & (out01.min(axis=2, keepdims=True) >= 0.97), bg_rgb, out01 * bg_rgb)
    return np.clip(np.where(zone[..., None], tinted, out01), 0.0, 1.0).astype(np.float32)


def restore_array(
    rgb01: np.ndarray,
    batch: int = 1,
    *,
    whiten_paper: bool = False,
) -> np.ndarray:  # the export fixes batch = 1
    """float32 HxWx3 in [0,1] -> same shape, restored."""
    h, w, _ = rgb01.shape
    tile = _pick_tile(h, w)
    H = -(-max(h, 64) // 16) * 16
    W = -(-max(w, 64) // 16) * 16
    tile_h, tile_w = min(tile, H), min(tile, W)
    x = np.pad(rgb01, ((0, H - h), (0, W - w), (0, 0)), mode="edge")
    coords = [(y, x0) for y in _starts(H, tile_h) for x0 in _starts(W, tile_w)]
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)
    sess = _session(_pick_provider(large=max(h, w) > 384))
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        b = np.stack([x[y:y + tile_h, x0:x0 + tile_w].transpose(2, 0, 1) for y, x0 in cs]).astype(np.float32)
        (out,) = sess.run(["restored"], {"image": b})
        for (y, x0), o in zip(cs, out):
            t = (_axis_w(y, H, tile_h)[:, None] * _axis_w(x0, W, tile_w)[None, :])[..., None]
            acc[y:y + tile_h, x0:x0 + tile_w] += o.transpose(1, 2, 0) * t
            wsum[y:y + tile_h, x0:x0 + tile_w] += t
    out = (acc / np.maximum(wsum, 1e-6))[:h, :w]
    if not whiten_paper:
        out = _preserve_background(rgb01, out)
    out = np.round(np.clip(out, 0, 1) * 255) / 255
    hi = (out >= 1 - SNAP).all(-1, keepdims=True)
    lo = (out <= SNAP).all(-1, keepdims=True)
    return np.where(hi, 1.0, np.where(lo, 0.0, out)).astype(np.float32)


def restore_image(img: Image.Image, *, whiten_paper: bool = False) -> Image.Image:
    from score.compare import composite_on_bg

    rgb = np.asarray(composite_on_bg(img).convert("RGB"), dtype=np.float32) / 255.0
    return Image.fromarray((restore_array(rgb, whiten_paper=whiten_paper) * 255 + 0.5).astype(np.uint8))


def restore_png(src: Path, dst: Path, *, whiten_paper: bool = False) -> Path:
    restore_image(Image.open(src), whiten_paper=whiten_paper).save(dst)
    return dst
