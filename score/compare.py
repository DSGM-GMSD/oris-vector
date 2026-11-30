"""Score candidate SVG vs ground-truth raster and vs a vtracer baseline.

Accept only if fidelity is better AND complexity is lower than vtracer.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim_fn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from degrade.rasterize import rasterize_svg  # noqa: E402

VTRACER_BIN = shutil.which("vtracer") or str(Path.home() / ".cargo" / "bin" / "vtracer")
PATH_RE = re.compile(r"<path\b", re.I)
SEG_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]")
D_ATTR_RE = re.compile(r'\bd="([^"]*)"', re.I)
PRIM_RE = re.compile(r"<(?:circle|ellipse|rect|polygon|polyline|line)\b", re.I)

_LPIPS_MODEL = None
_LPIPS_STATUS = "uninitialized"


LPIPS_BACKBONE = "alexnet-owt-7be5be79.pth"  # torchvision AlexNet weights LPIPS(net="alex") loads


def lpips_available() -> bool:
    """LPIPS needs `lpips`, torchvision and the AlexNet backbone weights in the
    torch hub cache (<torch hub dir>/checkpoints/alexnet-owt-7be5be79.pth). The
    weights are not downloaded here: where download.pytorch.org is not
    reachable that would fail on every image, so LPIPS is simply reported as
    unavailable until the file is in place."""
    global _LPIPS_STATUS
    if _LPIPS_STATUS == "uninitialized":
        try:
            import torch
            import torchvision  # noqa: F401
            import lpips  # noqa: F401

            ck = Path(torch.hub.get_dir()) / "checkpoints" / LPIPS_BACKBONE
            _LPIPS_STATUS = "available" if ck.exists() else f"unavailable: missing {ck}"
        except Exception as e:  # noqa: BLE001
            _LPIPS_STATUS = f"unavailable: {e}"
    return _LPIPS_STATUS == "available"


def lpips_status() -> str:
    lpips_available()
    return _LPIPS_STATUS


def compute_flip(pred: Image.Image, gt: Image.Image, size: int = 256) -> float | None:
    """Mean FLIP error (NVIDIA, LDR, default 67 pixels per degree), both images
    flattened on white and resized to `size`. 0 = identical; lower is better.
    FLIP is built for rendered image vs ground truth and weights edges; see
    refine/V2_RESULTS.md (metrics section)."""
    try:
        import flip_evaluator as flip
    except Exception:  # noqa: BLE001
        return None
    a = np.asarray(composite_on_bg(pred).resize((size, size), Image.Resampling.BILINEAR), np.float32) / 255.0
    b = np.asarray(composite_on_bg(gt).resize((size, size), Image.Resampling.BILINEAR), np.float32) / 255.0
    _, mean, _ = flip.evaluate(b, a, "LDR", applyMagma=False)
    return float(mean)


def _get_lpips():
    global _LPIPS_MODEL, _LPIPS_STATUS
    if _LPIPS_MODEL is None:
        import lpips

        _LPIPS_MODEL = lpips.LPIPS(net="alex")
        _LPIPS_MODEL.eval()
        _LPIPS_STATUS = "available"
    return _LPIPS_MODEL


def composite_on_bg(
    img: Image.Image, bg: tuple[int, int, int] = (255, 255, 255)
) -> Image.Image:
    """Alpha-composite onto an opaque background (default white / paper).

    Transparent icon GTs often store RGB=0 under alpha=0. Dropping alpha via
    convert("RGB") compares against black voids; train-time SSIM composites on
    white. Always flatten both sides the same way before MSE/SSIM/L1/LPIPS.
    Opaque procedural rasters are unchanged.
    """
    rgba = img.convert("RGBA")
    base = Image.new("RGBA", rgba.size, (*bg, 255))
    return Image.alpha_composite(base, rgba).convert("RGB")


def compute_lpips(a: Image.Image, b: Image.Image) -> float | None:
    if not lpips_available():
        return None
    try:
        import torch

        model = _get_lpips()

        def to_t(im: Image.Image):
            rgb = composite_on_bg(im).resize((256, 256), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0) * 2 - 1

        with torch.no_grad():
            d = model(to_t(a), to_t(b))
        return float(d.item())
    except Exception as e:  # noqa: BLE001
        global _LPIPS_STATUS
        _LPIPS_STATUS = f"runtime_fail: {e}"
        return None


def _to_rgb_array(img: Image.Image, size: int | None = None) -> np.ndarray:
    """Resize then flatten RGBA onto white before returning float RGB array."""
    # Composite first so bilinear resize blends against white, not black voids.
    rgb = composite_on_bg(img)
    if size is not None:
        rgb = rgb.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype=np.float64)


def multi_scale_mse_ssim(
    pred: Image.Image, gt: Image.Image, scales: Sequence[int] = (64, 128, 256)
) -> dict[str, Any]:
    mses, ssims = [], []
    for s in scales:
        a = _to_rgb_array(pred, s)
        b = _to_rgb_array(gt, s)
        mse = float(np.mean((a - b) ** 2))
        ag = np.mean(a, axis=2)
        bg = np.mean(b, axis=2)
        ssim = float(ssim_fn(ag, bg, data_range=255.0))
        mses.append(mse)
        ssims.append(ssim)
    return {
        "mse_mean": float(np.mean(mses)),
        "ssim_mean": float(np.mean(ssims)),
        "mse_by_scale": {str(s): m for s, m in zip(scales, mses)},
        "ssim_by_scale": {str(s): v for s, v in zip(scales, ssims)},
    }


def count_complexity(svg_text: str) -> dict[str, int]:
    path_count = len(PATH_RE.findall(svg_text))
    prims = len(PRIM_RE.findall(svg_text))
    segs = 0
    for d in D_ATTR_RE.findall(svg_text):
        segs += len(SEG_RE.findall(d))
    # primitives count as 1 each; do not invent 4 segments per circle/rect
    return {
        "path_count": path_count,
        "primitive_count": prims,
        "segment_count": segs,
        "complexity": path_count + prims + segs,
    }


def gap_heuristic(img: Image.Image) -> float:
    rgba = np.asarray(img.convert("RGBA"), dtype=np.float32)
    alpha = rgba[:, :, 3]
    thr_lo, thr_hi = 40.0, 200.0
    hole = alpha < thr_lo
    opaque = alpha > thr_hi
    lr = hole & np.roll(opaque, 1, axis=1) & np.roll(opaque, -1, axis=1)
    ud = hole & np.roll(opaque, 1, axis=0) & np.roll(opaque, -1, axis=0)
    gaps = int(np.sum(lr | ud))
    return float(gaps) / float(alpha.size)


def run_vtracer_baseline(raster_path: Path | str, out_svg: Path | str | None = None) -> dict[str, Any]:
    raster_path = Path(raster_path)
    result: dict[str, Any] = {"ok": False, "baseline_missing": False}
    cleanup = False
    if out_svg is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".svg", delete=False)
        out_svg = Path(tmp.name)
        tmp.close()
        cleanup = True
    else:
        out_svg = Path(out_svg)
        out_svg.parent.mkdir(parents=True, exist_ok=True)

    try:
        if Path(VTRACER_BIN).exists():
            attempts = [
                [
                    VTRACER_BIN, "--input", str(raster_path), "--output", str(out_svg),
                    "--colormode", "color", "--hierarchical", "stacked", "--mode", "spline",
                    "--filter_speckle", "4", "--color_precision", "6",
                    "--corner_threshold", "60", "--path_precision", "3",
                ],
                [
                    VTRACER_BIN, "--input", str(raster_path), "--output", str(out_svg),
                    "--colormode", "color",
                ],
            ]
            last_err = ""
            for cmd in attempts:
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode == 0 and out_svg.exists() and out_svg.stat().st_size > 0:
                    svg_text = out_svg.read_text(encoding="utf-8", errors="replace")
                    result.update({"ok": True, "svg_path": str(out_svg), "svg_text": svg_text, "via": "cli"})
                    return result
                last_err = proc.stderr or proc.stdout or "vtracer cli failed"
            # fall through to python
            err_cli = last_err
        else:
            err_cli = "vtracer binary not found"

        try:
            import vtracer as vt

            vt.convert_image_to_svg_py(
                str(raster_path),
                str(out_svg),
                colormode="color",
                hierarchical="stacked",
                mode="spline",
                filter_speckle=4,
                color_precision=6,
                corner_threshold=60,
                path_precision=3,
            )
            svg_text = out_svg.read_text(encoding="utf-8", errors="replace")
            result.update({"ok": True, "svg_path": str(out_svg), "svg_text": svg_text, "via": "python"})
            return result
        except Exception as e:  # noqa: BLE001
            result["baseline_missing"] = True
            result["error"] = f"cli={err_cli}; py={e}"
            return result
    except Exception as e:  # noqa: BLE001
        result["baseline_missing"] = True
        result["error"] = str(e)
        return result
    finally:
        if cleanup and out_svg.exists() and not result.get("ok"):
            out_svg.unlink(missing_ok=True)


def fidelity_score(metrics: dict) -> float:
    ssim = metrics["ssim_mean"]
    mse = metrics["mse_mean"]
    mse_term = 1.0 / (1.0 + mse / 100.0)
    gap = metrics.get("gap", 0.0)
    lp = metrics.get("lpips")
    score = 0.55 * ssim + 0.30 * mse_term - 0.10 * gap
    if lp is not None:
        score += 0.15 * (1.0 / (1.0 + lp))
    else:
        score += 0.05 * ssim
    return float(score)


def _write_temp_svg(text: str) -> Path:
    f = tempfile.NamedTemporaryFile(suffix=".svg", delete=False, mode="w", encoding="utf-8")
    f.write(text)
    f.close()
    return Path(f.name)


def score_candidate(
    candidate_svg: Path | str | None,
    gt_raster: Path | str | Image.Image,
    *,
    vtracer_svg: Path | str | None = None,
    dirty_raster_for_vtracer: Path | str | None = None,
    candidate_svg_text: str | None = None,
    size: int = 256,
) -> dict[str, Any]:
    if isinstance(gt_raster, (str, Path)):
        gt_img = Image.open(gt_raster).convert("RGBA")
    else:
        gt_img = gt_raster.convert("RGBA")

    tmp_cand = None
    if candidate_svg_text is None:
        assert candidate_svg is not None
        candidate_svg_text = Path(candidate_svg).read_text(encoding="utf-8", errors="replace")
        cand_path = Path(candidate_svg)
    else:
        if candidate_svg is not None:
            cand_path = Path(candidate_svg)
        else:
            tmp_cand = _write_temp_svg(candidate_svg_text)
            cand_path = tmp_cand

    try:
        cand_img = rasterize_svg(cand_path, size=size)
    finally:
        if tmp_cand is not None:
            tmp_cand.unlink(missing_ok=True)

    cand_metrics = multi_scale_mse_ssim(cand_img, gt_img)
    cand_metrics["gap"] = gap_heuristic(cand_img)
    cand_metrics["lpips"] = compute_lpips(cand_img, gt_img)
    cand_complex = count_complexity(candidate_svg_text)
    cand_fid = fidelity_score(cand_metrics)

    out: dict[str, Any] = {
        "candidate": {
            "metrics": cand_metrics,
            "complexity": cand_complex,
            "fidelity": cand_fid,
        },
        "lpips_status": _LPIPS_STATUS,
        "accepted": None,
        "reason": "",
    }

    vt_text = None
    vt_meta: dict[str, Any] = {}
    if vtracer_svg and Path(vtracer_svg).exists():
        vt_text = Path(vtracer_svg).read_text(encoding="utf-8", errors="replace")
        vt_meta = {"ok": True, "svg_path": str(vtracer_svg)}
    elif dirty_raster_for_vtracer is not None:
        vt_meta = run_vtracer_baseline(dirty_raster_for_vtracer)
        vt_text = vt_meta.get("svg_text")
    else:
        vt_meta = {"ok": False, "baseline_missing": True, "error": "no raster for vtracer"}

    out["vtracer"] = {k: v for k, v in vt_meta.items() if k != "svg_text"}

    if not vt_meta.get("ok") or not vt_text:
        out["accepted"] = None
        out["reason"] = "baseline missing; scored vs GT only"
        return out

    tmp_vt = _write_temp_svg(vt_text)
    try:
        vt_img = rasterize_svg(tmp_vt, size=size)
    finally:
        tmp_vt.unlink(missing_ok=True)

    vt_metrics = multi_scale_mse_ssim(vt_img, gt_img)
    vt_metrics["gap"] = gap_heuristic(vt_img)
    vt_metrics["lpips"] = compute_lpips(vt_img, gt_img)
    vt_complex = count_complexity(vt_text)
    vt_fid = fidelity_score(vt_metrics)

    out["vtracer"].update(
        {
            "metrics": vt_metrics,
            "complexity": vt_complex,
            "fidelity": vt_fid,
        }
    )

    better_fid = cand_fid > vt_fid
    lower_complex = cand_complex["complexity"] < vt_complex["complexity"]
    out["accepted"] = bool(better_fid and lower_complex)
    out["reason"] = (
        f"fidelity {cand_fid:.4f} vs {vt_fid:.4f} ({'better' if better_fid else 'worse'}); "
        f"complexity {cand_complex['complexity']} vs {vt_complex['complexity']} "
        f"({'lower' if lower_complex else 'not lower'})"
    )
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Score candidate SVG vs GT / vtracer")
    ap.add_argument("candidate_svg", type=Path)
    ap.add_argument("gt_raster", type=Path)
    ap.add_argument("--dirty", type=Path, default=None, help="dirty raster for vtracer baseline")
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args(argv)
    result = score_candidate(
        args.candidate_svg,
        args.gt_raster,
        dirty_raster_for_vtracer=args.dirty or args.gt_raster,
        size=args.size,
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
