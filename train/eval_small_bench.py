#!/usr/bin/env python3
"""Evaluate a trained `upscaler_v1.onnx` against Bicubic 2x on small degraded/clean images."""
from __future__ import annotations

import argparse
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * math.log10(1.0 / max(mse, 1e-10))


def _ssim_simple(a: np.ndarray, b: np.ndarray) -> float:
    # Fast global+windowless luma SSIM proxy + structural variance term (numpy-only, Apache-2.0)
    ya = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    yb = 0.2126 * b[..., 0] + 0.7152 * b[..., 1] + 0.0722 * b[..., 2]
    mu_a, mu_b = float(ya.mean()), float(yb.mean())
    va, vb = float(ya.var()), float(yb.var())
    cov = float(np.mean((ya - mu_a) * (yb - mu_b)))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2)))


def _edge_f1(pred: np.ndarray, gt: np.ndarray, thresh: float = 0.14) -> float:
    def grad_mag(x: np.ndarray) -> np.ndarray:
        y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        gx = np.abs(np.diff(y, axis=1, prepend=y[:, :1]))
        gy = np.abs(np.diff(y, axis=0, prepend=y[:1, :]))
        return np.hypot(gx, gy) > thresh

    ep, eg = grad_mag(pred), grad_mag(gt)
    tp = float(np.logical_and(ep, eg).sum())
    fp = float(np.logical_and(ep, ~eg).sum())
    fn = float(np.logical_and(~ep, eg).sum())
    return float((2.0 * tp) / max(2.0 * tp + fp + fn, 1.0))


def _make_lr(gt: Image.Image, lr_sz: int, deg: str) -> Image.Image:
    if deg == "clean":
        return gt.resize((lr_sz, lr_sz), Image.Resampling.LANCZOS)
    if deg == "jpeg":
        lr = gt.resize((lr_sz, lr_sz), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        lr.save(buf, format="JPEG", quality=48, subsampling="4:2:0")
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    lr = gt.filter(ImageFilter.GaussianBlur(radius=0.65)).resize((lr_sz, lr_sz), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    lr.save(buf, format="JPEG", quality=38, subsampling="4:2:0")
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _run_onnx(sess: ort.InferenceSession, lr: Image.Image) -> tuple[np.ndarray, float]:
    arr = (np.asarray(lr.convert("RGB"), dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
    _, _, h, w = arr.shape
    ph = (4 - h % 4) % 4
    pw = (4 - w % 4) % 4
    if ph or pw:
        arr_pad = np.pad(arr, ((0, 0), (0, 0), (0, ph), (0, pw)), mode="reflect")
    else:
        arr_pad = arr
    t0 = time.perf_counter()
    (out,) = sess.run(["upscaled"], {"image": arr_pad})
    ms = (time.perf_counter() - t0) * 1000.0
    out = np.clip(out[0, :, : h * 2, : w * 2].transpose(1, 2, 0), 0.0, 1.0)
    return out, ms


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark upscaler_v1.onnx vs Bicubic 2x on small logos")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--input-dir", type=Path, required=True, help="Directory of clean PNGs (e.g. kaggle_pack/val)")
    ap.add_argument("--sizes", type=str, default="64,96,128")
    ap.add_argument("--degradations", type=str, default="clean,jpeg,heavy")
    ap.add_argument("--limit", type=int, default=40)
    args = ap.parse_args()

    sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    imgs = sorted(p for p in args.input_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".webp"))
    gt_paths = [p for p in imgs if "_dirty" not in p.stem][: args.limit]
    if not gt_paths:
        raise SystemExit(f"No images found in {args.input_dir}")

    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    degs = [d.strip() for d in args.degradations.split(",") if d.strip()]
    report: list[dict[str, object]] = []

    for sz in sizes:
        hr_sz = sz * 2
        for deg in degs:
            bic_psnr, onnx_psnr = [], []
            bic_ssim, onnx_ssim = [], []
            bic_ef1, onnx_ef1 = [], []
            lat_ms = []
            for p in gt_paths:
                gt_im = Image.open(p).convert("RGB").resize((hr_sz, hr_sz), Image.Resampling.LANCZOS)
                lr_im = _make_lr(gt_im, sz, deg)
                gt_arr = np.asarray(gt_im, dtype=np.float32) / 255.0
                bic_arr = np.asarray(lr_im.resize((hr_sz, hr_sz), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
                onnx_arr, ms = _run_onnx(sess, lr_im)

                bic_psnr.append(_psnr(bic_arr, gt_arr))
                onnx_psnr.append(_psnr(onnx_arr, gt_arr))
                bic_ssim.append(_ssim_simple(bic_arr, gt_arr))
                onnx_ssim.append(_ssim_simple(onnx_arr, gt_arr))
                bic_ef1.append(_edge_f1(bic_arr, gt_arr))
                onnx_ef1.append(_edge_f1(onnx_arr, gt_arr))
                lat_ms.append(ms)

            row = {
                "lr_size": f"{sz}x{sz}",
                "deg": deg,
                "n": len(gt_paths),
                "bicubic_psnr": round(float(np.mean(bic_psnr)), 2),
                "upscaler_psnr": round(float(np.mean(onnx_psnr)), 2),
                "bicubic_ssim": round(float(np.mean(bic_ssim)), 4),
                "upscaler_ssim": round(float(np.mean(onnx_ssim)), 4),
                "bicubic_edge_f1": round(float(np.mean(bic_ef1)), 4),
                "upscaler_edge_f1": round(float(np.mean(onnx_ef1)), 4),
                "cpu_median_ms": round(float(np.median(lat_ms)), 1),
            }
            report.append(row)
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
