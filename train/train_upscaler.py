#!/usr/bin/env python3
"""Train NAFNetUpscaler2x (~1.0M params, ~3.9 MB ONNX) on-the-fly for small logos.

Uses the exact same leak-free `kaggle_pack` dataset format as `train_restorer.py`
(clean RGBA PNGs in `train/` + held-out `val.jsonl`), with ZERO re-upload needed.

Key design goals:
  - Handles BOTH clean small rasters (28% clean downscales) and degraded small
    logos (Web JPEG/WebP, downscale blur, micro-scaling, noise, quantization).
  - Preserves original backgrounds faithfully: BOTH LR and HR share the exact same
    sampled background across white (45%), pastel/light-grey (25%), rich brand
    colors (15%), and dark UI backgrounds (15%).
  - Pure FP32 default (no SimpleGate FP16 overflow on T4) + EMA + Cosine LR +
    5-minute periodic checkpointing + auto-resume + ONNX export on every best score.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.restorer_net import count_params  # noqa: E402
from train.train_restorer import (  # noqa: E402
    ModelEMA,
    _add_light_grey_details,
    _codec_roundtrip,
    _pil_to_chw,
    _snap_dark_to_black,
    composite_on_rgb,
)
from train.upscaler_net import NAFNetUpscaler2x, export_upscaler_onnx  # noqa: E402


PASTEL_PALETTE: tuple[tuple[int, int, int], ...] = (
    (205, 232, 228),  # #cde8e4 teal
    (232, 238, 245),  # #e8eef5 cool slate
    (243, 234, 216),  # #f3ead8 warm cream
    (217, 220, 227),  # #d9dce3 neutral grey
    (226, 240, 223),  # #e2f0df mint
    (244, 226, 231),  # #f4e2e7 blush
)

DARK_PALETTE: tuple[tuple[int, int, int], ...] = (
    (15, 23, 42),     # #0f172a slate
    (22, 27, 34),     # #161b22 charcoal
    (26, 32, 54),     # #1a2036 indigo dark
    (24, 38, 36),     # #182624 deep pine
    (36, 42, 52),     # #242a34 gunmetal
)


def _fg_mean_luminance(clean_rgba: Image.Image) -> float:
    arr = np.asarray(clean_rgba, dtype=np.float32)
    mask = arr[..., 3] > 64
    if not mask.any():
        return 128.0
    rgb = arr[mask, :3]
    lum = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
    return float(lum.mean())


def sample_faithful_bg(clean_rgba: Image.Image, rng: random.Random) -> tuple[int, int, int]:
    """Sample a background color shared by BOTH LR and HR with safe foreground contrast."""
    fg_lum = _fg_mean_luminance(clean_rgba)
    u = rng.random()

    if u < 0.45:
        return (255, 255, 255)

    if u < 0.70:
        if rng.random() < 0.5:
            bg = rng.choice(PASTEL_PALETTE)
        else:
            bg = (rng.randint(205, 246), rng.randint(205, 246), rng.randint(205, 246))
        bg_lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
        if abs(bg_lum - fg_lum) < 28.0 and fg_lum > 180.0:
            return (255, 255, 255) if fg_lum < 235.0 else (34, 40, 49)
        return bg

    if u < 0.85:
        for _ in range(4):
            bg = (rng.randint(36, 225), rng.randint(36, 225), rng.randint(36, 225))
            bg_lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
            if abs(bg_lum - fg_lum) >= 42.0:
                return bg
        return rng.choice(PASTEL_PALETTE) if fg_lum < 140.0 else rng.choice(DARK_PALETTE)

    if fg_lum >= 75.0:
        return rng.choice(DARK_PALETTE)
    return rng.choice(PASTEL_PALETTE) if rng.random() < 0.5 else (255, 255, 255)


def _crop_or_fit_rgba(clean_rgba: Image.Image, hr_crop: int, rng: random.Random) -> Image.Image:
    w, h = clean_rgba.size
    if w < hr_crop or h < hr_crop or rng.random() < 0.50:
        # Whole-logo view so small icons retain complete outer silhouette context
        return clean_rgba.resize((hr_crop, hr_crop), Image.Resampling.LANCZOS)

    arr = np.asarray(clean_rgba, dtype=np.uint8)[..., 3]
    best = (rng.randrange(h - hr_crop + 1), rng.randrange(w - hr_crop + 1))
    for _ in range(4):
        top = rng.randrange(h - hr_crop + 1)
        left = rng.randrange(w - hr_crop + 1)
        if float((arr[top:top + hr_crop, left:left + hr_crop] > 20).mean()) > 0.04:
            best = (top, left)
            break
    top, left = best
    return clean_rgba.crop((left, top, left + hr_crop, top + hr_crop))


def degrade_to_lr_2x(gt_hr: Image.Image, lr_size: int, rng: random.Random) -> Image.Image:
    """Create a realistic 2x downscaled LR image from HR ground truth (preserving BG color)."""
    u = rng.random()

    # 1) 28% Clean small raster (zero noise/codec; teaches crisp SR on small clean logos)
    if u < 0.28:
        resampler = rng.choice([
            Image.Resampling.LANCZOS,
            Image.Resampling.BICUBIC,
            Image.Resampling.BOX,
            Image.Resampling.BILINEAR,
        ])
        return gt_hr.resize((lr_size, lr_size), resampler)

    # 2) 34% Web small logo (downscale + optional mild blur + JPEG/WebP)
    if u < 0.62:
        im = gt_hr
        if rng.random() < 0.35:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.65)))
        resampler = rng.choice([Image.Resampling.LANCZOS, Image.Resampling.BICUBIC, Image.Resampling.BILINEAR])
        im = im.resize((lr_size, lr_size), resampler)
        if rng.random() < 0.80:
            sub = rng.choice(["4:2:0", "4:2:0", "4:4:4"])
            im = _codec_roundtrip(im, "JPEG", quality=rng.randint(22, 90), subsampling=sub)
            if rng.random() < 0.15:
                im = _codec_roundtrip(im, "JPEG", quality=rng.randint(48, 82), subsampling="4:2:0")
            return im
        return _codec_roundtrip(im, "WEBP", quality=rng.randint(25, 90))

    # 3) 26% Heavy degraded small logo (blur + downscale + micro-rescale + noise + codec)
    if u < 0.88:
        im = gt_hr.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.35, 1.25)))
        resampler = rng.choice([Image.Resampling.BOX, Image.Resampling.BILINEAR, Image.Resampling.BICUBIC])
        im = im.resize((lr_size, lr_size), resampler)
        if rng.random() < 0.45:
            mid = max(24, int(round(lr_size * rng.uniform(0.68, 0.92))))
            im = im.resize((mid, mid), Image.Resampling.BILINEAR).resize((lr_size, lr_size), Image.Resampling.BILINEAR)
        if rng.random() < 0.30:
            im = ImageOps.posterize(im, rng.randint(4, 6))
        if rng.random() < 0.65:
            arr = np.asarray(im, dtype=np.float32)
            sigma = rng.uniform(1.5, 10.0)
            rs = np.random.RandomState(rng.randrange(1 << 30))
            arr = np.clip(arr + rs.normal(0.0, sigma, arr.shape).astype(np.float32), 0.0, 255.0)
            im = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        if rng.random() < 0.78:
            return _codec_roundtrip(im, "JPEG", quality=rng.randint(20, 85), subsampling="4:2:0")
        return _codec_roundtrip(im, "WEBP", quality=rng.randint(22, 85))

    # 4) 12% Mild anti-aliased / sharpened thumbnail with mild JPEG
    im = gt_hr.resize((lr_size, lr_size), rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC]))
    if rng.random() < 0.55:
        im = im.filter(ImageFilter.UnsharpMask(radius=0.8, percent=rng.randint(60, 140), threshold=2))
    if rng.random() < 0.70:
        im = _codec_roundtrip(im, "JPEG", quality=rng.randint(60, 92), subsampling="4:4:4")
    return im


def make_2x_pair(clean_rgba: Image.Image, hr_crop: int, rng: random.Random) -> tuple[Image.Image, Image.Image]:
    """Generate aligned (lr_rgb, gt_hr_rgb) pair with faithful background."""
    hr_rgba = _crop_or_fit_rgba(clean_rgba, hr_crop, rng)
    bg = sample_faithful_bg(hr_rgba, rng)
    gt_hr = composite_on_rgb(hr_rgba, bg)
    lr = degrade_to_lr_2x(gt_hr, hr_crop // 2, rng)
    return lr, gt_hr


class Upscaler2xDataset(torch.utils.data.IterableDataset):
    def __init__(self, data_dir: Path, hr_crop: int = 256, seed: int = 2026, preload: bool = True) -> None:
        self.data_dir = Path(data_dir)
        self.train_dir = self.data_dir / "train"
        self.items = json.loads((self.data_dir / "train.json").read_text(encoding="utf-8"))
        self.hr_crop = hr_crop
        self.seed = seed
        self.raw_bytes: dict[str, bytes] | None = None
        if preload:
            self.raw_bytes = {it["png"]: (self.train_dir / it["png"]).read_bytes() for it in self.items}

    def __iter__(self):
        import gc

        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = random.Random(self.seed + wid * 10007 + int(time.time() * 1000) % 100000)
        n_yield = 0
        while True:
            it = rng.choice(self.items)
            fn = it["png"]
            if self.raw_bytes is not None:
                with io.BytesIO(self.raw_bytes[fn]) as bio, Image.open(bio) as _im:
                    clean = _im.convert("RGBA")
            else:
                with Image.open(self.train_dir / fn) as _im:
                    clean = _im.convert("RGBA")

            dom = str(it.get("domain", ""))
            is_type = dom.startswith("type_")
            if (not is_type) or rng.random() < 0.5:
                k = rng.randrange(8)
                if k & 4:
                    clean = clean.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if k & 3:
                    clean = clean.rotate(90 * (k & 3))

            if (is_type or dom.startswith("icon_")) and rng.random() < 0.25:
                clean = _snap_dark_to_black(clean)
            if rng.random() < 0.10:
                clean = _add_light_grey_details(clean, rng)

            lr, gt_hr = make_2x_pair(clean, self.hr_crop, rng)
            n_yield += 1
            if n_yield % 1000 == 0:
                gc.collect()
            yield _pil_to_chw(lr), _pil_to_chw(gt_hr)


# ------------------------------------------------------------------ Loss
class UpscalerLoss(nn.Module):
    def __init__(self, edge_w: float = 0.60, fft_w: float = 0.15, eps: float = 1e-3) -> None:
        super().__init__()
        self.edge_w = edge_w
        self.fft_w = fft_w
        self.eps2 = eps * eps
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3) / 8.0
        self.register_buffer("kx", kx)
        self.register_buffer("ky", kx.transpose(2, 3).contiguous())

    def _sobel(self, x: torch.Tensor) -> torch.Tensor:
        g = x.mean(1, keepdim=True)
        kx = self.kx.to(dtype=x.dtype)
        ky = self.ky.to(dtype=x.dtype)
        return torch.cat([F.conv2d(g, kx, padding=1), F.conv2d(g, ky, padding=1)], dim=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        charb = torch.sqrt((pred - target) ** 2 + self.eps2).mean()
        edge = F.l1_loss(self._sobel(pred), self._sobel(target))
        if self.fft_w > 0:
            fp = torch.fft.rfft2(pred.float(), norm="ortho")
            ft = torch.fft.rfft2(target.float(), norm="ortho")
            fft_l = F.l1_loss(torch.abs(fp), torch.abs(ft))
        else:
            fft_l = 0.0
        return charb + self.edge_w * edge + self.fft_w * fft_l


# ------------------------------------------------------------------ Deterministic 5-Bucket 2x Val Set
def _recolor_white_bg_smooth(gt_rgb: Image.Image, bg: tuple[int, int, int]) -> Image.Image:
    """Color-to-alpha un-premultiply from pure white onto `bg` for clean colored_bg validation."""
    arr = np.asarray(gt_rgb.convert("RGB"), dtype=np.float32)
    alpha = np.clip((255.0 - arr.min(axis=-1, keepdims=True)) / 255.0, 0.0, 1.0)
    fg = np.clip((arr - 255.0 * (1.0 - alpha)) / np.maximum(alpha, 1e-4), 0.0, 255.0)
    bg_arr = np.array(bg, dtype=np.float32).reshape(1, 1, 3)
    out = np.clip(fg * alpha + bg_arr * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def build_val_2x_set(data_dir: Path, hr_size: int = 256, max_items: int | None = None) -> list[dict[str, Any]]:
    val_dir = Path(data_dir) / "val"
    raw_rows = [json.loads(l) for l in (Path(data_dir) / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_items is not None:
        raw_rows = raw_rows[:max_items]

    type_rows = [r for r in raw_rows if r.get("bucket") == "type_heavy"]
    other_rows = [r for r in raw_rows if r.get("bucket") != "type_heavy"]
    ordered = other_rows + type_rows

    rng = random.Random(202604)
    lr_size = hr_size // 2
    buckets = ("clean_2x", "jpeg_2x", "heavy_2x", "tiny_type_2x", "colored_bg_2x")
    out: list[dict[str, Any]] = []

    bg_choices = list(PASTEL_PALETTE) + [(28, 34, 48), (45, 78, 120), (220, 224, 232)]
    for idx, r in enumerate(ordered):
        if r.get("bucket") == "type_heavy":
            b = "tiny_type_2x"
        else:
            b = buckets[idx % 4 if idx % 5 != 4 else 4]
            if idx % 5 == 4:
                b = "colored_bg_2x"
        gt_im = Image.open(val_dir / r["gt"]).convert("RGB").resize((hr_size, hr_size), Image.Resampling.LANCZOS)

        if b == "clean_2x":
            lr_im = gt_im.resize((lr_size, lr_size), Image.Resampling.LANCZOS)
        elif b == "jpeg_2x":
            lr_im = gt_im.resize((lr_size, lr_size), Image.Resampling.BICUBIC)
            lr_im = _codec_roundtrip(lr_im, "JPEG", quality=45 + (idx % 5) * 8, subsampling="4:2:0")
        elif b == "heavy_2x":
            lr_im = gt_im.filter(ImageFilter.GaussianBlur(radius=0.65)).resize((lr_size, lr_size), Image.Resampling.BILINEAR)
            lr_im = _codec_roundtrip(lr_im, "JPEG", quality=35 + (idx % 4) * 10, subsampling="4:2:0")
        elif b == "tiny_type_2x":
            lr_im = gt_im.resize((lr_size, lr_size), Image.Resampling.BICUBIC)
            if idx % 2 == 0:
                lr_im = _codec_roundtrip(lr_im, "JPEG", quality=52, subsampling="4:2:0")
        else:
            bg = bg_choices[idx % len(bg_choices)]
            gt_im = _recolor_white_bg_smooth(gt_im, bg)
            lr_im = gt_im.resize((lr_size, lr_size), Image.Resampling.BICUBIC)
            if idx % 2 == 1:
                lr_im = _codec_roundtrip(lr_im, "JPEG", quality=62, subsampling="4:2:0")

        out.append({"id": r["id"], "bucket": b, "x": _pil_to_chw(lr_im), "y": _pil_to_chw(gt_im)})
    return out


@torch.no_grad()
def evaluate_val_2x(
    model: nn.Module,
    val_rows: list[dict[str, Any]],
    device: torch.device,
    preview_path: Path | None = None,
) -> dict[str, Any]:
    model.eval()
    by_b: dict[str, list[tuple[float, float, float]]] = {}
    previews: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    seen_b: set[str] = set()

    for r in val_rows:
        x = r["x"][None].to(device)
        y = r["y"][None].to(device)
        _, _, h0, w0 = x.shape
        ph = (4 - h0 % 4) % 4
        pw = (4 - w0 % 4) % 4
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        p = model(xp)[:, :, : h0 * 2, : w0 * 2].clamp(0.0, 1.0)
        bil = F.interpolate(x, size=(h0 * 2, w0 * 2), mode="bilinear", align_corners=False)

        l1_bil = float((bil - y).abs().mean().item())
        l1_out = float((p - y).abs().mean().item())
        mse = float(((p - y) ** 2).mean().item())
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))
        by_b.setdefault(r["bucket"], []).append((l1_bil, l1_out, psnr))

        if preview_path is not None and r["bucket"] not in seen_b:
            seen_b.add(r["bucket"])
            previews.append((
                r["bucket"],
                (bil[0].cpu().permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8),
                (p[0].cpu().permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8),
                (y[0].cpu().permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8),
            ))

    summary: dict[str, Any] = {}
    for b, vals in sorted(by_b.items()):
        a = np.mean(vals, axis=0)
        summary[b] = {"l1_bil": round(float(a[0]), 5), "l1": round(float(a[1]), 5), "psnr": round(float(a[2]), 2)}

    weights = {
        "jpeg_2x": 0.25,
        "heavy_2x": 0.25,
        "tiny_type_2x": 0.20,
        "clean_2x": 0.15,
        "colored_bg_2x": 0.15,
    }
    w_sum = sum(weights.get(b, 0.2) for b in summary)
    score = sum(weights.get(b, 0.2) * summary[b]["l1"] for b in summary) / max(w_sum, 1e-6)
    summary["score"] = round(float(score), 6)

    if preview_path is not None and previews:
        sz = 256
        grid = Image.new("RGB", (sz * 3, sz * len(previews)), (255, 255, 255))
        for row_i, (_b, a_in, a_pr, a_gt) in enumerate(previews):
            for col_i, arr in enumerate((a_in, a_pr, a_gt)):
                grid.paste(Image.fromarray(arr).resize((sz, sz), Image.Resampling.LANCZOS), (col_i * sz, row_i * sz))
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        grid.save(preview_path)
    return summary


# ------------------------------------------------------------------ Training Loop
def train_loop(
    data_dir: Path,
    out_dir: Path,
    *,
    width: int = 36,
    hr_crop: int = 256,
    batch_size: int = 32,
    total_steps: int = 60000,
    max_hours: float = 4.5,
    lr: float = 3e-4,
    lr_min: float = 1e-5,
    eval_every: int = 1000,
    save_every_min: float = 5.0,
    num_workers: int = 0,
    resume_path: Path | None = None,
    onnx_name: str = "upscaler_v1.onnx",
    use_amp: bool = False,
    preload: bool = True,
    val_limit: int | None = None,
) -> Path:
    import gc

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    amp_enabled = use_amp and (amp_dtype == torch.bfloat16)
    print(f"Device: {device} (gpus={torch.cuda.device_count()}) | AMP={amp_enabled} ({amp_dtype})", flush=True)

    base_model = NAFNetUpscaler2x(width=width).to(device)
    print(f"NAFNetUpscaler2x(width={width}): {count_params(base_model):,} params", flush=True)
    ema = ModelEMA(base_model, decay=0.999)
    opt = torch.optim.AdamW(base_model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.99))
    criterion = UpscalerLoss().to(device)

    start_step = 0
    schedule_start = 0
    best_score = float("inf")
    ckpt_last = out_dir / "last.pt"
    ckpt_best = out_dir / "best.pt"
    if ckpt_last.exists() or (resume_path and resume_path.exists()):
        load_from = ckpt_last if ckpt_last.exists() else resume_path
        ck = torch.load(load_from, map_location=device)
        base_model.load_state_dict(ck["model"])
        if "ema" in ck:
            ema.ema.load_state_dict(ck["ema"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start_step = int(ck.get("step", 0))
        schedule_start = int(ck.get("schedule_start", 0))
        best_score = float(ck.get("best_score", float("inf")))
        del ck
        gc.collect()
        print(f"Resumed from {load_from} at step={start_step}, best_score={best_score:.6f}", flush=True)

    model: nn.Module = nn.DataParallel(base_model) if torch.cuda.device_count() > 1 else base_model
    dl = torch.utils.data.DataLoader(
        Upscaler2xDataset(data_dir, hr_crop=hr_crop, preload=preload),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )
    val_rows = build_val_2x_set(data_dir, hr_size=hr_crop, max_items=val_limit)
    print(f"Prepared {len(val_rows)} 2x val pairs across 5 buckets (preload={preload}).", flush=True)

    def _save(path: Path, step_i: int, ev: dict[str, Any] | None = None) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({
            "step": step_i,
            "schedule_start": schedule_start,
            "best_score": best_score,
            "width": width,
            "model": base_model.state_dict(),
            "ema": ema.ema.state_dict(),
            "opt": opt.state_dict(),
            "eval": ev,
        }, tmp)
        os.replace(tmp, path)

    def _export_best_onnx(check_ort: bool = False) -> None:
        try:
            exp_m = NAFNetUpscaler2x(width=width)
            exp_m.load_state_dict({k: v.detach().cpu() for k, v in ema.ema.state_dict().items()})
            info = export_upscaler_onnx(exp_m, out_dir / onnx_name, check_ort=check_ort)
            del exp_m
            if check_ort:
                print("ONNX exported & verified:", json.dumps(info, indent=2), flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"ONNX export note: {e}", flush=True)

    t0 = time.time()
    last_save_t = t0
    max_sec = max_hours * 3600.0
    step = start_step
    run_loss = 0.0
    nan_skips = 0
    history: list[dict[str, Any]] = []
    span = max(1, total_steps - schedule_start)
    warmup = min(1000, max(1, span // 20))

    model.train()
    for x, y in dl:
        if step >= total_steps or (time.time() - t0) >= max_sec:
            break
        rel = max(0, step - schedule_start)
        if rel < warmup:
            cur_lr = lr * float(rel + 1) / float(warmup)
        else:
            prog = min(1.0, (rel - warmup) / max(1, span - warmup))
            cur_lr = lr_min + (lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            pred = model(x)
            loss = criterion(pred, y)

        if not torch.isfinite(loss):
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            continue

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(base_model.parameters(), 0.5)
        if not torch.isfinite(grad_norm):
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        ema.update(base_model)

        step += 1
        lv = float(loss.item())
        run_loss = lv if (run_loss == 0.0 or not math.isfinite(run_loss)) else (0.98 * run_loss + 0.02 * lv)

        now = time.time()
        if step % eval_every == 0 or step >= total_steps or (now - t0) >= max_sec:
            ev = evaluate_val_2x(ema.ema, val_rows, device, preview_path=out_dir / "val_preview_2x.png")
            ev["step"] = step
            ev["loss"] = round(run_loss, 5)
            ev["lr"] = round(cur_lr, 7)
            ev["min"] = round((now - t0) / 60.0, 1)
            ev["nan_skips"] = nan_skips
            history.append(ev)
            print(json.dumps(ev), flush=True)
            if ev["score"] < best_score:
                best_score = ev["score"]
                _save(ckpt_best, step, ev)
                _export_best_onnx(check_ort=False)
            _save(ckpt_last, step, ev)
            (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            last_save_t = now
            model.train()
        elif (now - last_save_t) >= save_every_min * 60.0:
            _save(ckpt_last, step)
            gc.collect()
            last_save_t = now
            print(f"[ckpt] step={step} loss={run_loss:.5f} lr={cur_lr:.2e} elapsed={(now-t0)/60:.1f}m", flush=True)

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    best_src = ckpt_best if ckpt_best.exists() else ckpt_last
    if best_src.exists():
        ck = torch.load(best_src, map_location="cpu")
        exp_model = NAFNetUpscaler2x(width=int(ck.get("width", width)))
        exp_model.load_state_dict(ck.get("ema", ck["model"]))
        _ = export_upscaler_onnx(exp_model, out_dir / onnx_name, check_ort=True)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Train NAFNetUpscaler2x and export ONNX")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "upscaler-v1")
    ap.add_argument("--width", type=int, default=36)
    ap.add_argument("--hr-crop", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--hours", type=float, default=4.5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-min", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--onnx-name", type=str, default="upscaler_v1.onnx")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--val-limit", type=int, default=None)
    a = ap.parse_args()
    train_loop(
        a.data,
        a.out,
        width=a.width,
        hr_crop=a.hr_crop,
        batch_size=a.batch,
        total_steps=a.steps,
        max_hours=a.hours,
        lr=a.lr,
        lr_min=a.lr_min,
        eval_every=a.eval_every,
        save_every_min=a.save_min,
        num_workers=a.workers,
        resume_path=a.resume,
        onnx_name=a.onnx_name,
        use_amp=a.amp,
        val_limit=a.val_limit,
    )


if __name__ == "__main__":
    main()
