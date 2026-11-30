#!/usr/bin/env python3
"""Train NAFNetRestorer (~6.9M params) on-the-fly and export drop-in ONNX for refine/restorer.py.

Works both locally (CPU dry-run / GPU) and inside Kaggle Notebooks (T4x2 / P100).
Features:
  - On-the-fly multi-degradation pipeline: heavy blur + tinted paper (45%),
    Web JPEG/WebP (25%), small downscale / double-JPEG (20%), clean identity (10%).
  - Charbonnier L1 + 0.5 * Sobel Edge L1 + 0.15 * FFT Amplitude L1 loss.
  - AMP fp16 + Multi-GPU DataParallel + Exponential Moving Average (EMA) weights.
  - Periodic checkpointing every N minutes (default 5 min) + automatic resume.
  - Evaluates 5 isolated validation buckets + writes visual preview + exports ONNX.
"""
from __future__ import annotations

import argparse
import copy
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

from train.restorer_net import NAFNetRestorer, count_params, export_onnx  # noqa: E402


# ------------------------------------------------------------------ On-the-fly degradations
def composite_on_rgb(img: Image.Image, bg: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    base = Image.new("RGBA", img.size, (*bg, 255))
    return Image.alpha_composite(base, img).convert("RGB")


def _pil_to_chw(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _codec_roundtrip(im: Image.Image, fmt: str, **save_kwargs) -> Image.Image:
    with io.BytesIO() as buf:
        im.save(buf, format=fmt, **save_kwargs)
        buf.seek(0)
        with Image.open(buf) as dec:
            return dec.convert("RGB")


def _add_light_grey_details(clean_rgba: Image.Image, rng: random.Random) -> Image.Image:
    """Draw subtle legitimate light-grey gridlines/shapes so the network learns NOT to bleach them."""
    from PIL import ImageDraw

    w, h = clean_rgba.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    v = rng.randint(176, 220)
    col = (v, min(255, v + rng.randint(-4, 6)), min(255, v + rng.randint(-2, 10)), 255)
    mode = rng.randrange(3)
    if mode == 0:  # subtle chart gridlines behind foreground
        step = rng.choice([24, 32, 48])
        for x in range(step, w, step):
            draw.line([(x, 16), (x, h - 16)], fill=col, width=rng.choice([1, 2]))
        for y in range(step, h, step):
            draw.line([(16, y), (w - 16, y)], fill=col, width=rng.choice([1, 2]))
    elif mode == 1:  # soft neutral pill / card behind icon/text
        pad = rng.randint(18, 42)
        rx = rng.randint(12, 32)
        draw.rounded_rectangle([pad, pad, w - pad, h - pad], radius=rx, fill=col)
    else:  # pale geometric accents
        for _ in range(rng.randint(2, 4)):
            cx, cy = rng.randint(40, w - 40), rng.randint(40, h - 40)
            rad = rng.randint(10, 28)
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=col, width=rng.choice([2, 3]))
    return Image.alpha_composite(layer, clean_rgba)


def _snap_dark_to_black(clean_rgba: Image.Image, thresh: int = 65) -> Image.Image:
    """Force dark opaque pixels to pure #000000 to teach crisp pure-black ink recovery."""
    arr = np.asarray(clean_rgba, dtype=np.uint8).copy()
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    dark = (arr[..., 3] > 128) & (lum < thresh)
    if dark.any():
        arr[dark, :3] = 0
    return Image.fromarray(arr, mode="RGBA")


def degrade_on_the_fly(clean_rgba: Image.Image, rng: random.Random) -> tuple[Image.Image, Image.Image]:
    """Return (dirty_rgb, target_rgb_on_white) with v10.1 vector-art degradations."""
    gt = composite_on_rgb(clean_rgba, (255, 255, 255))
    w, h = gt.size
    u = rng.random()

    # 1) 10% Clean identity (teaches network never to harm crisp lines or smooth gradients)
    if u < 0.10:
        return gt.copy(), gt

    # 2) 35% Web JPEG / WebP (wider JPEG quality 20..92 + optional mild resize, inspired by FBCNN)
    if u < 0.45:
        im = gt
        if rng.random() < 0.40:
            scale = rng.uniform(0.72, 0.96)
            nw, nh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
            im = im.resize((nw, nh), Image.Resampling.BICUBIC).resize((w, h), Image.Resampling.BICUBIC)
        if rng.random() < 0.80:
            q = rng.randint(20, 92)
            sub = rng.choice(["4:2:0", "4:2:0", "4:4:4"])
            im = _codec_roundtrip(im, "JPEG", quality=q, subsampling=sub)
            if rng.random() < 0.15:  # occasional social re-save
                im = _codec_roundtrip(im, "JPEG", quality=rng.randint(50, 85), subsampling="4:2:0")
            return im, gt
        return _codec_roundtrip(im, "WEBP", quality=rng.randint(25, 90)), gt

    # 3) 17% Low-res thumbnail / screenshot / social double-JPEG
    if u < 0.62:
        lo = rng.randint(64, min(160, w))
        lo_h = max(64, int(round(lo * h / w)))
        down_m = rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS])
        up_m = rng.choice([Image.Resampling.BILINEAR, Image.Resampling.BICUBIC])
        im = gt.resize((lo, lo_h), down_m).resize((w, h), up_m)
        if rng.random() < 0.50:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.25, 0.85)))
        if rng.random() < 0.70:
            im = _codec_roundtrip(im, "JPEG", quality=rng.randint(45, 88), subsampling="4:2:0")
            if rng.random() < 0.25:  # double JPEG compression
                im = _codec_roundtrip(im, "JPEG", quality=rng.randint(40, 75), subsampling="4:2:0")
        return im, gt

    # 4) 38% Heavy (tinted paper reduced to 35% in [222..254] + downscale + blur + posterize + noise)
    if rng.random() < 0.35:
        bg = (rng.randint(222, 254), rng.randint(222, 254), rng.randint(222, 254))
        if 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2] < 210:
            bg = (255, 255, 255)
    else:
        bg = (255, 255, 255)
    im = composite_on_rgb(clean_rgba, bg)

    lo = rng.randint(48, min(144, w))
    lo_h = max(48, int(round(lo * h / w)))
    im = im.resize((lo, lo_h), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)

    if rng.random() < 0.85:
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 2.0)))
    if rng.random() < 0.50:
        im = ImageOps.posterize(im, rng.randint(3, 6))
    if rng.random() < 0.70:
        arr = np.asarray(im, dtype=np.float32)
        sigma = rng.uniform(2.0, 14.0)
        rs = np.random.RandomState(rng.randrange(1 << 30))
        arr = np.clip(arr + rs.normal(0.0, sigma, arr.shape).astype(np.float32), 0.0, 255.0)
        im = Image.fromarray(arr.astype(np.uint8), mode="RGB")

    codec = rng.random()
    if codec < 0.65:
        im = _codec_roundtrip(im, "JPEG", quality=rng.randint(22, 85))
    elif codec < 0.80:
        im = _codec_roundtrip(im, "WEBP", quality=rng.randint(25, 85))
    return im, gt


class RestorerDataset(torch.utils.data.IterableDataset):
    def __init__(self, data_dir: Path, crop: int = 192, seed: int = 2026, preload: bool = True) -> None:
        self.data_dir = Path(data_dir)
        self.train_dir = self.data_dir / "train"
        self.items = json.loads((self.data_dir / "train.json").read_text(encoding="utf-8"))
        self.crop = crop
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
            # Geometric augmentation (keep typography upright 50% of the time)
            if (not is_type) or rng.random() < 0.5:
                k = rng.randrange(8)
                if k & 4:
                    clean = clean.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                if k & 3:
                    clean = clean.rotate(90 * (k & 3))

            # Fix #1: 30% of icons/typography use pure #000000 ink
            if (is_type or dom.startswith("icon_")) and rng.random() < 0.30:
                clean = _snap_dark_to_black(clean)
            # Fix #2: 12% of items include legitimate light-grey gridlines/shapes on white
            if rng.random() < 0.12:
                clean = _add_light_grey_details(clean, rng)

            dirty, gt = degrade_on_the_fly(clean, rng)
            x, y = _pil_to_chw(dirty), _pil_to_chw(gt)
            _, H, W = x.shape
            c = self.crop
            if H >= c and W >= c:
                # Bias crop toward non-empty foreground 70% of the time
                best_ij = (rng.randrange(H - c + 1), rng.randrange(W - c + 1))
                for _ in range(3):
                    i, j = rng.randrange(H - c + 1), rng.randrange(W - c + 1)
                    if float((1.0 - y[:, i:i + c, j:j + c]).mean()) > 0.03:
                        best_ij = (i, j)
                        break
                i, j = best_ij
                x = x[:, i:i + c, j:j + c]
                y = y[:, i:i + c, j:j + c]
            else:
                x = F.interpolate(x[None], size=(c, c), mode="bilinear", align_corners=False)[0]
                y = F.interpolate(y[None], size=(c, c), mode="bilinear", align_corners=False)[0]
            n_yield += 1
            if n_yield % 1000 == 0:
                gc.collect()
            yield x.contiguous(), y.contiguous()


# ------------------------------------------------------------------ Loss & EMA
class RestorerLoss(nn.Module):
    def __init__(self, edge_w: float = 0.5, fft_w: float = 0.15, eps: float = 1e-3) -> None:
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


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach().to(v.device), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k].detach().to(v.device))


# ------------------------------------------------------------------ Validation
def load_val_set(data_dir: Path) -> list[dict[str, Any]]:
    val_dir = data_dir / "val"
    rows = []
    for line in (data_dir / "val.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append({
            "id": r["id"],
            "bucket": r["bucket"],
            "x": _pil_to_chw(Image.open(val_dir / r["dirty"])),
            "y": _pil_to_chw(Image.open(val_dir / r["gt"])),
        })
    return rows


@torch.no_grad()
def evaluate_val(model: nn.Module, val_rows: list[dict[str, Any]], device: torch.device,
                 preview_path: Path | None = None) -> dict[str, Any]:
    model.eval()
    by_b: dict[str, list[tuple[float, float, float]]] = {}
    previews: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    seen_preview_b: set[str] = set()

    for r in val_rows:
        x = r["x"][None].to(device)
        y = r["y"][None].to(device)
        _, _, h0, w0 = x.shape
        ph = (8 - h0 % 8) % 8
        pw = (8 - w0 % 8) % 8
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x
        p = model(xp)[:, :, :h0, :w0].clamp(0.0, 1.0)
        l1_in = float((x - y).abs().mean().item())
        l1_out = float((p - y).abs().mean().item())
        mse = float(((p - y) ** 2).mean().item())
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))
        by_b.setdefault(r["bucket"], []).append((l1_in, l1_out, psnr))
        if preview_path is not None and r["bucket"] not in seen_preview_b:
            seen_preview_b.add(r["bucket"])
            previews.append((
                r["bucket"],
                (x[0].cpu().permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8),
                (p[0].cpu().permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8),
                (y[0].cpu().permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8),
            ))

    summary: dict[str, Any] = {}
    for b, vals in sorted(by_b.items()):
        a = np.mean(vals, axis=0)
        summary[b] = {"l1_in": round(float(a[0]), 5), "l1": round(float(a[1]), 5), "psnr": round(float(a[2]), 2)}

    # Weighted selection score (lower is better); penalize identity drift > 0.005
    weights = {"heavy_blur_tinted": 0.40, "type_heavy": 0.25, "web_jpeg": 0.15, "small_downscale": 0.15, "clean_identity": 0.05}
    score = sum(weights.get(b, 0.1) * summary[b]["l1"] for b in summary)
    if "clean_identity" in summary and summary["clean_identity"]["l1"] > 0.005:
        score += 2.0 * (summary["clean_identity"]["l1"] - 0.005)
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


def train_loop(
    data_dir: Path,
    out_dir: Path,
    *,
    width: int = 48,
    crop: int = 192,
    batch_size: int = 24,
    total_steps: int = 45000,
    max_hours: float = 5.0,
    lr: float = 7e-5,
    lr_min: float = 4e-6,
    eval_every: int = 1000,
    save_every_min: float = 5.0,
    num_workers: int = 0,
    resume_path: Path | None = None,
    fine_tune_from: Path | None = None,
    onnx_name: str = "restorer_v2_1.onnx",
    use_amp: bool = False,
    preload: bool = True,
) -> Path:
    import gc

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # NAFNet SimpleGate (x1 * x2) overflows FP16 on Tesla T4; default to pure FP32 (or BF16 if supported)
    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    amp_enabled = use_amp and (amp_dtype == torch.bfloat16)
    print(f"Device: {device} (gpus={torch.cuda.device_count()}) | AMP={amp_enabled} ({amp_dtype})", flush=True)

    base_model = NAFNetRestorer(width=width).to(device)
    print(f"NAFNetRestorer(width={width}): {count_params(base_model):,} params", flush=True)
    ema = ModelEMA(base_model, decay=0.999)
    opt = torch.optim.AdamW(base_model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.99))
    criterion = RestorerLoss().to(device)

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
    elif fine_tune_from and fine_tune_from.exists():
        ck = torch.load(fine_tune_from, map_location=device)
        base_model.load_state_dict(ck.get("ema", ck["model"]))
        ema.ema.load_state_dict(ck.get("ema", ck["model"]))
        start_step = int(ck.get("step", 27000))
        schedule_start = start_step
        del ck
        gc.collect()
        print(f"Fine-tuning from {fine_tune_from} at step={start_step} -> {total_steps} (lr {lr:.1e} -> {lr_min:.1e})", flush=True)

    model: nn.Module = nn.DataParallel(base_model) if torch.cuda.device_count() > 1 else base_model
    dl = torch.utils.data.DataLoader(
        RestorerDataset(data_dir, crop=crop, preload=preload),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=False,
    )
    val_rows = load_val_set(data_dir)
    print(f"Loaded {len(val_rows)} validation pairs across 5 buckets (preload={preload}, workers={num_workers}).", flush=True)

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
            exp_m = NAFNetRestorer(width=width)
            exp_m.load_state_dict({k: v.detach().cpu() for k, v in ema.ema.state_dict().items()})
            info = export_onnx(exp_m, out_dir / onnx_name, check_ort=check_ort)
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
    warmup = min(500 if schedule_start > 0 else 1000, max(1, span // 20))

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
            if nan_skips <= 5 or nan_skips % 50 == 0:
                print(f"[WARN] non-finite loss skipped (count={nan_skips}) at step={step}", flush=True)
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
            ev = evaluate_val(ema.ema, val_rows, device, preview_path=out_dir / "val_preview.png")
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

    # Final verified ONNX export of best EMA weights
    best_src = ckpt_best if ckpt_best.exists() else ckpt_last
    if best_src.exists():
        ck = torch.load(best_src, map_location="cpu")
        exp_model = NAFNetRestorer(width=int(ck.get("width", width)))
        exp_model.load_state_dict(ck.get("ema", ck["model"]))
        onnx_path = out_dir / onnx_name
        try:
            info = export_onnx(exp_model, onnx_path, check_ort=True)
            print("ONNX exported:", json.dumps(info, indent=2), flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"ONNX export note: {e}", flush=True)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Train NAFNetRestorer and export ONNX")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "restorer-v2")
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--crop", type=int, default=192)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--steps", type=int, default=45000)
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=7e-5)
    ap.add_argument("--lr-min", type=float, default=4e-6)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-min", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--fine-tune", type=Path, default=None)
    ap.add_argument("--onnx-name", type=str, default="restorer_v2_1.onnx")
    a = ap.parse_args()
    train_loop(
        a.data, a.out, width=a.width, crop=a.crop, batch_size=a.batch,
        total_steps=a.steps, max_hours=a.hours, lr=a.lr, lr_min=a.lr_min,
        eval_every=a.eval_every, save_every_min=a.save_min, num_workers=a.workers,
        resume_path=a.resume, fine_tune_from=a.fine_tune, onnx_name=a.onnx_name,
    )


if __name__ == "__main__":
    main()
