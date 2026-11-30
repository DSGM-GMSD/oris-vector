#!/usr/bin/env python3
"""Smoke test for NAFNetUpscaler2x architecture, ONNX parity, CPU latency, and training."""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.restorer_net import count_params  # noqa: E402
from train.train_upscaler import sample_faithful_bg, train_loop  # noqa: E402
from train.upscaler_net import NAFNetUpscaler2x, export_upscaler_onnx  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Smoke test NAFNetUpscaler2x & ONNX runtime parity")
    ap.add_argument("--data", type=Path, default=None, help="Optional path to kaggle_pack for 2-step train smoke test")
    args = ap.parse_args()

    m = NAFNetUpscaler2x()
    params = count_params(m)
    print(f"[1/4] Params: {params:,}", flush=True)
    assert params < 1_200_000, f"Too many params: {params}"

    m.eval()
    with torch.no_grad():
        x = torch.rand(1, 3, 64, 64)
        y = m(x)
        ref = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        diff = float((y - ref).abs().max())
    print(f"[2/4] Bilinear init max_diff={diff:.2e}", flush=True)
    assert diff < 1e-6, f"Init not identity bilinear: {diff}"

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        onnx_info = export_upscaler_onnx(m, td_path / "smoke_upscaler.onnx", check_ort=True, bench_cpu=True)
        print("[3/4] ONNX + CPU bench:", json.dumps(onnx_info), flush=True)

        if args.data is not None:
            # Verify background sampler emits both white and non-white grounds cleanly
            from PIL import Image, ImageDraw
            sample_rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            ImageDraw.Draw(sample_rgba).ellipse([12, 12, 52, 52], fill=(24, 96, 132, 255))
            rng = random.Random(42)
            bgs = {sample_faithful_bg(sample_rgba, rng) for _ in range(40)}
            assert len(bgs) > 3, f"Expected diverse backgrounds, got {bgs}"

            out_dir = td_path / "train_out"
            train_loop(
                args.data,
                out_dir,
                batch_size=2,
                total_steps=2,
                max_hours=0.2,
                eval_every=2,
                preload=False,
                val_limit=5,
                onnx_name="upscaler_v1.onnx",
            )
            assert (out_dir / "upscaler_v1.onnx").exists(), "Missing exported upscaler_v1.onnx"
            assert (out_dir / "val_preview_2x.png").exists(), "Missing val_preview_2x.png"
            print("[4/4] 2-step train + 5-bucket val + ONNX export OK", flush=True)
        else:
            print("[4/4] Skipped dataset train smoke test (pass --data to run)", flush=True)

    print("ALL UPSCALER SMOKE CHECKS PASSED", flush=True)


if __name__ == "__main__":
    main()
