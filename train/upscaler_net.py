"""Compact 2x Super-Resolution + Restoration NAFNet for small logos (Apache-2.0).

Reuses `NAFBlock` (`GroupNorm(1, C)` + `SimpleGate` + `PixelShuffle`) from
`train/restorer_net.py` so every op is 100% ONNX / ONNX Runtime / DirectML safe.

ONNX contract:
  input : "image"    float32 [batch, 3, height, width] in [0, 1] (H, W mult of 4)
  output: "upscaled" float32 [batch, 3, 2*height, 2*width] in [0, 1]
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.restorer_net import NAFBlock, SimpleGate, count_params


class NAFNetUpscaler2x(nn.Module):
    """2-scale NAFNet U-Net at 1x resolution + lean PixelShuffle(2) residual head.

    Default `(width=36, enc=(2, 3), mid=4, dec=(2, 2))` with a pure-convolutional
    `SimpleGate` 2x HR head (~998K params, ~3.93 MB ONNX) keeps CPU latency fast
    (`~70 ms` at `64x64`, `~259 ms` at `128x128`) while preserving full edge/ringing
    recovery. `ending` is zero-initialized so step 0 equals exact bilinear 2x.
    """

    def __init__(
        self,
        in_ch: int = 3,
        out_ch: int = 3,
        width: int = 36,
        enc_blk_nums: Sequence[int] = (2, 3),
        middle_blk_num: int = 4,
        dec_blk_nums: Sequence[int] = (2, 2),
    ) -> None:
        super().__init__()
        self.width = width
        self.enc_blk_nums = tuple(enc_blk_nums)
        self.middle_blk_num = middle_blk_num
        self.dec_blk_nums = tuple(dec_blk_nums)

        self.intro = nn.Conv2d(in_ch, width, kernel_size=3, padding=1, bias=True)

        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        ch = width
        for n in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))
            self.downs.append(nn.Conv2d(ch, ch * 2, kernel_size=2, stride=2, bias=True))
            ch *= 2

        self.middle = nn.Sequential(*[NAFBlock(ch) for _ in range(middle_blk_num)])

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for n in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(ch, ch * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            ch //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))

        self.up_head = nn.Sequential(
            nn.Conv2d(width, width * 4, kernel_size=3, padding=1, bias=True),
            nn.PixelShuffle(2),
            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=True),
            SimpleGate(),
        )
        self.ending = nn.Conv2d(width // 2, out_ch, kernel_size=3, padding=1, bias=True)

        # Zero-init ending so initial network outputs exact bilinear 2x baseline
        nn.init.zeros_(self.ending.weight)
        if self.ending.bias is not None:
            nn.init.zeros_(self.ending.bias)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(inp, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.intro(inp)
        encs: list[torch.Tensor] = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            encs.append(x)
            x = down(x)
        x = self.middle(x)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(encs)):
            x = up(x) + skip
            x = dec(x)
        hr_feat = self.up_head(x)
        residual = self.ending(hr_feat)
        return torch.clamp(base + residual, 0.0, 1.0)


def export_upscaler_onnx(
    model: nn.Module,
    out_path: Path | str,
    *,
    opset: int = 17,
    check_ort: bool = True,
    bench_cpu: bool = False,
) -> dict[str, object]:
    """Export 2x upscaler to ONNX with dynamic H/W and optional ORT parity & CPU timing."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu()
    dummy = torch.rand(1, 3, 128, 128, dtype=torch.float32)

    export_kwargs = dict(
        input_names=["image"],
        output_names=["upscaled"],
        dynamic_axes={
            "image": {0: "batch", 2: "height", 3: "width"},
            "upscaled": {0: "batch", 2: "height", 3: "width"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model_cpu, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(out_path), **export_kwargs)

    info: dict[str, object] = {
        "onnx": str(out_path),
        "params": count_params(model_cpu),
        "bytes": out_path.stat().st_size,
        "mb": round(out_path.stat().st_size / (1024.0 * 1024.0), 2),
    }

    if check_ort or bench_cpu:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])

        if check_ort:
            for h, w in ((64, 64), (96, 128), (192, 160)):
                t = torch.rand(1, 3, h, w, dtype=torch.float32)
                with torch.no_grad():
                    ref = model_cpu(t).numpy()
                (got,) = sess.run(["upscaled"], {"image": t.numpy()})
                assert got.shape == (1, 3, h * 2, w * 2), f"bad ORT shape {got.shape}"
                err = float(np.max(np.abs(ref - got)))
                assert err < 1e-4, f"ORT parity exceeded threshold at {h}x{w}: {err}"
                info[f"max_err_{h}x{w}"] = err

        if bench_cpu:
            lat: dict[str, float] = {}
            for sz in (64, 128, 192):
                arr = np.random.rand(1, 3, sz, sz).astype(np.float32)
                sess.run(["upscaled"], {"image": arr})
                times = []
                n_runs = 7 if sz <= 128 else 5
                for _ in range(n_runs):
                    t0 = time.perf_counter()
                    sess.run(["upscaled"], {"image": arr})
                    times.append((time.perf_counter() - t0) * 1000.0)
                lat[f"{sz}x{sz}_ms"] = round(float(np.median(times)), 1)
            info["cpu_latency"] = lat

    return info


if __name__ == "__main__":
    m = NAFNetUpscaler2x()
    print(f"NAFNetUpscaler2x params: {count_params(m):,}")
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        y = m(x)
        ref = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    print("Forward OK:", tuple(y.shape), "bilinear init diff:", float((y - ref).abs().max()))
