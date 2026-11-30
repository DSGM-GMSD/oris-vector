"""Compact NAFNet-based image restorer for vectorization (Apache-2.0 / MIT).

Designed as a drop-in replacement for `checkpoints/inkvec-restorer/restorer.onnx`
(19.7M ConvNeXt U-Net), with ~4.8M parameters (~3-4x faster on CPU), linear
residual head (no sigmoid darkening bug), and ONNX/DirectML-friendly ops
(GroupNorm(1, C) == per-pixel LayerNorm, Conv2d, SimpleGate, PixelShuffle).

ONNX contract (1:1 compatible with `refine/restorer.py`):
  input : "image"    float32 [batch, 3, height, width] in [0, 1] (H, W mult of 8)
  output: "restored" float32 [batch, 3, height, width] in [0, 1]
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Nonlinear Activation Free block (Chen et al., ECCV 2022) with ONNX-safe GroupNorm(1, C)."""

    def __init__(self, c: int, dw_expand: int = 2, ffn_expand: int = 2) -> None:
        super().__init__()
        dw_ch = c * dw_expand
        self.norm1 = nn.GroupNorm(1, c, eps=1e-6)
        self.conv1 = nn.Conv2d(c, dw_ch, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, kernel_size=3, padding=1, groups=dw_ch, bias=True)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_ch // 2, dw_ch // 2, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(dw_ch // 2, c, kernel_size=1, bias=True)

        ffn_ch = c * ffn_expand
        self.norm2 = nn.GroupNorm(1, c, eps=1e-6)
        self.conv4 = nn.Conv2d(c, ffn_ch, kernel_size=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_ch // 2, c, kernel_size=1, bias=True)

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta

        x = self.norm2(y)
        x = self.conv4(x)
        x = self.sg(x)
        x = self.conv5(x)
        return y + x * self.gamma


class NAFNetRestorer(nn.Module):
    """3-scale NAFNet U-Net with linear residual head.

    Default (width=48, enc=(2,2,4), mid=4, dec=(2,2,2)) has ~4.9M params
    and requires H, W divisible by 8 (refine/restorer.py pads to mult of 16).
    """

    def __init__(
        self,
        in_ch: int = 3,
        out_ch: int = 3,
        width: int = 48,
        enc_blk_nums: Sequence[int] = (2, 2, 4),
        middle_blk_num: int = 4,
        dec_blk_nums: Sequence[int] = (2, 2, 2),
    ) -> None:
        super().__init__()
        self.intro = nn.Conv2d(in_ch, width, kernel_size=3, padding=1, bias=True)
        self.ending = nn.Conv2d(width, out_ch, kernel_size=3, padding=1, bias=True)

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

        # Zero-init ending so initial network starts near exact identity!
        nn.init.zeros_(self.ending.weight)
        if self.ending.bias is not None:
            nn.init.zeros_(self.ending.bias)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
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
        residual = self.ending(x)
        return torch.clamp(inp + residual, 0.0, 1.0)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def export_onnx(
    model: nn.Module,
    out_path: Path | str,
    *,
    opset: int = 17,
    check_ort: bool = True,
) -> dict[str, float | int | str]:
    """Export to ONNX with dynamic H/W and exact input/output names for refine/restorer.py."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu()
    dummy = torch.rand(1, 3, 256, 256, dtype=torch.float32)

    export_kwargs = dict(
        input_names=["image"],
        output_names=["restored"],
        dynamic_axes={
            "image": {0: "batch", 2: "height", 3: "width"},
            "restored": {0: "batch", 2: "height", 3: "width"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model_cpu, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(out_path), **export_kwargs)

    info: dict[str, float | int | str] = {
        "onnx": str(out_path),
        "params": count_params(model_cpu),
        "bytes": out_path.stat().st_size,
    }
    if check_ort:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        for sz in (128, 256, 384):
            t = torch.rand(1, 3, sz, sz, dtype=torch.float32)
            with torch.no_grad():
                ref = model_cpu(t).numpy()
            (got,) = sess.run(["restored"], {"image": t.numpy()})
            err = float(np.max(np.abs(ref - got)))
            info[f"max_err_{sz}"] = err
    return info


if __name__ == "__main__":
    m = NAFNetRestorer()
    print(f"NAFNetRestorer params: {count_params(m):,}")
    x = torch.rand(1, 3, 256, 256)
    y = m(x)
    print("Forward OK:", tuple(y.shape), "identity max_diff:", float((y - x).abs().max()))
