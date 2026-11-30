# Training `NAFNetUpscaler2x` (`upscaler_v1.onnx`) on Kaggle

Compact **~1.0M-parameter (~3.93 MB ONNX)** 2× Super-Resolution + Restoration model for small raster logos (`<= 192 px`).

- **No new dataset upload required:** reuses your existing **`kaggle_pack`** dataset directly (`train/` + `val.jsonl`).
- **Trained cleanly on white, pastel, colored, and dark grounds** (same shared background on both LR and HR — zero background bleaching).
- **Safe for clean AND degraded icons:** 28% clean 2× downscales + 72% Web JPEG/WebP, micro-downscale blur, and noise.
- **FP32 default** (`SimpleGate` avoids FP16 NaN overflows on T4 GPUs) with EMA weights, 5-minute checkpointing, and automatic `upscaler_v1.onnx` export on every best validation score.

---

## 1-Cell Kaggle Notebook Runner (~4.5 hours, keeps ~8.5h of your 13h quota)

Set Kaggle Notebook Accelerator to **GPU T4 x2** (or **GPU T4** / **P100**), attach your **`kaggle_pack`** dataset, and run this cell:

```python
import os, pathlib, subprocess

# 1) Clone or update Oris Vector repo
repo = pathlib.Path("/kaggle/working/oris-vector")
if not repo.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/DSGM-GMSD/oris-vector.git", str(repo)], check=True)
else:
    subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)

# 2) Auto-detect attached kaggle_pack directory
cands = sorted(pathlib.Path("/kaggle/input").glob("**/train.json"))
assert cands, "Attach your kaggle_pack dataset to this Kaggle Notebook first!"
data_dir = cands[0].parent
print("Detected dataset:", data_dir)

# 3) Launch 4.5-hour FP32 training (saves best upscaler_v1.onnx & last.pt every eval/5m)
out_dir = pathlib.Path("/kaggle/working/upscaler_v1_out")
cmd = [
    "python3", "-u", str(repo / "train" / "train_upscaler.py"),
    "--data", str(data_dir),
    "--out", str(out_dir),
    "--hours", "4.5",
    "--steps", "60000",
    "--batch", "32",
    "--eval-every", "1000",
    "--save-min", "5",
    "--onnx-name", "upscaler_v1.onnx",
]
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)
```

---

## Output Files & Optional Resume

After the run finishes, download **`/kaggle/working/upscaler_v1_out/upscaler_v1.onnx`** (~3.93 MB) plus `history.json` and `val_preview_2x.png`.

To extend training later (e.g. another 3–4 hours up to 90k steps):
1. Attach your previous notebook output dataset (or keep `last.pt` in `out_dir`).
2. Pass `--resume /kaggle/input/.../last.pt --steps 90000 --hours 4.0`.

## Local Validation After Downloading `upscaler_v1.onnx`

```bash
python train/eval_small_bench.py \
  --onnx /path/to/upscaler_v1.onnx \
  --input-dir ../kaggle_pack/val \
  --sizes 64,96,128 \
  --degradations clean,jpeg,heavy
```
