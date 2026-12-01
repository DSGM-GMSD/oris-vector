# Oris Vector

**Oris Vector** is an open-source, high-precision raster-to-SVG vectorization engine built on [Inkvec](https://github.com/logolabs/inkvec) (Apache-2.0) and powered by a custom **6.9M-parameter `NAFNetRestorer` (`restorer_v2_1.onnx`)**, a 3-tier pixel router, and whole-shape geometric primitive fitting.

Our goal is to **vectorize bitmaps the way a human designer would**: producing clean, faithful, minimal vector geometry with accurate colors and original backgrounds preserved — whether the source is a crisp high-resolution export or a degraded web JPEG, blurred icon, downscaled UI asset, or compressed typography.

---

## Visual Comparison (`Inkvec Raw` vs `Oris Vector v10.2`)

![Oris Vector Visual Comparison](docs/assets/hero_comparison.png)

---

## Benchmarks

![Oris Vector Benchmark Summary](docs/assets/benchmark_summary.png)

All benchmarks compare vectorized SVGs back against their **ground-truth source SVGs** across multiple independent, leak-free corpora (`0` training overlap).

### 1. Degraded Inputs (`heavy2`: `bench_v6` `n = 290` + `bench_type` `n = 40`)

Design principle: **trace what is visible**, the way a person would. A tinted or coloured
ground is part of the picture and stays in the SVG; changing it is an edit the user makes.
So `heavy2` keeps the blur, downscale, noise, JPEG and paper colour of the original
`heavy` condition (same seeds) but no posterization (which shifts every colour), and it
scores against the artist's SVG **on the same paper colour** the input shows.

| Corpus (`heavy2`, default settings) | SSIM ↑ | FLIP ↓ | `dE00` ↓ | Geom Error ↓ | Edge F1 ↑ | Nodes ↓ | `p95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bench_v6` (`n=290`, 8 icon/logo/emoji/synthetic families) | **`0.9852`** | `0.0578` | `0.924` | `0.561 px` | `0.9518` | `104.9` | `6.3 s` |
| `bench_type` (`n=40`, 16 unseen fonts) | **`0.9824`** | `0.0690` | `1.405` | `1.050 px` | `0.9394` | `177.0` | `5.5 s` |

- **Zero failures (`0/330`)**. Weakest families: `fluent_color` (gradients) `0.969`, `outlined_text` `0.963`, `logo` `0.976`.
- Numbers published before 2026-11-30 (`heavy` SSIM `0.9835`) turned light paper white and were scored against white references; they are not comparable.

### 2. Web JPEGs & Large-Image Speedup (`400–512 px`)

| Split | Condition (`n`) | SSIM ↑ | `dE00` ↓ | Edge F1 ↑ | Mean Latency | `p95` Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`bench_v6`** | `web` (`80` stratified, `v10.1`) | `0.9905` | `0.359` | `0.9837` | `9.92 s` | `19.7 s` |
| **`bench_v6`** | **`web` (`80` stratified, `v10.2`)** | **`0.9903`** | `0.374` | `0.9826` | **`2.43 s` (4.08× faster)** | **`4.5 s` (4.38× faster)** |
| **`bench_type`** | `web` (`40`, 16 unseen fonts, `v10.2`) | **`0.9941`** | **`0.297`** | **`0.9957`** | **`3.85 s` (−33%)** | **`8.0 s`** |

---

## Architecture

Oris Vector uses a **3-tier pixel-only router** (`refine/run_v2.py`) so clean files never suffer unnecessary filtering while damaged inputs get full neural restoration + fallback geometric cleanup:

1. **Tier 1 — Clean Lossless Route (`refine/inkvec_trace.py: try_clean_route`):**
   Sharp lossless PNGs (including native 32-bit alpha & `<linearGradient>`/`<radialGradient>` artwork) trace directly through `Inkvec` and pass a strict self-SSIM gate.
2. **Pre-pass — `NAFNetRestorer v2.1` (`refine/restorer.py`, `27.75 MB` ONNX):**
   - ONNX-safe & DirectML-safe `NAFNetRestorer(width=48)` (`6,884,787` params, `GroupNorm(1, C)`, linear residual head — no `Sigmoid` saturation).
   - Removes Gaussian blur, JPEG ringing, and downscale aliasing **while keeping the visible background colour** (tinted, coloured or grey grounds are traced as they look).
   - Adaptive CPU tiling (`256 / 512 / 384 / 512`) eliminates redundant 4-tile overlap on `257–512 px` rasters.
3. **Tier 2 — Restored Direct Inkvec (`try_restored_direct`):**
   If the restored raster reaches crisp edge spread (`< 2.6`) and high self-fidelity, it goes directly to Inkvec Quality mode (preserving thin outlines, typography, smooth gradients, and faithful colored grounds while skipping `--editability` superlinear overhead on `>300 px` complex scenes).
4. **Tier 3 — Restored Inkvec Fallback (`restored_fallback`):**
   Anything that passes neither gate is traced by Inkvec on the restored raster (`--lossy on`), with no fidelity gate — the same route as the Rust core. It replaced the former sub-pixel coverage trace, which simplified away the drawing on real detailed input (photographed signs, scans): in a blind A/B on 40 real images, the Rust core (already on this route) won 14 of the 15 pairs where Python had taken the sub-pixel trace, with 1 tie. When Tier 2 had traced the restored image and missed its gate (a crisp but noisy input: a photographed sign, a scan), Tier 3 caps the palette at 16 inks with a wider merge, so the noise is not traced as colour patches: on 20 such real images, −37% nodes and −23% time with slightly better self-fidelity, and preferred in a blind A/B.
5. **Post-pass — Geometric Primitives (`refine/whole_shapes.py`):**
   MDL-gated replacement of polygonal/bezier approximations with analytic `<rect>`, `<circle>`, **rotated `<ellipse>`** (normalized algebraic fit + exact Newton distance check), **concentric stroked frames** (`<rect [rx] fill="none" stroke=...>` / `<circle>`), regular polygons, and stars.

---

## Quickstart

### Prebuilt Downloads (Windows / Linux / macOS)

Download the ready-to-run archive for your OS from [**GitHub Releases**](https://github.com/DSGM-GMSD/oris-vector/releases/latest) (`windows-x86_64.zip`, `linux-x86_64.tar.gz`, or `macos-arm64.tar.gz`):
- Every archive bundles `oris-vector-app` (desktop GUI), `oris-vector-cli`, `restorer_v2_1.onnx`, and the ONNX Runtime shared library — extract and launch `oris-vector-app` directly with **zero installation**.

### Building from Source (Python CLI)
```bash
git clone https://github.com/DSGM-GMSD/oris-vector.git
cd oris-vector
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Install `inkvec` binary
Download or build `inkvec` (`>= 0.3.1`, Apache-2.0) from [logolabs/inkvec](https://github.com/logolabs/inkvec):
- Place `inkvec` / `inkvec.exe` in `./bin/`, **or** put it on `PATH`, **or** set `INKVEC_BIN=/path/to/inkvec`.

### 3. Download `restorer_v2_1.onnx` (automatic or manual)
Oris Vector automatically downloads `restorer_v2_1.onnx` from [Release `v0.1.0`](https://github.com/DSGM-GMSD/oris-vector/releases/tag/v0.1.0) into `checkpoints/restorer-v2/` on first run, or you can pre-fetch it explicitly:
```bash
python oris_vector.py --download-weights
```
(Set `RESTORER_WEIGHTS=/path/to/model.onnx` to use custom weights, or `ORIS_NO_DOWNLOAD=1` to disable auto-download.)

### 4. Vectorize an image
```bash
# Automatic 3-tier routing
python oris_vector.py input.png -o output.svg

# Limit palette + remove outer background
python oris_vector.py logo.jpg -o logo.svg --colors 12 --no-background

# Save routing & timing metadata
python oris_vector.py artwork.png -o artwork.svg --meta-out meta.json
```

#### Useful CLI Flags
- `--colors N` — Cap extracted palette size (e.g. `12` for flat logos, `32` for rich illustrations)
- `--no-background` — Knock out outer background face to transparency
- `--hypotheses` — Multi-hypothesis MDL search (lower `dE00` on subtle palettes, slower)
- `--layers` — Recover translucent overlapping layers
- `--corner-angle DEG` — Corner sharpness threshold (`1..60`, default `10`)
- `--use-symbols` — Deduplicate repeated harmonized shapes into `<defs>/<use>`
- `--monochrome` / `--bilevel` — Black ink artwork or two-tone scan/stamp modes
- `--editability` — Force Inkvec `--editability` even on `>300 px` inputs
- `--sketch` / `--sketch-strokes` — Illumination-normalized scan/sketch vectorization
- `--no-restore` — Bypass `NAFNetRestorer` pre-pass

---

## Training `NAFNetRestorer` Yourself

All model and training code is included in `train/` under Apache-2.0:
- `train/restorer_net.py` — `NAFNetRestorer` PyTorch module + ONNX exporter (`input: "image"`, `output: "restored"`).
- `train/build_kaggle_pack.py` — Leak-free corpus & validation bucket builder.
- `train/train_restorer.py` — Pure FP32 training script (avoids `SimpleGate` FP16 overflow on T4/Pascal GPUs) with in-memory PNG preloading, multi-bucket validation, and best-checkpoint ONNX export.

---

## Native Rust Desktop App (`oris-vector-app`) & Core CLI (`rust/`)

Oris Vector includes a full native Rust workspace with **zero Python runtime**:
- **`oris-vector-core`** — Embeds `inkvec` in-memory, `restorer_v2_1.onnx` (`6.88M`), compact `upscaler_v1.onnx` (`1.0M`, `3.95 MB`, automatic 2× super-resolution for `<= 192 px` logos: `+6.4` to `+11.2 dB` PSNR & `Edge F1 0.50 → 0.89` vs Bicubic), visible background colours kept as they look, in-memory `resvg` self-SSIM routing, and pure-Rust `whole_shapes` primitive fitting.
- **`oris-vector-app`** — Native cross-platform desktop app written **entirely in Rust with a [Slint](https://slint.dev) UI** (no WebView, no local HTTP server, no JavaScript) with:
  - **Crisp live-SVG viewport**: the visible region is re-rasterized with `resvg` at the window's physical resolution on every zoom/pan (coalesced on a background thread), so vectors stay razor sharp at any zoom while the original bitmap is shown pixel-exact
  - Interactive **A/B Split comparator**, **synchronized Side-by-Side** view, SVG-only / Original-only views, Full-Canvas focus mode, Light & Dark themes (persisted), and transparency checkerboard
  - **Bézier Curve & Path Inspector**: click any shape to see its tag, fill color and anchor count, with its bounding box, anchors and cubic control handles drawn on top; hide/show it to inspect the layers underneath
  - All tuning controls (`colors`, `precision`, `min_area`, `merge`, `Quality/Balanced/Fast`, `AI Restorer`, `Upscaler 2×`, `--no-background`, `whole_shapes`, `editability`, `harmonize`, `detect_strokes`, `hypotheses`, `max_dim`) with debounced live re-trace
  - **Native OS drag-and-drop, Clipboard Paste (Ctrl+V) + Parallel Bulk Filmstrip/Export** for folders and multi-file batches with Rayon workers
  - Keyboard shortcuts: `Ctrl+O` open · `Ctrl+Shift+O` open folder · `Ctrl+S` save · `Ctrl+V` paste · `0` fit · `1` actual size · `+`/`-` zoom · `I` inspector · `F` focus · `←`/`→` previous/next image
- **`oris-vector-cli`** — Single-file & Rayon parallel `--bulk` CLI.

### Build & Run (Rust)
```bash
cd rust
cargo build --release --workspace

# Launch Desktop GUI (optionally pass images or folders to queue)
./target/release/oris-vector-app
./target/release/oris-vector-app ./logos/ extra.png

# Single file CLI
./target/release/oris-vector-cli ../input.png -o ../output.svg --weights ../checkpoints/restorer-v2/restorer_v2_1.onnx

# Parallel bulk folder CLI
./target/release/oris-vector-cli --bulk ./input_folder -o ./output_svgs --weights ../checkpoints/restorer-v2/restorer_v2_1.onnx
```
*(Requires `onnxruntime.dll` / `libonnxruntime.so` next to the binary or via `--ort-dylib` / `ORT_DYLIB_PATH`.)*

On Linux, building the desktop app needs the fontconfig and xkbcommon development headers:
`sudo apt-get install pkg-config libfontconfig1-dev libxkbcommon-dev`.

### Rust vs Python Validation (2026-11-30, same items, paired bootstrap 95 % CI)

`bench_v6`: 80 items (10 per family) per condition; `bench_type`: all 40 per condition.
Default settings; times include one process start per image.

| Condition | Python SSIM / `dE00` / geom | Rust SSIM / `dE00` / geom | Verdict |
| :--- | :---: | :---: | :--- |
| `bench_v6 clean` | `0.9922` / `0.201` / `0.29 px` | `0.9930` / `0.144` / `0.15 px` | Rust equal or better |
| `bench_v6 web` | `0.9907` / `0.373` / `0.47 px` | `0.9923` / `0.253` / `0.20 px` | Rust better (`dE00`, geom) |
| `bench_v6 heavy2` | `0.9823` / `1.024` / `0.68 px` | `0.9862` / `0.754` / `0.39 px` | Rust better |
| `bench_v6 small` (128 px) | `0.9802` / `0.555` / `0.51 px` | `0.9786` / `0.741` / `0.42 px` | Rust worse on colour (`upscaler_v1` auto) |
| `bench_type clean` / `web` / `heavy2` | `0.9962` / `0.9942` / `0.9824` | `0.9962` / `0.9943` / `0.9828` | equal |
| `bench_type small` (128 px) | `0.9859` / `0.475` / `0.19 px` | `0.9815` / `0.809` / `0.36 px` | Rust worse (`upscaler_v1` auto; +55 % nodes) |

The 2× upscaler's `auto` mode currently fires on sharp small PNGs too, where it costs colour
accuracy and nodes (`--upscale off`: `bench_type small` SSIM `0.9858`, `dE00` `0.476`); it is
being changed to run only on small inputs that are not already clean.

---

## Smoke Verification

```bash
# Python suite
python tests/smoke_test.py

# Rust suite
cd rust && cargo test --workspace
```

---

## Roadmap

1. **Shared Rust Engine Crate (`oris-vector-core` + CLI)** — ✅ **Done** (`rust/crates/oris-vector-core` + `oris-vector-cli`).
2. **Desktop Bulk Vectorizer App (`oris-vector-app`)** — ✅ **Done** (`rust/crates/oris-vector-app`: pure Rust + Slint VTracer-style UI + drag-and-drop parallel bulk queue).
3. **Real-world benchmark** — images as they actually arrive (screenshots, re-shared social-media images, phone photos, AI-generated logos, scans), judged blind by a person.

---

## License & Acknowledgments

- **Oris Vector** is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)) — this covers the Python pipeline, `oris-vector-core` and `oris-vector-cli`.
- The desktop GUI **`oris-vector-app`** uses [Slint](https://slint.dev) under its open-source **GPL-3.0-only** license, so the app crate and its binary are distributed under **GPL-3.0-only** (see [`rust/crates/oris-vector-app/LICENSE`](rust/crates/oris-vector-app/LICENSE)). The Apache-2.0 code it links is GPLv3-compatible and remains available under Apache-2.0 on its own.
- Built on **[logolabs/inkvec](https://github.com/logolabs/inkvec)** (Apache-2.0) — upstream notices preserved in [`third_party/inkvec/`](third_party/inkvec/).
- Benchmark visual examples use open-licensed assets from Lucide (ISC/MIT), Material Icons (Apache-2.0), Noto Emoji (Apache-2.0), Fluent Emoji (MIT), OpenClipart (CC0), and Google Fonts (OFL-1.1).
