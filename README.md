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

### 1. Degraded Inputs (`bench_v6 heavy`, `n = 290`, 8 icon/logo/emoji/synthetic families)

| Engine | Mean SSIM ↑ | FLIP ↓ | `dE00` ↓ | Geom Error ↓ | Edge F1 ↑ | Nodes ↓ | Time/img |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`v6` / Inkvec Denoiser 19.7M) | `0.9236` | `0.0888` | `1.69` | `0.86 px` | `0.8822` | `246.8` | — |
| Oris v10 (`NAFNetRestorer v2`, 6.9M) | `0.9748` | `0.0576` | `1.009` | `0.606 px` | `0.9430` | `104.7` | `4.30 s` |
| **Oris v10.1 / v10.2 (`restorer_v2_1.onnx`)** | **`0.9835`** | **`0.0522`** | **`0.886`** | **`0.537 px`** | **`0.9502`** | **`90.8` (−63%)** | **`2.92 s`** |

- **Zero failures (`0/290`)**; worst-case heavy outlier raised from `0.387` (`v10`) to **`0.8848`**.
- **Per-family `heavy` SSIM highlights (`v6 → v10.1+`):** `lucide` `0.9628 → 0.9836`, `material` `0.8803 → 0.9921`, `simple-icons` `0.7741 → 0.9928`, `logo` `0.9301 → 0.9767`, `openmoji` `0.9680 → 0.9868`, `fluent_color` `0.9343 → 0.9660`.

### 2. Web JPEGs & Large-Image Speedup (`400–512 px`)

| Split | Condition (`n`) | SSIM ↑ | `dE00` ↓ | Edge F1 ↑ | Mean Latency | `p95` Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`bench_v6`** | `web` (`80` stratified, `v10.1`) | `0.9905` | `0.359` | `0.9837` | `9.92 s` | `19.7 s` |
| **`bench_v6`** | **`web` (`80` stratified, `v10.2`)** | **`0.9903`** | `0.374` | `0.9826` | **`2.43 s` (4.08× faster)** | **`4.5 s` (4.38× faster)** |
| **`bench_type`** | `web` (`40`, 16 unseen fonts, `v10.2`) | **`0.9941`** | **`0.297`** | **`0.9957`** | **`3.85 s` (−33%)** | **`8.0 s`** |
| **`bench_type`** | `heavy` (`40`, 16 unseen fonts) | **`0.9825`** | **`1.295`** | **`0.9473`** | **`2.10 s`** | **`3.0 s`** |

---

## Architecture

Oris Vector uses a **3-tier pixel-only router** (`refine/run_v2.py`) so clean files never suffer unnecessary filtering while damaged inputs get full neural restoration + fallback geometric cleanup:

1. **Tier 1 — Clean Lossless Route (`refine/inkvec_trace.py: try_clean_route`):**
   Sharp lossless PNGs (including native 32-bit alpha & `<linearGradient>`/`<radialGradient>` artwork) trace directly through `Inkvec` and pass a strict self-SSIM gate.
2. **Pre-pass — `NAFNetRestorer v2.1` (`refine/restorer.py`, `27.75 MB` ONNX):**
   - ONNX-safe & DirectML-safe `NAFNetRestorer(width=48)` (`6,884,787` params, `GroupNorm(1, C)`, linear residual head — no `Sigmoid` saturation).
   - Removes Gaussian blur, JPEG ringing, and downscale aliasing **while faithfully preserving original background colors by default** (`whiten_paper=False`; opt-in via `--whiten-paper` when cleaning photographed/aged paper scans).
   - Adaptive CPU tiling (`256 / 512 / 384 / 512`) eliminates redundant 4-tile overlap on `257–512 px` rasters.
3. **Tier 2 — Restored Direct Inkvec (`try_restored_direct`):**
   If the restored raster reaches crisp edge spread (`< 2.6`) and high self-fidelity, it goes directly to Inkvec Quality mode (preserving thin outlines, typography, smooth gradients, and faithful colored grounds while skipping `--editability` superlinear overhead on `>300 px` complex scenes).
4. **Tier 3 — Sub-pixel Coverage Fallback (`refine/subpixel_trace.py`):**
   Handles extreme blur or explicit `--whiten-paper` paper-whitening scans via K-means palette extraction, anti-edge-spill ink assignment, and `2×` smooth coverage tracing.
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
- `--whiten-paper` — Whiten uniform aged/tinted scan paper backgrounds to `#ffffff` (off by default; preserves original background color)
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
- **`oris-vector-core`** — Embeds `inkvec` in-memory, `restorer_v2_1.onnx` (`6.88M`), compact `upscaler_v1.onnx` (`1.0M`, `3.95 MB`, automatic 2× super-resolution for `<= 192 px` logos: `+6.4` to `+11.2 dB` PSNR & `Edge F1 0.50 → 0.89` vs Bicubic), faithful background preservation (`whiten_paper = false` default), in-memory `resvg` self-SSIM routing, and pure-Rust `whole_shapes` primitive fitting.
- **`oris-vector-app`** — Native cross-platform desktop app written **entirely in Rust with a [Slint](https://slint.dev) UI** (no WebView, no local HTTP server, no JavaScript) with:
  - **Crisp live-SVG viewport**: the visible region is re-rasterized with `resvg` at the window's physical resolution on every zoom/pan (coalesced on a background thread), so vectors stay razor sharp at any zoom while the original bitmap is shown pixel-exact
  - Interactive **A/B Split comparator**, **synchronized Side-by-Side** view, SVG-only / Original-only views, Full-Canvas focus mode, Light & Dark themes (persisted), and transparency checkerboard
  - **Bézier Curve & Path Inspector**: click any shape to see its tag, fill color and anchor count, with its bounding box, anchors and cubic control handles drawn on top; hide/show it to inspect the layers underneath
  - All tuning controls (`colors`, `precision`, `min_area`, `merge`, `Quality/Balanced/Fast`, `AI Restorer`, `Upscaler 2×`, `--whiten-paper` opt-in, `--no-background`, `whole_shapes`, `editability`, `harmonize`, `detect_strokes`, `hypotheses`, `max_dim`) with debounced live re-trace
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

### Rust vs Python Validation (30-image stratified check)

| Subset | Python v10.2 (SSIM / geom / nodes) | Rust Release (SSIM / geom / nodes) | Rust `--bulk` Speedup |
| :--- | :---: | :---: | :---: |
| `bench_v6 web` (`400px`, `n=12`) | `0.9901` / `0.274 px` / `62.8` | **`0.9904` / `0.265 px` / `60.3`** | **`1.00 s/img` (`1.89×` faster)** |
| `bench_v6 heavy` (`256px`, `n=12`, `--whiten-paper`) | `0.9766` / `0.451 px` / `69.8` | `0.9759` / `0.448 px` / **`65.8`** | **`0.68 s/img` (`2.31×` faster)** |
| `bench_type web` (`512px`, `n=6`) | `0.9938` / `0.161 px` / `368.3` | **`0.9942`** / `0.186 px` / **`336.2`** | **`1.74 s/img` (`1.20×` faster)** |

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
3. **TraceDraw Bitmap Tracer Integration** — Upgrade [tracedraw/tracedraw](https://github.com/tracedraw/tracedraw)'s *Trace Bitmap* engine while preserving all editor adjustment controls.

---

## License & Acknowledgments

- **Oris Vector** is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)) — this covers the Python pipeline, `oris-vector-core` and `oris-vector-cli`.
- The desktop GUI **`oris-vector-app`** uses [Slint](https://slint.dev) under its open-source **GPL-3.0-only** license, so the app crate and its binary are distributed under **GPL-3.0-only** (see [`rust/crates/oris-vector-app/LICENSE`](rust/crates/oris-vector-app/LICENSE)). The Apache-2.0 code it links is GPLv3-compatible and remains available under Apache-2.0 on its own.
- Built on **[logolabs/inkvec](https://github.com/logolabs/inkvec)** (Apache-2.0) — upstream notices preserved in [`third_party/inkvec/`](third_party/inkvec/).
- Benchmark visual examples use open-licensed assets from Lucide (ISC/MIT), Material Icons (Apache-2.0), Noto Emoji (Apache-2.0), Fluent Emoji (MIT), OpenClipart (CC0), and Google Fonts (OFL-1.1).
