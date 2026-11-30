use crate::{Error, Result};
use image::{Rgb, RgbImage};
use ort::session::Session;
use ort::value::Tensor;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

const OVERLAP: usize = 32;
const SNAP: f32 = 6.0 / 255.0;

static ORT_INIT: OnceLock<std::result::Result<(), String>> = OnceLock::new();

/// Ensure ONNX Runtime dynamic library is initialized once per process.
pub fn init_ort_dylib(explicit_dylib: Option<&Path>) -> Result<()> {
    let res = ORT_INIT.get_or_init(|| {
        if let Some(p) = explicit_dylib {
            if p.exists() {
                return ort::init_from(p)
                    .map(|b| {
                        let _ = b.commit();
                    })
                    .map_err(|e| format!("ort::init_from({}): {e}", p.display()));
            }
        }
        if let Ok(env_p) = std::env::var("ORT_DYLIB_PATH") {
            let p = PathBuf::from(env_p.trim());
            if p.exists() {
                return ort::init_from(&p)
                    .map(|b| {
                        let _ = b.commit();
                    })
                    .map_err(|e| format!("ort::init_from({}): {e}", p.display()));
            }
        }
        let mut cands: Vec<PathBuf> = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                cands.push(dir.join("onnxruntime.dll"));
                cands.push(dir.join("libonnxruntime.so"));
                cands.push(dir.join("libonnxruntime.dylib"));
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            for ancestor in cwd.ancestors().take(4) {
                cands.push(ancestor.join("onnxruntime.dll"));
                cands.push(ancestor.join(".venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll"));
                cands.push(
                    ancestor.join(
                        "vectorizador-pipeline/.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll",
                    ),
                );
            }
        }
        for c in cands {
            if c.exists() {
                return ort::init_from(&c)
                    .map(|b| {
                        let _ = b.commit();
                    })
                    .map_err(|e| format!("ort::init_from({}): {e}", c.display()));
            }
        }
        Err(
            "Could not locate onnxruntime dynamic library (set ORT_DYLIB_PATH or pass --ort-dylib, \
             or place onnxruntime.dll next to the executable)"
                .into(),
        )
    });
    match res {
        Ok(()) => Ok(()),
        Err(msg) => Err(Error::Ort(msg.clone())),
    }
}

pub fn pick_tile(h: usize, w: usize) -> usize {
    if let Ok(v) = std::env::var("RESTORER_TILE") {
        if let Ok(n) = v.trim().parse::<usize>() {
            return n.max(128);
        }
    }
    let m = h.max(w);
    if m <= 256 {
        256
    } else if m <= 512 {
        512
    } else if m <= 768 {
        384
    } else {
        512
    }
}

fn tile_starts(n: usize, tile: usize) -> Vec<usize> {
    if n <= tile {
        return vec![0];
    }
    let step = tile.saturating_sub(OVERLAP).max(1);
    let mut s: Vec<usize> = (0..=(n - tile)).step_by(step).collect();
    if *s.last().unwrap_or(&0) != n - tile {
        s.push(n - tile);
    }
    s
}

fn axis_weights(start: usize, n: usize, tile: usize) -> Vec<f32> {
    let mut w = vec![1.0f32; tile];
    let denom = (OVERLAP + 1) as f32;
    if start > 0 {
        for i in 0..OVERLAP.min(tile) {
            w[i] = (i + 1) as f32 / denom;
        }
    }
    if start + tile < n {
        for i in 0..OVERLAP.min(tile) {
            let idx = tile - OVERLAP + i;
            let ramp = (OVERLAP - i) as f32 / denom;
            w[idx] = w[idx].min(ramp);
        }
    }
    w
}

/// Thread-safe ONNX Runtime NAFNetRestorer wrapper.
pub struct Restorer {
    weights_path: PathBuf,
    session: Mutex<Session>,
}

impl Restorer {
    pub fn load(weights_path: &Path, explicit_ort_dylib: Option<&Path>) -> Result<Self> {
        if !weights_path.exists() {
            return Err(Error::MissingWeights(weights_path.to_path_buf()));
        }
        init_ort_dylib(explicit_ort_dylib)?;
        let session = Session::builder()
            .map_err(|e| Error::Ort(format!("Session::builder: {e}")))?
            .commit_from_file(weights_path)
            .map_err(|e| Error::Ort(format!("commit_from_file({}): {e}", weights_path.display())))?;
        Ok(Self {
            weights_path: weights_path.to_path_buf(),
            session: Mutex::new(session),
        })
    }

    pub fn weights_path(&self) -> &Path {
        &self.weights_path
    }

    /// Restore an RGB8 image cleanly, preserving original background color unless `whiten_paper`.
    pub fn restore_rgb(&self, rgb: &RgbImage, whiten_paper: bool) -> Result<RgbImage> {
        let w = rgb.width() as usize;
        let h = rgb.height() as usize;
        let mut inp01 = vec![0.0f32; w * h * 3];
        for (i, px) in rgb.pixels().enumerate() {
            inp01[i * 3] = px[0] as f32 / 255.0;
            inp01[i * 3 + 1] = px[1] as f32 / 255.0;
            inp01[i * 3 + 2] = px[2] as f32 / 255.0;
        }

        let tile = pick_tile(h, w);
        let pad_h = h.max(64).div_ceil(16) * 16;
        let pad_w = w.max(64).div_ceil(16) * 16;
        let tile_h = tile.min(pad_h);
        let tile_w = tile.min(pad_w);

        // Edge-padded HWC f32 image
        let mut padded = vec![0.0f32; pad_h * pad_w * 3];
        for py in 0..pad_h {
            let sy = py.min(h - 1);
            for px in 0..pad_w {
                let sx = px.min(w - 1);
                let src = (sy * w + sx) * 3;
                let dst = (py * pad_w + px) * 3;
                padded[dst..dst + 3].copy_from_slice(&inp01[src..src + 3]);
            }
        }

        let ys = tile_starts(pad_h, tile_h);
        let xs = tile_starts(pad_w, tile_w);
        let mut acc = vec![0.0f32; pad_h * pad_w * 3];
        let mut wsum = vec![0.0f32; pad_h * pad_w];

        {
            let mut sess = self
                .session
                .lock()
                .map_err(|_| Error::Internal("restorer session lock poisoned".into()))?;
            for &y0 in &ys {
                let wy = axis_weights(y0, pad_h, tile_h);
                for &x0 in &xs {
                    let wx = axis_weights(x0, pad_w, tile_w);
                    let plane = tile_h * tile_w;
                    let mut nchw = vec![0.0f32; 3 * plane];
                    for ty in 0..tile_h {
                        for tx in 0..tile_w {
                            let src = ((y0 + ty) * pad_w + (x0 + tx)) * 3;
                            let idx = ty * tile_w + tx;
                            nchw[idx] = padded[src];
                            nchw[plane + idx] = padded[src + 1];
                            nchw[2 * plane + idx] = padded[src + 2];
                        }
                    }
                    let tensor = Tensor::from_array((vec![1usize, 3, tile_h, tile_w], nchw))
                        .map_err(|e| Error::Ort(format!("Tensor::from_array: {e}")))?;
                    let outputs = sess
                        .run(ort::inputs!["image" => tensor])
                        .map_err(|e| Error::Ort(format!("session.run: {e}")))?;
                    let (_, out_slice) = outputs["restored"]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| Error::Ort(format!("try_extract_tensor: {e}")))?;

                    for ty in 0..tile_h {
                        let wy_v = wy[ty];
                        for tx in 0..tile_w {
                            let t = wy_v * wx[tx];
                            let idx = ty * tile_w + tx;
                            let dst = (y0 + ty) * pad_w + (x0 + tx);
                            acc[dst * 3] += out_slice[idx] * t;
                            acc[dst * 3 + 1] += out_slice[plane + idx] * t;
                            acc[dst * 3 + 2] += out_slice[2 * plane + idx] * t;
                            wsum[dst] += t;
                        }
                    }
                }
            }
        }

        let mut out01 = vec![0.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let s = y * pad_w + x;
                let ws = wsum[s].max(1e-6);
                let d = (y * w + x) * 3;
                out01[d] = acc[s * 3] / ws;
                out01[d + 1] = acc[s * 3 + 1] / ws;
                out01[d + 2] = acc[s * 3 + 2] / ws;
            }
        }

        if !whiten_paper {
            preserve_background(&inp01, &mut out01, w, h);
        }

        let mut out_img = RgbImage::new(w as u32, h as u32);
        for (i, px) in out_img.pixels_mut().enumerate() {
            let mut r = (out01[i * 3].clamp(0.0, 1.0) * 255.0).round() / 255.0;
            let mut g = (out01[i * 3 + 1].clamp(0.0, 1.0) * 255.0).round() / 255.0;
            let mut b = (out01[i * 3 + 2].clamp(0.0, 1.0) * 255.0).round() / 255.0;
            if r >= 1.0 - SNAP && g >= 1.0 - SNAP && b >= 1.0 - SNAP {
                r = 1.0;
                g = 1.0;
                b = 1.0;
            } else if r <= SNAP && g <= SNAP && b <= SNAP {
                r = 0.0;
                g = 0.0;
                b = 0.0;
            }
            *px = Rgb([
                (r * 255.0 + 0.5) as u8,
                (g * 255.0 + 0.5) as u8,
                (b * 255.0 + 0.5) as u8,
            ]);
        }
        Ok(out_img)
    }
}

fn median_sorted(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// Restore uniform non-white backgrounds when NAFNet bleached them toward white.
pub fn preserve_background(inp01: &[f32], out01: &mut [f32], w: usize, h: usize) {
    if w < 2 || h < 2 {
        return;
    }
    let mut b_in = [Vec::new(), Vec::new(), Vec::new()];
    let mut b_out = [Vec::new(), Vec::new(), Vec::new()];
    let mut push_px = |x: usize, y: usize| {
        let i = (y * w + x) * 3;
        for c in 0..3 {
            b_in[c].push(inp01[i + c]);
            b_out[c].push(out01[i + c]);
        }
    };
    for x in 0..w {
        push_px(x, 0);
        push_px(x, h - 1);
    }
    for y in 0..h {
        push_px(0, y);
        push_px(w - 1, y);
    }

    let bg_in = [
        median_sorted(&mut b_in[0]),
        median_sorted(&mut b_in[1]),
        median_sorted(&mut b_in[2]),
    ];
    let bg_out = [
        median_sorted(&mut b_out[0]),
        median_sorted(&mut b_out[1]),
        median_sorted(&mut b_out[2]),
    ];
    let mut mad_vals = Vec::with_capacity(b_in[0].len() * 3);
    for c in 0..3 {
        for &v in &b_in[c] {
            mad_vals.push((v - bg_in[c]).abs());
        }
    }
    let mad_in = median_sorted(&mut mad_vals);
    let bg_out_min = bg_out[0].min(bg_out[1]).min(bg_out[2]);
    let bg_shift = (bg_out[0] - bg_in[0])
        .max(bg_out[1] - bg_in[1])
        .max(bg_out[2] - bg_in[2]);
    if mad_in > 0.04 || bg_out_min < 0.95 || bg_shift < 0.03 {
        return;
    }

    let n = w * h;
    let mut seed = vec![false; n];
    for i in 0..n {
        let o0 = out01[i * 3];
        let o1 = out01[i * 3 + 1];
        let o2 = out01[i * 3 + 2];
        if o0.min(o1).min(o2) < 0.90 {
            continue;
        }
        let d_bg = (inp01[i * 3] - bg_in[0])
            .abs()
            .max((inp01[i * 3 + 1] - bg_in[1]).abs())
            .max((inp01[i * 3 + 2] - bg_in[2]).abs());
        let d_wh = (1.0 - inp01[i * 3])
            .abs()
            .max((1.0 - inp01[i * 3 + 1]).abs())
            .max((1.0 - inp01[i * 3 + 2]).abs());
        if d_bg <= 0.16 && d_bg < d_wh * 0.85 {
            seed[i] = true;
        }
    }

    // Verify at least one border pixel is seeded (8-connected check not even needed if BFS from borders)
    let mut touches_border = false;
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    for x in 0..w {
        for &y in &[0, h - 1] {
            let idx = y * w + x;
            if seed[idx] && !visited[idx] {
                visited[idx] = true;
                touches_border = true;
                q.push_back((x, y));
            }
        }
    }
    for y in 0..h {
        for &x in &[0, w - 1] {
            let idx = y * w + x;
            if seed[idx] && !visited[idx] {
                visited[idx] = true;
                touches_border = true;
                q.push_back((x, y));
            }
        }
    }
    if !touches_border {
        return;
    }
    // Note: keep all `seed` (both exterior background & interior background holes), matching Python `_preserve_background`
    let _ = &mut q;

    // Dilate `seed` by 2 pixels (8-neighborhood iterations=2 -> Chebyshev radius 2; 4-neighborhood matches ndi.binary_dilation iterations=2)
    let mut zone = seed.clone();
    for _ in 0..2 {
        let prev = zone.clone();
        for y in 0..h {
            for x in 0..w {
                if prev[y * w + x] {
                    if x > 0 {
                        zone[y * w + (x - 1)] = true;
                    }
                    if x + 1 < w {
                        zone[y * w + (x + 1)] = true;
                    }
                    if y > 0 {
                        zone[(y - 1) * w + x] = true;
                    }
                    if y + 1 < h {
                        zone[(y + 1) * w + x] = true;
                    }
                }
            }
        }
    }

    for i in 0..n {
        if !zone[i] {
            continue;
        }
        let o0 = out01[i * 3];
        let o1 = out01[i * 3 + 1];
        let o2 = out01[i * 3 + 2];
        if seed[i] && o0.min(o1).min(o2) >= 0.97 {
            out01[i * 3] = bg_in[0];
            out01[i * 3 + 1] = bg_in[1];
            out01[i * 3 + 2] = bg_in[2];
        } else {
            out01[i * 3] = (o0 * bg_in[0]).clamp(0.0, 1.0);
            out01[i * 3 + 1] = (o1 * bg_in[1]).clamp(0.0, 1.0);
            out01[i * 3 + 2] = (o2 * bg_in[2]).clamp(0.0, 1.0);
        }
    }
}
