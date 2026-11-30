use crate::restorer::init_ort_dylib;
use crate::{Error, Result};
use image::{Rgb, RgbImage};
use ort::session::Session;
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const TILE: usize = 192;
const OVERLAP: usize = 16;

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

fn axis_weights_2x(start: usize, n: usize, tile: usize) -> Vec<f32> {
    let out_tile = tile * 2;
    let out_ov = OVERLAP * 2;
    let mut w = vec![1.0f32; out_tile];
    let denom = (out_ov + 1) as f32;
    if start > 0 {
        for (i, slot) in w.iter_mut().enumerate().take(out_ov.min(out_tile)) {
            *slot = (i + 1) as f32 / denom;
        }
    }
    if start + tile < n {
        for i in 0..out_ov.min(out_tile) {
            let idx = out_tile - out_ov + i;
            let ramp = (out_ov - i) as f32 / denom;
            w[idx] = w[idx].min(ramp);
        }
    }
    w
}

/// Thread-safe ONNX Runtime NAFNetUpscaler2x wrapper (`upscaler_v1.onnx`).
pub struct Upscaler {
    weights_path: PathBuf,
    session: Mutex<Session>,
}

impl Upscaler {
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

    /// Super-resolve & restore an RGB8 image by 2x, faithfully preserving background color.
    pub fn upscale_rgb_2x(&self, rgb: &RgbImage) -> Result<RgbImage> {
        let w = rgb.width() as usize;
        let h = rgb.height() as usize;
        if w == 0 || h == 0 {
            return Err(Error::InvalidImage("empty image".into()));
        }

        let pad_h = h.div_ceil(4) * 4;
        let pad_w = w.div_ceil(4) * 4;
        let mut padded = vec![0.0f32; pad_h * pad_w * 3];
        for py in 0..pad_h {
            let sy = py.min(h - 1);
            for px in 0..pad_w {
                let sx = px.min(w - 1);
                let p = rgb.get_pixel(sx as u32, sy as u32);
                let dst = (py * pad_w + px) * 3;
                padded[dst] = p[0] as f32 / 255.0;
                padded[dst + 1] = p[1] as f32 / 255.0;
                padded[dst + 2] = p[2] as f32 / 255.0;
            }
        }

        let out_pad_h = pad_h * 2;
        let out_pad_w = pad_w * 2;
        let mut acc = vec![0.0f32; out_pad_h * out_pad_w * 3];
        let mut wsum = vec![0.0f32; out_pad_h * out_pad_w];

        // Single-shot fast path for all small logos (<= 256px), tiled fallback above
        let tile_h = if pad_h <= 256 { pad_h } else { TILE.min(pad_h) };
        let tile_w = if pad_w <= 256 { pad_w } else { TILE.min(pad_w) };
        let ys = tile_starts(pad_h, tile_h);
        let xs = tile_starts(pad_w, tile_w);

        {
            let mut sess = self
                .session
                .lock()
                .map_err(|_| Error::Internal("upscaler session lock poisoned".into()))?;
            for &y0 in &ys {
                let wy = axis_weights_2x(y0, pad_h, tile_h);
                for &x0 in &xs {
                    let wx = axis_weights_2x(x0, pad_w, tile_w);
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
                        .map_err(|e| Error::Ort(format!("upscaler session.run: {e}")))?;
                    let (_, out_slice) = outputs["upscaled"]
                        .try_extract_tensor::<f32>()
                        .map_err(|e| Error::Ort(format!("upscaler try_extract_tensor: {e}")))?;

                    let oh = tile_h * 2;
                    let ow = tile_w * 2;
                    let oplane = oh * ow;
                    let oy0 = y0 * 2;
                    let ox0 = x0 * 2;
                    for ty in 0..oh {
                        let wy_v = wy[ty];
                        for tx in 0..ow {
                            let t = wy_v * wx[tx];
                            let idx = ty * ow + tx;
                            let dst = (oy0 + ty) * out_pad_w + (ox0 + tx);
                            acc[dst * 3] += out_slice[idx] * t;
                            acc[dst * 3 + 1] += out_slice[oplane + idx] * t;
                            acc[dst * 3 + 2] += out_slice[2 * oplane + idx] * t;
                            wsum[dst] += t;
                        }
                    }
                }
            }
        }

        let out_w = w * 2;
        let out_h = h * 2;
        let mut out_img = RgbImage::new(out_w as u32, out_h as u32);
        for y in 0..out_h {
            for x in 0..out_w {
                let s = y * out_pad_w + x;
                let ws = wsum[s].max(1e-6);
                let r = (acc[s * 3] / ws).clamp(0.0, 1.0);
                let g = (acc[s * 3 + 1] / ws).clamp(0.0, 1.0);
                let b = (acc[s * 3 + 2] / ws).clamp(0.0, 1.0);
                out_img.put_pixel(
                    x as u32,
                    y as u32,
                    Rgb([
                        (r * 255.0).round() as u8,
                        (g * 255.0).round() as u8,
                        (b * 255.0).round() as u8,
                    ]),
                );
            }
        }
        Ok(out_img)
    }
}
