//! Oris Vector core Rust engine.
//!
//! Embeds Inkvec in-memory, `NAFNetRestorer v2.1` (`restorer_v2_1.onnx` via `ort`),
//! faithful background color preservation (`whiten_paper: false` default), and
//! MDL-gated analytic whole-shape primitive fitting (`whole_shapes`).

pub mod metrics;
pub mod restorer;
pub mod router;
pub mod upscaler;
pub mod whole_shapes;

use image::{DynamicImage, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use thiserror::Error;

pub use restorer::Restorer;
pub use upscaler::Upscaler;
pub use whole_shapes::{fit_whole_shapes, WholeShapesStats};

#[derive(Error, Debug)]
pub enum Error {
    #[error("invalid image: {0}")]
    InvalidImage(String),
    #[error("missing restorer weights at {0}")]
    MissingWeights(PathBuf),
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
    #[error("Inkvec tracing error: {0}")]
    Inkvec(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("internal error: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TraceMode {
    #[default]
    Quality,
    Balanced,
    Fast,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UpscaleMode {
    #[default]
    Auto,
    On,
    Off,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrisOptions {
    pub colors: Option<u32>,
    pub precision: Option<f64>,
    pub min_area: Option<f64>,
    pub merge: Option<f64>,
    pub max_dim: u32,
    pub no_background: bool,
    pub monochrome: bool,
    pub hypotheses: bool,
    pub editability: Option<bool>,
    pub harmonize: bool,
    pub detect_strokes: bool,
    pub whiten_paper: bool,
    pub restore: bool,
    pub upscale: UpscaleMode,
    pub whole_shapes: bool,
    pub keep_aspect: bool,
    pub mode: TraceMode,
}

impl Default for OrisOptions {
    fn default() -> Self {
        Self {
            colors: None,
            precision: None,
            min_area: None,
            merge: None,
            max_dim: 0,
            no_background: false,
            monochrome: false,
            hypotheses: false,
            editability: None,
            harmonize: true,
            detect_strokes: true,
            whiten_paper: false,
            restore: true,
            upscale: UpscaleMode::Auto,
            whole_shapes: true,
            keep_aspect: true,
            mode: TraceMode::Quality,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VectorizeResult {
    pub svg: String,
    pub width: u32,
    pub height: u32,
    pub route: String,
    pub restored: bool,
    pub upscaled: bool,
    pub self_ssim: Option<f64>,
    pub whole_shapes: WholeShapesStats,
    pub elapsed_ms: u64,
}

/// Thread-safe engine owning the lazily-loaded `NAFNetRestorer v2.1` & `NAFNetUpscaler2x` ONNX sessions.
pub struct OrisEngine {
    weights_path: Option<PathBuf>,
    upscaler_weights_path: Option<PathBuf>,
    ort_dylib_path: Option<PathBuf>,
    restorer: OnceLock<Option<Restorer>>,
    upscaler: OnceLock<Option<Upscaler>>,
}

impl OrisEngine {
    /// Discover default `restorer_v2_1.onnx` if present next to executable or in workspace.
    pub fn discover_weights() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("RESTORER_WEIGHTS") {
            let pb = PathBuf::from(p.trim());
            if pb.exists() {
                return Some(pb);
            }
        }
        let mut cands = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                cands.push(dir.join("restorer_v2_1.onnx"));
                cands.push(dir.join("checkpoints/restorer-v2/restorer_v2_1.onnx"));
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            for a in cwd.ancestors().take(4) {
                cands.push(a.join("checkpoints/restorer-v2/restorer_v2_1.onnx"));
                cands.push(
                    a.join("vectorizador-pipeline/checkpoints/restorer-v2/restorer_v2_1.onnx"),
                );
            }
        }
        cands.into_iter().find(|p| p.exists())
    }

    /// Discover default `upscaler_v1.onnx` if present next to executable or in workspace.
    pub fn discover_upscaler_weights() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("UPSCALER_WEIGHTS") {
            let pb = PathBuf::from(p.trim());
            if pb.exists() {
                return Some(pb);
            }
        }
        let mut cands = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                cands.push(dir.join("upscaler_v1.onnx"));
                cands.push(dir.join("checkpoints/upscaler-v1/upscaler_v1.onnx"));
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            for a in cwd.ancestors().take(4) {
                cands.push(a.join("checkpoints/upscaler-v1/upscaler_v1.onnx"));
            }
        }
        cands.into_iter().find(|p| p.exists())
    }

    pub fn new(weights_path: Option<PathBuf>, ort_dylib_path: Option<PathBuf>) -> Self {
        Self::with_upscaler(weights_path, None, ort_dylib_path)
    }

    pub fn with_upscaler(
        weights_path: Option<PathBuf>,
        upscaler_weights_path: Option<PathBuf>,
        ort_dylib_path: Option<PathBuf>,
    ) -> Self {
        let wp = weights_path.or_else(Self::discover_weights);
        let uwp = upscaler_weights_path.or_else(Self::discover_upscaler_weights);
        Self {
            weights_path: wp,
            upscaler_weights_path: uwp,
            ort_dylib_path,
            restorer: OnceLock::new(),
            upscaler: OnceLock::new(),
        }
    }

    pub fn weights_path(&self) -> Option<&Path> {
        self.weights_path.as_deref()
    }

    pub fn upscaler_weights_path(&self) -> Option<&Path> {
        self.upscaler_weights_path.as_deref()
    }

    pub fn restorer(&self) -> Result<Option<&Restorer>> {
        if let Some(r) = self.restorer.get() {
            return Ok(r.as_ref());
        }
        let loaded = match &self.weights_path {
            Some(p) if p.exists() => Some(Restorer::load(p, self.ort_dylib_path.as_deref())?),
            Some(p) => return Err(Error::MissingWeights(p.clone())),
            None => None,
        };
        let _ = self.restorer.set(loaded);
        Ok(self.restorer.get().and_then(|o| o.as_ref()))
    }

    pub fn upscaler(&self) -> Result<Option<&Upscaler>> {
        if let Some(u) = self.upscaler.get() {
            return Ok(u.as_ref());
        }
        let loaded = match &self.upscaler_weights_path {
            Some(p) if p.exists() => Some(Upscaler::load(p, self.ort_dylib_path.as_deref())?),
            Some(p) => return Err(Error::MissingWeights(p.clone())),
            None => None,
        };
        let _ = self.upscaler.set(loaded);
        Ok(self.upscaler.get().and_then(|o| o.as_ref()))
    }

    pub fn vectorize_image(
        &self,
        img: &DynamicImage,
        is_lossy: bool,
        opts: &OrisOptions,
    ) -> Result<VectorizeResult> {
        let max_side = img.width().max(img.height());
        let up = match opts.upscale {
            UpscaleMode::Off => None,
            UpscaleMode::On => self.upscaler()?,
            UpscaleMode::Auto => {
                if !opts.whiten_paper && max_side <= router::SMALL_MAX_SIDE {
                    self.upscaler().ok().flatten()
                } else {
                    None
                }
            }
        };
        let rst = if opts.restore && up.is_none() {
            self.restorer()?
        } else {
            None
        };
        router::run_vectorize(img, is_lossy, opts, rst, up)
    }

    pub fn vectorize_bytes(
        &self,
        bytes: &[u8],
        ext_hint: Option<&str>,
        opts: &OrisOptions,
    ) -> Result<VectorizeResult> {
        let fmt = image::guess_format(bytes).ok();
        let is_lossy = match fmt {
            Some(image::ImageFormat::Jpeg) => true,
            Some(image::ImageFormat::WebP) => true,
            _ => matches!(
                ext_hint.map(|s| s.to_ascii_lowercase()).as_deref(),
                Some("jpg" | "jpeg" | "webp" | ".jpg" | ".jpeg" | ".webp")
            ),
        };
        let img = image::load_from_memory(bytes)
            .map_err(|e| Error::InvalidImage(format!("decode failed: {e}")))?;
        self.vectorize_image(&img, is_lossy, opts)
    }

    pub fn vectorize_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        is_lossy: bool,
        opts: &OrisOptions,
    ) -> Result<VectorizeResult> {
        let buf = RgbaImage::from_raw(width, height, rgba.to_vec())
            .ok_or_else(|| Error::InvalidImage("RGBA buffer size mismatch".into()))?;
        self.vectorize_image(&DynamicImage::ImageRgba8(buf), is_lossy, opts)
    }

    pub fn vectorize_file(&self, path: &Path, opts: &OrisOptions) -> Result<VectorizeResult> {
        let bytes = std::fs::read(path)?;
        let ext = path.extension().and_then(|s| s.to_str());
        self.vectorize_bytes(&bytes, ext, opts)
    }

    /// Vectorize a slice of files in parallel with Rayon, writing `.svg` files into `out_dir`.
    pub fn vectorize_batch<F>(
        &self,
        files: &[PathBuf],
        out_dir: &Path,
        opts: &OrisOptions,
        on_done: F,
    ) -> Vec<(PathBuf, Result<VectorizeResult>)>
    where
        F: Fn(usize, &Path, &Result<VectorizeResult>) + Sync,
    {
        let cancel = std::sync::atomic::AtomicBool::new(false);
        self.vectorize_batch_cancellable(files, out_dir, opts, &cancel, |done, _idx, inp, res| {
            on_done(done, inp, res);
        })
    }

    /// Vectorize files in parallel with Rayon, stopping before new items when `cancel` is true.
    pub fn vectorize_batch_cancellable<F>(
        &self,
        files: &[PathBuf],
        out_dir: &Path,
        opts: &OrisOptions,
        cancel: &std::sync::atomic::AtomicBool,
        on_done: F,
    ) -> Vec<(PathBuf, Result<VectorizeResult>)>
    where
        F: Fn(usize, usize, &Path, &Result<VectorizeResult>) + Sync,
    {
        if opts.restore {
            let _ = self.restorer();
        }
        if opts.upscale != UpscaleMode::Off {
            let _ = self.upscaler();
        }
        let counter = std::sync::atomic::AtomicUsize::new(0);
        files
            .par_iter()
            .enumerate()
            .map(|(idx, inp)| {
                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    let res = Err(Error::Internal("cancelled".into()));
                    return (inp.clone(), res);
                }
                let res = self.vectorize_file(inp, opts).and_then(|vr| {
                    let stem = inp.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
                    let out_svg = out_dir.join(format!("{stem}.svg"));
                    if let Some(p) = out_svg.parent() {
                        std::fs::create_dir_all(p)?;
                    }
                    std::fs::write(&out_svg, &vr.svg)?;
                    Ok(vr)
                });
                let done = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                on_done(done, idx, inp, &res);
                (inp.clone(), res)
            })
            .collect()
    }
}

/// Expand files and folders (1 sub-level deep) into sorted, deduplicated supported image paths.
pub fn collect_supported_images(paths: &[PathBuf]) -> Vec<PathBuf> {
    fn is_supported(p: &Path) -> bool {
        p.is_file()
            && p.extension()
                .and_then(|s| s.to_str())
                .map(|ext| {
                    matches!(
                        ext.to_ascii_lowercase().as_str(),
                        "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif"
                    )
                })
                .unwrap_or(false)
    }

    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for p in paths {
        if is_supported(p) {
            if seen.insert(p.clone()) {
                out.push(p.clone());
            }
        } else if p.is_dir() {
            if let Ok(entries) = std::fs::read_dir(p) {
                for entry in entries.flatten() {
                    let ep = entry.path();
                    if is_supported(&ep) {
                        if seen.insert(ep.clone()) {
                            out.push(ep);
                        }
                    } else if ep.is_dir() {
                        if let Ok(sub) = std::fs::read_dir(&ep) {
                            for se in sub.flatten() {
                                let sp = se.path();
                                if is_supported(&sp) && seen.insert(sp.clone()) {
                                    out.push(sp);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Rgb, Rgba};
    use std::f64::consts::TAU;

    #[test]
    fn test_whole_shapes_rotated_ellipse_and_concentric_frame() {
        // Rotated ellipse (30 deg)
        let (cx, cy, rx, ry, ang) = (64.0f64, 64.0f64, 42.0f64, 20.0f64, 30.0f64.to_radians());
        let (ca, sa) = (ang.cos(), ang.sin());
        let mut pts = Vec::new();
        for k in 0..32 {
            let t = TAU * (k as f64) / 32.0;
            let px = rx * t.cos();
            let py = ry * t.sin();
            let x = cx + px * ca - py * sa;
            let y = cy + px * sa + py * ca;
            pts.push(format!("{} {:.2} {:.2}", if k == 0 { "M" } else { "L" }, x, y));
        }
        let svg_ell = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128"><path d="{} Z" fill="#2563eb"/></svg>"##,
            pts.join(" ")
        );
        let (out_ell, st_ell) = fit_whole_shapes(&svg_ell);
        assert_eq!(st_ell.ellipses, 1, "expected 1 ellipse: {out_ell}");
        assert!(out_ell.contains("<ellipse") && out_ell.contains("rotate(30.00"));

        // Concentric rounded frame (uniform 8px border)
        let outer = "M 24 10 L 76 10 A 14 14 0 0 1 90 24 L 90 76 A 14 14 0 0 1 76 90 L 24 90 A 14 14 0 0 1 10 76 L 10 24 A 14 14 0 0 1 24 10 Z";
        let inner = "M 24 18 L 76 18 A 6 6 0 0 1 82 24 L 82 76 A 6 6 0 0 1 76 82 L 24 82 A 6 6 0 0 1 18 76 L 18 24 A 6 6 0 0 1 24 18 Z";
        let svg_frame = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"><path d="{outer} {inner}" fill="#111111" fill-rule="evenodd"/></svg>"##
        );
        let (out_frame, st_frame) = fit_whole_shapes(&svg_frame);
        assert_eq!(st_frame.stroked_rects, 1, "expected 1 stroked rect: {out_frame}");
        assert!(out_frame.contains(r##"fill="none""##) && out_frame.contains(r##"stroke="#111111""##));

        // Eccentric hole must be rejected
        let inner_ecc = "M 30 22 L 78 22 A 6 6 0 0 1 84 28 L 84 74 A 6 6 0 0 1 78 80 L 30 80 A 6 6 0 0 1 24 74 L 24 28 A 6 6 0 0 1 30 22 Z";
        let svg_ecc = format!(
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"><path d="{outer} {inner_ecc}" fill="#111111" fill-rule="evenodd"/></svg>"##
        );
        let (out_ecc, st_ecc) = fit_whole_shapes(&svg_ecc);
        assert_eq!(st_ecc.stroked_rects, 0, "eccentric hole should not fit: {out_ecc}");
    }

    #[test]
    fn test_preserve_background_unit() {
        let (w, h) = (64usize, 64usize);
        let bg = [205.0f32 / 255.0, 232.0 / 255.0, 228.0 / 255.0];
        let mut inp = vec![0.0f32; w * h * 3];
        let mut out = vec![1.0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 3;
                // Dark square border [16..48), pure white center [24..40)
                if (16..48).contains(&x) && (16..48).contains(&y) {
                    if (24..40).contains(&x) && (24..40).contains(&y) {
                        inp[i..i + 3].copy_from_slice(&[1.0, 1.0, 1.0]);
                        out[i..i + 3].copy_from_slice(&[1.0, 1.0, 1.0]);
                    } else {
                        inp[i..i + 3].copy_from_slice(&[0.1, 0.1, 0.1]);
                        out[i..i + 3].copy_from_slice(&[0.05, 0.05, 0.05]);
                    }
                } else {
                    inp[i..i + 3].copy_from_slice(&bg);
                    out[i..i + 3].copy_from_slice(&[1.0, 1.0, 1.0]); // restorer bleached bg to white
                }
            }
        }
        restorer::preserve_background(&inp, &mut out, w, h);
        // Corner must restore to bg_in
        assert!((out[0] - bg[0]).abs() < 0.01);
        assert!((out[1] - bg[1]).abs() < 0.01);
        assert!((out[2] - bg[2]).abs() < 0.01);
        // Pure white interior hole must stay white (1.0)
        let ci = (32 * w + 32) * 3;
        assert!(out[ci] > 0.98 && out[ci + 1] > 0.98 && out[ci + 2] > 0.98);
    }

    #[test]
    fn test_engine_clean_and_degraded_preserve_vs_whiten() {
        let engine = OrisEngine::new(None, None);
        // 1) Clean rounded square
        let mut clean = ImageBuffer::from_pixel(128, 128, Rgba([255u8, 255, 255, 255]));
        for y in 24..104 {
            for x in 24..104 {
                clean.put_pixel(x, y, Rgba([20, 90, 200, 255]));
            }
        }
        let mut opts_clean = OrisOptions::default();
        opts_clean.upscale = UpscaleMode::Off;
        let r1 = engine
            .vectorize_rgba(clean.as_raw(), 128, 128, false, &opts_clean)
            .expect("clean trace");
        assert!(r1.svg.contains("<svg") && r1.route == "clean_inkvec" && !r1.upscaled);

        // 1b) Small 96x96 logo auto-routes through upscaler_v1.onnx if available
        if engine.upscaler().ok().flatten().is_some() {
            let small = ImageBuffer::from_pixel(96, 96, Rgba([232u8, 238, 245, 255]));
            let ru = engine
                .vectorize_rgba(small.as_raw(), 96, 96, true, &OrisOptions::default())
                .expect("upscaled trace");
            assert!(ru.svg.contains("<svg") && ru.route == "upscaled_2x_inkvec" && ru.upscaled);
            assert_eq!((ru.width, ru.height), (96, 96));
        }

        // 2) Blurred teal-bg JPEG-like image if restorer weights + ORT dll are available
        if engine.restorer().ok().flatten().is_some() {
            let mut dirty = ImageBuffer::from_pixel(192, 192, Rgb([205u8, 232, 228]));
            for y in 40..152 {
                for x in 40..152 {
                    dirty.put_pixel(x, y, Rgb([25, 30, 35]));
                }
            }
            let blurred = image::imageops::blur(&DynamicImage::ImageRgb8(dirty), 1.5);
            let mut opts_keep = OrisOptions::default();
            opts_keep.whiten_paper = false;
            let rk = engine
                .vectorize_image(&DynamicImage::ImageRgba8(blurred.clone()), true, &opts_keep)
                .expect("preserve bg");
            let rast_k = metrics::rasterize_svg_rgba(&rk.svg, 192).unwrap();
            let px_k = rast_k.get_pixel(8, 8);
            assert!(
                (px_k[0] as i32 - 205).abs() <= 12
                    && (px_k[1] as i32 - 232).abs() <= 12
                    && (px_k[2] as i32 - 228).abs() <= 12,
                "expected preserved pastel bg, got {:?}",
                px_k
            );

            let mut opts_wh = OrisOptions::default();
            opts_wh.whiten_paper = true;
            let rw = engine
                .vectorize_image(&DynamicImage::ImageRgba8(blurred), true, &opts_wh)
                .expect("whiten paper");
            let rast_w = metrics::rasterize_svg_rgba(&rw.svg, 192).unwrap();
            let px_w = rast_w.get_pixel(8, 8);
            assert!(
                px_w[0] >= 245 && px_w[1] >= 245 && px_w[2] >= 245,
                "expected whitened bg, got {:?}",
                px_w
            );
        }
    }

    #[test]
    fn test_collect_supported_images() {
        let base = std::env::temp_dir().join(format!(
            "oris_collect_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sub = base.join("nested");
        std::fs::create_dir_all(&sub).unwrap();
        let f_png = base.join("a.png");
        let f_jpg = sub.join("b.jpg");
        let f_txt = base.join("ignore.txt");
        std::fs::write(&f_png, b"1").unwrap();
        std::fs::write(&f_jpg, b"2").unwrap();
        std::fs::write(&f_txt, b"3").unwrap();

        let got = collect_supported_images(&[base.clone(), f_png.clone()]);
        assert_eq!(got.len(), 2);
        assert!(got.contains(&f_png) && got.contains(&f_jpg));
        let _ = std::fs::remove_dir_all(&base);
    }
}
