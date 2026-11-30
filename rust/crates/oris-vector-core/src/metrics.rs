use crate::{Error, Result};
use image::{imageops::FilterType, DynamicImage, Rgb, RgbImage, RgbaImage};
use resvg::tiny_skia;
use resvg::usvg;

/// Composite an image over a solid white (#ffffff) background.
pub fn composite_on_white(img: &DynamicImage) -> RgbImage {
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    for (x, y, px) in rgba.enumerate_pixels() {
        let a = px[3] as u32;
        if a == 255 {
            out.put_pixel(x, y, Rgb([px[0], px[1], px[2]]));
        } else if a == 0 {
            out.put_pixel(x, y, Rgb([255, 255, 255]));
        } else {
            let inv = 255 - a;
            let r = ((px[0] as u32 * a + 255 * inv + 127) / 255) as u8;
            let g = ((px[1] as u32 * a + 255 * inv + 127) / 255) as u8;
            let b = ((px[2] as u32 * a + 255 * inv + 127) / 255) as u8;
            out.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    out
}

/// Convert RGB to grayscale float image (mean channel in [0, 255]).
fn luma_mean_f64(rgb: &RgbImage) -> (usize, usize, Vec<f64>) {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    let mut g = Vec::with_capacity(w * h);
    for px in rgb.pixels() {
        g.push((px[0] as f64 + px[1] as f64 + px[2] as f64) / 3.0);
    }
    (w, h, g)
}

#[inline]
fn at_clamped(buf: &[f64], w: usize, h: usize, x: isize, y: isize) -> f64 {
    let cx = x.clamp(0, w as isize - 1) as usize;
    let cy = y.clamp(0, h as isize - 1) as usize;
    buf[cy * w + cx]
}

fn sobel_mag(buf: &[f64], w: usize, h: usize) -> Vec<f64> {
    let mut mag = vec![0.0f64; w * h];
    for y in 0..h as isize {
        for x in 0..w as isize {
            let p00 = at_clamped(buf, w, h, x - 1, y - 1);
            let p01 = at_clamped(buf, w, h, x, y - 1);
            let p02 = at_clamped(buf, w, h, x + 1, y - 1);
            let p10 = at_clamped(buf, w, h, x - 1, y);
            let p12 = at_clamped(buf, w, h, x + 1, y);
            let p20 = at_clamped(buf, w, h, x - 1, y + 1);
            let p21 = at_clamped(buf, w, h, x, y + 1);
            let p22 = at_clamped(buf, w, h, x + 1, y + 1);
            let gx = (-p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22) / 8.0;
            let gy = (-p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22) / 8.0;
            mag[y as usize * w + x as usize] = gx.hypot(gy);
        }
    }
    mag
}

fn percentile_sorted(vals: &mut [f64], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let pos = (q / 100.0) * (vals.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    vals[lo] * (1.0 - frac) + vals[hi] * frac
}

/// Edge-width estimator matching `subpixel_trace.edge_spread` (fraction of weak vs strong edges).
pub fn edge_spread(rgb: &RgbImage) -> f64 {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    if w < 3 || h < 3 {
        return 1.0;
    }
    let lum: Vec<f64> = rgb
        .pixels()
        .map(|p| 0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64)
        .collect();
    let mag = sobel_mag(&lum, w, h);
    let n4 = mag.iter().filter(|&&v| v > 4.0).count();
    let n20 = mag.iter().filter(|&&v| v > 20.0).count().max(1);
    n4 as f64 / n20 as f64
}

/// High-frequency noise RMS (0..255) on the flattest half vs 5x5 median (`subpixel_trace.estimate_noise`).
pub fn estimate_noise(rgb: &RgbImage) -> f64 {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    if w < 5 || h < 5 {
        return 0.0;
    }
    let raw = rgb.as_raw();
    let mut med = vec![0.0f64; w * h * 3];
    let mut tmp = [0u8; 25];
    for y in 0..h {
        let y0 = y.saturating_sub(2);
        let y1 = (y + 2).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(2);
            let x1 = (x + 2).min(w - 1);
            for c in 0..3 {
                let mut k = 0usize;
                for yy in y0..=y1 {
                    for xx in x0..=x1 {
                        tmp[k] = raw[(yy * w + xx) * 3 + c];
                        k += 1;
                    }
                }
                tmp[..k].sort_unstable();
                med[(y * w + x) * 3 + c] = tmp[k / 2] as f64;
            }
        }
    }
    let med_mean: Vec<f64> = (0..w * h)
        .map(|i| (med[i * 3] + med[i * 3 + 1] + med[i * 3 + 2]) / 3.0)
        .collect();
    let grad = sobel_mag(&med_mean, w, h);
    let mut grad_sorted = grad.clone();
    let p50 = percentile_sorted(&mut grad_sorted, 50.0);

    let mut sq_sum = 0.0f64;
    let mut count = 0usize;
    for i in 0..w * h {
        if grad[i] <= p50 {
            for c in 0..3 {
                let d = raw[i * 3 + c] as f64 - med[i * 3 + c];
                sq_sum += d * d;
                count += 1;
            }
        }
    }
    if count > 0 {
        (sq_sum / count as f64).sqrt()
    } else {
        0.0
    }
}

/// Share of pixels belonging to smooth color gradients (noticeable slope, low curvature).
pub fn gradient_fraction(rgb: &RgbImage, side: u32) -> f64 {
    let long_side = rgb.width().max(rgb.height());
    let scaled: RgbImage;
    let src = if long_side > side {
        let f = side as f64 / long_side as f64;
        let nw = ((rgb.width() as f64 * f).round() as u32).max(1);
        let nh = ((rgb.height() as f64 * f).round() as u32).max(1);
        scaled = image::imageops::resize(rgb, nw, nh, FilterType::Lanczos3);
        &scaled
    } else {
        rgb
    };
    let (w, h, g) = luma_mean_f64(src);
    let mag = sobel_mag(&g, w, h);
    let mut hits = 0usize;
    for y in 0..h as isize {
        for x in 0..w as isize {
            let g1 = mag[y as usize * w + x as usize];
            if g1 > 0.5 && g1 < 12.0 {
                let c = at_clamped(&g, w, h, x, y);
                let lap = (at_clamped(&g, w, h, x - 1, y)
                    + at_clamped(&g, w, h, x + 1, y)
                    + at_clamped(&g, w, h, x, y - 1)
                    + at_clamped(&g, w, h, x, y + 1)
                    - 4.0 * c)
                    .abs();
                if lap < 2.5 {
                    hits += 1;
                }
            }
        }
    }
    hits as f64 / (w * h).max(1) as f64
}

/// Render an SVG string in memory via `resvg` with longer side capped/scaled to `size`.
pub fn rasterize_svg_rgba(svg_text: &str, max_side: u32) -> Result<RgbaImage> {
    let opt = usvg::Options::default();
    let tree = usvg::Tree::from_str(svg_text, &opt)
        .map_err(|e| Error::Internal(format!("resvg parse failed: {e}")))?;
    let sz = tree.size();
    let (sw, sh) = (sz.width().max(1.0), sz.height().max(1.0));
    let scale = max_side as f32 / sw.max(sh);
    let pw = ((sw * scale).round() as u32).max(1);
    let ph = ((sh * scale).round() as u32).max(1);
    let mut pixmap = tiny_skia::Pixmap::new(pw, ph)
        .ok_or_else(|| Error::Internal("tiny_skia Pixmap allocation failed".into()))?;
    let transform = tiny_skia::Transform::from_scale(pw as f32 / sw, ph as f32 / sh);
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    // tiny_skia uses premultiplied RGBA; convert to straight RGBA8 for compositing.
    let mut out = RgbaImage::new(pw, ph);
    for (i, px) in pixmap.pixels().iter().enumerate() {
        let x = (i as u32) % pw;
        let y = (i as u32) / pw;
        let d = px.demultiply();
        out.put_pixel(x, y, image::Rgba([d.red(), d.green(), d.blue(), d.alpha()]));
    }
    Ok(out)
}

/// Windowed SSIM (11x11 uniform window matching `skimage.metrics.structural_similarity(win_size=7)` style)
/// on mean-channel luma in [0, 255].
pub fn ssim_luma(a: &RgbImage, b: &RgbImage) -> f64 {
    let (w, h) = (a.width() as usize, a.height() as usize);
    if w != b.width() as usize || h != b.height() as usize || w < 7 || h < 7 {
        return 0.0;
    }
    let ga: Vec<f64> = a
        .pixels()
        .map(|p| (p[0] as f64 + p[1] as f64 + p[2] as f64) / 3.0)
        .collect();
    let gb: Vec<f64> = b
        .pixels()
        .map(|p| (p[0] as f64 + p[1] as f64 + p[2] as f64) / 3.0)
        .collect();

    // Separable 7x7 uniform box filter -> fast O(W*H) exact SSIM
    let r: usize = 3;
    let box_filter = |src: &[f64]| -> Vec<f64> {
        let mut tmp = vec![0.0f64; w * h];
        for y in 0..h {
            let row = &src[y * w..(y + 1) * w];
            for x in 0..w {
                let x0 = x.saturating_sub(r);
                let x1 = (x + r).min(w - 1);
                let mut s = 0.0;
                for xx in x0..=x1 {
                    s += row[xx];
                }
                tmp[y * w + x] = s / (x1 - x0 + 1) as f64;
            }
        }
        let mut dst = vec![0.0f64; w * h];
        for y in 0..h {
            let y0 = y.saturating_sub(r);
            let y1 = (y + r).min(h - 1);
            let cnt = (y1 - y0 + 1) as f64;
            for x in 0..w {
                let mut s = 0.0;
                for yy in y0..=y1 {
                    s += tmp[yy * w + x];
                }
                dst[y * w + x] = s / cnt;
            }
        }
        dst
    };

    let ga2: Vec<f64> = ga.iter().map(|v| v * v).collect();
    let gb2: Vec<f64> = gb.iter().map(|v| v * v).collect();
    let gab: Vec<f64> = ga.iter().zip(gb.iter()).map(|(x, y)| x * y).collect();

    let mu_a = box_filter(&ga);
    let mu_b = box_filter(&gb);
    let s_a2 = box_filter(&ga2);
    let s_b2 = box_filter(&gb2);
    let s_ab = box_filter(&gab);

    let c1 = (0.01 * 255.0_f64).powi(2);
    let c2 = (0.03 * 255.0_f64).powi(2);
    let mut sum = 0.0;
    let n = w * h;
    for i in 0..n {
        let ma = mu_a[i];
        let mb = mu_b[i];
        let va = (s_a2[i] - ma * ma).max(0.0);
        let vb = (s_b2[i] - mb * mb).max(0.0);
        let cab = s_ab[i] - ma * mb;
        let num = (2.0 * ma * mb + c1) * (2.0 * cab + c2);
        let den = (ma * ma + mb * mb + c1) * (va + vb + c2);
        sum += num / den.max(1e-12);
    }
    sum / n as f64
}

/// Compute `(self_ssim, self_l1)` between traced SVG and target RGB at up to `side` px.
pub fn self_fidelity(svg_text: &str, ref_rgb: &RgbImage, side: u32) -> Result<(f64, f64)> {
    let (rw, rh) = ref_rgb.dimensions();
    let f = (side as f64 / rw.max(rh) as f64).min(1.0);
    let sw = ((rw as f64 * f).round() as u32).max(1);
    let sh = ((rh as f64 * f).round() as u32).max(1);
    let ref_scaled = if (sw, sh) != (rw, rh) {
        image::imageops::resize(ref_rgb, sw, sh, FilterType::Lanczos3)
    } else {
        ref_rgb.clone()
    };

    let rast = rasterize_svg_rgba(svg_text, sw.max(sh))?;
    let mut pred_rgb = composite_on_white(&DynamicImage::ImageRgba8(rast));
    if pred_rgb.dimensions() != (sw, sh) {
        pred_rgb = image::imageops::resize(&pred_rgb, sw, sh, FilterType::Lanczos3);
    }
    let ssim = ssim_luma(&ref_scaled, &pred_rgb);
    let mut l1_sum = 0.0f64;
    for (p1, p2) in ref_scaled.pixels().zip(pred_rgb.pixels()) {
        l1_sum += (p1[0] as f64 - p2[0] as f64).abs()
            + (p1[1] as f64 - p2[1] as f64).abs()
            + (p1[2] as f64 - p2[2] as f64).abs();
    }
    let l1 = l1_sum / ((sw * sh * 3) as f64);
    Ok((ssim, l1))
}

/// Median border color and per-channel MAD on the 1-px frame.
pub fn border_stats_rgb(rgb: &RgbImage) -> ([u8; 3], f64) {
    let (w, h) = rgb.dimensions();
    let mut ch = [Vec::new(), Vec::new(), Vec::new()];
    for x in 0..w {
        let t = rgb.get_pixel(x, 0);
        let b = rgb.get_pixel(x, h - 1);
        for c in 0..3 {
            ch[c].push(t[c]);
            ch[c].push(b[c]);
        }
    }
    for y in 0..h {
        let l = rgb.get_pixel(0, y);
        let r = rgb.get_pixel(w - 1, y);
        for c in 0..3 {
            ch[c].push(l[c]);
            ch[c].push(r[c]);
        }
    }
    let mut med = [255u8; 3];
    let mut mad_sum = 0.0f64;
    let mut count = 0usize;
    for c in 0..3 {
        ch[c].sort_unstable();
        if !ch[c].is_empty() {
            med[c] = ch[c][ch[c].len() / 2];
            for &v in &ch[c] {
                mad_sum += (v as f64 - med[c] as f64).abs();
            }
            count += ch[c].len();
        }
    }
    (med, if count > 0 { mad_sum / count as f64 } else { 0.0 })
}
