use crate::metrics::{
    border_stats_rgb, composite_on_white, edge_spread, estimate_noise, gradient_fraction,
    self_fidelity,
};
use crate::restorer::Restorer;
use crate::upscaler::Upscaler;
use crate::whole_shapes::{fit_whole_shapes, WholeShapesStats};
use crate::{OrisOptions, Result, TraceMode, UpscaleMode, VectorizeResult};
use image::{DynamicImage, GrayImage, Luma, RgbImage, RgbaImage};
use regex::Regex;
use std::time::Instant;

const CLEAN_SELF_SSIM: f64 = 0.985;
const SMALL_CLEAN_SSIM: f64 = 0.94;
pub(crate) const SMALL_MAX_SIDE: u32 = 192;
const PRESCREEN_SSIM: f64 = 0.96;
const LOSSY_PRESCREEN_SSIM: f64 = 0.988;
const LOSSY_CLEAN_SSIM: f64 = 0.992;
const EDITABILITY_MAX_SIDE: u32 = 300;
const GRAD_SELF_SSIM: f64 = 0.92;
const CLEAN_ALPHA_SSIM: f64 = 0.88;
const RESTORED_DIRECT_SSIM: f64 = 0.90;
/// Tier 3 palette for crisp-but-noisy inputs (see run_vectorize).
const TIER3_NOISY_COLORS: u32 = 16;
const TIER3_NOISY_MERGE: f64 = 0.08;
const GRAD_FRAC_MIN: f64 = 0.11;
const CLEAN_OPAQUE_GRAD_MIN: f64 = 0.04;
const GRAD_MAX_SPREAD: f64 = 2.8;

fn rgb_to_rgba_bytes(rgb: &RgbImage) -> Vec<u8> {
    let mut out = Vec::with_capacity((rgb.width() * rgb.height() * 4) as usize);
    for px in rgb.pixels() {
        out.extend_from_slice(&[px[0], px[1], px[2], 255]);
    }
    out
}

fn rgba_has_transparency(img: &DynamicImage) -> bool {
    match img {
        DynamicImage::ImageRgba8(a) => a.pixels().any(|p| p[3] < 255),
        DynamicImage::ImageLumaA8(a) => a.pixels().any(|p| p[1] < 255),
        DynamicImage::ImageRgba16(a) => a.pixels().any(|p| p[3] < u16::MAX),
        DynamicImage::ImageLumaA16(a) => a.pixels().any(|p| p[1] < u16::MAX),
        _ => false,
    }
}

fn build_inkvec_opts(
    opts: &OrisOptions,
    max_side: u32,
    fast: bool,
    small_clean: bool,
) -> inkvec::Options {
    let mut iv = inkvec::Options::default();
    iv.minify = true;
    iv.no_background = opts.no_background;
    iv.monochrome = opts.monochrome;
    iv.hypotheses = opts.hypotheses;
    iv.harmonize = opts.harmonize;
    iv.detect_strokes = opts.detect_strokes;
    if opts.max_dim > 0 {
        iv.max_dim = opts.max_dim;
    }
    if let Some(c) = opts.colors {
        iv.colors = c.clamp(1, 4096);
    }
    if let Some(p) = opts.precision {
        iv.precision = p;
    }
    if let Some(ma) = opts.min_area {
        iv.min_area = ma;
    } else if small_clean {
        iv.min_area = 0.5;
    }
    if let Some(mg) = opts.merge {
        iv.merge = mg;
    }
    if fast {
        iv.mode = "fast".to_string();
        iv.editability = false;
    } else {
        iv.mode = match opts.mode {
            TraceMode::Quality => "quality",
            TraceMode::Balanced => "balanced",
            TraceMode::Fast => "fast",
        }
        .to_string();
        // Omit superlinear --editability pass above 300px unless explicitly requested
        iv.editability = opts.editability.unwrap_or(max_side <= EDITABILITY_MAX_SIDE);
    }
    iv
}

fn finalize_svg_aspect(svg: String, w: u32, h: u32) -> String {
    let re = Regex::new(r"<svg\b[^>]*>").unwrap();
    let Some(m) = re.find(&svg) else {
        return svg;
    };
    let tag = m.as_str();
    let vb_re = Regex::new(r#"viewBox="([^"]+)""#).unwrap();
    let vbs = vb_re
        .captures(tag)
        .map(|c| c.get(1).unwrap().as_str().to_string())
        .unwrap_or_else(|| format!("0 0 {w} {h}"));
    let new_tag = format!(
        r#"<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="{vbs}" preserveAspectRatio="none">"#
    );
    svg.replacen(tag, &new_tag, 1)
}

fn clean_svg_comments(svg: &str) -> String {
    let meta = Regex::new(r"(?s)<metadata>.*?</metadata>").unwrap();
    let comm = Regex::new(r"(?s)<!--.*?-->").unwrap();
    let s1 = meta.replace_all(svg, "");
    comm.replace_all(&s1, "").into_owned()
}

fn rgb_with_upscaled_alpha(up_rgb: &RgbImage, orig_rgba: &RgbaImage) -> Vec<u8> {
    let (ow, oh) = orig_rgba.dimensions();
    let mut alpha = GrayImage::new(ow, oh);
    for (x, y, px) in orig_rgba.enumerate_pixels() {
        alpha.put_pixel(x, y, Luma([px[3]]));
    }
    let up_alpha = image::imageops::resize(
        &alpha,
        up_rgb.width(),
        up_rgb.height(),
        image::imageops::FilterType::CatmullRom,
    );
    let mut out = Vec::with_capacity((up_rgb.width() * up_rgb.height() * 4) as usize);
    for (rgb_px, a_px) in up_rgb.pixels().zip(up_alpha.pixels()) {
        out.extend_from_slice(&[rgb_px[0], rgb_px[1], rgb_px[2], a_px[0]]);
    }
    out
}

pub fn run_vectorize(
    img: &DynamicImage,
    is_lossy: bool,
    opts: &OrisOptions,
    restorer: Option<&Restorer>,
    upscaler: Option<&Upscaler>,
) -> Result<VectorizeResult> {
    let t0 = Instant::now();
    let rgba_orig: RgbaImage = img.to_rgba8();
    let (w, h) = rgba_orig.dimensions();
    let max_side = w.max(h);
    let flat_rgb = composite_on_white(img);

    // 0) Small-logo 2x Super-Resolution + Restoration route (NAFNetUpscaler2x)
    let should_upscale = match opts.upscale {
        UpscaleMode::Off => false,
        UpscaleMode::On => upscaler.is_some(),
        UpscaleMode::Auto => upscaler.is_some() && max_side <= SMALL_MAX_SIDE,
    };
    if should_upscale {
        if let Some(up) = upscaler {
            let up_rgb = up.upscale_rgb_2x(&flat_rgb)?;
            let (up_w, up_h) = up_rgb.dimensions();
            let up_rgba = if rgba_has_transparency(img) {
                rgb_with_upscaled_alpha(&up_rgb, &rgba_orig)
            } else {
                rgb_to_rgba_bytes(&up_rgb)
            };
            let iv_opts = build_inkvec_opts(opts, up_w.max(up_h), false, false);
            let traced = inkvec::trace_rgba_restored(&up_rgba, up_w, up_h, &iv_opts)
                .map_err(|e| crate::Error::Inkvec(e.to_string()))?;
            let raw_svg = clean_svg_comments(&traced.svg);
            let ssim = self_fidelity(&raw_svg, &up_rgb, 256).ok().map(|x| x.0);
            return finish_svg(
                raw_svg,
                w,
                h,
                "upscaled_2x_inkvec",
                true,
                true,
                ssim,
                opts,
                t0,
            );
        }
    }

    // 1) Tier 1: Clean direct route (native RGBA preserved)
    if !is_lossy {
        let has_alpha = rgba_has_transparency(img);
        let es = edge_spread(&flat_rgb);
        let mut is_grad = es < GRAD_MAX_SPREAD && gradient_fraction(&flat_rgb, 256) >= GRAD_FRAC_MIN;
        let gf = if is_grad {
            GRAD_FRAC_MIN
        } else {
            gradient_fraction(&flat_rgb, 256)
        };
        let mut is_clean_alpha = false;
        if has_alpha && es < 2.5 && estimate_noise(&flat_rgb) < 0.8 {
            is_clean_alpha = true;
        } else if !is_grad && es < 2.3 && gf >= CLEAN_OPAQUE_GRAD_MIN && estimate_noise(&flat_rgb) < 0.7 {
            let (bg, _) = border_stats_rgb(&flat_rgb);
            let bg_lum = (bg[0] as f64 + bg[1] as f64 + bg[2] as f64) / 3.0;
            if bg_lum > 250.0 || bg_lum < 15.0 {
                is_grad = true;
            }
        }
        let is_small_clean = max_side <= SMALL_MAX_SIDE && es < GRAD_MAX_SPREAD;

        if is_grad || is_small_clean || is_clean_alpha {
            let iv_opts = build_inkvec_opts(opts, max_side, false, is_small_clean);
            if let Ok(traced) = inkvec::trace_rgba(rgba_orig.as_raw(), w, h, &iv_opts) {
                let raw_svg = clean_svg_comments(&traced.svg);
                if let Ok((ssim, _)) = self_fidelity(&raw_svg, &flat_rgb, 256) {
                    let has_grads = raw_svg.contains("Gradient");
                    let need = if is_clean_alpha {
                        CLEAN_ALPHA_SSIM
                    } else if has_grads {
                        GRAD_SELF_SSIM
                    } else if is_small_clean {
                        SMALL_CLEAN_SSIM
                    } else {
                        CLEAN_SELF_SSIM
                    };
                    if ssim >= need {
                        return finish_svg(raw_svg, w, h, "clean_inkvec", false, false, Some(ssim), opts, t0);
                    }
                }
            }
        }
    }

    // Fast pre-screen for sharp flat inputs (lossless or spotless JPEG)
    let fast_opts = build_inkvec_opts(opts, max_side, true, false);
    if let Ok(fast) = inkvec::trace_rgba(rgba_orig.as_raw(), w, h, &fast_opts) {
        if let Ok((pre, _)) = self_fidelity(&fast.svg, &flat_rgb, 256) {
            let pre_need = if is_lossy {
                LOSSY_PRESCREEN_SSIM
            } else {
                PRESCREEN_SSIM
            };
            if pre >= pre_need {
                let full_opts = build_inkvec_opts(opts, max_side, false, false);
                if let Ok(traced) = inkvec::trace_rgba(rgba_orig.as_raw(), w, h, &full_opts) {
                    let raw_svg = clean_svg_comments(&traced.svg);
                    if let Ok((ssim, _)) = self_fidelity(&raw_svg, &flat_rgb, 256) {
                        let tau = if is_lossy { LOSSY_CLEAN_SSIM } else { CLEAN_SELF_SSIM };
                        if ssim >= tau {
                            return finish_svg(raw_svg, w, h, "clean_inkvec", false, false, Some(ssim), opts, t0);
                        }
                    }
                }
            }
        }
    }

    // 2) Neural pre-pass (NAFNetRestorer v2.1) + Tier 2 restored Inkvec Quality
    let orig_es = edge_spread(&flat_rgb);
    let mut restored_used = false;
    let work_rgb = if opts.restore {
        if let Some(rst) = restorer {
            restored_used = true;
            rst.restore_rgb(&flat_rgb)?
        } else {
            flat_rgb.clone()
        }
    } else {
        flat_rgb.clone()
    };

    // Whether Tier 2 traced the restored image (and missed its gate).
    let mut tier2_trace = false;
    if restored_used {
        let es = edge_spread(&work_rgb);
        let (es_lim, need_ssim) = if orig_es < 3.5 {
            (3.0, RESTORED_DIRECT_SSIM)
        } else {
            (2.6, 0.92)
        };
        if es < es_lim {
            let work_rgba = rgb_to_rgba_bytes(&work_rgb);
            let iv_opts = build_inkvec_opts(opts, max_side, false, false);
            if let Ok(traced) = inkvec::trace_rgba_restored(&work_rgba, w, h, &iv_opts) {
                let raw_svg = clean_svg_comments(&traced.svg);
                let ssim = self_fidelity(&raw_svg, &work_rgb, 256).ok().map(|x| x.0);
                if ssim.is_some_and(|v| v >= need_ssim) {
                    return finish_svg(
                        raw_svg,
                        w,
                        h,
                        "restored_inkvec",
                        true,
                        false,
                        ssim,
                        opts,
                        t0,
                    );
                }
                tier2_trace = true;
            }
        }
    }

    // 3) Fallback: Inkvec quality trace on restored (or flat) RGB
    // Tier 3. When Tier 2 traced the restored image and missed its gate, the input is
    // crisp but noisy (a photographed sign, a scan): its 64-ink palette traces the noise
    // as colour patches. A smaller palette with a wider merge keeps the drawing with
    // ~0.6x the nodes; blind A/B on 8 real images: 7 preferred, 1 tie, 0 worse
    // (PLAN.md, Fase 2). Blurry inputs that skipped Tier 2 keep the full palette, where
    // the same change lost detail (3 of 4 worse). Explicit --colors/--merge win.
    let simplify_palette = tier2_trace;
    let work_rgba = rgb_to_rgba_bytes(&work_rgb);
    let mut iv_opts = build_inkvec_opts(opts, max_side, false, false);
    if simplify_palette {
        if opts.colors.is_none() {
            iv_opts.colors = TIER3_NOISY_COLORS;
        }
        if opts.merge.is_none() {
            iv_opts.merge = TIER3_NOISY_MERGE;
        }
    }
    let traced = if restored_used {
        inkvec::trace_rgba_restored(&work_rgba, w, h, &iv_opts)
    } else {
        inkvec::trace_rgba(&work_rgba, w, h, &iv_opts)
    }
    .map_err(|e| crate::Error::Inkvec(e.to_string()))?;
    let raw_svg = clean_svg_comments(&traced.svg);
    let ssim = self_fidelity(&raw_svg, &work_rgb, 256).ok().map(|x| x.0);
    finish_svg(
        raw_svg,
        w,
        h,
        if restored_used {
            "restored_fallback"
        } else {
            "inkvec_fallback"
        },
        restored_used,
        false,
        ssim,
        opts,
        t0,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_svg(
    mut svg: String,
    w: u32,
    h: u32,
    route: &str,
    restored: bool,
    upscaled: bool,
    self_ssim: Option<f64>,
    opts: &OrisOptions,
    t0: Instant,
) -> Result<VectorizeResult> {
    let ws = if opts.whole_shapes {
        let (fitted, st) = fit_whole_shapes(&svg);
        svg = fitted;
        st
    } else {
        WholeShapesStats::default()
    };
    if opts.keep_aspect {
        svg = finalize_svg_aspect(svg, w, h);
    }
    Ok(VectorizeResult {
        svg,
        width: w,
        height: h,
        route: route.to_string(),
        restored,
        upscaled,
        self_ssim,
        whole_shapes: ws,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}
