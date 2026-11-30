use image::{ImageEncoder, Rgba, RgbaImage};

pub struct SampleAsset {
    pub name: &'static str,
    pub bytes: Vec<u8>,
}

fn blend_px(img: &mut RgbaImage, x: i32, y: i32, fg: Rgba<u8>, cov: f32) {
    if x < 0 || y < 0 || cov <= 0.0 {
        return;
    }
    let (ux, uy) = (x as u32, y as u32);
    if ux >= img.width() || uy >= img.height() {
        return;
    }
    let a = (cov.clamp(0.0, 1.0)) * (fg[3] as f32 / 255.0);
    let bg = img.get_pixel(ux, uy);
    let inv = 1.0 - a;
    let out = Rgba([
        (fg[0] as f32 * a + bg[0] as f32 * inv).round() as u8,
        (fg[1] as f32 * a + bg[1] as f32 * inv).round() as u8,
        (fg[2] as f32 * a + bg[2] as f32 * inv).round() as u8,
        255,
    ]);
    img.put_pixel(ux, uy, out);
}

fn fill_circle(img: &mut RgbaImage, cx: f32, cy: f32, r: f32, color: Rgba<u8>) {
    let x0 = (cx - r - 2.0).floor() as i32;
    let x1 = (cx + r + 2.0).ceil() as i32;
    let y0 = (cy - r - 2.0).floor() as i32;
    let y1 = (cy + r + 2.0).ceil() as i32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let d = ((x as f32 + 0.5 - cx).hypot(y as f32 + 0.5 - cy)) - r;
            let cov = (0.5 - d).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_px(img, x, y, color, cov);
            }
        }
    }
}

fn fill_ring(img: &mut RgbaImage, cx: f32, cy: f32, r: f32, thickness: f32, color: Rgba<u8>) {
    let half = thickness * 0.5;
    let x0 = (cx - r - half - 2.0).floor() as i32;
    let x1 = (cx + r + half + 2.0).ceil() as i32;
    let y0 = (cy - r - half - 2.0).floor() as i32;
    let y1 = (cy + r + half + 2.0).ceil() as i32;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dist = ((x as f32 + 0.5 - cx).hypot(y as f32 + 0.5 - cy) - r).abs() - half;
            let cov = (0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_px(img, x, y, color, cov);
            }
        }
    }
}

fn fill_rounded_rect(
    img: &mut RgbaImage,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    rad: f32,
    color: Rgba<u8>,
) {
    let cx = x + w * 0.5;
    let cy = y + h * 0.5;
    let bx = w * 0.5 - rad;
    let by = h * 0.5 - rad;
    let x0 = (x - 2.0).floor() as i32;
    let x1 = (x + w + 2.0).ceil() as i32;
    let y0 = (y - 2.0).floor() as i32;
    let y1 = (y + h + 2.0).ceil() as i32;
    for py in y0..=y1 {
        for px in x0..=x1 {
            let qx = (px as f32 + 0.5 - cx).abs() - bx;
            let qy = (py as f32 + 0.5 - cy).abs() - by;
            let d = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - rad;
            let cov = (0.5 - d).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_px(img, px, py, color, cov);
            }
        }
    }
}

fn fill_polygon(img: &mut RgbaImage, pts: &[(f32, f32)], color: Rgba<u8>) {
    let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
    let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);
    for &(px, py) in pts {
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
    }
    let x0 = (min_x - 2.0).floor() as i32;
    let x1 = (max_x + 2.0).ceil() as i32;
    let y0 = (min_y - 2.0).floor() as i32;
    let y1 = (max_y + 2.0).ceil() as i32;
    let n = pts.len();
    for y in y0..=y1 {
        for x in x0..=x1 {
            let mut inside = false;
            let mut min_dist = f32::MAX;
            let pxf = x as f32 + 0.5;
            let pyf = y as f32 + 0.5;
            for i in 0..n {
                let (x1p, y1p) = pts[i];
                let (x2p, y2p) = pts[(i + 1) % n];
                if (y1p > pyf) != (y2p > pyf) {
                    let inter_x = (x2p - x1p) * (pyf - y1p) / (y2p - y1p) + x1p;
                    if pxf < inter_x {
                        inside = !inside;
                    }
                }
                let vx = x2p - x1p;
                let vy = y2p - y1p;
                let wx = pxf - x1p;
                let wy = pyf - y1p;
                let len2 = (vx * vx + vy * vy).max(1e-6);
                let t = ((wx * vx + wy * vy) / len2).clamp(0.0, 1.0);
                let dx = pxf - (x1p + t * vx);
                let dy = pyf - (y1p + t * vy);
                min_dist = min_dist.min(dx.hypot(dy));
            }
            let signed = if inside { -min_dist } else { min_dist };
            let cov = (0.5 - signed).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_px(img, x, y, color, cov);
            }
        }
    }
}

fn fill_capsule(
    img: &mut RgbaImage,
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    radius: f32,
    color: Rgba<u8>,
) {
    let x0 = (ax.min(bx) - radius - 2.0).floor() as i32;
    let x1 = (ax.max(bx) + radius + 2.0).ceil() as i32;
    let y0 = (ay.min(by) - radius - 2.0).floor() as i32;
    let y1 = (ay.max(by) + radius + 2.0).ceil() as i32;
    let vx = bx - ax;
    let vy = by - ay;
    let len2 = (vx * vx + vy * vy).max(1e-6);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let pxf = x as f32 + 0.5;
            let pyf = y as f32 + 0.5;
            let t = (((pxf - ax) * vx + (pyf - ay) * vy) / len2).clamp(0.0, 1.0);
            let d = (pxf - (ax + t * vx)).hypot(pyf - (ay + t * vy)) - radius;
            let cov = (0.5 - d).clamp(0.0, 1.0);
            if cov > 0.0 {
                blend_px(img, x, y, color, cov);
            }
        }
    }
}

fn encode_png(img: &RgbaImage) -> Vec<u8> {
    let mut out = Vec::new();
    let enc = image::codecs::png::PngEncoder::new(&mut out);
    let _ = enc.write_image(
        img.as_raw(),
        img.width(),
        img.height(),
        image::ExtendedColorType::Rgba8,
    );
    out
}

fn encode_jpeg(img: &RgbaImage, quality: u8) -> Vec<u8> {
    let rgb = image::DynamicImage::ImageRgba8(img.clone()).to_rgb8();
    let mut out = Vec::new();
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
    let _ = enc.encode(
        rgb.as_raw(),
        rgb.width(),
        rgb.height(),
        image::ExtendedColorType::Rgb8,
    );
    out
}

fn build_teal_emblem() -> SampleAsset {
    // Pastel teal background (#cde8e4) showcasing faithful background preservation + analytic shapes
    let mut img = RgbaImage::from_pixel(384, 384, Rgba([0xcd, 0xe8, 0xe4, 255]));
    let cx = 192.0;
    let cy = 192.0;

    let mut hex = Vec::with_capacity(6);
    for i in 0..6 {
        let a = (i as f32) * std::f32::consts::FRAC_PI_3 - std::f32::consts::FRAC_PI_6;
        hex.push((cx + 128.0 * a.cos(), cy + 128.0 * a.sin()));
    }
    fill_polygon(&mut img, &hex, Rgba([0x16, 0x3b, 0x48, 255]));
    fill_circle(&mut img, cx, cy, 88.0, Rgba([0x21, 0x76, 0x8a, 255]));
    fill_ring(&mut img, cx, cy, 88.0, 10.0, Rgba([0xf4, 0xf9, 0xf8, 255]));
    fill_circle(&mut img, cx, cy, 44.0, Rgba([0xf2, 0x8f, 0x3b, 255]));
    fill_rounded_rect(&mut img, 178.0, 82.0, 28.0, 48.0, 10.0, Rgba([0xf4, 0xf9, 0xf8, 255]));
    fill_rounded_rect(&mut img, 178.0, 254.0, 28.0, 48.0, 10.0, Rgba([0xf4, 0xf9, 0xf8, 255]));

    SampleAsset {
        name: "Emblem (Teal BG).png",
        bytes: encode_png(&img),
    }
}

fn build_sunset_badge() -> SampleAsset {
    // Warm multi-layer landscape badge saved as JPEG to demonstrate NAFNet v2.1 restoration
    let (w, h) = (400u32, 300u32);
    let mut img = RgbaImage::from_pixel(w, h, Rgba([0x1b, 0x22, 0x38, 255]));

    // Rounded sky card
    fill_rounded_rect(&mut img, 24.0, 20.0, 352.0, 260.0, 26.0, Rgba([0xee, 0x86, 0x4b, 255]));
    fill_rounded_rect(&mut img, 24.0, 20.0, 352.0, 128.0, 26.0, Rgba([0xc9, 0x4a, 0x56, 255]));

    // Sun & reflection
    fill_circle(&mut img, 272.0, 104.0, 40.0, Rgba([0xff, 0xd1, 0x66, 255]));
    fill_circle(&mut img, 272.0, 104.0, 24.0, Rgba([0xff, 0xf3, 0xb0, 255]));

    // Distant ridge
    fill_polygon(
        &mut img,
        &[(24.0, 212.0), (118.0, 118.0), (218.0, 188.0), (308.0, 134.0), (376.0, 202.0), (376.0, 280.0), (24.0, 280.0)],
        Rgba([0x46, 0x37, 0x59, 255]),
    );
    // Foreground mountain
    fill_polygon(
        &mut img,
        &[(24.0, 232.0), (156.0, 146.0), (284.0, 236.0), (376.0, 198.0), (376.0, 280.0), (24.0, 280.0)],
        Rgba([0x24, 0x2c, 0x42, 255]),
    );
    // Crisp lake ribbon
    fill_rounded_rect(&mut img, 24.0, 226.0, 352.0, 54.0, 14.0, Rgba([0x1e, 0x5c, 0x73, 255]));
    fill_capsule(&mut img, 96.0, 252.0, 304.0, 252.0, 4.5, Rgba([0xff, 0xd1, 0x66, 255]));

    SampleAsset {
        name: "Sunset Badge.jpg",
        bytes: encode_jpeg(&img, 68),
    }
}

fn build_bw_compass() -> SampleAsset {
    let mut img = RgbaImage::from_pixel(360, 360, Rgba([0xf8, 0xf9, 0xfa, 255]));
    let cx = 180.0;
    let cy = 180.0;
    fill_ring(&mut img, cx, cy, 126.0, 16.0, Rgba([0x16, 0x18, 0x1d, 255]));
    fill_ring(&mut img, cx, cy, 86.0, 6.0, Rgba([0x16, 0x18, 0x1d, 255]));

    // 4-point compass star
    let star = [
        (cx, cy - 118.0),
        (cx + 24.0, cy - 24.0),
        (cx + 118.0, cy),
        (cx + 24.0, cy + 24.0),
        (cx, cy + 118.0),
        (cx - 24.0, cy + 24.0),
        (cx - 118.0, cy),
        (cx - 24.0, cy - 24.0),
    ];
    fill_polygon(&mut img, &star, Rgba([0x16, 0x18, 0x1d, 255]));
    fill_circle(&mut img, cx, cy, 22.0, Rgba([0xf8, 0xf9, 0xfa, 255]));
    fill_circle(&mut img, cx, cy, 11.0, Rgba([0x16, 0x18, 0x1d, 255]));

    SampleAsset {
        name: "Ink Compass (BW).png",
        bytes: encode_png(&img),
    }
}

fn build_tiny_logo() -> SampleAsset {
    // 96x96 JPEG on pastel slate (#e8eef5) to demonstrate automatic 2x super-resolution
    let mut img = RgbaImage::from_pixel(96, 96, Rgba([0xe8, 0xee, 0xf5, 255]));
    fill_rounded_rect(&mut img, 12.0, 12.0, 72.0, 72.0, 16.0, Rgba([0x16, 0x2a, 0x45, 255]));
    fill_ring(&mut img, 48.0, 48.0, 22.0, 6.0, Rgba([0x38, 0xbd, 0xf8, 255]));
    fill_circle(&mut img, 48.0, 48.0, 9.0, Rgba([0xf5, 0x9e, 0x0b, 255]));
    fill_capsule(&mut img, 26.0, 72.0, 70.0, 24.0, 2.6, Rgba([0xf8, 0xfa, 0xfc, 255]));

    SampleAsset {
        name: "Tiny Logo (96px).jpg",
        bytes: encode_jpeg(&img, 55),
    }
}

pub fn build_default_samples() -> Vec<SampleAsset> {
    vec![
        build_teal_emblem(),
        build_sunset_badge(),
        build_bw_compass(),
        build_tiny_logo(),
    ]
}
