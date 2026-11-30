//! MDL-gated analytic primitive replacement for clean SVG outputs.
//!
//! Replaces redundant multi-segment closed `<path>` elements with exact SVG primitives:
//! - `<rect>` / `<rect rx>` (axis-aligned or rotated)
//! - `<ellipse>` (axis-aligned or rotated via normalized conic fit + exact Newton distance)
//! - Concentric 2-subpath stroked frames (`<rect [rx] fill="none" stroke=...>` and `<circle>`)
//! - Regular `<polygon>` (3..12 sides) & star polygons (4..12 points)

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::OnceLock;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WholeShapesStats {
    pub rounded_rects: usize,
    pub rects: usize,
    pub ellipses: usize,
    pub stroked_rects: usize,
    pub rings: usize,
    pub polygons: usize,
    pub stars: usize,
    pub params_saved: isize,
}

#[derive(Clone, Copy, Debug)]
struct Pt {
    x: f64,
    y: f64,
}

fn path_tag_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<path\b([^>]*?)\s*/>").expect("valid path regex"))
}

fn attr_re(name: &str) -> Regex {
    Regex::new(&format!(r#"\b{name}="([^"]*)""#)).expect("valid attr regex")
}

fn tokenize_d(d: &str) -> Vec<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
            .expect("valid token regex")
    });
    re.find_iter(d).map(|m| m.as_str().to_string()).collect()
}

fn count_path_numbers(d: &str) -> usize {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE
        .get_or_init(|| Regex::new(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?").unwrap());
    re.find_iter(d).count()
}

fn is_cmd(s: &str) -> bool {
    s.len() == 1 && s.as_bytes()[0].is_ascii_alphabetic()
}

fn next_num(toks: &[String], idx: &mut usize) -> Option<f64> {
    if *idx < toks.len() && !is_cmd(&toks[*idx]) {
        let v = toks[*idx].parse::<f64>().ok()?;
        *idx += 1;
        Some(v)
    } else {
        None
    }
}

/// Sample SVG arc (endpoint parameterization) into polyline points (excluding start).
#[allow(clippy::too_many_arguments)]
fn sample_svg_arc(
    x0: f64,
    y0: f64,
    mut rx: f64,
    mut ry: f64,
    phi_deg: f64,
    fa: bool,
    fs: bool,
    x1: f64,
    y1: f64,
    steps: usize,
) -> Vec<Pt> {
    if (x0 - x1).hypot(y0 - y1) < 1e-9 || rx.abs() < 1e-9 || ry.abs() < 1e-9 {
        return vec![Pt { x: x1, y: y1 }];
    }
    rx = rx.abs();
    ry = ry.abs();
    let phi = phi_deg.to_radians();
    let (cp, sp) = (phi.cos(), phi.sin());
    let dx2 = (x0 - x1) * 0.5;
    let dy2 = (y0 - y1) * 0.5;
    let x1p = cp * dx2 + sp * dy2;
    let y1p = -sp * dx2 + cp * dy2;
    let lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lam > 1.0 {
        let s = lam.sqrt();
        rx *= s;
        ry *= s;
    }
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let num = (rx2 * ry2 - rx2 * y1p * y1p - ry2 * x1p * x1p).max(0.0);
    let den = (rx2 * y1p * y1p + ry2 * x1p * x1p).max(1e-12);
    let sign = if fa == fs { -1.0 } else { 1.0 };
    let coef = sign * (num / den).sqrt();
    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * (-ry * x1p / rx);
    let cx = cp * cxp - sp * cyp + (x0 + x1) * 0.5;
    let cy = sp * cxp + cp * cyp + (y0 + y1) * 0.5;

    let ang = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let len = (ux * ux + uy * uy).sqrt() * (vx * vx + vy * vy).sqrt();
        let a = (dot / len.max(1e-12)).clamp(-1.0, 1.0).acos();
        if ux * vy - uy * vx < 0.0 {
            -a
        } else {
            a
        }
    };
    let t1 = ang(1.0, 0.0, (x1p - cxp) / rx, (y1p - cyp) / ry);
    let mut dt = ang(
        (x1p - cxp) / rx,
        (y1p - cyp) / ry,
        (-x1p - cxp) / rx,
        (-y1p - cyp) / ry,
    );
    if !fs && dt > 0.0 {
        dt -= TAU;
    } else if fs && dt < 0.0 {
        dt += TAU;
    }
    let mut pts = Vec::with_capacity(steps);
    for s in 1..=steps {
        let t = t1 + dt * (s as f64 / steps as f64);
        let (ct, st) = (t.cos(), t.sin());
        pts.push(Pt {
            x: cx + cp * (rx * ct) - sp * (ry * st),
            y: cy + sp * (rx * ct) + cp * (ry * st),
        });
    }
    pts
}

/// Sample subpaths of an SVG `d` string into closed point loops.
fn sample_subpaths(d: &str) -> Option<Vec<(Vec<Pt>, bool)>> {
    let toks = tokenize_d(d);
    let mut subpaths: Vec<(Vec<Pt>, bool)> = Vec::new();
    let mut cur_pts: Vec<Pt> = Vec::new();
    let mut cx = 0.0f64;
    let mut cy = 0.0f64;
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut last_c: Option<Pt> = None;
    let mut last_q: Option<Pt> = None;
    let mut cmd = String::new();
    let mut i = 0usize;

    while i < toks.len() {
        if is_cmd(&toks[i]) {
            cmd = toks[i].clone();
            i += 1;
            if cmd == "Z" || cmd == "z" {
                cx = sx;
                cy = sy;
                if !cur_pts.is_empty() {
                    subpaths.push((std::mem::take(&mut cur_pts), true));
                }
                last_c = None;
                last_q = None;
                continue;
            }
        }
        if cmd.is_empty() {
            return None;
        }
        let rel = cmd.chars().next()?.is_ascii_lowercase();
        let cu = cmd.to_ascii_uppercase();
        match cu.as_str() {
            "M" => {
                let x = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                let y = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                if !cur_pts.is_empty() {
                    subpaths.push((std::mem::take(&mut cur_pts), false));
                }
                cx = x;
                cy = y;
                sx = x;
                sy = y;
                cur_pts.push(Pt { x, y });
                cmd = if rel { "l".into() } else { "L".into() };
                last_c = None;
                last_q = None;
            }
            "L" => {
                let x = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                let y = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                cx = x;
                cy = y;
                cur_pts.push(Pt { x, y });
                last_c = None;
                last_q = None;
            }
            "H" => {
                let x = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                cx = x;
                cur_pts.push(Pt { x, y: cy });
                last_c = None;
                last_q = None;
            }
            "V" => {
                let y = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                cy = y;
                cur_pts.push(Pt { x: cx, y });
                last_c = None;
                last_q = None;
            }
            "C" => {
                let x1 = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                let y1 = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                let x2 = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                let y2 = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                let x3 = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                let y3 = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                for s in 1..=8 {
                    let t = s as f64 / 8.0;
                    let mt = 1.0 - t;
                    let px = mt * mt * mt * cx
                        + 3.0 * mt * mt * t * x1
                        + 3.0 * mt * t * t * x2
                        + t * t * t * x3;
                    let py = mt * mt * mt * cy
                        + 3.0 * mt * mt * t * y1
                        + 3.0 * mt * t * t * y2
                        + t * t * t * y3;
                    cur_pts.push(Pt { x: px, y: py });
                }
                last_c = Some(Pt { x: x2, y: y2 });
                last_q = None;
                cx = x3;
                cy = y3;
            }
            "S" => {
                let (x1, y1) = match last_c {
                    Some(c) => (2.0 * cx - c.x, 2.0 * cy - c.y),
                    None => (cx, cy),
                };
                let x2 = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                let y2 = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                let x3 = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                let y3 = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                for s in 1..=8 {
                    let t = s as f64 / 8.0;
                    let mt = 1.0 - t;
                    cur_pts.push(Pt {
                        x: mt * mt * mt * cx
                            + 3.0 * mt * mt * t * x1
                            + 3.0 * mt * t * t * x2
                            + t * t * t * x3,
                        y: mt * mt * mt * cy
                            + 3.0 * mt * mt * t * y1
                            + 3.0 * mt * t * t * y2
                            + t * t * t * y3,
                    });
                }
                last_c = Some(Pt { x: x2, y: y2 });
                last_q = None;
                cx = x3;
                cy = y3;
            }
            "Q" => {
                let x1 = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                let y1 = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                let x2 = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                let y2 = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                for s in 1..=6 {
                    let t = s as f64 / 6.0;
                    let mt = 1.0 - t;
                    cur_pts.push(Pt {
                        x: mt * mt * cx + 2.0 * mt * t * x1 + t * t * x2,
                        y: mt * mt * cy + 2.0 * mt * t * y1 + t * t * y2,
                    });
                }
                last_q = Some(Pt { x: x1, y: y1 });
                last_c = None;
                cx = x2;
                cy = y2;
            }
            "T" => {
                let (x1, y1) = match last_q {
                    Some(q) => (2.0 * cx - q.x, 2.0 * cy - q.y),
                    None => (cx, cy),
                };
                let x2 = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                let y2 = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                for s in 1..=6 {
                    let t = s as f64 / 6.0;
                    let mt = 1.0 - t;
                    cur_pts.push(Pt {
                        x: mt * mt * cx + 2.0 * mt * t * x1 + t * t * x2,
                        y: mt * mt * cy + 2.0 * mt * t * y1 + t * t * y2,
                    });
                }
                last_q = Some(Pt { x: x1, y: y1 });
                last_c = None;
                cx = x2;
                cy = y2;
            }
            "A" => {
                let rx = next_num(&toks, &mut i)?;
                let ry = next_num(&toks, &mut i)?;
                let phi = next_num(&toks, &mut i)?;
                let fa = next_num(&toks, &mut i)? != 0.0;
                let fs = next_num(&toks, &mut i)? != 0.0;
                let x1 = next_num(&toks, &mut i)? + if rel { cx } else { 0.0 };
                let y1 = next_num(&toks, &mut i)? + if rel { cy } else { 0.0 };
                cur_pts.extend(sample_svg_arc(cx, cy, rx, ry, phi, fa, fs, x1, y1, 8));
                cx = x1;
                cy = y1;
                last_c = None;
                last_q = None;
            }
            _ => return None,
        }
    }
    if !cur_pts.is_empty() {
        subpaths.push((cur_pts, false));
    }
    Some(subpaths)
}

fn poly_area_abs(pts: &[Pt]) -> f64 {
    if pts.len() < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    let n = pts.len();
    for i in 0..n {
        let j = (i + 1) % n;
        s += pts[i].x * pts[j].y - pts[j].x * pts[i].y;
    }
    0.5 * s.abs()
}

fn resample_closed_loop(pts: &[Pt], step: f64, max_pts: usize) -> Vec<Pt> {
    if pts.len() < 3 {
        return Vec::new();
    }
    let mut clean: Vec<Pt> = Vec::with_capacity(pts.len());
    for &p in pts {
        if let Some(last) = clean.last() {
            if (p.x - last.x).hypot(p.y - last.y) <= 1e-6 {
                continue;
            }
        }
        clean.push(p);
    }
    if clean.len() >= 2
        && (clean[0].x - clean.last().unwrap().x).hypot(clean[0].y - clean.last().unwrap().y)
            <= 1e-6
    {
        clean.pop();
    }
    if clean.len() < 3 {
        return Vec::new();
    }
    let n = clean.len();
    let mut out = Vec::new();
    for i in 0..n {
        let a = clean[i];
        let b = clean[(i + 1) % n];
        let seg = (b.x - a.x).hypot(b.y - a.y);
        let k = ((seg / step).ceil() as usize).clamp(1, 24);
        for t_i in 0..k {
            let t = t_i as f64 / k as f64;
            out.push(Pt {
                x: a.x + t * (b.x - a.x),
                y: a.y + t * (b.y - a.y),
            });
            if out.len() >= max_pts {
                return out;
            }
        }
    }
    out
}

#[inline]
fn rbox_sdf_abs(lx: f64, ly: f64, w: f64, h: f64, r: f64) -> f64 {
    let bx = w * 0.5 - r;
    let by = h * 0.5 - r;
    let qx = lx.abs() - bx;
    let qy = ly.abs() - by;
    let out_d = qx.max(0.0).hypot(qy.max(0.0));
    let in_d = qx.max(qy).min(0.0);
    (out_d + in_d - r).abs()
}

struct RRectFit {
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
    r: f64,
    deg: f64,
}

fn fit_rounded_rect(pts_in: &[Pt]) -> Option<RRectFit> {
    if pts_in.len() < 4 {
        return None;
    }
    let area_pts = poly_area_abs(pts_in);
    if area_pts < 16.0 {
        return None;
    }
    let pts = resample_closed_loop(pts_in, 2.0, 220);
    if pts.len() < 8 {
        return None;
    }

    // Check axis-aligned bounding box first; refine via angle sweep if needed
    let mut angles = vec![0.0f64];
    for a in (0..90).step_by(3) {
        angles.push((a as f64).to_radians());
    }
    let mut best_angle = 0.0f64;
    let mut best_rect_area = f64::INFINITY;
    for &ang in &angles {
        let (ca, sa) = ((-ang).cos(), (-ang).sin());
        let (mut minx, mut maxx, mut miny, mut maxy) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for p in &pts {
            let rx = p.x * ca - p.y * sa;
            let ry = p.x * sa + p.y * ca;
            minx = minx.min(rx);
            maxx = maxx.max(rx);
            miny = miny.min(ry);
            maxy = maxy.max(ry);
        }
        let a = (maxx - minx) * (maxy - miny);
        if a < best_rect_area {
            best_rect_area = a;
            best_angle = ang;
        }
    }
    // Fine search +/- 3 deg
    for step in -6..=6 {
        let ang = best_angle + (step as f64 * 0.5).to_radians();
        let (ca, sa) = ((-ang).cos(), (-ang).sin());
        let (mut minx, mut maxx, mut miny, mut maxy) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for p in &pts {
            let rx = p.x * ca - p.y * sa;
            let ry = p.x * sa + p.y * ca;
            minx = minx.min(rx);
            maxx = maxx.max(rx);
            miny = miny.min(ry);
            maxy = maxy.max(ry);
        }
        let a = (maxx - minx) * (maxy - miny);
        if a < best_rect_area {
            best_rect_area = a;
            best_angle = ang;
        }
    }

    let deg_mod = best_angle.to_degrees().rem_euclid(90.0);
    if deg_mod < 1.5 || deg_mod > 88.5 {
        best_angle = 0.0;
    }

    let (ca, sa) = ((-best_angle).cos(), (-best_angle).sin());
    let mut local = Vec::with_capacity(pts.len());
    let (mut minx, mut maxx, mut miny, mut maxy) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for p in &pts {
        let rx = p.x * ca - p.y * sa;
        let ry = p.x * sa + p.y * ca;
        minx = minx.min(rx);
        maxx = maxx.max(rx);
        miny = miny.min(ry);
        maxy = maxy.max(ry);
        local.push(Pt { x: rx, y: ry });
    }
    let (w, h) = (maxx - minx, maxy - miny);
    if w < 4.0 || h < 4.0 {
        return None;
    }
    let (cx_loc, cy_loc) = ((minx + maxx) * 0.5, (miny + maxy) * 0.5);
    for p in &mut local {
        p.x -= cx_loc;
        p.y -= cy_loc;
    }

    let r_max = 0.5 * w.min(h);
    let eval_r = |r: f64| -> (f64, f64, f64) {
        let mut max_d = 0.0f64;
        let mut sum_d = 0.0f64;
        for p in &local {
            let d = rbox_sdf_abs(p.x, p.y, w, h, r);
            if d > max_d {
                max_d = d;
            }
            sum_d += d;
        }
        let mean_d = sum_d / local.len() as f64;
        (max_d + 0.5 * mean_d, max_d, mean_d)
    };

    let mut best_r = 0.0f64;
    let mut best_score = f64::INFINITY;
    for k in 0..=40 {
        let r = r_max * (k as f64 / 40.0);
        let (sc, _, _) = eval_r(r);
        if sc < best_score {
            best_score = sc;
            best_r = r;
        }
    }
    let lo = (best_r - r_max / 20.0).max(0.0);
    let hi = (best_r + r_max / 20.0).min(r_max);
    for k in 0..=24 {
        let r = lo + (hi - lo) * (k as f64 / 24.0);
        let (sc, _, _) = eval_r(r);
        if sc < best_score {
            best_score = sc;
            best_r = r;
        }
    }

    if (w - h).abs() / w.max(h) < 0.05 && best_r > 0.45 * w.min(h) {
        return None;
    }
    if best_r < 0.5 {
        best_r = 0.0;
    }
    let (_, dmax, dmean) = eval_r(best_r);
    let tol = (0.0075 * w.max(h)).max(0.55);
    if dmax > tol || dmean > tol * 0.4 {
        return None;
    }
    let rbox_area = w * h - (4.0 - PI) * best_r * best_r;
    if (area_pts - rbox_area).abs() / rbox_area.max(1.0) > 0.025 {
        return None;
    }

    let (cw, sw) = (best_angle.cos(), best_angle.sin());
    let cx = cx_loc * cw - cy_loc * sw;
    let cy = cx_loc * sw + cy_loc * cw;
    let mut deg = best_angle.to_degrees().rem_euclid(180.0);
    if deg > 90.0 {
        deg -= 180.0;
    }
    if deg.abs() < 1.5 {
        deg = 0.0;
    }
    Some(RRectFit {
        cx,
        cy,
        w,
        h,
        r: best_r,
        deg,
    })
}

/// Exact distance from `(px, py)` in ellipse local coordinates to axis-aligned ellipse `(rx, ry)`.
fn ellipse_point_dist(px: f64, py: f64, rx: f64, ry: f64) -> f64 {
    let ax = px.abs();
    let ay = py.abs();
    let mut t = (ay * rx).atan2(ax * ry);
    if t.is_nan() {
        t = 0.0;
    }
    for _ in 0..5 {
        let (ct, st) = (t.cos(), t.sin());
        let ex = rx * ct;
        let ey = ry * st;
        let dx = ex - ax;
        let dy = ey - ay;
        let dex = -rx * st;
        let dey = ry * ct;
        let f = dx * dex + dy * dey;
        let df = dex * dex + dey * dey - dx * ex - dy * ey;
        if df.abs() < 1e-12 {
            break;
        }
        t = (t - f / df).clamp(0.0, FRAC_PI_2);
    }
    (rx * t.cos() - ax).hypot(ry * t.sin() - ay)
}

/// Smallest eigenvalue/eigenvector of symmetric 6x6 matrix via Jacobi rotations.
fn smallest_eig_6x6(mut m: [[f64; 6]; 6]) -> [f64; 6] {
    let mut v = [[0.0f64; 6]; 6];
    for i in 0..6 {
        v[i][i] = 1.0;
    }
    for _ in 0..50 {
        let (mut p, mut q, mut best) = (0usize, 1usize, 0.0f64);
        for i in 0..6 {
            for j in (i + 1)..6 {
                if m[i][j].abs() > best {
                    best = m[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if best < 1e-14 {
            break;
        }
        let app = m[p][p];
        let aqq = m[q][q];
        let apq = m[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        m[p][p] = app - t * apq;
        m[q][q] = aqq + t * apq;
        m[p][q] = 0.0;
        m[q][p] = 0.0;
        for r in 0..6 {
            if r != p && r != q {
                let mrp = m[r][p];
                let mrq = m[r][q];
                m[r][p] = c * mrp - s * mrq;
                m[p][r] = m[r][p];
                m[r][q] = s * mrp + c * mrq;
                m[q][r] = m[r][q];
            }
        }
        for r in 0..6 {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let mut min_i = 0usize;
    for i in 1..6 {
        if m[i][i] < m[min_i][min_i] {
            min_i = i;
        }
    }
    let mut eig = [0.0f64; 6];
    for r in 0..6 {
        eig[r] = v[r][min_i];
    }
    eig
}

struct EllipseFit {
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    deg: f64,
}

fn fit_ellipse(pts_in: &[Pt]) -> Option<EllipseFit> {
    if pts_in.len() < 6 {
        return None;
    }
    let area_pts = poly_area_abs(pts_in);
    if area_pts < 20.0 {
        return None;
    }
    let pts = resample_closed_loop(pts_in, 2.0, 220);
    if pts.len() < 10 {
        return None;
    }

    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.x).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.y).sum::<f64>() / n;
    let sc = pts
        .iter()
        .map(|p| (p.x - mx).abs().max((p.y - my).abs()))
        .fold(1.0f64, f64::max);

    // Build scatter matrix D^T D in normalized coordinates
    let mut s = [[0.0f64; 6]; 6];
    for p in &pts {
        let u = (p.x - mx) / sc;
        let v = (p.y - my) / sc;
        let row = [u * u, u * v, v * v, u, v, 1.0];
        for i in 0..6 {
            for j in 0..6 {
                s[i][j] += row[i] * row[j];
            }
        }
    }
    let mut q = smallest_eig_6x6(s);
    if q[0] < 0.0 {
        for x in &mut q {
            *x = -*x;
        }
    }
    let (a, b, c, d, e, f) = (q[0], q[1], q[2], q[3], q[4], q[5]);
    let disc = b * b - 4.0 * a * c;
    if disc >= -1e-9 || a <= 1e-12 || c <= 1e-12 {
        return None;
    }
    let den = 4.0 * a * c - b * b;
    let u0 = (b * e - 2.0 * c * d) / den;
    let v0 = (b * d - 2.0 * a * e) / den;
    let f0 = f + a * u0 * u0 + b * u0 * v0 + c * v0 * v0 + d * u0 + e * v0;
    if f0 >= -1e-12 {
        return None;
    }
    let rhs = -f0;
    let tr = a + c;
    let root = ((a - c) * (a - c) + b * b).sqrt();
    let lam1 = 0.5 * (tr - root);
    let lam2 = 0.5 * (tr + root);
    if lam1 <= 1e-12 || lam2 <= 1e-12 {
        return None;
    }
    let mut rx = (rhs / lam1).sqrt() * sc;
    let mut ry = (rhs / lam2).sqrt() * sc;
    // Since lam2 >= lam1: c - a = (lam2 - lam1) * cos(2*theta) and -b = (lam2 - lam1) * sin(2*theta)
    let mut ang = 0.5 * (-b).atan2(c - a);
    if ry > rx {
        std::mem::swap(&mut rx, &mut ry);
        ang += FRAC_PI_2;
    }
    let cx = mx + u0 * sc;
    let cy = my + v0 * sc;

    if rx < 4.0 || ry < 2.0 {
        return None;
    }
    // Keep near-circles untouched (Inkvec fits <circle> cleanly)
    if ry / rx > 0.94 {
        return None;
    }
    // Near-axis snap
    let mut deg = ang.to_degrees().rem_euclid(180.0);
    if deg > 90.0 {
        deg -= 180.0;
    }
    if deg.abs() < 1.5 {
        deg = 0.0;
    } else if (deg.abs() - 90.0).abs() < 1.5 {
        std::mem::swap(&mut rx, &mut ry);
        deg = 0.0;
    }

    let rad = deg.to_radians();
    let (ca, sa) = ((-rad).cos(), (-rad).sin());
    let mut max_d = 0.0f64;
    let mut sum_d = 0.0f64;
    for p in &pts {
        let dx = p.x - cx;
        let dy = p.y - cy;
        let lx = dx * ca - dy * sa;
        let ly = dx * sa + dy * ca;
        let dist = ellipse_point_dist(lx, ly, rx, ry);
        if dist > max_d {
            max_d = dist;
        }
        sum_d += dist;
    }
    let mean_d = sum_d / pts.len() as f64;
    let tol = (0.0075 * rx).max(0.55);
    if max_d > tol || mean_d > tol * 0.4 {
        return None;
    }
    let ell_area = PI * rx * ry;
    if (area_pts - ell_area).abs() / ell_area.max(1.0) > 0.03 {
        return None;
    }
    Some(EllipseFit { cx, cy, rx, ry, deg })
}

struct PolygonFit {
    is_star: bool,
    vertices: Vec<Pt>,
}

fn poly_perimeter(pts: &[Pt]) -> f64 {
    let n = pts.len();
    (0..n)
        .map(|i| {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            (b.x - a.x).hypot(b.y - a.y)
        })
        .sum()
}

fn point_seg_dist(p: Pt, a: Pt, b: Pt) -> f64 {
    let vx = b.x - a.x;
    let vy = b.y - a.y;
    let len2 = vx * vx + vy * vy;
    if len2 < 1e-12 {
        return (p.x - a.x).hypot(p.y - a.y);
    }
    let t = (((p.x - a.x) * vx + (p.y - a.y) * vy) / len2).clamp(0.0, 1.0);
    (p.x - (a.x + t * vx)).hypot(p.y - (a.y + t * vy))
}

fn fit_polygon_or_star(pts_in: &[Pt]) -> Option<PolygonFit> {
    if pts_in.len() < 3 {
        return None;
    }
    let area_pts = poly_area_abs(pts_in);
    if area_pts < 25.0 {
        return None;
    }
    let perim_pts = poly_perimeter(pts_in);
    if perim_pts < 12.0 {
        return None;
    }
    let pts = resample_closed_loop(pts_in, 2.0, 200);
    if pts.len() < 8 {
        return None;
    }
    let cx = pts.iter().map(|p| p.x).sum::<f64>() / pts.len() as f64;
    let cy = pts.iter().map(|p| p.y).sum::<f64>() / pts.len() as f64;
    let max_r = pts.iter().map(|p| (p.x - cx).hypot(p.y - cy)).fold(0.0f64, f64::max);
    if max_r < 5.0 {
        return None;
    }

    let check_verts = |verts: &[Pt]| -> bool {
        let a_v = poly_area_abs(verts);
        let p_v = poly_perimeter(verts);
        if (area_pts - a_v).abs() / a_v.max(1.0) > 0.035
            || (perim_pts - p_v).abs() / p_v.max(1.0) > 0.04
        {
            return false;
        }
        let tol = (0.015 * max_r).max(0.6);
        let mut max_d = 0.0f64;
        let mut sum_d = 0.0f64;
        for &p in &pts {
            let mut dmin = f64::INFINITY;
            for k in 0..verts.len() {
                dmin = dmin.min(point_seg_dist(p, verts[k], verts[(k + 1) % verts.len()]));
            }
            max_d = max_d.max(dmin);
            sum_d += dmin;
        }
        max_d <= tol && (sum_d / pts.len() as f64) <= tol * 0.4
    };

    // 1) Regular polygon (3..12 sides)
    for n in 3..=12usize {
        // Estimate outer radius & orientation from point furthest along radial rays
        let mut best_theta = 0.0f64;
        let mut max_rad = 0.0f64;
        for p in &pts {
            let r = (p.x - cx).hypot(p.y - cy);
            if r > max_rad {
                max_rad = r;
                best_theta = (p.y - cy).atan2(p.x - cx);
            }
        }
        let verts: Vec<Pt> = (0..n)
            .map(|k| {
                let a = best_theta + TAU * (k as f64) / (n as f64);
                Pt {
                    x: cx + max_rad * a.cos(),
                    y: cy + max_rad * a.sin(),
                }
            })
            .collect();
        if check_verts(&verts) {
            return Some(PolygonFit {
                is_star: false,
                vertices: verts,
            });
        }
    }

    // 2) Regular star (4..12 points)
    for n in 4..=12usize {
        let mut best_theta = 0.0f64;
        let mut r_out = 0.0f64;
        for p in &pts {
            let r = (p.x - cx).hypot(p.y - cy);
            if r > r_out {
                r_out = r;
                best_theta = (p.y - cy).atan2(p.x - cx);
            }
        }
        let mut r_in = r_out;
        for k in 0..n {
            let mid_ang = best_theta + PI / (n as f64) + TAU * (k as f64) / (n as f64);
            // Find closest sampled point in angle to valley ray
            let mut closest_r = r_out;
            let mut best_da = 1e9;
            for p in &pts {
                let a = (p.y - cy).atan2(p.x - cx);
                let da = (a - mid_ang).sin().atan2((a - mid_ang).cos()).abs();
                if da < best_da {
                    best_da = da;
                    closest_r = (p.x - cx).hypot(p.y - cy);
                }
            }
            r_in = r_in.min(closest_r);
        }
        if r_in >= 0.15 * r_out && r_in <= 0.85 * r_out {
            let mut verts = Vec::with_capacity(2 * n);
            for k in 0..(2 * n) {
                let r = if k % 2 == 0 { r_out } else { r_in };
                let a = best_theta + PI * (k as f64) / (n as f64);
                verts.push(Pt {
                    x: cx + r * a.cos(),
                    y: cy + r * a.sin(),
                });
            }
            if check_verts(&verts) {
                return Some(PolygonFit {
                    is_star: true,
                    vertices: verts,
                });
            }
        }
    }
    None
}

struct ConcentricFrameFit {
    is_circle: bool,
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
    rx_mid: f64,
    r_mid: f64,
    stroke_w: f64,
    deg: f64,
}

fn fit_concentric_frame(pts_a: &[Pt], pts_b: &[Pt]) -> Option<ConcentricFrameFit> {
    let area_a = poly_area_abs(pts_a);
    let area_b = poly_area_abs(pts_b);
    if area_a < 36.0 || area_b < 16.0 || (area_a - area_b).abs() / area_a.max(area_b) < 0.05 {
        return None;
    }
    let (outer, inner) = if area_a >= area_b {
        (pts_a, pts_b)
    } else {
        (pts_b, pts_a)
    };

    // 1) Try concentric rounded-rect / square frame
    if let (Some(fo), Some(fi)) = (fit_rounded_rect(outer), fit_rounded_rect(inner)) {
        if (fo.cx - fi.cx).hypot(fo.cy - fi.cy) <= 1.2 && (fo.deg - fi.deg).abs() <= 2.0 {
            let sw_w = 0.5 * (fo.w - fi.w);
            let sw_h = 0.5 * (fo.h - fi.h);
            if sw_w >= 1.0 && sw_h >= 1.0 && (sw_w - sw_h).abs() <= (0.8 + 0.12 * sw_w.max(sw_h))
            {
                let sw = 0.5 * (sw_w + sw_h);
                let expected_ri = (fo.r - sw).max(0.0);
                if (fi.r - expected_ri).abs() <= 1.5 {
                    let mid_w = 0.5 * (fo.w + fi.w);
                    let mid_h = 0.5 * (fo.h + fi.h);
                    let rx_mid = if fo.r > 0.5 {
                        0.5 * ((fo.r - 0.5 * sw).max(0.0) + (fi.r + 0.5 * sw))
                    } else {
                        0.0
                    };
                    return Some(ConcentricFrameFit {
                        is_circle: false,
                        cx: 0.5 * (fo.cx + fi.cx),
                        cy: 0.5 * (fo.cy + fi.cy),
                        w: mid_w,
                        h: mid_h,
                        rx_mid,
                        r_mid: 0.0,
                        stroke_w: sw,
                        deg: fo.deg,
                    });
                }
            }
        }
    }

    // 2) Try concentric ring (<circle fill="none" stroke=...>)
    let lo_o = resample_closed_loop(outer, 2.0, 200);
    let lo_i = resample_closed_loop(inner, 2.0, 200);
    if lo_o.len() >= 10 && lo_i.len() >= 10 {
        let fit_circ = |pts: &[Pt]| -> Option<(f64, f64, f64)> {
            let cx = pts.iter().map(|p| p.x).sum::<f64>() / pts.len() as f64;
            let cy = pts.iter().map(|p| p.y).sum::<f64>() / pts.len() as f64;
            let rs: Vec<f64> = pts.iter().map(|p| (p.x - cx).hypot(p.y - cy)).collect();
            let r = rs.iter().sum::<f64>() / rs.len() as f64;
            let max_err = rs.iter().map(|&v| (v - r).abs()).fold(0.0f64, f64::max);
            if r >= 4.0 && max_err <= (0.008 * r).max(0.6) {
                Some((cx, cy, r))
            } else {
                None
            }
        };
        if let (Some((cxo, cyo, ro)), Some((cxi, cyi, ri))) = (fit_circ(&lo_o), fit_circ(&lo_i)) {
            if (cxo - cxi).hypot(cyo - cyi) <= 1.2 && (ro - ri) >= 1.0 {
                return Some(ConcentricFrameFit {
                    is_circle: true,
                    cx: 0.5 * (cxo + cxi),
                    cy: 0.5 * (cyo + cyi),
                    w: 0.0,
                    h: 0.0,
                    rx_mid: 0.0,
                    r_mid: 0.5 * (ro + ri),
                    stroke_w: ro - ri,
                    deg: 0.0,
                });
            }
        }
    }

    None
}

fn format_attrs_without(attrs: &str, remove: &[&str]) -> String {
    let mut out = attrs.trim().to_string();
    for key in remove {
        let re = Regex::new(&format!(r#"\s*\b{key}="[^"]*""#)).unwrap();
        out = re.replace_all(&out, "").to_string();
    }
    out.trim().to_string()
}

/// Replace eligible closed `<path>` tags in an SVG string with cleaner geometric primitives.
pub fn fit_whole_shapes(svg: &str) -> (String, WholeShapesStats) {
    let mut stats = WholeShapesStats::default();
    let d_re = attr_re("d");
    let fill_re = attr_re("fill");
    let stroke_re = attr_re("stroke");

    let out = path_tag_re()
        .replace_all(svg, |caps: &regex::Captures| {
            let full = caps.get(0).unwrap().as_str();
            let attrs = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            // Skip paths that already use strokes cleanly
            if stroke_re.is_match(attrs) {
                return full.to_string();
            }
            let Some(d_cap) = d_re.captures(attrs) else {
                return full.to_string();
            };
            let d_str = d_cap.get(1).unwrap().as_str();
            let n_params_old = count_path_numbers(d_str) as isize;
            let Some(subpaths) = sample_subpaths(d_str) else {
                return full.to_string();
            };

            let fill_val = fill_re
                .captures(attrs)
                .map(|c| c.get(1).unwrap().as_str())
                .unwrap_or("#000000");
            let extra_attrs = format_attrs_without(attrs, &["d", "fill-rule", "clip-rule"]);
            let extra_no_fill = format_attrs_without(&extra_attrs, &["fill"]);
            let tail = if extra_attrs.is_empty() {
                String::new()
            } else {
                format!(" {extra_attrs}")
            };

            // Case A: 2 closed subpaths -> concentric stroked frame / ring
            if subpaths.len() == 2 && subpaths[0].1 && subpaths[1].1 && fill_val != "none" {
                if let Some(frame) = fit_concentric_frame(&subpaths[0].0, &subpaths[1].0) {
                    let n_new = if frame.is_circle {
                        4isize
                    } else {
                        5 + usize::from(frame.rx_mid > 0.5) as isize
                            + usize::from(frame.deg.abs() > 0.0) as isize
                    };
                    if n_new < n_params_old {
                        stats.params_saved += n_params_old - n_new;
                        let tail_nf = if extra_no_fill.is_empty() {
                            String::new()
                        } else {
                            format!(" {extra_no_fill}")
                        };
                        if frame.is_circle {
                            stats.rings += 1;
                            return format!(
                                r#"<circle cx="{:.2}" cy="{:.2}" r="{:.2}" fill="none" stroke="{}" stroke-width="{:.2}"{}/>"#,
                                frame.cx, frame.cy, frame.r_mid, fill_val, frame.stroke_w, tail_nf
                            );
                        } else {
                            stats.stroked_rects += 1;
                            let rx_s = if frame.rx_mid > 0.5 {
                                format!(r#" rx="{:.2}""#, frame.rx_mid)
                            } else {
                                String::new()
                            };
                            let tf_s = if frame.deg.abs() > 0.0 {
                                format!(
                                    r#" transform="rotate({:.2} {:.2} {:.2})""#,
                                    frame.deg, frame.cx, frame.cy
                                )
                            } else {
                                String::new()
                            };
                            return format!(
                                r#"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}"{}{} fill="none" stroke="{}" stroke-width="{:.2}"{}/>"#,
                                frame.cx - frame.w * 0.5,
                                frame.cy - frame.h * 0.5,
                                frame.w,
                                frame.h,
                                rx_s,
                                tf_s,
                                fill_val,
                                frame.stroke_w,
                                tail_nf
                            );
                        }
                    }
                }
            }

            // Case B: single closed subpath -> rect/rrect, or rotated ellipse
            if subpaths.len() == 1 && subpaths[0].1 {
                let pts = &subpaths[0].0;
                if let Some(rr) = fit_rounded_rect(pts) {
                    let n_new = 4isize
                        + usize::from(rr.r > 0.0) as isize
                        + usize::from(rr.deg.abs() > 0.0) as isize;
                    if n_new < n_params_old {
                        stats.params_saved += n_params_old - n_new;
                        if rr.r > 0.0 {
                            stats.rounded_rects += 1;
                        } else {
                            stats.rects += 1;
                        }
                        let rx_s = if rr.r > 0.0 {
                            format!(r#" rx="{:.2}""#, rr.r)
                        } else {
                            String::new()
                        };
                        let tf_s = if rr.deg.abs() > 0.0 {
                            format!(r#" transform="rotate({:.2} {:.2} {:.2})""#, rr.deg, rr.cx, rr.cy)
                        } else {
                            String::new()
                        };
                        return format!(
                            r#"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}"{}{}{}/>"#,
                            rr.cx - rr.w * 0.5,
                            rr.cy - rr.h * 0.5,
                            rr.w,
                            rr.h,
                            rx_s,
                            tf_s,
                            tail
                        );
                    }
                }
                if let Some(el) = fit_ellipse(pts) {
                    let n_new = 4isize + usize::from(el.deg.abs() > 0.0) as isize;
                    if n_new < n_params_old {
                        stats.params_saved += n_params_old - n_new;
                        stats.ellipses += 1;
                        let tf_s = if el.deg.abs() > 0.0 {
                            format!(r#" transform="rotate({:.2} {:.2} {:.2})""#, el.deg, el.cx, el.cy)
                        } else {
                            String::new()
                        };
                        return format!(
                            r#"<ellipse cx="{:.2}" cy="{:.2}" rx="{:.2}" ry="{:.2}"{}{}/>"#,
                            el.cx, el.cy, el.rx, el.ry, tf_s, tail
                        );
                    }
                }
                if let Some(pf) = fit_polygon_or_star(pts) {
                    let n_new = (pf.vertices.len() * 2) as isize;
                    if n_new < n_params_old {
                        stats.params_saved += n_params_old - n_new;
                        if pf.is_star {
                            stats.stars += 1;
                        } else {
                            stats.polygons += 1;
                        }
                        let pstr: Vec<String> = pf
                            .vertices
                            .iter()
                            .map(|p| format!("{:.2},{:.2}", p.x, p.y))
                            .collect();
                        return format!(r#"<polygon points="{}"{}/>"#, pstr.join(" "), tail);
                    }
                }
            }

            full.to_string()
        })
        .into_owned();

    (out, stats)
}
