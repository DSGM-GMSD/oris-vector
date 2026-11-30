//! Background viewport renderer.
//!
//! The SVG is never handed to Slint as a static bitmap: every time the camera
//! (zoom / pan / pane size) changes, the *visible region* is re-rasterized with
//! resvg at the window's physical resolution, so vectors stay razor sharp at
//! any zoom level. Requests are coalesced, so a fast drag only renders the most
//! recent camera.
//!
//! The same thread also owns the curve & path inspector: hit-testing the shape
//! under the cursor, drawing its bounding box / anchors / Bézier handles on top
//! of the render, and temporarily hiding it.

use resvg::tiny_skia::{
    FillRule, Paint, PathBuilder, PathSegment, Pixmap, Point, Rect, Stroke, StrokeDash, Transform,
};
use resvg::usvg;
use slint::{Rgba8Pixel, SharedPixelBuffer};
use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;

/// Element names the inspector can select.
const SHAPE_TAGS: [&str; 7] = [
    "path", "rect", "circle", "ellipse", "polygon", "polyline", "line",
];
/// Keep the overlay readable (and cheap) on very dense artwork.
const OVERLAY_CAP: usize = 450;
/// Largest render target side, in physical pixels.
const MAX_TARGET_SIDE: u32 = 8192;

/// Viewport camera in logical pixels. `zoom` is logical pixels per source-image pixel,
/// `pan_*` is where the image's top-left corner sits inside the SVG pane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub zoom: f32,
    pub pan_x: f32,
    pub pan_y: f32,
    pub pane_w: f32,
    pub pane_h: f32,
    pub scale: f32,
}

pub struct Frame {
    pub doc_id: u64,
    pub cam: Camera,
    pub buffer: SharedPixelBuffer<Rgba8Pixel>,
}

#[derive(Clone, Debug)]
pub struct PickInfo {
    pub tag: String,
    pub rgba: [u8; 4],
    pub color_text: String,
    pub detail: String,
    pub hidden: bool,
}

pub enum RenderEvent {
    Frame(Frame),
    Cleared { doc_id: u64 },
    Picked(Option<PickInfo>),
    HiddenChanged(bool),
}

enum Msg {
    SetDoc {
        doc_id: u64,
        svg: Option<Arc<String>>,
        img_w: u32,
        img_h: u32,
    },
    Render(Camera),
    Pick {
        x: f32,
        y: f32,
    },
    ToggleHidden,
    ClearSelection,
}

/// Handle to the render thread. Dropping it stops the thread.
pub struct Renderer {
    tx: Sender<Msg>,
}

impl Renderer {
    pub fn spawn(sink: impl Fn(RenderEvent) + Send + 'static) -> Self {
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("oris-viewport-render".into())
            .spawn(move || run(rx, sink))
            .expect("spawn render thread");
        Self { tx }
    }

    pub fn set_doc(&self, doc_id: u64, svg: Option<Arc<String>>, img_w: u32, img_h: u32) {
        let _ = self.tx.send(Msg::SetDoc {
            doc_id,
            svg,
            img_w,
            img_h,
        });
    }

    pub fn render(&self, cam: Camera) {
        let _ = self.tx.send(Msg::Render(cam));
    }

    /// Select the topmost shape under a point given in SVG-pane logical coordinates.
    pub fn pick(&self, x: f32, y: f32) {
        let _ = self.tx.send(Msg::Pick { x, y });
    }

    pub fn toggle_hidden(&self) {
        let _ = self.tx.send(Msg::ToggleHidden);
    }

    pub fn clear_selection(&self) {
        let _ = self.tx.send(Msg::ClearSelection);
    }
}

fn run(rx: Receiver<Msg>, sink: impl Fn(RenderEvent)) {
    let mut worker = Worker::default();
    while let Ok(first) = rx.recv() {
        let mut batch = vec![first];
        while let Ok(more) = rx.try_recv() {
            batch.push(more);
        }

        let mut needs_render = false;
        for msg in batch {
            match msg {
                Msg::SetDoc {
                    doc_id,
                    svg,
                    img_w,
                    img_h,
                } => {
                    worker.doc_id = doc_id;
                    worker.doc = svg.and_then(|svg| Doc::new(&svg, img_w, img_h));
                    if worker.doc.is_some() {
                        needs_render = true;
                    } else {
                        sink(RenderEvent::Cleared { doc_id });
                    }
                }
                Msg::Render(cam) => {
                    worker.cam = Some(cam);
                    needs_render = true;
                }
                Msg::Pick { x, y } => {
                    sink(RenderEvent::Picked(worker.pick(x, y)));
                    needs_render = true;
                }
                Msg::ToggleHidden => {
                    if let Some(hidden) = worker.toggle_hidden() {
                        sink(RenderEvent::HiddenChanged(hidden));
                        needs_render = true;
                    }
                }
                Msg::ClearSelection => {
                    worker.clear_selection();
                    needs_render = true;
                }
            }
        }

        if needs_render {
            if let Some(frame) = worker.render() {
                sink(RenderEvent::Frame(frame));
            }
        }
    }
}

#[derive(Default)]
struct Worker {
    doc_id: u64,
    doc: Option<Doc>,
    cam: Option<Camera>,
}

struct ShapeRef {
    key: String,
    tag: String,
    /// Byte offset in `Doc::keyed` just after `<tagname`, where attributes can be inserted.
    attr_at: usize,
}

#[derive(Default, Clone)]
struct Geometry {
    bbox: Option<Rect>,
    anchors: Vec<Point>,
    /// (anchor, control point) pairs.
    handles: Vec<(Point, Point)>,
}

struct Selection {
    index: usize,
    geom: Geometry,
}

struct Doc {
    /// SVG source with a unique `id` on every selectable shape.
    keyed: String,
    shapes: Vec<ShapeRef>,
    key_to_index: HashMap<String, usize>,
    tree: usvg::Tree,
    canvas_w: f32,
    canvas_h: f32,
    img_w: f32,
    img_h: f32,
    hidden: Option<usize>,
    selected: Option<Selection>,
}

fn parse_tree(svg: &str) -> Option<usvg::Tree> {
    usvg::Tree::from_str(svg, &usvg::Options::default()).ok()
}

impl Doc {
    fn new(svg: &str, img_w: u32, img_h: u32) -> Option<Self> {
        let (keyed, shapes, tree) = match inject_shape_keys(svg) {
            Some((keyed, shapes)) => match parse_tree(&keyed) {
                Some(tree) => (keyed, shapes, tree),
                None => (svg.to_string(), Vec::new(), parse_tree(svg)?),
            },
            None => (svg.to_string(), Vec::new(), parse_tree(svg)?),
        };
        let size = tree.size();
        let key_to_index = shapes
            .iter()
            .enumerate()
            .map(|(i, s)| (s.key.clone(), i))
            .collect();
        Some(Self {
            keyed,
            shapes,
            key_to_index,
            canvas_w: size.width().max(1e-3),
            canvas_h: size.height().max(1e-3),
            img_w: img_w.max(1) as f32,
            img_h: img_h.max(1) as f32,
            tree,
            hidden: None,
            selected: None,
        })
    }

    /// Canvas (SVG user units) → physical pixels of the render target.
    fn canvas_to_target(&self, cam: &Camera) -> Transform {
        let kx = cam.zoom * cam.scale * self.img_w / self.canvas_w;
        let ky = cam.zoom * cam.scale * self.img_h / self.canvas_h;
        Transform::from_row(
            kx,
            0.0,
            0.0,
            ky,
            cam.pan_x * cam.scale,
            cam.pan_y * cam.scale,
        )
    }

    fn set_hidden(&mut self, hidden: Option<usize>) {
        if self.hidden == hidden {
            return;
        }
        let source = match hidden.and_then(|i| self.shapes.get(i)) {
            Some(shape) => {
                let mut s = String::with_capacity(self.keyed.len() + 18);
                s.push_str(&self.keyed[..shape.attr_at]);
                s.push_str(" display=\"none\"");
                s.push_str(&self.keyed[shape.attr_at..]);
                s
            }
            None => self.keyed.clone(),
        };
        if let Some(tree) = parse_tree(&source) {
            self.tree = tree;
            self.hidden = hidden;
        }
    }
}

impl Worker {
    fn render(&self) -> Option<Frame> {
        let doc = self.doc.as_ref()?;
        let cam = self.cam?;
        let w = ((cam.pane_w * cam.scale).round() as u32).clamp(1, MAX_TARGET_SIDE);
        let h = ((cam.pane_h * cam.scale).round() as u32).clamp(1, MAX_TARGET_SIDE);
        if cam.pane_w < 1.0 || cam.pane_h < 1.0 || cam.zoom <= 0.0 {
            return None;
        }
        let mut pixmap = Pixmap::new(w, h)?;
        let ts = doc.canvas_to_target(&cam);
        resvg::render(&doc.tree, ts, &mut pixmap.as_mut());
        if let Some(sel) = &doc.selected {
            draw_overlay(&mut pixmap, &sel.geom, ts, cam.scale);
        }

        let mut buffer = SharedPixelBuffer::<Rgba8Pixel>::new(w, h);
        buffer.make_mut_bytes().copy_from_slice(pixmap.data());
        Some(Frame {
            doc_id: self.doc_id,
            cam,
            buffer,
        })
    }

    fn pick(&mut self, x: f32, y: f32) -> Option<PickInfo> {
        let cam = self.cam?;
        let doc = self.doc.as_mut()?;
        if doc.shapes.is_empty() {
            return None;
        }
        // Pane logical px → SVG canvas units.
        let cx = (x - cam.pan_x) / cam.zoom * doc.canvas_w / doc.img_w;
        let cy = (y - cam.pan_y) / cam.zoom * doc.canvas_h / doc.img_h;
        // Logical screen px per canvas unit (for a ~3px click tolerance).
        let s = cam.zoom * doc.img_w / doc.canvas_w;

        let mut paths = Vec::new();
        collect_paths(doc.tree.root(), &mut paths);

        let hit = |exact: bool| {
            paths.iter().rev().find_map(|p| {
                let index = *doc.key_to_index.get(p.id())?;
                path_hits(p, cx, cy, s, exact).then_some((index, *p))
            })
        };
        let Some((index, path)) = hit(true).or_else(|| hit(false)) else {
            // Clicking empty canvas deselects (and restores a hidden shape).
            doc.selected = None;
            doc.set_hidden(None);
            return None;
        };

        let info = describe(path, &doc.shapes[index].tag, doc.img_w / doc.canvas_w);
        let geom = geometry(path);
        if doc.hidden.is_some_and(|h| h != index) {
            doc.set_hidden(None);
        }
        doc.selected = Some(Selection { index, geom });
        Some(PickInfo {
            hidden: doc.hidden == Some(index),
            ..info
        })
    }

    fn toggle_hidden(&mut self) -> Option<bool> {
        let doc = self.doc.as_mut()?;
        let index = doc.selected.as_ref()?.index;
        let target = if doc.hidden == Some(index) {
            None
        } else {
            Some(index)
        };
        doc.set_hidden(target);
        Some(doc.hidden == Some(index))
    }

    fn clear_selection(&mut self) {
        if let Some(doc) = self.doc.as_mut() {
            doc.selected = None;
            doc.set_hidden(None);
        }
    }
}

fn collect_paths<'a>(group: &'a usvg::Group, out: &mut Vec<&'a usvg::Path>) {
    for node in group.children() {
        match node {
            usvg::Node::Group(g) => collect_paths(g, out),
            usvg::Node::Path(p) => out.push(p),
            _ => {}
        }
    }
}

/// Precise hit-test: rasterize the single path into a tiny pixmap centred on the point.
fn path_hits(p: &usvg::Path, cx: f32, cy: f32, s: f32, exact: bool) -> bool {
    if !p.is_visible() || p.id().is_empty() {
        return false;
    }
    let tol = 4.0 / s.max(1e-6);
    let bb = p.abs_stroke_bounding_box();
    if cx < bb.left() - tol
        || cx > bb.right() + tol
        || cy < bb.top() - tol
        || cy > bb.bottom() + tol
    {
        return false;
    }
    const SIDE: u32 = 9;
    let Some(mut pm) = Pixmap::new(SIDE, SIDE) else {
        return false;
    };
    let half = SIDE as f32 / 2.0;
    let ts = Transform::from_row(s, 0.0, 0.0, s, half - cx * s, half - cy * s)
        .pre_concat(p.abs_transform());
    let mut paint = Paint::default();
    paint.set_color_rgba8(0, 0, 0, 255);
    paint.anti_alias = false;
    if let Some(fill) = p.fill() {
        let rule = match fill.rule() {
            usvg::FillRule::EvenOdd => FillRule::EvenOdd,
            usvg::FillRule::NonZero => FillRule::Winding,
        };
        pm.fill_path(p.data(), &paint, rule, ts, None);
    }
    if let Some(stroke) = p.stroke() {
        let st = Stroke {
            width: stroke.width().get().max(1.0 / s.max(1e-6)),
            ..Stroke::default()
        };
        pm.stroke_path(p.data(), &paint, &st, ts, None);
    }
    if exact {
        let c = SIDE / 2;
        pm.pixel(c, c).is_some_and(|px| px.alpha() > 0)
    } else {
        pm.pixels().iter().any(|px| px.alpha() > 0)
    }
}

fn describe(p: &usvg::Path, tag: &str, canvas_to_img: f32) -> PickInfo {
    let paint_rgba = |paint: &usvg::Paint, opacity: f32| match paint {
        usvg::Paint::Color(c) => Some([c.red, c.green, c.blue, (opacity * 255.0).round() as u8]),
        _ => None,
    };
    let fill = p
        .fill()
        .map(|f| (paint_rgba(f.paint(), f.opacity().get()), "gradient"));
    let stroke = p
        .stroke()
        .map(|s| (paint_rgba(s.paint(), s.opacity().get()), "gradient"));
    let (rgba, color_text) = match fill.or(stroke) {
        Some((Some(rgba), _)) => {
            let text = if rgba[3] < 255 {
                format!(
                    "#{:02x}{:02x}{:02x}{:02x}",
                    rgba[0], rgba[1], rgba[2], rgba[3]
                )
            } else {
                format!("#{:02x}{:02x}{:02x}", rgba[0], rgba[1], rgba[2])
            };
            (rgba, text)
        }
        Some((None, kind)) => ([0, 0, 0, 0], kind.to_string()),
        None => ([0, 0, 0, 0], "none".to_string()),
    };

    let detail = if tag == "path" {
        let anchors = geometry(p).anchors.len();
        format!("{anchors} anchors")
    } else {
        let bb = p.abs_bounding_box();
        format!(
            "{}×{}",
            (bb.width() * canvas_to_img).round(),
            (bb.height() * canvas_to_img).round()
        )
    };
    PickInfo {
        tag: tag.to_string(),
        rgba,
        color_text,
        detail,
        hidden: false,
    }
}

fn geometry(p: &usvg::Path) -> Geometry {
    let ts = p.abs_transform();
    let map = |pt: Point| {
        let mut q = pt;
        ts.map_point(&mut q);
        q
    };
    let mut g = Geometry {
        bbox: Some(p.abs_bounding_box()),
        ..Geometry::default()
    };
    let mut cur = Point::zero();
    let mut start = Point::zero();
    for seg in p.data().segments() {
        match seg {
            PathSegment::MoveTo(pt) => {
                cur = map(pt);
                start = cur;
                g.anchors.push(cur);
            }
            PathSegment::LineTo(pt) => {
                cur = map(pt);
                g.anchors.push(cur);
            }
            PathSegment::QuadTo(c, pt) => {
                let c = map(c);
                let end = map(pt);
                g.handles.push((cur, c));
                g.handles.push((end, c));
                g.anchors.push(end);
                cur = end;
            }
            PathSegment::CubicTo(c1, c2, pt) => {
                let (c1, c2, end) = (map(c1), map(c2), map(pt));
                g.handles.push((cur, c1));
                g.handles.push((end, c2));
                g.anchors.push(end);
                cur = end;
            }
            PathSegment::Close => {
                // The closing segment usually lands back on the start anchor.
                if g.anchors
                    .last()
                    .is_some_and(|a| (a.x - start.x).abs() < 1e-3 && (a.y - start.y).abs() < 1e-3)
                    && g.anchors.len() > 1
                {
                    g.anchors.pop();
                }
                cur = start;
            }
        }
    }
    g
}

fn solid(r: u8, g: u8, b: u8, a: u8) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color_rgba8(r, g, b, a);
    paint.anti_alias = true;
    paint
}

fn draw_overlay(pixmap: &mut Pixmap, geom: &Geometry, ts: Transform, scale: f32) {
    let map = |pt: Point| {
        let mut q = pt;
        ts.map_point(&mut q);
        q
    };
    let id = Transform::identity();
    let sky = solid(0x38, 0xbd, 0xf8, 255);
    let amber = solid(0xf5, 0x9e, 0x0b, 255);
    let white = solid(255, 255, 255, 255);
    let ink = solid(0x0f, 0x17, 0x2a, 255);

    if let Some(bb) = geom.bbox {
        let a = map(Point::from_xy(bb.left(), bb.top()));
        let b = map(Point::from_xy(bb.right(), bb.bottom()));
        if let Some(rect) = Rect::from_ltrb(a.x.min(b.x), a.y.min(b.y), a.x.max(b.x), a.y.max(b.y))
        {
            let path = PathBuilder::from_rect(rect);
            let stroke = Stroke {
                width: 1.5 * scale,
                dash: StrokeDash::new(vec![5.0 * scale, 3.0 * scale], 0.0),
                ..Stroke::default()
            };
            pixmap.stroke_path(&path, &sky, &stroke, id, None);
        }
    }

    let thin = Stroke {
        width: 1.1 * scale,
        ..Stroke::default()
    };
    for (anchor, ctrl) in geom.handles.iter().take(OVERLAY_CAP) {
        let (a, c) = (map(*anchor), map(*ctrl));
        let mut pb = PathBuilder::new();
        pb.move_to(a.x, a.y);
        pb.line_to(c.x, c.y);
        if let Some(line) = pb.finish() {
            pixmap.stroke_path(&line, &amber, &thin, id, None);
        }
        if let Some(dot) = PathBuilder::from_circle(c.x, c.y, 2.6 * scale) {
            pixmap.fill_path(&dot, &white, FillRule::Winding, id, None);
            let ring = Stroke {
                width: 1.2 * scale,
                ..Stroke::default()
            };
            pixmap.stroke_path(&dot, &amber, &ring, id, None);
        }
    }

    let r = 2.8 * scale;
    let edge = Stroke {
        width: 0.9 * scale,
        ..Stroke::default()
    };
    for anchor in geom.anchors.iter().take(OVERLAY_CAP) {
        let a = map(*anchor);
        if let Some(rect) = Rect::from_xywh(a.x - r, a.y - r, r * 2.0, r * 2.0) {
            let sq = PathBuilder::from_rect(rect);
            pixmap.fill_path(&sq, &sky, FillRule::Winding, id, None);
            pixmap.stroke_path(&sq, &ink, &edge, id, None);
        }
    }
}

/// Give every selectable shape a stable `id` (keeping existing ids) so render-tree
/// paths can be mapped back to source elements for picking and hiding.
fn inject_shape_keys(svg: &str) -> Option<(String, Vec<ShapeRef>)> {
    let opts = roxmltree::ParsingOptions {
        allow_dtd: true,
        ..roxmltree::ParsingOptions::default()
    };
    let doc = roxmltree::Document::parse_with_options(svg, opts).ok()?;
    let mut out = String::with_capacity(svg.len() + svg.len() / 8);
    let mut shapes = Vec::new();
    let mut copied = 0usize;
    let mut delta = 0usize;

    for node in doc.descendants().filter(|n| n.is_element()) {
        let tag = node.tag_name().name();
        if !SHAPE_TAGS.contains(&tag) {
            continue;
        }
        let start = node.range().start;
        if svg.as_bytes().get(start) != Some(&b'<') {
            continue;
        }
        let name_len = svg[start + 1..]
            .find(|c: char| c.is_whitespace() || c == '/' || c == '>')
            .unwrap_or(0);
        let name_end = start + 1 + name_len;
        if name_end < copied {
            continue;
        }
        let attr_at = name_end + delta;
        let key = match node.attribute("id") {
            Some(existing) if !existing.is_empty() => existing.to_string(),
            _ => {
                let key = format!("oris-shape-{}", shapes.len());
                out.push_str(&svg[copied..name_end]);
                let attr = format!(" id=\"{key}\"");
                out.push_str(&attr);
                copied = name_end;
                delta += attr.len();
                key
            }
        };
        shapes.push(ShapeRef {
            key,
            tag: tag.to_string(),
            attr_at,
        });
    }
    out.push_str(&svg[copied..]);
    Some((out, shapes))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100"><rect width="100" height="100" fill="#ffffff"/><circle id="dot" cx="50" cy="50" r="20" fill="#ff0000"/><path d="M10 80 C20 70 30 70 40 80 Z" fill="#0000ff"/></svg>"##;

    fn cam() -> Camera {
        Camera {
            zoom: 2.0,
            pan_x: 0.0,
            pan_y: 0.0,
            pane_w: 200.0,
            pane_h: 200.0,
            scale: 1.0,
        }
    }

    #[test]
    fn keys_are_injected_and_existing_ids_kept() {
        let (keyed, shapes) = inject_shape_keys(SVG).unwrap();
        assert_eq!(shapes.len(), 3);
        assert_eq!(shapes[0].key, "oris-shape-0");
        assert_eq!(shapes[1].key, "dot");
        assert_eq!(shapes[2].tag, "path");
        assert!(keyed.contains(r#"<rect id="oris-shape-0""#));
        for s in &shapes {
            assert!(keyed[s.attr_at - s.tag.len() - 1..].starts_with(&format!("<{}", s.tag)));
        }
        assert!(parse_tree(&keyed).is_some());
    }

    #[test]
    fn renders_at_camera_resolution() {
        let w = Worker {
            doc: Doc::new(SVG, 100, 100),
            cam: Some(cam()),
            ..Worker::default()
        };
        let frame = w.render().unwrap();
        assert_eq!((frame.buffer.width(), frame.buffer.height()), (200, 200));
        // centre of the red circle at zoom 2
        let px = frame.buffer.as_slice()[100 * 200 + 100];
        assert!(px.r > 200 && px.g < 40 && px.b < 40, "{px:?}");
    }

    #[test]
    fn pick_hide_and_clear() {
        let mut w = Worker {
            doc: Doc::new(SVG, 100, 100),
            cam: Some(cam()),
            ..Worker::default()
        };

        let info = w.pick(100.0, 100.0).expect("circle under cursor");
        assert_eq!(info.tag, "circle");
        assert_eq!(info.color_text, "#ff0000");
        assert!(!info.hidden);

        assert_eq!(w.toggle_hidden(), Some(true));
        let frame = w.render().unwrap();
        let px = frame.buffer.as_slice()[100 * 200 + 100];
        assert!(
            px.r > 200 && px.g > 200 && px.b > 200,
            "hidden circle reveals white bg: {px:?}"
        );

        // Clicking the background rect selects it and restores the circle.
        let info = w.pick(4.0, 4.0).unwrap();
        assert_eq!(info.tag, "rect");
        assert_eq!(info.detail, "100×100");
        assert_eq!(w.doc.as_ref().unwrap().hidden, None);

        let info = w.pick(50.0, 155.0).unwrap();
        assert_eq!(info.tag, "path");
        assert_eq!(info.detail, "2 anchors");

        w.clear_selection();
        assert!(w.doc.as_ref().unwrap().selected.is_none());
    }
}
