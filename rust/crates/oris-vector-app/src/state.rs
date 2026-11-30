use crate::samples::build_default_samples;
use image::imageops::FilterType;
use oris_vector_core::{collect_supported_images, OrisEngine, OrisOptions, VectorizeResult};
use rayon::prelude::*;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ItemStatus {
    Pending,
    Tracing,
    Done,
    Error(String),
}

#[derive(Clone, Debug)]
pub struct TraceMeta {
    pub route: String,
    pub restored: bool,
    pub upscaled: bool,
    pub self_ssim: Option<f64>,
    pub elapsed_ms: u64,
    pub svg_bytes: usize,
    pub element_count: usize,
    pub node_count: usize,
    pub whole_shapes_fitted: usize,
}

#[derive(Clone, Debug)]
pub struct QueueItem {
    pub id: u64,
    pub name: String,
    pub bytes: Arc<Vec<u8>>,
    pub thumb: Arc<image::RgbaImage>,
    pub width: u32,
    pub height: u32,
    pub is_sample: bool,
    pub svg: Option<Arc<String>>,
    pub meta: Option<TraceMeta>,
    pub status: ItemStatus,
}

#[derive(Clone, Debug)]
pub struct ItemSummary {
    pub id: u64,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub status: ItemStatus,
    pub meta: Option<TraceMeta>,
    pub has_svg: bool,
}

#[derive(Clone, Debug)]
pub struct BulkState {
    pub running: bool,
    pub done: usize,
    pub total: usize,
    pub last_export_dir: Option<String>,
}

#[derive(Clone, Debug)]
pub struct StatusResponse {
    pub items: Vec<ItemSummary>,
    pub bulk: BulkState,
}

#[derive(Clone, Debug)]
pub struct TraceResponse {
    pub svg: Arc<String>,
}

pub struct AppState {
    pub engine: Arc<OrisEngine>,
    items: Mutex<Vec<QueueItem>>,
    next_id: AtomicU64,
    bulk_running: AtomicBool,
    bulk_cancel: AtomicBool,
    bulk_done: AtomicUsize,
    bulk_total: AtomicUsize,
    bulk_last_export_dir: Mutex<Option<String>>,
}

impl AppState {
    pub fn new(engine: Arc<OrisEngine>, load_samples: bool) -> Arc<Self> {
        let state = Arc::new(Self {
            engine,
            items: Mutex::new(Vec::new()),
            next_id: AtomicU64::new(1),
            bulk_running: AtomicBool::new(false),
            bulk_cancel: AtomicBool::new(false),
            bulk_done: AtomicUsize::new(0),
            bulk_total: AtomicUsize::new(0),
            bulk_last_export_dir: Mutex::new(None),
        });
        if load_samples {
            state.load_default_samples();
        }
        state
    }

    pub fn load_default_samples(&self) {
        for sample in build_default_samples() {
            let _ = self.add_bytes_internal(sample.name.to_string(), sample.bytes, true);
        }
    }

    pub fn add_bytes(&self, name: String, bytes: Vec<u8>) -> Result<ItemSummary, String> {
        self.add_bytes_internal(name, bytes, false)
    }

    fn add_bytes_internal(
        &self,
        name: String,
        bytes: Vec<u8>,
        is_sample: bool,
    ) -> Result<ItemSummary, String> {
        let decoded = image::load_from_memory(&bytes)
            .map_err(|e| format!("Could not decode '{name}': {e}"))?;
        let (width, height) = (decoded.width(), decoded.height());
        let thumb = Arc::new(make_thumbnail(&decoded, THUMB_SIDE));
        drop(decoded);

        let mut guard = self.items.lock().unwrap();
        if !is_sample && !guard.is_empty() && guard.iter().all(|it| it.is_sample) {
            guard.clear();
        }

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let item = QueueItem {
            id,
            name,
            bytes: Arc::new(bytes),
            thumb,
            width,
            height,
            is_sample,
            svg: None,
            meta: None,
            status: ItemStatus::Pending,
        };
        let summary = item.summary();
        guard.push(item);
        Ok(summary)
    }

    pub fn add_paths(&self, paths: &[PathBuf]) -> Vec<ItemSummary> {
        let expanded = collect_supported_images(paths);
        let mut added = Vec::new();
        for path in expanded {
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("image.png")
                .to_string();
            if let Ok(sum) = self.add_bytes(name, bytes) {
                added.push(sum);
            }
        }
        added
    }

    pub fn status(&self) -> StatusResponse {
        let items = {
            let guard = self.items.lock().unwrap();
            guard.iter().map(QueueItem::summary).collect()
        };
        StatusResponse {
            items,
            bulk: BulkState {
                running: self.bulk_running.load(Ordering::Relaxed),
                done: self.bulk_done.load(Ordering::Relaxed),
                total: self.bulk_total.load(Ordering::Relaxed),
                last_export_dir: self.bulk_last_export_dir.lock().unwrap().clone(),
            },
        }
    }

    pub fn get_image_bytes(&self, id: u64) -> Option<Arc<Vec<u8>>> {
        let guard = self.items.lock().unwrap();
        guard
            .iter()
            .find(|it| it.id == id)
            .map(|it| Arc::clone(&it.bytes))
    }

    pub fn get_thumbnail(&self, id: u64) -> Option<Arc<image::RgbaImage>> {
        let guard = self.items.lock().unwrap();
        guard
            .iter()
            .find(|it| it.id == id)
            .map(|it| Arc::clone(&it.thumb))
    }

    pub fn summary(&self, id: u64) -> Option<ItemSummary> {
        let guard = self.items.lock().unwrap();
        guard.iter().find(|it| it.id == id).map(QueueItem::summary)
    }

    pub fn get_svg(&self, id: u64) -> Option<(String, Arc<String>)> {
        let guard = self.items.lock().unwrap();
        guard
            .iter()
            .find(|it| it.id == id)
            .and_then(|it| it.svg.clone().map(|svg| (it.name.clone(), svg)))
    }

    pub fn default_svg_filename(&self, id: u64) -> String {
        let guard = self.items.lock().unwrap();
        let stem = guard
            .iter()
            .find(|it| it.id == id)
            .and_then(|it| Path::new(&it.name).file_stem().and_then(|s| s.to_str()))
            .unwrap_or("vectorized");
        format!("{stem}.svg")
    }

    pub fn remove_item(&self, id: u64) -> bool {
        let mut guard = self.items.lock().unwrap();
        let before = guard.len();
        guard.retain(|it| it.id != id);
        guard.len() != before
    }

    pub fn clear_queue(&self, restore_samples: bool) {
        self.bulk_cancel.store(true, Ordering::Relaxed);
        {
            let mut guard = self.items.lock().unwrap();
            guard.clear();
        }
        *self.bulk_last_export_dir.lock().unwrap() = None;
        self.bulk_done.store(0, Ordering::Relaxed);
        self.bulk_total.store(0, Ordering::Relaxed);
        if restore_samples {
            self.load_default_samples();
        }
    }

    pub fn mark_tracing(&self, id: u64) {
        let mut guard = self.items.lock().unwrap();
        if let Some(item) = guard.iter_mut().find(|it| it.id == id) {
            item.status = ItemStatus::Tracing;
        }
    }

    pub fn trace_item_single(&self, id: u64, opts: &OrisOptions) -> Result<TraceResponse, String> {
        let (bytes, ext) = {
            let mut guard = self.items.lock().unwrap();
            let Some(item) = guard.iter_mut().find(|it| it.id == id) else {
                return Err(format!("Item {id} not found"));
            };
            item.status = ItemStatus::Tracing;
            let ext = Path::new(&item.name)
                .extension()
                .and_then(|s| s.to_str())
                .map(str::to_string);
            (Arc::clone(&item.bytes), ext)
        };

        let result = self.engine.vectorize_bytes(&bytes, ext.as_deref(), opts);

        match result {
            Ok(vr) => {
                let meta = meta_from_result(&vr);
                let svg = Arc::new(vr.svg);
                let mut guard = self.items.lock().unwrap();
                if let Some(item) = guard.iter_mut().find(|it| it.id == id) {
                    item.svg = Some(Arc::clone(&svg));
                    item.meta = Some(meta);
                    item.status = ItemStatus::Done;
                }
                Ok(TraceResponse { svg })
            }
            Err(e) => {
                let msg = e.to_string();
                let mut guard = self.items.lock().unwrap();
                if let Some(item) = guard.iter_mut().find(|it| it.id == id) {
                    item.status = ItemStatus::Error(msg.clone());
                }
                Err(msg)
            }
        }
    }

    pub fn start_bulk(
        self: &Arc<Self>,
        opts: OrisOptions,
        export_dir: Option<PathBuf>,
    ) -> Result<usize, String> {
        if self.bulk_running.swap(true, Ordering::SeqCst) {
            return Err("Bulk job is already running".into());
        }

        let work: Vec<(u64, String, Arc<Vec<u8>>)> = {
            let mut guard = self.items.lock().unwrap();
            for item in guard.iter_mut() {
                item.status = ItemStatus::Pending;
            }
            guard
                .iter()
                .map(|it| (it.id, it.name.clone(), Arc::clone(&it.bytes)))
                .collect()
        };

        let total = work.len();
        if total == 0 {
            self.bulk_running.store(false, Ordering::SeqCst);
            return Err("Queue is empty".into());
        }

        self.bulk_cancel.store(false, Ordering::SeqCst);
        self.bulk_done.store(0, Ordering::SeqCst);
        self.bulk_total.store(total, Ordering::SeqCst);
        *self.bulk_last_export_dir.lock().unwrap() = export_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());

        let state = Arc::clone(self);
        std::thread::spawn(move || {
            let out_names = allocate_unique_svg_names(&work);
            if opts.restore {
                let _ = state.engine.restorer();
            }

            work.par_iter().zip(out_names.par_iter()).for_each(
                |((id, name, bytes), out_filename)| {
                    if state.bulk_cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    {
                        let mut guard = state.items.lock().unwrap();
                        if let Some(item) = guard.iter_mut().find(|it| it.id == *id) {
                            item.status = ItemStatus::Tracing;
                        }
                    }

                    let ext = Path::new(name).extension().and_then(|s| s.to_str());
                    let res = state.engine.vectorize_bytes(bytes, ext, &opts);

                    let write_res: Result<(Arc<String>, TraceMeta), String> = match res {
                        Ok(vr) => {
                            let meta = meta_from_result(&vr);
                            if let Some(ref dir) = export_dir {
                                if let Err(e) = std::fs::create_dir_all(dir)
                                    .and_then(|_| std::fs::write(dir.join(out_filename), &vr.svg))
                                {
                                    Err(format!("Failed writing {out_filename}: {e}"))
                                } else {
                                    Ok((Arc::new(vr.svg), meta))
                                }
                            } else {
                                Ok((Arc::new(vr.svg), meta))
                            }
                        }
                        Err(e) => Err(e.to_string()),
                    };

                    {
                        let mut guard = state.items.lock().unwrap();
                        if let Some(item) = guard.iter_mut().find(|it| it.id == *id) {
                            match write_res {
                                Ok((svg, meta)) => {
                                    item.svg = Some(svg);
                                    item.meta = Some(meta);
                                    item.status = ItemStatus::Done;
                                }
                                Err(msg) => {
                                    item.status = ItemStatus::Error(msg);
                                }
                            }
                        }
                    }
                    state.bulk_done.fetch_add(1, Ordering::Relaxed);
                },
            );

            state.bulk_running.store(false, Ordering::SeqCst);
        });

        Ok(total)
    }

    pub fn cancel_bulk(&self) {
        self.bulk_cancel.store(true, Ordering::SeqCst);
    }

    pub fn export_all_traced(&self, out_dir: &Path) -> Result<usize, String> {
        std::fs::create_dir_all(out_dir).map_err(|e| format!("Failed creating folder: {e}"))?;
        let guard = self.items.lock().unwrap();
        let exportable: Vec<(u64, String, Arc<String>)> = guard
            .iter()
            .filter_map(|it| {
                it.svg
                    .as_ref()
                    .map(|svg| (it.id, it.name.clone(), Arc::clone(svg)))
            })
            .collect();
        drop(guard);

        let names = allocate_unique_svg_names(&exportable);
        let mut count = 0usize;
        for ((_, _, svg), filename) in exportable.iter().zip(names.iter()) {
            std::fs::write(out_dir.join(filename), svg.as_bytes())
                .map_err(|e| format!("Failed writing {filename}: {e}"))?;
            count += 1;
        }
        *self.bulk_last_export_dir.lock().unwrap() = Some(out_dir.to_string_lossy().into_owned());
        Ok(count)
    }
}

impl QueueItem {
    pub fn summary(&self) -> ItemSummary {
        ItemSummary {
            id: self.id,
            name: self.name.clone(),
            width: self.width,
            height: self.height,
            status: self.status.clone(),
            meta: self.meta.clone(),
            has_svg: self.svg.is_some(),
        }
    }
}

fn meta_from_result(vr: &VectorizeResult) -> TraceMeta {
    let (element_count, node_count) = count_svg_stats(&vr.svg);
    TraceMeta {
        route: vr.route.clone(),
        restored: vr.restored,
        upscaled: vr.upscaled,
        self_ssim: vr.self_ssim,
        elapsed_ms: vr.elapsed_ms,
        svg_bytes: vr.svg.len(),
        element_count,
        node_count,
        whole_shapes_fitted: vr.whole_shapes.rounded_rects
            + vr.whole_shapes.rects
            + vr.whole_shapes.ellipses
            + vr.whole_shapes.stroked_rects
            + vr.whole_shapes.rings
            + vr.whole_shapes.polygons
            + vr.whole_shapes.stars,
    }
}

/// Count drawable SVG shape elements and path commands/segments for live UI telemetry.
pub fn count_svg_stats(svg: &str) -> (usize, usize) {
    let mut elements = 0usize;
    let mut nodes = 0usize;
    let bytes = svg.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let rest = &svg[i + 1..];
            let is_shape = ["path", "circle", "ellipse", "rect", "polygon", "polyline"]
                .iter()
                .any(|tag| {
                    rest.starts_with(tag)
                        && rest
                            .as_bytes()
                            .get(tag.len())
                            .is_some_and(|b| b.is_ascii_whitespace() || *b == b'/' || *b == b'>')
                });
            if is_shape {
                elements += 1;
                if let Some(end) = rest.find('>') {
                    let tag_body = &rest[..end];
                    if rest.starts_with("path") {
                        if let Some(d) = extract_attr(tag_body, "d") {
                            nodes += d
                                .bytes()
                                .filter(|b| {
                                    matches!(
                                        b,
                                        b'M' | b'm'
                                            | b'L'
                                            | b'l'
                                            | b'H'
                                            | b'h'
                                            | b'V'
                                            | b'v'
                                            | b'C'
                                            | b'c'
                                            | b'S'
                                            | b's'
                                            | b'Q'
                                            | b'q'
                                            | b'T'
                                            | b't'
                                            | b'A'
                                            | b'a'
                                    )
                                })
                                .count();
                        }
                    } else if rest.starts_with("circle")
                        || rest.starts_with("ellipse")
                        || rest.starts_with("rect")
                    {
                        nodes += 4;
                    }
                    i += end + 2;
                    continue;
                }
            }
        }
        i += 1;
    }
    (elements, nodes)
}

fn extract_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let pattern_dq = format!("{attr}=\"");
    if let Some(pos) = tag.find(&pattern_dq) {
        let start = pos + pattern_dq.len();
        if let Some(end) = tag[start..].find('"') {
            return Some(&tag[start..start + end]);
        }
    }
    let pattern_sq = format!("{attr}='");
    if let Some(pos) = tag.find(&pattern_sq) {
        let start = pos + pattern_sq.len();
        if let Some(end) = tag[start..].find('\'') {
            return Some(&tag[start..start + end]);
        }
    }
    None
}

fn allocate_unique_svg_names<T>(items: &[(u64, String, T)]) -> Vec<String> {
    let mut used = HashSet::new();
    items
        .iter()
        .map(|(_, name, _)| unique_stem_svg(name, &mut used))
        .collect()
}

fn unique_stem_svg(name: &str, used: &mut HashSet<String>) -> String {
    let stem = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("vector");
    let mut candidate = format!("{stem}.svg");
    let mut idx = 1usize;
    while !used.insert(candidate.to_ascii_lowercase()) {
        candidate = format!("{stem}_{idx}.svg");
        idx += 1;
    }
    candidate
}

const THUMB_SIDE: u32 = 220;

fn make_thumbnail(img: &image::DynamicImage, side: u32) -> image::RgbaImage {
    let (w, h) = (img.width().max(1), img.height().max(1));
    if w <= side && h <= side {
        return img.to_rgba8();
    }
    let scale = side as f64 / w.max(h) as f64;
    let tw = ((w as f64 * scale).round() as u32).max(1);
    let th = ((h as f64 * scale).round() as u32).max(1);
    img.resize_exact(tw, th, FilterType::Triangle).to_rgba8()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_decode_and_load_into_state() {
        let engine = Arc::new(OrisEngine::new(None, None));
        let state = AppState::new(engine, true);
        let st = state.status();
        assert_eq!(st.items.len(), 4);
        assert!(st
            .items
            .iter()
            .all(|it| it.width > 0 && it.height > 0 && !it.has_svg));
    }

    #[test]
    fn adding_user_file_replaces_default_samples() {
        let engine = Arc::new(OrisEngine::new(None, None));
        let state = AppState::new(engine, true);
        let sample = build_default_samples().into_iter().next().unwrap();
        let added = state
            .add_bytes("user_logo.png".into(), sample.bytes)
            .unwrap();
        assert_eq!(added.name, "user_logo.png");
        let st = state.status();
        assert_eq!(st.items.len(), 1);
        assert_eq!(st.items[0].name, "user_logo.png");
    }

    #[test]
    fn svg_stats_counts_shapes_and_nodes() {
        let svg = r##"<svg viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg"><rect width="100" height="100" fill="#cde8e4"/><circle cx="50" cy="50" r="20" fill="#000"/><path d="M10 10 C20 20 30 20 40 10 L40 40 Z" fill="#fff"/></svg>"##;
        let (elements, nodes) = count_svg_stats(svg);
        assert_eq!(elements, 3);
        assert_eq!(nodes, 4 + 4 + 3);
    }

    #[test]
    fn unique_stem_handles_collisions() {
        let items: Vec<(u64, String, ())> = vec![
            (1, "a/icon.png".into(), ()),
            (2, "b/icon.jpg".into(), ()),
            (3, "other.png".into(), ()),
        ];
        let names = allocate_unique_svg_names(&items);
        assert_eq!(names, vec!["icon.svg", "icon_1.svg", "other.svg"]);
    }
}
