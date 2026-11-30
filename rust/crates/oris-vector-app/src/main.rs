#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod worker;

use eframe::egui;
use oris_vector_core::metrics::rasterize_svg_rgba;
use oris_vector_core::{collect_supported_images, OrisEngine, OrisOptions, TraceMode, VectorizeResult};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use worker::{spawn_bulk_trace, spawn_single_trace, BulkEvent, SingleEvent};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tab {
    Single,
    Bulk,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewMode {
    SideBySide,
    SplitWipe,
    VectorOnly,
    OriginalOnly,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EditabilityChoice {
    Auto,
    ForceOn,
    ForceOff,
}

#[derive(Clone)]
enum QueueStatus {
    Pending,
    Done {
        route: String,
        elapsed_ms: u64,
        svg_bytes: usize,
        out_svg: PathBuf,
    },
    Error(String),
}

struct QueueItem {
    path: PathBuf,
    status: QueueStatus,
}

struct UiControls {
    monochrome: bool,
    mode: TraceMode,
    restore: bool,
    whiten_paper: bool,
    no_background: bool,
    whole_shapes: bool,
    hypotheses: bool,
    editability: EditabilityChoice,
    auto_colors: bool,
    colors: u32,
    auto_precision: bool,
    precision: f64,
    auto_min_area: bool,
    min_area: f64,
    auto_merge: bool,
    merge: f64,
}

impl Default for UiControls {
    fn default() -> Self {
        Self {
            monochrome: false,
            mode: TraceMode::Quality,
            restore: true,
            whiten_paper: false,
            no_background: false,
            whole_shapes: true,
            hypotheses: false,
            editability: EditabilityChoice::Auto,
            auto_colors: true,
            colors: 16,
            auto_precision: true,
            precision: 1.0,
            auto_min_area: true,
            min_area: 2.0,
            auto_merge: true,
            merge: 0.02,
        }
    }
}

impl UiControls {
    fn to_options(&self) -> OrisOptions {
        OrisOptions {
            colors: if self.auto_colors { None } else { Some(self.colors) },
            precision: if self.auto_precision { None } else { Some(self.precision) },
            min_area: if self.auto_min_area { None } else { Some(self.min_area) },
            merge: if self.auto_merge { None } else { Some(self.merge) },
            max_dim: 0,
            no_background: self.no_background,
            monochrome: self.monochrome,
            hypotheses: self.hypotheses,
            editability: match self.editability {
                EditabilityChoice::Auto => None,
                EditabilityChoice::ForceOn => Some(true),
                EditabilityChoice::ForceOff => Some(false),
            },
            harmonize: true,
            detect_strokes: true,
            whiten_paper: self.whiten_paper,
            restore: self.restore,
            whole_shapes: self.whole_shapes,
            keep_aspect: true,
            mode: self.mode,
        }
    }
}

struct OrisApp {
    engine: Arc<OrisEngine>,
    weights_path: Option<PathBuf>,
    ort_dylib_path: Option<PathBuf>,

    dark_mode: bool,
    tab: Tab,
    view_mode: ViewMode,
    split_pos: f32,
    zoom: f32,
    pan: egui::Vec2,

    controls: UiControls,
    auto_trace: bool,
    dirty_options: bool,

    // Single preview state
    current_input: Option<PathBuf>,
    orig_tex: Option<egui::TextureHandle>,
    orig_size: [usize; 2],
    svg_tex: Option<egui::TextureHandle>,
    last_result: Option<VectorizeResult>,
    single_error: Option<String>,
    single_running: bool,
    single_job_id: u64,
    single_tx: Sender<SingleEvent>,
    single_rx: Receiver<SingleEvent>,

    // Bulk queue state
    queue: Vec<QueueItem>,
    bulk_out_dir: Option<PathBuf>,
    bulk_running: bool,
    bulk_job_id: u64,
    bulk_done: usize,
    bulk_summary: Option<String>,
    bulk_cancel: Arc<AtomicBool>,
    bulk_tx: Sender<BulkEvent>,
    bulk_rx: Receiver<BulkEvent>,
}

impl OrisApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let weights_path = OrisEngine::discover_weights();
        let ort_dylib_path = std::env::var("ORT_DYLIB_PATH").ok().map(PathBuf::from);
        let engine = Arc::new(OrisEngine::new(weights_path.clone(), ort_dylib_path.clone()));
        let (single_tx, single_rx) = mpsc::channel();
        let (bulk_tx, bulk_rx) = mpsc::channel();

        Self {
            engine,
            weights_path,
            ort_dylib_path,
            dark_mode: true,
            tab: Tab::Single,
            view_mode: ViewMode::SideBySide,
            split_pos: 0.5,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            controls: UiControls::default(),
            auto_trace: true,
            dirty_options: false,
            current_input: None,
            orig_tex: None,
            orig_size: [0, 0],
            svg_tex: None,
            last_result: None,
            single_error: None,
            single_running: false,
            single_job_id: 0,
            single_tx,
            single_rx,
            queue: Vec::new(),
            bulk_out_dir: None,
            bulk_running: false,
            bulk_job_id: 0,
            bulk_done: 0,
            bulk_summary: None,
            bulk_cancel: Arc::new(AtomicBool::new(false)),
            bulk_tx,
            bulk_rx,
        }
    }

    fn rebuild_engine(&mut self) {
        self.engine = Arc::new(OrisEngine::new(
            self.weights_path.clone(),
            self.ort_dylib_path.clone(),
        ));
    }

    fn load_single_file(&mut self, ctx: &egui::Context, path: PathBuf, auto_start: bool) {
        self.current_input = Some(path.clone());
        self.last_result = None;
        self.svg_tex = None;
        self.single_error = None;
        self.pan = egui::Vec2::ZERO;
        self.zoom = 1.0;

        match image::open(&path) {
            Ok(img) => {
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                self.orig_size = [w as usize, h as usize];
                let ci = egui::ColorImage::from_rgba_unmultiplied(
                    [w as usize, h as usize],
                    rgba.as_raw(),
                );
                self.orig_tex = Some(ctx.load_texture("orig_preview", ci, egui::TextureOptions::LINEAR));
                if auto_start {
                    self.start_single_trace(ctx);
                }
            }
            Err(e) => {
                self.orig_tex = None;
                self.single_error = Some(format!("Failed to load image: {e}"));
            }
        }
    }

    fn start_single_trace(&mut self, ctx: &egui::Context) {
        let Some(path) = self.current_input.clone() else {
            return;
        };
        self.single_job_id += 1;
        self.single_running = true;
        self.single_error = None;
        self.dirty_options = false;
        spawn_single_trace(
            self.single_job_id,
            Arc::clone(&self.engine),
            path,
            self.controls.to_options(),
            self.single_tx.clone(),
            ctx.clone(),
        );
    }

    fn add_paths_to_queue(&mut self, paths: &[PathBuf]) {
        let imgs = collect_supported_images(paths);
        if imgs.is_empty() {
            return;
        }
        if self.bulk_out_dir.is_none() {
            if let Some(parent) = imgs[0].parent() {
                self.bulk_out_dir = Some(parent.join("oris_svg_out"));
            }
        }
        let mut existing: std::collections::HashSet<PathBuf> =
            self.queue.iter().map(|q| q.path.clone()).collect();
        for p in imgs {
            if existing.insert(p.clone()) {
                self.queue.push(QueueItem {
                    path: p,
                    status: QueueStatus::Pending,
                });
            }
        }
    }

    fn start_bulk_run(&mut self, ctx: &egui::Context) {
        if self.queue.is_empty() || self.bulk_running {
            return;
        }
        let out_dir = self.bulk_out_dir.clone().unwrap_or_else(|| {
            self.queue[0]
                .path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join("oris_svg_out")
        });
        self.bulk_out_dir = Some(out_dir.clone());
        for item in &mut self.queue {
            item.status = QueueStatus::Pending;
        }
        let files: Vec<PathBuf> = self.queue.iter().map(|q| q.path.clone()).collect();
        self.bulk_job_id += 1;
        self.bulk_running = true;
        self.bulk_done = 0;
        self.bulk_summary = None;
        self.bulk_cancel.store(false, Ordering::Relaxed);
        spawn_bulk_trace(
            self.bulk_job_id,
            Arc::clone(&self.engine),
            files,
            out_dir,
            self.controls.to_options(),
            Arc::clone(&self.bulk_cancel),
            self.bulk_tx.clone(),
            ctx.clone(),
        );
    }

    fn poll_workers(&mut self, ctx: &egui::Context) {
        while let Ok(evt) = self.single_rx.try_recv() {
            if evt.job_id != self.single_job_id {
                continue;
            }
            self.single_running = false;
            match evt.res {
                Ok(payload) => {
                    let ci = egui::ColorImage::from_rgba_unmultiplied(
                        payload.preview_size,
                        &payload.preview_rgba,
                    );
                    self.svg_tex =
                        Some(ctx.load_texture("svg_preview", ci, egui::TextureOptions::LINEAR));
                    self.last_result = Some(payload.vr);
                    self.single_error = None;
                }
                Err(err) => {
                    self.single_error = Some(err);
                }
            }
        }

        while let Ok(evt) = self.bulk_rx.try_recv() {
            match evt {
                BulkEvent::ItemDone {
                    job_id,
                    index,
                    route,
                    elapsed_ms,
                    svg_bytes,
                    out_svg,
                    error,
                } if job_id == self.bulk_job_id => {
                    self.bulk_done += 1;
                    if let Some(item) = self.queue.get_mut(index) {
                        item.status = match error {
                            None => QueueStatus::Done {
                                route: route.unwrap_or_default(),
                                elapsed_ms,
                                svg_bytes,
                                out_svg: out_svg.unwrap_or_default(),
                            },
                            Some(e) => QueueStatus::Error(e),
                        };
                    }
                }
                BulkEvent::Finished {
                    job_id,
                    ok,
                    failed,
                    cancelled,
                    total_sec,
                } if job_id == self.bulk_job_id => {
                    self.bulk_running = false;
                    let rate = ok as f64 / total_sec.max(1e-6);
                    self.bulk_summary = Some(if cancelled {
                        format!("Cancelled: {ok} completed, {failed} skipped/failed in {total_sec:.2}s")
                    } else {
                        format!("Completed: {ok} SVG(s) exported, {failed} failed in {total_sec:.2}s ({rate:.2} img/s)")
                    });
                }
                _ => {}
            }
        }
    }

    fn handle_drops(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if dropped.is_empty() {
            return;
        }
        let paths: Vec<PathBuf> = dropped.into_iter().filter_map(|d| d.path).collect();
        if paths.is_empty() {
            return;
        }
        if paths.len() == 1 && paths[0].is_file() {
            self.tab = Tab::Single;
            self.load_single_file(ctx, paths[0].clone(), true);
        } else {
            self.add_paths_to_queue(&paths);
            self.tab = Tab::Bulk;
        }
    }
}

fn draw_checkerboard(painter: &egui::Painter, rect: egui::Rect, dark: bool) {
    let c1 = if dark {
        egui::Color32::from_gray(42)
    } else {
        egui::Color32::from_gray(235)
    };
    let c2 = if dark {
        egui::Color32::from_gray(52)
    } else {
        egui::Color32::from_gray(250)
    };
    painter.rect_filled(rect, 4.0, c1);
    let cell = 14.0;
    let cols = (rect.width() / cell).ceil() as usize;
    let rows = (rect.height() / cell).ceil() as usize;
    // Cap draw calls on zoomed large rects
    if cols * rows <= 3500 {
        for r in 0..rows {
            for c in 0..cols {
                if (r + c) % 2 == 0 {
                    let x0 = rect.left() + c as f32 * cell;
                    let y0 = rect.top() + r as f32 * cell;
                    let cr = egui::Rect::from_min_max(
                        egui::pos2(x0, y0),
                        egui::pos2((x0 + cell).min(rect.right()), (y0 + cell).min(rect.bottom())),
                    );
                    painter.rect_filled(cr, 0.0, c2);
                }
            }
        }
    }
}

fn fit_rect(avail: egui::Rect, aspect: f32, zoom: f32, pan: egui::Vec2) -> egui::Rect {
    let aw = avail.width().max(16.0);
    let ah = avail.height().max(16.0);
    let (bw, bh) = if aw / ah > aspect {
        (ah * aspect * 0.94, ah * 0.94)
    } else {
        (aw * 0.94, aw / aspect * 0.94)
    };
    let size = egui::vec2(bw * zoom, bh * zoom);
    let center = avail.center() + pan;
    egui::Rect::from_center_size(center, size)
}

impl eframe::App for OrisApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.dark_mode {
            ctx.set_visuals(egui::Visuals::dark());
        } else {
            ctx.set_visuals(egui::Visuals::light());
        }

        self.poll_workers(ctx);
        self.handle_drops(ctx);

        // Top bar
        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.heading("Oris Vector");
                ui.separator();

                ui.selectable_value(&mut self.tab, Tab::Single, "Single Preview");
                ui.selectable_value(
                    &mut self.tab,
                    Tab::Bulk,
                    format!("Bulk Queue ({})", self.queue.len()),
                );
                ui.separator();

                if ui.button("Open Image...").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp", "gif"])
                        .pick_file()
                    {
                        self.tab = Tab::Single;
                        self.load_single_file(ctx, p, true);
                    }
                }
                if ui.button("Open Folder (Bulk)...").clicked() {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        self.add_paths_to_queue(&[dir]);
                        self.tab = Tab::Bulk;
                    }
                }
                if self.tab == Tab::Single {
                    let can_export = self.last_result.is_some();
                    if ui
                        .add_enabled(can_export, egui::Button::new("Export SVG..."))
                        .clicked()
                    {
                        if let Some(vr) = &self.last_result {
                            let default_name = self
                                .current_input
                                .as_ref()
                                .and_then(|p| p.file_stem())
                                .and_then(|s| s.to_str())
                                .map(|s| format!("{s}.svg"))
                                .unwrap_or_else(|| "output.svg".into());
                            if let Some(dst) = rfd::FileDialog::new()
                                .add_filter("SVG", &["svg"])
                                .set_file_name(default_name)
                                .save_file()
                            {
                                let _ = std::fs::write(dst, &vr.svg);
                            }
                        }
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .button(if self.dark_mode { "Light" } else { "Dark" })
                        .clicked()
                    {
                        self.dark_mode = !self.dark_mode;
                    }
                    ui.separator();
                    if let Some(wp) = &self.weights_path {
                        let name = wp.file_name().and_then(|s| s.to_str()).unwrap_or("onnx");
                        ui.colored_label(
                            egui::Color32::from_rgb(72, 199, 116),
                            format!("NAFNet ONNX: {name}"),
                        );
                    } else if ui
                        .colored_label(
                            egui::Color32::from_rgb(240, 173, 78),
                            "Select restorer_v2_1.onnx...",
                        )
                        .clicked()
                    {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter("ONNX", &["onnx"])
                            .pick_file()
                        {
                            self.weights_path = Some(p);
                            self.rebuild_engine();
                        }
                    }
                });
            });
            ui.add_space(4.0);
        });

        // Left parameter sidebar (shared between Single & Bulk)
        egui::SidePanel::left("controls_panel")
            .default_width(290.0)
            .min_width(260.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(6.0);
                    ui.strong("Vectorization Controls");
                    ui.add_space(6.0);

                    let mut changed = false;

                    ui.horizontal(|ui| {
                        ui.label("Color:");
                        changed |= ui
                            .selectable_value(&mut self.controls.monochrome, false, "Color")
                            .changed();
                        changed |= ui
                            .selectable_value(&mut self.controls.monochrome, true, "Monochrome")
                            .changed();
                    });

                    ui.horizontal(|ui| {
                        ui.label("Mode:");
                        changed |= ui
                            .selectable_value(&mut self.controls.mode, TraceMode::Quality, "Quality")
                            .changed();
                        changed |= ui
                            .selectable_value(
                                &mut self.controls.mode,
                                TraceMode::Balanced,
                                "Balanced",
                            )
                            .changed();
                        changed |= ui
                            .selectable_value(&mut self.controls.mode, TraceMode::Fast, "Fast")
                            .changed();
                    });

                    ui.separator();
                    ui.strong("Pre- & Post-Processing");
                    changed |= ui
                        .checkbox(&mut self.controls.restore, "AI Restorer (NAFNet v2.1)")
                        .on_hover_text("Deblurs and removes JPEG artifacts before tracing")
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.controls.whiten_paper, "Whiten Scan Paper")
                        .on_hover_text(
                            "Off by default (preserves background color). Enable for photographed/aged paper scans.",
                        )
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.controls.no_background, "Remove Background")
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.controls.whole_shapes, "Fit Geometric Primitives")
                        .on_hover_text("Replaces shapes with exact <rect>, <ellipse>, <circle>, <polygon>")
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.controls.hypotheses, "Multi-Hypothesis MDL")
                        .on_hover_text("Higher color accuracy (~3.6x slower)")
                        .changed();

                    ui.horizontal(|ui| {
                        ui.label("Editability:");
                        changed |= ui
                            .selectable_value(
                                &mut self.controls.editability,
                                EditabilityChoice::Auto,
                                "Auto",
                            )
                            .changed();
                        changed |= ui
                            .selectable_value(
                                &mut self.controls.editability,
                                EditabilityChoice::ForceOn,
                                "On",
                            )
                            .changed();
                        changed |= ui
                            .selectable_value(
                                &mut self.controls.editability,
                                EditabilityChoice::ForceOff,
                                "Off",
                            )
                            .changed();
                    });

                    ui.separator();
                    ui.strong("Curve & Palette Tuning");

                    ui.horizontal(|ui| {
                        changed |= ui
                            .checkbox(&mut self.controls.auto_colors, "Auto")
                            .changed();
                        ui.label("Max Colors");
                    });
                    if !self.controls.auto_colors {
                        changed |= ui
                            .add(egui::Slider::new(&mut self.controls.colors, 2..=128))
                            .changed();
                    }

                    ui.horizontal(|ui| {
                        changed |= ui
                            .checkbox(&mut self.controls.auto_precision, "Auto")
                            .changed();
                        ui.label("Detail (Precision px)");
                    });
                    if !self.controls.auto_precision {
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut self.controls.precision, 0.2..=4.0)
                                    .step_by(0.1),
                            )
                            .changed();
                    }

                    ui.horizontal(|ui| {
                        changed |= ui
                            .checkbox(&mut self.controls.auto_min_area, "Auto")
                            .changed();
                        ui.label("Filter Speckle (Min Area)");
                    });
                    if !self.controls.auto_min_area {
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut self.controls.min_area, 0.5..=16.0)
                                    .step_by(0.5),
                            )
                            .changed();
                    }

                    ui.horizontal(|ui| {
                        changed |= ui
                            .checkbox(&mut self.controls.auto_merge, "Auto")
                            .changed();
                        ui.label("Color Merge (OKLab)");
                    });
                    if !self.controls.auto_merge {
                        changed |= ui
                            .add(
                                egui::Slider::new(&mut self.controls.merge, 0.0..=0.10)
                                    .step_by(0.005),
                            )
                            .changed();
                    }

                    if changed {
                        self.dirty_options = true;
                        if self.tab == Tab::Single
                            && self.auto_trace
                            && self.current_input.is_some()
                            && !self.single_running
                        {
                            self.start_single_trace(ctx);
                        }
                    }

                    ui.separator();
                    ui.checkbox(&mut self.auto_trace, "Auto-trace on slider change");

                    ui.horizontal(|ui| {
                        let btn_text = if self.single_running {
                            "Tracing..."
                        } else {
                            "Trace Now"
                        };
                        if ui
                            .add_enabled(
                                self.current_input.is_some() && !self.single_running,
                                egui::Button::new(btn_text),
                            )
                            .clicked()
                        {
                            self.tab = Tab::Single;
                            self.start_single_trace(ctx);
                        }
                        if ui.button("Reset").clicked() {
                            self.controls = UiControls::default();
                            self.dirty_options = true;
                            if self.tab == Tab::Single && self.auto_trace && self.current_input.is_some() {
                                self.start_single_trace(ctx);
                            }
                        }
                    });
                });
            });

        // Main workspace
        egui::CentralPanel::default().show(ctx, |ui| match self.tab {
            Tab::Single => self.render_single_tab(ui, ctx),
            Tab::Bulk => self.render_bulk_tab(ui, ctx),
        });
    }
}

impl OrisApp {
    fn render_single_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        // Toolbar row
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.view_mode, ViewMode::SideBySide, "Side by Side");
            ui.selectable_value(&mut self.view_mode, ViewMode::SplitWipe, "Split Wipe");
            ui.selectable_value(&mut self.view_mode, ViewMode::VectorOnly, "Vector Only");
            ui.selectable_value(&mut self.view_mode, ViewMode::OriginalOnly, "Original Only");
            if self.view_mode == ViewMode::SplitWipe {
                ui.add(egui::Slider::new(&mut self.split_pos, 0.0..=1.0).show_value(false));
            }
            ui.separator();
            if ui.button("-").clicked() {
                self.zoom = (self.zoom * 0.8).max(0.2);
            }
            if ui.button(format!("{:.0}%", self.zoom * 100.0)).clicked() {
                self.zoom = 1.0;
                self.pan = egui::Vec2::ZERO;
            }
            if ui.button("+").clicked() {
                self.zoom = (self.zoom * 1.25).min(12.0);
            }
            if self.single_running {
                ui.spinner();
                ui.label("Vectorizing...");
            } else if let Some(err) = &self.single_error {
                ui.colored_label(egui::Color32::from_rgb(235, 85, 85), err);
            }
        });
        ui.separator();

        // Canvas area
        let bottom_h = 30.0;
        let canvas_h = (ui.available_height() - bottom_h).max(160.0);
        let (canvas_rect, resp) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), canvas_h),
            egui::Sense::drag(),
        );
        if resp.dragged() {
            self.pan += resp.drag_delta();
        }
        if resp.hovered() {
            let scroll = ctx.input(|i| i.raw_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let factor = if scroll > 0.0 { 1.1 } else { 0.9 };
                self.zoom = (self.zoom * factor).clamp(0.2, 12.0);
            }
        }

        if self.orig_tex.is_none() {
            ui.painter().text(
                canvas_rect.center(),
                egui::Align2::CENTER_CENTER,
                "Drag & drop an image (or multiple files / a folder for Bulk)\nor click Open Image...",
                egui::FontId::proportional(16.0),
                ui.visuals().text_color().gamma_multiply(0.65),
            );
        } else {
            let aspect = if self.orig_size[1] > 0 {
                self.orig_size[0] as f32 / self.orig_size[1] as f32
            } else {
                1.0
            };
            let painter = ui.painter_at(canvas_rect);
            let uv_full = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));

            match self.view_mode {
                ViewMode::SideBySide => {
                    let half = canvas_rect.width() * 0.5 - 6.0;
                    let left = egui::Rect::from_min_size(
                        canvas_rect.min,
                        egui::vec2(half, canvas_rect.height()),
                    );
                    let right = egui::Rect::from_min_size(
                        egui::pos2(canvas_rect.left() + half + 12.0, canvas_rect.top()),
                        egui::vec2(half, canvas_rect.height()),
                    );
                    if let Some(orig) = &self.orig_tex {
                        let r = fit_rect(left, aspect, self.zoom, self.pan);
                        painter.image(orig.id(), r, uv_full, egui::Color32::WHITE);
                        painter.text(
                            left.left_top() + egui::vec2(8.0, 6.0),
                            egui::Align2::LEFT_TOP,
                            "Original",
                            egui::FontId::proportional(12.0),
                            ui.visuals().text_color(),
                        );
                    }
                    if let Some(svgt) = &self.svg_tex {
                        let r = fit_rect(right, aspect, self.zoom, self.pan);
                        draw_checkerboard(&painter, r, self.dark_mode);
                        painter.image(svgt.id(), r, uv_full, egui::Color32::WHITE);
                        painter.text(
                            right.left_top() + egui::vec2(8.0, 6.0),
                            egui::Align2::LEFT_TOP,
                            "Vector (SVG)",
                            egui::FontId::proportional(12.0),
                            ui.visuals().text_color(),
                        );
                    }
                }
                ViewMode::SplitWipe => {
                    let r = fit_rect(canvas_rect, aspect, self.zoom, self.pan);
                    let split_x = egui::lerp(r.left()..=r.right(), self.split_pos);
                    if let Some(orig) = &self.orig_tex {
                        let r_l = egui::Rect::from_min_max(r.min, egui::pos2(split_x, r.bottom()));
                        let uv_l = egui::Rect::from_min_max(
                            egui::pos2(0.0, 0.0),
                            egui::pos2(self.split_pos, 1.0),
                        );
                        painter.image(orig.id(), r_l, uv_l, egui::Color32::WHITE);
                    }
                    if let Some(svgt) = &self.svg_tex {
                        let r_r = egui::Rect::from_min_max(egui::pos2(split_x, r.top()), r.max);
                        let uv_r = egui::Rect::from_min_max(
                            egui::pos2(self.split_pos, 0.0),
                            egui::pos2(1.0, 1.0),
                        );
                        draw_checkerboard(&painter, r_r, self.dark_mode);
                        painter.image(svgt.id(), r_r, uv_r, egui::Color32::WHITE);
                    }
                    painter.line_segment(
                        [egui::pos2(split_x, r.top()), egui::pos2(split_x, r.bottom())],
                        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(56, 189, 248)),
                    );
                }
                ViewMode::VectorOnly => {
                    if let Some(svgt) = &self.svg_tex {
                        let r = fit_rect(canvas_rect, aspect, self.zoom, self.pan);
                        draw_checkerboard(&painter, r, self.dark_mode);
                        painter.image(svgt.id(), r, uv_full, egui::Color32::WHITE);
                    }
                }
                ViewMode::OriginalOnly => {
                    if let Some(orig) = &self.orig_tex {
                        let r = fit_rect(canvas_rect, aspect, self.zoom, self.pan);
                        painter.image(orig.id(), r, uv_full, egui::Color32::WHITE);
                    }
                }
            }
        }

        // Bottom metadata status bar
        ui.separator();
        ui.horizontal(|ui| {
            if let Some(vr) = &self.last_result {
                let ssim_s = vr
                    .self_ssim
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or_else(|| "n/a".into());
                let kb = vr.svg.len() as f64 / 1024.0;
                let ws = &vr.whole_shapes;
                let prims = ws.rects
                    + ws.rounded_rects
                    + ws.ellipses
                    + ws.stroked_rects
                    + ws.rings
                    + ws.polygons
                    + ws.stars;
                ui.label(format!(
                    "{}x{} | route: {} | self-SSIM: {} | {:.1} KB | primitives: {} | {} ms",
                    vr.width, vr.height, vr.route, ssim_s, kb, prims, vr.elapsed_ms
                ));
            } else if let Some(p) = &self.current_input {
                ui.label(format!("Loaded: {}", p.display()));
            } else {
                ui.label("Ready");
            }
        });
    }

    fn render_bulk_tab(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            ui.label("Output Folder:");
            let out_s = self
                .bulk_out_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "(auto: <input>/oris_svg_out)".into());
            ui.monospace(out_s);
            if ui.button("Choose...").clicked() {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    self.bulk_out_dir = Some(dir);
                }
            }
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui.add_enabled(!self.bulk_running, egui::Button::new("Add Files...")).clicked() {
                if let Some(files) = rfd::FileDialog::new()
                    .add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp", "gif"])
                    .pick_files()
                {
                    self.add_paths_to_queue(&files);
                }
            }
            if ui.add_enabled(!self.bulk_running, egui::Button::new("Add Folder...")).clicked() {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    self.add_paths_to_queue(&[dir]);
                }
            }
            if ui.add_enabled(!self.bulk_running && !self.queue.is_empty(), egui::Button::new("Clear Queue")).clicked() {
                self.queue.clear();
                self.bulk_summary = None;
            }
            ui.separator();
            if self.bulk_running {
                if ui.button("Cancel").clicked() {
                    self.bulk_cancel.store(true, Ordering::Relaxed);
                }
                ui.spinner();
            } else {
                let run_btn = egui::Button::new(
                    egui::RichText::new(format!("Run Bulk Export ({})", self.queue.len()))
                        .strong()
                        .color(egui::Color32::WHITE),
                )
                .fill(egui::Color32::from_rgb(30, 155, 78));
                if ui.add_enabled(!self.queue.is_empty(), run_btn).clicked() {
                    self.start_bulk_run(ctx);
                }
            }
        });

        if self.bulk_running && !self.queue.is_empty() {
            let frac = self.bulk_done as f32 / self.queue.len() as f32;
            ui.add(
                egui::ProgressBar::new(frac)
                    .text(format!("{} / {}", self.bulk_done, self.queue.len()))
                    .animate(true),
            );
        } else if let Some(msg) = &self.bulk_summary {
            ui.colored_label(egui::Color32::from_rgb(72, 199, 116), msg);
        }

        ui.separator();

        let mut remove_idx: Option<usize> = None;
        let mut preview_req: Option<(PathBuf, Option<PathBuf>)> = None;

        egui::ScrollArea::vertical().show(ui, |ui| {
            for (i, item) in self.queue.iter().enumerate() {
                ui.horizontal(|ui| {
                    let name = item
                        .path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("?");
                    ui.label(format!("{:>3}. {}", i + 1, name));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if !self.bulk_running && ui.small_button("Remove").clicked() {
                            remove_idx = Some(i);
                        }
                        match &item.status {
                            QueueStatus::Pending => {
                                ui.weak("Pending");
                            }
                            QueueStatus::Done {
                                route,
                                elapsed_ms,
                                svg_bytes,
                                out_svg,
                            } => {
                                if ui.small_button("Preview").clicked() {
                                    preview_req = Some((item.path.clone(), Some(out_svg.clone())));
                                }
                                ui.colored_label(
                                    egui::Color32::from_rgb(72, 199, 116),
                                    format!(
                                        "{} · {} ms · {:.1} KB",
                                        route,
                                        elapsed_ms,
                                        *svg_bytes as f64 / 1024.0
                                    ),
                                );
                            }
                            QueueStatus::Error(e) => {
                                ui.colored_label(egui::Color32::from_rgb(235, 85, 85), e);
                            }
                        }
                    });
                });
                ui.separator();
            }
        });

        if let Some(idx) = remove_idx {
            self.queue.remove(idx);
        }
        if let Some((inp, svg_opt)) = preview_req {
            self.tab = Tab::Single;
            self.load_single_file(ctx, inp, svg_opt.is_none());
            if let Some(svg_path) = svg_opt {
                if let Ok(svg_txt) = std::fs::read_to_string(&svg_path) {
                    if let Ok(preview) = rasterize_svg_rgba(&svg_txt, 1024) {
                        let sz = [preview.width() as usize, preview.height() as usize];
                        let ci = egui::ColorImage::from_rgba_unmultiplied(sz, preview.as_raw());
                        self.svg_tex =
                            Some(ctx.load_texture("svg_preview", ci, egui::TextureOptions::LINEAR));
                        self.last_result = Some(VectorizeResult {
                            svg: svg_txt,
                            width: self.orig_size[0] as u32,
                            height: self.orig_size[1] as u32,
                            route: "exported".into(),
                            restored: true,
                            self_ssim: None,
                            whole_shapes: Default::default(),
                            elapsed_ms: 0,
                        });
                    }
                }
            }
        }
    }
}

fn main() -> eframe::Result<()> {
    for arg in std::env::args().skip(1) {
        if matches!(arg.as_str(), "--help" | "-h" | "--version" | "-V") {
            println!("oris-vector-app {}", env!("CARGO_PKG_VERSION"));
            println!("Native desktop GUI & parallel bulk vectorizer powered by oris-vector-core.");
            return Ok(());
        }
    }

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([900.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Oris Vector",
        native_options,
        Box::new(|cc| Ok(Box::new(OrisApp::new(cc)))),
    )
}
