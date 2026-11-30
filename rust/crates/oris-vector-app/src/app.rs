//! Glue between the Slint UI, the vectorization queue (`AppState`) and the
//! viewport renderer. Everything here runs on the UI thread; heavy work
//! (decoding, tracing, bulk jobs, rasterizing) runs on worker threads and
//! reports back through `slint::invoke_from_event_loop`.

use crate::render::{Camera, RenderEvent, Renderer};
use crate::state::{AppState, ItemStatus, ItemSummary};
use crate::{AppWindow, ItemRow, Opts};
use oris_vector_core::{OrisOptions, TraceMode, UpscaleMode};
use slint::winit_030::{winit, EventResult, WinitWindowAccessor};
use slint::{
    ComponentHandle, Image, Model, Rgba8Pixel, SharedPixelBuffer, Timer, TimerMode, VecModel,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

const IMAGE_EXTS: [&str; 6] = ["png", "jpg", "jpeg", "webp", "bmp", "gif"];
/// Largest side of the decoded original shown in the viewport.
const MAX_PREVIEW_SIDE: u32 = 8192;

thread_local! {
    static CTRL: RefCell<Option<Rc<Controller>>> = const { RefCell::new(None) };
}

/// Run `f` with the UI-thread controller (no-op once the window is gone).
fn with_ctrl(f: impl FnOnce(&Rc<Controller>)) {
    let ctrl = CTRL.with(|c| c.borrow().clone());
    if let Some(ctrl) = ctrl {
        f(&ctrl);
    }
}

/// Run `f` on the UI thread from any worker thread.
fn post(f: impl FnOnce(&Rc<Controller>) + Send + 'static) {
    let _ = slint::invoke_from_event_loop(move || with_ctrl(f));
}

pub struct Controller {
    ui: slint::Weak<AppWindow>,
    state: Arc<AppState>,
    renderer: Renderer,
    items: Rc<VecModel<ItemRow>>,
    inner: RefCell<Inner>,
    debounce: Timer,
    toast_timer: Timer,
    bulk_timer: Timer,
    drop_timer: Timer,
}

#[derive(Default)]
struct Inner {
    active: Option<u64>,
    thumbs: HashMap<u64, Image>,
    trace_running: bool,
    trace_pending: bool,
    doc_id: u64,
    /// The SVG currently handed to the renderer (pointer identity of the Arc).
    shown_svg: Option<Arc<String>>,
    dropped: Vec<PathBuf>,
    dark: bool,
    paste_counter: u32,
}

impl Controller {
    pub fn install(ui: &AppWindow, state: Arc<AppState>) {
        let renderer = Renderer::spawn(|event| post(move |c| c.on_render_event(event)));
        let items = Rc::new(VecModel::<ItemRow>::default());
        ui.set_items(items.clone().into());
        ui.set_app_version(env!("CARGO_PKG_VERSION").into());

        let ctrl = Rc::new(Controller {
            ui: ui.as_weak(),
            state,
            renderer,
            items,
            inner: RefCell::new(Inner {
                dark: settings::load_dark_theme().unwrap_or(true),
                ..Inner::default()
            }),
            debounce: Timer::default(),
            toast_timer: Timer::default(),
            bulk_timer: Timer::default(),
            drop_timer: Timer::default(),
        });
        CTRL.with(|c| *c.borrow_mut() = Some(Rc::clone(&ctrl)));

        ctrl.apply_theme();
        ctrl.update_engine_badge();
        ctrl.wire_callbacks(ui);
        ctrl.refresh_items();
        if let Some(first) = ctrl.state.status().items.first() {
            ctrl.select_item(first.id, true);
        }
    }

    pub fn shutdown() {
        with_ctrl(|c| c.state.cancel_bulk());
        CTRL.with(|c| c.borrow_mut().take());
    }

    fn ui(&self) -> Option<AppWindow> {
        self.ui.upgrade()
    }

    // ------------------------------------------------------------------ wiring

    fn wire_callbacks(&self, ui: &AppWindow) {
        ui.on_open_files(|| with_ctrl(|c| c.open_files()));
        ui.on_open_folder(|| with_ctrl(|c| c.open_folder()));
        ui.on_save_svg(|| with_ctrl(|c| c.save_svg()));
        ui.on_toggle_theme(|| with_ctrl(|c| c.toggle_theme()));
        ui.on_select_item(|id| with_ctrl(|c| c.select_item(id as u64, true)));
        ui.on_remove_item(|id| with_ctrl(|c| c.remove_item(id as u64)));
        ui.on_bulk_trace(|| with_ctrl(|c| c.bulk_trace()));
        ui.on_bulk_stop(|| {
            with_ctrl(|c| {
                c.state.cancel_bulk();
                c.toast("Stopping bulk job…", false);
            })
        });
        ui.on_bulk_export(|| with_ctrl(|c| c.bulk_export()));
        ui.on_queue_reset(|| with_ctrl(|c| c.queue_reset()));
        ui.on_view_changed(|| with_ctrl(|c| c.view_changed()));
        ui.on_pick(|x, y| with_ctrl(|c| c.renderer.pick(x, y)));
        ui.on_toggle_shape(|| with_ctrl(|c| c.renderer.toggle_hidden()));
        ui.on_clear_shape(|| {
            with_ctrl(|c| {
                c.renderer.clear_selection();
                if let Some(ui) = c.ui() {
                    ui.set_chip_visible(false);
                }
            })
        });
        ui.on_paste(|| with_ctrl(|c| c.paste()));
        ui.on_navigate(|delta| with_ctrl(|c| c.navigate(delta)));
        ui.global::<Opts>()
            .on_changed(|immediate| with_ctrl(|c| c.options_changed(immediate)));

        // Native file drag & drop straight from the OS (Explorer / Finder / Files).
        ui.window().on_winit_window_event(|_, event| {
            match event {
                winit::event::WindowEvent::HoveredFile(_) => with_ctrl(|c| c.set_drag_over(true)),
                winit::event::WindowEvent::HoveredFileCancelled => {
                    with_ctrl(|c| c.set_drag_over(false))
                }
                winit::event::WindowEvent::DroppedFile(path) => {
                    let path = path.clone();
                    with_ctrl(move |c| c.file_dropped(path));
                }
                _ => {}
            }
            EventResult::Propagate
        });
    }

    // ------------------------------------------------------------------ queue / filmstrip

    fn thumb(&self, id: u64) -> Image {
        if let Some(img) = self.inner.borrow().thumbs.get(&id) {
            return img.clone();
        }
        let img = self
            .state
            .get_thumbnail(id)
            .map(|t| {
                Image::from_rgba8(SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(
                    t.as_raw(),
                    t.width(),
                    t.height(),
                ))
            })
            .unwrap_or_default();
        self.inner.borrow_mut().thumbs.insert(id, img.clone());
        img
    }

    fn refresh_items(&self) {
        let Some(ui) = self.ui() else { return };
        let status = self.state.status();
        let active = self.inner.borrow().active;

        {
            let live: std::collections::HashSet<u64> =
                status.items.iter().map(|it| it.id).collect();
            self.inner
                .borrow_mut()
                .thumbs
                .retain(|id, _| live.contains(id));
        }

        let rows: Vec<ItemRow> = status
            .items
            .iter()
            .map(|it| ItemRow {
                id: it.id as i32,
                name: it.name.as_str().into(),
                thumb: self.thumb(it.id),
                badge: badge_text(it).into(),
                kind: match it.status {
                    ItemStatus::Pending => "pending",
                    ItemStatus::Tracing => "tracing",
                    ItemStatus::Done => "done",
                    ItemStatus::Error(_) => "error",
                }
                .into(),
                active: Some(it.id) == active,
            })
            .collect();

        let same_ids = self.items.row_count() == rows.len()
            && self
                .items
                .iter()
                .zip(rows.iter())
                .all(|(a, b)| a.id == b.id);
        if same_ids {
            for (i, row) in rows.into_iter().enumerate() {
                if self.items.row_data(i).as_ref() != Some(&row) {
                    self.items.set_row_data(i, row);
                }
            }
        } else {
            self.items.set_vec(rows);
        }

        let total = status.items.len();
        let traced = status.items.iter().filter(|it| it.has_svg).count();
        ui.set_queue_count_text(
            if total == 1 {
                "1 image".to_string()
            } else {
                format!("{total} images")
            }
            .into(),
        );
        ui.set_bulk_running(status.bulk.running);
        ui.set_can_export(traced > 0);
        let bulk_text = if status.bulk.running {
            format!(
                "Tracing {} / {} in parallel…",
                status.bulk.done, status.bulk.total
            )
        } else if let Some(dir) = &status.bulk.last_export_dir {
            format!("Exported to {dir}")
        } else if traced > 0 {
            format!("{traced} / {total} vectorized")
        } else {
            "Ready for single or bulk processing".to_string()
        };
        ui.set_bulk_status_text(bulk_text.into());
    }

    fn update_engine_badge(&self) {
        let Some(ui) = self.ui() else { return };
        let restorer = self.state.engine.weights_path().is_some();
        let upscaler = self.state.engine.upscaler_weights_path().is_some();
        let text = match (restorer, upscaler) {
            (true, true) => "NAFNet v2.1 + 2× Ready",
            (true, false) => "NAFNet v2.1 Ready",
            (false, true) => "Upscaler 2× Ready",
            (false, false) => "Inkvec Only (No ONNX Weights)",
        };
        ui.set_engine_text(text.into());
        ui.set_engine_ok(restorer || upscaler);
    }

    fn select_item(&self, id: u64, trace_if_needed: bool) {
        let Some(ui) = self.ui() else { return };
        let Some(sum) = self.state.summary(id) else {
            return;
        };

        self.inner.borrow_mut().active = Some(id);
        ui.set_active_name(sum.name.as_str().into());
        ui.set_img_w(sum.width as i32);
        ui.set_img_h(sum.height as i32);
        ui.set_source_image(Image::default());
        ui.set_chip_visible(false);
        ui.invoke_fit();
        self.update_meta(&sum);
        self.refresh_items();

        // Decode the full-resolution original off the UI thread.
        if let Some(bytes) = self.state.get_image_bytes(id) {
            std::thread::spawn(move || {
                let Ok(mut img) = image::load_from_memory(&bytes) else {
                    return;
                };
                // Stay within GPU texture limits; the UI scales it back to the
                // original pixel grid, so only extreme zooms lose detail.
                if img.width().max(img.height()) > MAX_PREVIEW_SIDE {
                    img = img.resize(
                        MAX_PREVIEW_SIDE,
                        MAX_PREVIEW_SIDE,
                        image::imageops::FilterType::Triangle,
                    );
                }
                let rgba = img.to_rgba8();
                let buffer = SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(
                    rgba.as_raw(),
                    rgba.width(),
                    rgba.height(),
                );
                post(move |c| {
                    if c.inner.borrow().active == Some(id) {
                        if let Some(ui) = c.ui() {
                            ui.set_source_image(Image::from_rgba8(buffer));
                        }
                    }
                });
            });
        }

        match self.state.get_svg(id) {
            Some((_, svg)) => {
                self.show_svg(Some(svg), &sum);
                ui.set_can_save(true);
            }
            None => {
                self.show_svg(None, &sum);
                ui.set_can_save(false);
                if trace_if_needed {
                    self.request_trace();
                }
            }
        }
    }

    fn clear_active(&self) {
        let Some(ui) = self.ui() else { return };
        self.inner.borrow_mut().active = None;
        ui.set_active_name("No image loaded".into());
        ui.set_img_w(0);
        ui.set_img_h(0);
        ui.set_source_image(Image::default());
        ui.set_meta_text("—".into());
        ui.set_route_text("".into());
        ui.set_can_save(false);
        ui.set_chip_visible(false);
        let doc_id = self.next_doc_id(None);
        self.renderer.set_doc(doc_id, None, 0, 0);
    }

    fn next_doc_id(&self, svg: Option<Arc<String>>) -> u64 {
        let mut inner = self.inner.borrow_mut();
        inner.doc_id += 1;
        inner.shown_svg = svg;
        inner.doc_id
    }

    fn show_svg(&self, svg: Option<Arc<String>>, sum: &ItemSummary) {
        let unchanged = {
            let inner = self.inner.borrow();
            match (&inner.shown_svg, &svg) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
        };
        if unchanged {
            return;
        }
        if let Some(ui) = self.ui() {
            ui.set_chip_visible(false);
        }
        let doc_id = self.next_doc_id(svg.clone());
        self.renderer.set_doc(doc_id, svg, sum.width, sum.height);
        self.view_changed();
    }

    fn update_meta(&self, sum: &ItemSummary) {
        let Some(ui) = self.ui() else { return };
        let dims = format!("{}×{} px", sum.width, sum.height);
        match &sum.meta {
            Some(m) => {
                let ssim = m
                    .self_ssim
                    .map(|s| format!(" · SSIM {s:.3}"))
                    .unwrap_or_default();
                let primitives = if m.whole_shapes_fitted > 0 {
                    format!(" · {} primitives", m.whole_shapes_fitted)
                } else {
                    String::new()
                };
                ui.set_meta_text(
                    format!(
                        "{dims} · {:.1} KB · {} shapes · {} nodes{primitives} · {:.2}s{ssim}",
                        m.svg_bytes as f64 / 1024.0,
                        m.element_count,
                        m.node_count,
                        m.elapsed_ms as f64 / 1000.0
                    )
                    .into(),
                );
                let route = if m.upscaled {
                    "Upscaled 2×".to_string()
                } else if m.restored {
                    format!("Restored · {}", m.route)
                } else {
                    m.route.clone()
                };
                ui.set_route_text(route.into());
            }
            None => {
                ui.set_meta_text(dims.into());
                ui.set_route_text("".into());
            }
        }
    }

    fn remove_item(&self, id: u64) {
        let ids: Vec<u64> = self.state.status().items.iter().map(|it| it.id).collect();
        let pos = ids.iter().position(|&x| x == id);
        if !self.state.remove_item(id) {
            return;
        }
        let was_active = self.inner.borrow().active == Some(id);
        self.refresh_items();
        if was_active {
            let remaining: Vec<u64> = self.state.status().items.iter().map(|it| it.id).collect();
            match pos.and_then(|p| remaining.get(p.min(remaining.len().saturating_sub(1)))) {
                Some(&next) => self.select_item(next, true),
                None => self.clear_active(),
            }
        }
    }

    fn navigate(&self, delta: i32) {
        let ids: Vec<u64> = self.state.status().items.iter().map(|it| it.id).collect();
        if ids.len() < 2 {
            return;
        }
        let cur = self
            .inner
            .borrow()
            .active
            .and_then(|a| ids.iter().position(|&x| x == a))
            .unwrap_or(0) as i64;
        let next = (cur + delta as i64).rem_euclid(ids.len() as i64) as usize;
        self.select_item(ids[next], true);
    }

    fn queue_reset(&self) {
        self.state.clear_queue(true);
        self.inner.borrow_mut().thumbs.clear();
        self.clear_active();
        self.refresh_items();
        if let Some(first) = self.state.status().items.first() {
            self.select_item(first.id, true);
        }
    }

    fn on_added(&self, added: Vec<ItemSummary>, source: &str) {
        self.refresh_items();
        match added.first() {
            Some(first) => {
                self.select_item(first.id, true);
                let n = added.len();
                self.toast(
                    &format!("Loaded {n} image{} {source}", if n == 1 { "" } else { "s" }),
                    false,
                );
            }
            None => self.toast("No supported images found", true),
        }
    }

    fn add_paths_async(&self, paths: Vec<PathBuf>, source: &'static str) {
        let state = Arc::clone(&self.state);
        std::thread::spawn(move || {
            let added = state.add_paths(&paths);
            post(move |c| c.on_added(added, source));
        });
    }

    // ------------------------------------------------------------------ file dialogs

    fn dialog(&self) -> rfd::FileDialog {
        let dlg = rfd::FileDialog::new();
        match self.ui() {
            Some(ui) => ui
                .window()
                .with_winit_window(|w| dlg.clone().set_parent(w))
                .unwrap_or(dlg),
            None => dlg,
        }
    }

    fn open_files(&self) {
        if let Some(files) = self.dialog().add_filter("Images", &IMAGE_EXTS).pick_files() {
            self.add_paths_async(files, "");
        }
    }

    fn open_folder(&self) {
        if let Some(dir) = self.dialog().pick_folder() {
            self.add_paths_async(vec![dir], "from folder");
        }
    }

    fn save_svg(&self) {
        let Some(id) = self.inner.borrow().active else {
            return;
        };
        let Some((_, svg)) = self.state.get_svg(id) else {
            self.toast(
                "Nothing to save yet — the image is still being traced",
                true,
            );
            return;
        };
        let default_name = self.state.default_svg_filename(id);
        let Some(mut path) = self
            .dialog()
            .add_filter("SVG Vector", &["svg"])
            .set_file_name(&default_name)
            .save_file()
        else {
            return;
        };
        if path.extension().is_none() {
            path.set_extension("svg");
        }
        match std::fs::write(&path, svg.as_bytes()) {
            Ok(()) => self.toast(&format!("Saved SVG to {}", path.display()), false),
            Err(e) => self.toast(&format!("Could not save SVG: {e}"), true),
        }
    }

    fn bulk_export(&self) {
        let Some(dir) = self.dialog().pick_folder() else {
            return;
        };
        match self.state.export_all_traced(&dir) {
            Ok(n) => self.toast(
                &format!(
                    "Exported {n} SVG file{} to {}",
                    if n == 1 { "" } else { "s" },
                    dir.display()
                ),
                false,
            ),
            Err(e) => self.toast(&e, true),
        }
        self.refresh_items();
    }

    // ------------------------------------------------------------------ drag & drop / paste

    fn set_drag_over(&self, active: bool) {
        if let Some(ui) = self.ui() {
            ui.set_drag_over(active);
        }
    }

    fn file_dropped(&self, path: PathBuf) {
        self.set_drag_over(false);
        self.inner.borrow_mut().dropped.push(path);
        // winit delivers one event per file: batch them.
        self.drop_timer
            .start(TimerMode::SingleShot, Duration::from_millis(60), || {
                with_ctrl(|c| {
                    let paths = std::mem::take(&mut c.inner.borrow_mut().dropped);
                    if !paths.is_empty() {
                        c.add_paths_async(paths, "");
                    }
                })
            });
    }

    fn paste(&self) {
        let image = arboard::Clipboard::new().and_then(|mut cb| cb.get_image());
        let img = match image {
            Ok(img) => img,
            Err(_) => {
                self.toast("The clipboard does not contain an image", true);
                return;
            }
        };
        let Some(rgba) =
            image::RgbaImage::from_raw(img.width as u32, img.height as u32, img.bytes.into_owned())
        else {
            self.toast("Unsupported clipboard image format", true);
            return;
        };
        let mut png = Vec::new();
        if let Err(e) = image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        {
            self.toast(&format!("Could not read clipboard image: {e}"), true);
            return;
        }
        let n = {
            let mut inner = self.inner.borrow_mut();
            inner.paste_counter += 1;
            inner.paste_counter
        };
        match self.state.add_bytes(format!("pasted-{n}.png"), png) {
            Ok(sum) => {
                self.refresh_items();
                self.select_item(sum.id, true);
                self.toast("Pasted image from clipboard", false);
            }
            Err(e) => self.toast(&e, true),
        }
    }

    // ------------------------------------------------------------------ tracing

    fn read_options(&self) -> OrisOptions {
        let Some(ui) = self.ui() else {
            return OrisOptions::default();
        };
        let o = ui.global::<Opts>();
        let nonzero = |v: f32| (v > 0.0).then_some(v as f64);
        OrisOptions {
            mode: match o.get_mode().as_str() {
                "fast" => TraceMode::Fast,
                "balanced" => TraceMode::Balanced,
                _ => TraceMode::Quality,
            },
            restore: o.get_restore(),
            upscale: match o.get_upscale().as_str() {
                "on" => UpscaleMode::On,
                "off" => UpscaleMode::Off,
                _ => UpscaleMode::Auto,
            },
            whiten_paper: o.get_whiten_paper(),
            whole_shapes: o.get_whole_shapes(),
            monochrome: o.get_monochrome(),
            no_background: o.get_no_background(),
            colors: nonzero(o.get_colors()).map(|v| v.round() as u32),
            merge: nonzero(o.get_merge()),
            precision: nonzero(o.get_precision()),
            min_area: nonzero(o.get_min_area()),
            editability: match o.get_editability().as_str() {
                "true" => Some(true),
                "false" => Some(false),
                _ => None,
            },
            harmonize: o.get_harmonize(),
            detect_strokes: o.get_detect_strokes(),
            hypotheses: o.get_hypotheses(),
            max_dim: o.get_max_dim().max(0.0).round() as u32,
            ..OrisOptions::default()
        }
    }

    fn options_changed(&self, immediate: bool) {
        if immediate {
            self.debounce.stop();
            self.request_trace();
        } else {
            self.debounce
                .start(TimerMode::SingleShot, Duration::from_millis(160), || {
                    with_ctrl(|c| c.request_trace())
                });
        }
    }

    fn request_trace(&self) {
        if self.inner.borrow().active.is_none() {
            return;
        }
        {
            let mut inner = self.inner.borrow_mut();
            if inner.trace_running {
                inner.trace_pending = true;
                return;
            }
        }
        self.start_trace();
    }

    fn start_trace(&self) {
        let Some(id) = self.inner.borrow().active else {
            if let Some(ui) = self.ui() {
                ui.set_tracing(false);
            }
            return;
        };
        self.inner.borrow_mut().trace_running = true;
        if let Some(ui) = self.ui() {
            ui.set_tracing(true);
        }
        self.state.mark_tracing(id);
        self.refresh_items();

        let opts = self.read_options();
        let state = Arc::clone(&self.state);
        std::thread::spawn(move || {
            let result = state.trace_item_single(id, &opts);
            post(move |c| c.trace_finished(id, result));
        });
    }

    fn trace_finished(&self, id: u64, result: Result<crate::state::TraceResponse, String>) {
        self.inner.borrow_mut().trace_running = false;
        let is_active = self.inner.borrow().active == Some(id);
        match result {
            Ok(res) if is_active => {
                if let Some(sum) = self.state.summary(id) {
                    self.show_svg(Some(res.svg), &sum);
                    self.update_meta(&sum);
                }
                if let Some(ui) = self.ui() {
                    ui.set_can_save(true);
                }
            }
            Err(e) if is_active => self.toast(&format!("Trace failed: {e}"), true),
            _ => {}
        }
        self.refresh_items();

        let pending = std::mem::take(&mut self.inner.borrow_mut().trace_pending);
        if pending {
            self.start_trace();
        } else if let Some(ui) = self.ui() {
            ui.set_tracing(false);
        }
    }

    fn bulk_trace(&self) {
        let opts = self.read_options();
        match self.state.start_bulk(opts, None) {
            Ok(total) => {
                self.toast(&format!("Vectorizing {total} images in parallel…"), false);
                self.refresh_items();
                self.bulk_timer
                    .start(TimerMode::Repeated, Duration::from_millis(200), || {
                        with_ctrl(|c| c.bulk_tick())
                    });
            }
            Err(e) => self.toast(&e, true),
        }
    }

    fn bulk_tick(&self) {
        self.refresh_items();
        let status = self.state.status();
        if status.bulk.running {
            return;
        }
        self.bulk_timer.stop();
        let ok = status
            .items
            .iter()
            .filter(|it| it.status == ItemStatus::Done)
            .count();
        let failed = status
            .items
            .iter()
            .filter(|it| matches!(it.status, ItemStatus::Error(_)))
            .count();
        let msg = if failed > 0 {
            format!("Bulk finished: {ok} vectorized, {failed} failed")
        } else {
            format!("Bulk finished: {ok} vectorized")
        };
        self.toast(&msg, failed > 0);

        // Show the freshly traced SVG of the active item.
        let active = self.inner.borrow().active;
        if let Some(id) = active {
            if let (Some(sum), Some((_, svg))) = (self.state.summary(id), self.state.get_svg(id)) {
                self.show_svg(Some(svg), &sum);
                self.update_meta(&sum);
                if let Some(ui) = self.ui() {
                    ui.set_can_save(true);
                }
            }
        }
    }

    // ------------------------------------------------------------------ viewport

    fn view_changed(&self) {
        let Some(ui) = self.ui() else { return };
        if ui.get_view_mode() == "original" {
            return;
        }
        self.renderer.render(Camera {
            zoom: ui.get_zoom(),
            pan_x: ui.get_pan_x(),
            pan_y: ui.get_pan_y(),
            pane_w: ui.get_svg_pane_w(),
            pane_h: ui.get_svg_pane_h(),
            scale: ui.window().scale_factor(),
        });
    }

    fn on_render_event(&self, event: RenderEvent) {
        let Some(ui) = self.ui() else { return };
        match event {
            RenderEvent::Frame(frame) => {
                if frame.doc_id != self.inner.borrow().doc_id {
                    return;
                }
                let (w, h) = (frame.buffer.width(), frame.buffer.height());
                ui.set_svg_image(Image::from_rgba8_premultiplied(frame.buffer));
                ui.set_render_zoom(frame.cam.zoom);
                ui.set_render_pan_x(frame.cam.pan_x);
                ui.set_render_pan_y(frame.cam.pan_y);
                ui.set_render_w(w as f32 / frame.cam.scale);
                ui.set_render_h(h as f32 / frame.cam.scale);
                ui.set_has_svg_render(true);
            }
            RenderEvent::Cleared { doc_id } => {
                if doc_id == self.inner.borrow().doc_id {
                    ui.set_has_svg_render(false);
                    ui.set_svg_image(Image::default());
                }
            }
            RenderEvent::Picked(Some(info)) => {
                ui.set_chip_tag(info.tag.into());
                ui.set_chip_color(slint::Color::from_argb_u8(
                    info.rgba[3],
                    info.rgba[0],
                    info.rgba[1],
                    info.rgba[2],
                ));
                ui.set_chip_color_text(info.color_text.into());
                ui.set_chip_detail(info.detail.into());
                ui.set_chip_hidden(info.hidden);
                ui.set_chip_visible(true);
            }
            RenderEvent::Picked(None) => ui.set_chip_visible(false),
            RenderEvent::HiddenChanged(hidden) => ui.set_chip_hidden(hidden),
        }
    }

    // ------------------------------------------------------------------ chrome

    fn toast(&self, msg: &str, is_error: bool) {
        let Some(ui) = self.ui() else { return };
        ui.set_toast_text(msg.into());
        ui.set_toast_error(is_error);
        ui.set_toast_visible(true);
        self.toast_timer
            .start(TimerMode::SingleShot, Duration::from_millis(3600), || {
                with_ctrl(|c| {
                    if let Some(ui) = c.ui() {
                        ui.set_toast_visible(false);
                    }
                })
            });
    }

    fn apply_theme(&self) {
        let Some(ui) = self.ui() else { return };
        let dark = self.inner.borrow().dark;
        ui.invoke_set_dark(dark);
        ui.set_checker(checker_image(dark));
    }

    fn toggle_theme(&self) {
        let dark = {
            let mut inner = self.inner.borrow_mut();
            inner.dark = !inner.dark;
            inner.dark
        };
        self.apply_theme();
        settings::save_dark_theme(dark);
    }
}

fn badge_text(it: &ItemSummary) -> String {
    match (&it.status, &it.meta) {
        (ItemStatus::Done, Some(m)) => format!("{:.1}k", m.svg_bytes as f64 / 1024.0),
        (ItemStatus::Tracing, _) => "…".to_string(),
        (ItemStatus::Error(_), _) => "ERR".to_string(),
        _ => format!("{}×{}", it.width, it.height),
    }
}

/// 16×16 transparency checkerboard tile (8 px squares).
fn checker_image(dark: bool) -> Image {
    let (a, b) = if dark {
        ([0x16, 0x1b, 0x22], [0x1e, 0x25, 0x30])
    } else {
        ([0xff, 0xff, 0xff], [0xe6, 0xeb, 0xf1])
    };
    let mut buf = SharedPixelBuffer::<Rgba8Pixel>::new(16, 16);
    for (i, px) in buf.make_mut_slice().iter_mut().enumerate() {
        let (x, y) = (i % 16, i / 16);
        let c = if (x / 8 + y / 8) % 2 == 0 { a } else { b };
        *px = Rgba8Pixel::new(c[0], c[1], c[2], 255);
    }
    Image::from_rgba8(buf)
}

/// Tiny persisted preferences (theme only), stored as `key=value` lines.
mod settings {
    use std::path::PathBuf;

    fn file() -> Option<PathBuf> {
        let base = if cfg!(target_os = "windows") {
            std::env::var_os("APPDATA").map(PathBuf::from)
        } else if cfg!(target_os = "macos") {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support"))
        } else {
            std::env::var_os("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        }?;
        Some(base.join("oris-vector").join("settings.txt"))
    }

    pub fn load_dark_theme() -> Option<bool> {
        let text = std::fs::read_to_string(file()?).ok()?;
        text.lines()
            .find_map(|l| l.trim().strip_prefix("theme="))
            .map(|v| v.trim() != "light")
    }

    pub fn save_dark_theme(dark: bool) {
        if let Some(path) = file() {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = std::fs::write(
                path,
                format!("theme={}\n", if dark { "dark" } else { "light" }),
            );
        }
    }
}
