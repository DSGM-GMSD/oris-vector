use eframe::egui;
use oris_vector_core::metrics::rasterize_svg_rgba;
use oris_vector_core::{OrisEngine, OrisOptions, VectorizeResult};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

pub struct SinglePayload {
    pub vr: VectorizeResult,
    pub preview_rgba: Vec<u8>,
    pub preview_size: [usize; 2],
}

pub struct SingleEvent {
    pub job_id: u64,
    #[allow(dead_code)]
    pub path: PathBuf,
    pub res: Result<SinglePayload, String>,
}

pub enum BulkEvent {
    ItemDone {
        job_id: u64,
        index: usize,
        route: Option<String>,
        elapsed_ms: u64,
        svg_bytes: usize,
        out_svg: Option<PathBuf>,
        error: Option<String>,
    },
    Finished {
        job_id: u64,
        ok: usize,
        failed: usize,
        cancelled: bool,
        total_sec: f64,
    },
}

pub fn spawn_single_trace(
    job_id: u64,
    engine: Arc<OrisEngine>,
    path: PathBuf,
    opts: OrisOptions,
    tx: Sender<SingleEvent>,
    ctx: egui::Context,
) {
    std::thread::spawn(move || {
        let res = engine
            .vectorize_file(&path, &opts)
            .map_err(|e| e.to_string())
            .and_then(|vr| {
                let preview = rasterize_svg_rgba(&vr.svg, 1024).map_err(|e| e.to_string())?;
                let preview_size = [preview.width() as usize, preview.height() as usize];
                let preview_rgba = preview.into_raw();
                Ok(SinglePayload {
                    vr,
                    preview_rgba,
                    preview_size,
                })
            });
        let _ = tx.send(SingleEvent { job_id, path, res });
        ctx.request_repaint();
    });
}

pub fn spawn_bulk_trace(
    job_id: u64,
    engine: Arc<OrisEngine>,
    files: Vec<PathBuf>,
    out_dir: PathBuf,
    opts: OrisOptions,
    cancel: Arc<AtomicBool>,
    tx: Sender<BulkEvent>,
    ctx: egui::Context,
) {
    std::thread::spawn(move || {
        let t0 = Instant::now();
        let results =
            engine.vectorize_batch_cancellable(&files, &out_dir, &opts, &cancel, |_, idx, inp, res| {
                let stem = inp.file_stem().and_then(|s| s.to_str()).unwrap_or("out");
                let out_svg = out_dir.join(format!("{stem}.svg"));
                let evt = match res {
                    Ok(vr) => BulkEvent::ItemDone {
                        job_id,
                        index: idx,
                        route: Some(vr.route.clone()),
                        elapsed_ms: vr.elapsed_ms,
                        svg_bytes: vr.svg.len(),
                        out_svg: Some(out_svg),
                        error: None,
                    },
                    Err(e) => BulkEvent::ItemDone {
                        job_id,
                        index: idx,
                        route: None,
                        elapsed_ms: 0,
                        svg_bytes: 0,
                        out_svg: None,
                        error: Some(e.to_string()),
                    },
                };
                let _ = tx.send(evt);
                ctx.request_repaint();
            });
        let ok = results.iter().filter(|(_, r)| r.is_ok()).count();
        let failed = results.len().saturating_sub(ok);
        let _ = tx.send(BulkEvent::Finished {
            job_id,
            ok,
            failed,
            cancelled: cancel.load(Ordering::Relaxed),
            total_sec: t0.elapsed().as_secs_f64(),
        });
        ctx.request_repaint();
    });
}
