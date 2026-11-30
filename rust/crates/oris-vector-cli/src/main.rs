use clap::{Parser, ValueEnum};
use oris_vector_core::{OrisEngine, OrisOptions, TraceMode, UpscaleMode};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CliMode {
    Quality,
    Balanced,
    Fast,
}

impl From<CliMode> for TraceMode {
    fn from(m: CliMode) -> Self {
        match m {
            CliMode::Quality => TraceMode::Quality,
            CliMode::Balanced => TraceMode::Balanced,
            CliMode::Fast => TraceMode::Fast,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CliUpscale {
    Auto,
    On,
    Off,
}

impl From<CliUpscale> for UpscaleMode {
    fn from(u: CliUpscale) -> Self {
        match u {
            CliUpscale::Auto => UpscaleMode::Auto,
            CliUpscale::On => UpscaleMode::On,
            CliUpscale::Off => UpscaleMode::Off,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "oris-vector-cli",
    version,
    about = "Native Rust CLI & parallel bulk processor for Oris Vector"
)]
struct Args {
    /// Input raster image (single-file mode)
    #[arg(value_name = "INPUT")]
    input: Option<PathBuf>,

    /// Output SVG file (single-file mode) or output directory (--bulk mode)
    #[arg(short, long, value_name = "OUT")]
    out: PathBuf,

    /// Parallel bulk mode: process all PNG/JPG/WebP images in DIR
    #[arg(long, value_name = "DIR")]
    bulk: Option<PathBuf>,

    /// Number of Rayon worker threads in --bulk mode (0 = automatic)
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Path to restorer_v2_1.onnx (auto-discovered if omitted)
    #[arg(long)]
    weights: Option<PathBuf>,

    /// Path to upscaler_v1.onnx (auto-discovered if omitted)
    #[arg(long)]
    upscaler_weights: Option<PathBuf>,

    /// Small-logo 2x upscaler mode: auto (<=192px), on, or off
    #[arg(long, value_enum, default_value_t = CliUpscale::Auto)]
    upscale: CliUpscale,

    /// Path to onnxruntime.dll / libonnxruntime.so (auto-discovered if omitted)
    #[arg(long)]
    ort_dylib: Option<PathBuf>,

    /// Optional JSON metadata path (single-file mode)
    #[arg(long)]
    meta_out: Option<PathBuf>,

    #[arg(long)]
    colors: Option<u32>,
    #[arg(long)]
    precision: Option<f64>,
    #[arg(long)]
    min_area: Option<f64>,
    #[arg(long)]
    merge: Option<f64>,
    #[arg(long, default_value_t = 0)]
    max_dim: u32,
    #[arg(long)]
    no_background: bool,
    #[arg(long)]
    monochrome: bool,
    #[arg(long)]
    hypotheses: bool,
    #[arg(long)]
    editability: bool,
    #[arg(long)]
    whiten_paper: bool,
    #[arg(long)]
    no_restore: bool,
    #[arg(long)]
    no_whole_shapes: bool,
    #[arg(long)]
    no_keep_aspect: bool,
    #[arg(long, value_enum, default_value_t = CliMode::Quality)]
    mode: CliMode,
}

fn collect_images(dir: &PathBuf) -> std::io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file() {
            if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
                if matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif"
                ) {
                    files.push(path);
                }
            }
        }
    }
    files.sort();
    Ok(files)
}

fn main() {
    let args = Args::parse();
    let opts = OrisOptions {
        colors: args.colors,
        precision: args.precision,
        min_area: args.min_area,
        merge: args.merge,
        max_dim: args.max_dim,
        no_background: args.no_background,
        monochrome: args.monochrome,
        hypotheses: args.hypotheses,
        editability: if args.editability { Some(true) } else { None },
        harmonize: true,
        detect_strokes: true,
        whiten_paper: args.whiten_paper,
        restore: !args.no_restore,
        upscale: args.upscale.into(),
        whole_shapes: !args.no_whole_shapes,
        keep_aspect: !args.no_keep_aspect,
        mode: args.mode.into(),
    };

    let engine = OrisEngine::with_upscaler(args.weights, args.upscaler_weights, args.ort_dylib);

    if let Some(bulk_dir) = args.bulk {
        if args.threads > 0 {
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(args.threads)
                .build_global();
        }
        let files = collect_images(&bulk_dir).unwrap_or_else(|e| {
            eprintln!("Failed to read {}: {e}", bulk_dir.display());
            std::process::exit(1);
        });
        if files.is_empty() {
            eprintln!("No supported images found in {}", bulk_dir.display());
            std::process::exit(1);
        }
        std::fs::create_dir_all(&args.out).expect("create output directory");
        let total = files.len();
        let t0 = Instant::now();
        let results = engine.vectorize_batch(&files, &args.out, &opts, |done, inp, res| {
            let name = inp.file_name().and_then(|s| s.to_str()).unwrap_or("?");
            match res {
                Ok(vr) => eprintln!(
                    "[{done}/{total}] {name} -> {} ({} ms)",
                    vr.route, vr.elapsed_ms
                ),
                Err(e) => eprintln!("[{done}/{total}] {name} -> ERROR: {e}"),
            }
        });
        let ok = results.iter().filter(|(_, r)| r.is_ok()).count();
        let fail = total - ok;
        let elapsed = t0.elapsed().as_secs_f64();
        let summary = serde_json::json!({
            "total": total,
            "ok": ok,
            "failed": fail,
            "total_sec": (elapsed * 1000.0).round() / 1000.0,
            "img_per_sec": (ok as f64 / elapsed.max(1e-6) * 100.0).round() / 100.0,
        });
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        if fail > 0 {
            std::process::exit(1);
        }
        return;
    }

    let Some(inp) = args.input else {
        eprintln!("Provide either <INPUT> or --bulk <DIR>");
        std::process::exit(2);
    };
    let vr = engine.vectorize_file(&inp, &opts).unwrap_or_else(|e| {
        eprintln!("Vectorize failed: {e}");
        std::process::exit(1);
    });
    if let Some(p) = args.out.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p).expect("create output dir");
        }
    }
    std::fs::write(&args.out, &vr.svg).expect("write SVG");

    let meta = serde_json::json!({
        "engine": "oris-vector-rust",
        "route": vr.route,
        "restored": vr.restored,
        "upscaled": vr.upscaled,
        "width": vr.width,
        "height": vr.height,
        "self_ssim": vr.self_ssim,
        "whole_shapes": vr.whole_shapes,
        "elapsed_ms": vr.elapsed_ms,
        "svg": args.out,
        "bytes": vr.svg.len(),
    });
    if let Some(meta_path) = args.meta_out {
        if let Some(p) = meta_path.parent() {
            if !p.as_os_str().is_empty() {
                std::fs::create_dir_all(p).expect("create meta dir");
            }
        }
        std::fs::write(&meta_path, serde_json::to_string_pretty(&meta).unwrap())
            .expect("write meta JSON");
    }
    println!("{}", serde_json::to_string_pretty(&meta).unwrap());
}
