#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! Oris Vector desktop app — native Rust + Slint UI.

mod app;
mod render;
mod samples;
mod state;

slint::include_modules!();

use oris_vector_core::OrisEngine;
use state::AppState;
use std::path::PathBuf;
use std::sync::Arc;

const USAGE: &str = "\
Oris Vector — high-precision raster-to-SVG desktop app

USAGE:
    oris-vector-app [IMAGES_OR_FOLDERS...]

Files and folders given on the command line are added to the queue.
With no arguments the queue starts with a few sample images.";

fn parse_args() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("oris-vector-app {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            // Flags of the former WebView/HTTP build: accepted and ignored.
            "--browser" | "--no-open" => {
                eprintln!("note: '{arg}' is no longer needed; the UI is native now");
            }
            "--port" => {
                let _ = args.next();
                eprintln!("note: '--port' is no longer needed; the UI is native now");
            }
            _ if arg.starts_with('-') => eprintln!("warning: unknown option '{arg}' ignored"),
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    paths
}

fn main() -> Result<(), slint::PlatformError> {
    let paths = parse_args();

    // The winit backend gives us native OS file drag & drop. `SLINT_BACKEND`
    // (e.g. `winit-software`) still overrides the renderer when set.
    if std::env::var_os("SLINT_BACKEND").is_none() {
        slint::BackendSelector::new()
            .backend_name("winit".into())
            .select()?;
    }

    let engine = Arc::new(OrisEngine::new(None, None));
    let state = AppState::new(engine, paths.is_empty());
    if !paths.is_empty() {
        state.add_paths(&paths);
        if state.status().items.is_empty() {
            eprintln!("warning: no supported images found in the given paths; loading samples");
            state.load_default_samples();
        }
    }

    let ui = AppWindow::new()?;
    app::Controller::install(&ui, state);
    let result = ui.run();
    app::Controller::shutdown();
    result
}
