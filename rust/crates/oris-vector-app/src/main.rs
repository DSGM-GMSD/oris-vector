#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod samples;
mod server;
mod state;

use oris_vector_core::OrisEngine;
use state::{AppState, DialogHandler, DialogKind, DialogResult};
use std::path::PathBuf;
use std::sync::mpsc::{self, SyncSender};
use std::sync::Arc;
use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tao::window::WindowBuilder;
use wry::WebViewBuilder;

enum UserEvent {
    Dialog {
        kind: DialogKind,
        reply: SyncSender<DialogResult>,
    },
    DragOver(bool),
    FilesAdded(Option<u64>),
}

struct CliArgs {
    browser: bool,
    no_open: bool,
    port: u16,
    paths: Vec<PathBuf>,
}

fn parse_args() -> CliArgs {
    let mut args = std::env::args().skip(1);
    let mut browser = false;
    let mut no_open = false;
    let mut port = 0u16;
    let mut paths = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--browser" => browser = true,
            "--no-open" => no_open = true,
            "--port" => {
                if let Some(val) = args.next() {
                    if let Ok(p) = val.parse::<u16>() {
                        port = p;
                    }
                }
            }
            _ if !arg.starts_with('-') => {
                paths.push(PathBuf::from(arg));
            }
            _ => {}
        }
    }
    CliArgs {
        browser,
        no_open,
        port,
        paths,
    }
}

fn main() {
    let cli = parse_args();
    let engine = Arc::new(OrisEngine::new(None, None));
    let preload_empty = cli.paths.is_empty();
    let state = AppState::new(engine, preload_empty);
    if !cli.paths.is_empty() {
        state.add_paths(&cli.paths);
        if state.status().items.is_empty() {
            state.load_default_samples();
        }
    }

    let srv = match server::start_server(Arc::clone(&state), cli.port) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Fatal: {e}");
            std::process::exit(1);
        }
    };

    let base_url = format!("http://127.0.0.1:{}/", srv.port);
    if cli.no_open {
        println!("ORIS_SERVER_URL={base_url}");
        loop {
            std::thread::park();
        }
    }
    if cli.browser {
        println!("Oris Vector Web UI: {base_url}");
        let _ = webbrowser::open(&base_url);
        loop {
            std::thread::park();
        }
    }

    if let Err(e) = run_webview_app(Arc::clone(&state), &base_url) {
        eprintln!("WebView failed ({e}); falling back to browser at {base_url}");
        let _ = webbrowser::open(&base_url);
        loop {
            std::thread::park();
        }
    }
    srv.stop();
}

fn run_webview_app(state: Arc<AppState>, base_url: &str) -> wry::Result<()> {
    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    let dialog_proxy = proxy.clone();
    let handler: DialogHandler = Arc::new(move |kind| {
        let (tx, rx) = mpsc::sync_channel(1);
        if dialog_proxy
            .send_event(UserEvent::Dialog { kind, reply: tx })
            .is_err()
        {
            return DialogResult::Folder(None);
        }
        rx.recv().unwrap_or(DialogResult::Folder(None))
    });
    state.set_dialog_handler(handler);

    let window = WindowBuilder::new()
        .with_title("Oris Vector")
        .with_inner_size(LogicalSize::new(1380.0, 860.0))
        .with_min_inner_size(LogicalSize::new(920.0, 620.0))
        .build(&event_loop)
        .expect("create main window");

    let allowed_prefix = base_url.to_string();
    let allowed_prefix_new = base_url.to_string();
    let drop_proxy = proxy.clone();
    let drop_state = Arc::clone(&state);

    let builder = WebViewBuilder::new()
        .with_url(base_url)
        .with_devtools(cfg!(debug_assertions))
        .with_navigation_handler(move |url| {
            if url.starts_with(&allowed_prefix) || url.starts_with("blob:") || url.starts_with("data:")
            {
                return true;
            }
            if url.starts_with("http://") || url.starts_with("https://") {
                let _ = webbrowser::open(&url);
            }
            false
        })
        .with_new_window_req_handler(move |url, _features| {
            if url.starts_with(&allowed_prefix_new) {
                return wry::NewWindowResponse::Allow;
            }
            if url.starts_with("http://") || url.starts_with("https://") {
                let _ = webbrowser::open(&url);
            }
            wry::NewWindowResponse::Deny
        })
        .with_drag_drop_handler(move |event| {
            match event {
                wry::DragDropEvent::Enter { .. } => {
                    let _ = drop_proxy.send_event(UserEvent::DragOver(true));
                }
                wry::DragDropEvent::Leave => {
                    let _ = drop_proxy.send_event(UserEvent::DragOver(false));
                }
                wry::DragDropEvent::Drop { paths, .. } => {
                    let _ = drop_proxy.send_event(UserEvent::DragOver(false));
                    let st = Arc::clone(&drop_state);
                    let px = drop_proxy.clone();
                    std::thread::spawn(move || {
                        let added = st.add_paths(&paths);
                        let first_id = added.first().map(|it| it.id);
                        let _ = px.send_event(UserEvent::FilesAdded(first_id));
                    });
                }
                _ => {}
            }
            true
        });

    #[cfg(any(target_os = "windows", target_os = "macos"))]
    let webview = builder.build(&window)?;
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let webview = {
        use tao::platform::unix::WindowExtUnix;
        use wry::WebViewBuilderExtUnix;
        let vbox = window.default_vbox().expect("GTK default vbox");
        builder.build_gtk(vbox)?
    };

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;

        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                state.cancel_bulk();
                *control_flow = ControlFlow::Exit;
            }
            Event::UserEvent(UserEvent::Dialog { kind, reply }) => {
                let res = match kind {
                    DialogKind::PickFiles => {
                        let files = rfd::FileDialog::new()
                            .set_parent(&window)
                            .add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp", "gif"])
                            .pick_files()
                            .unwrap_or_default();
                        DialogResult::Files(files)
                    }
                    DialogKind::PickFolder => {
                        let dir = rfd::FileDialog::new().set_parent(&window).pick_folder();
                        DialogResult::Folder(dir)
                    }
                    DialogKind::SaveSvg { default_name } => {
                        let path = rfd::FileDialog::new()
                            .set_parent(&window)
                            .add_filter("SVG Vector", &["svg"])
                            .set_file_name(&default_name)
                            .save_file();
                        DialogResult::Save(path)
                    }
                };
                let _ = reply.send(res);
            }
            Event::UserEvent(UserEvent::DragOver(active)) => {
                let _ = webview.evaluate_script(&format!(
                    "window.__orisSetDragOver && window.__orisSetDragOver({active});"
                ));
            }
            Event::UserEvent(UserEvent::FilesAdded(first_id)) => {
                let arg = first_id.map(|id| id.to_string()).unwrap_or_else(|| "null".to_string());
                let _ = webview.evaluate_script(&format!(
                    "window.__orisOnNativeFilesAdded && window.__orisOnNativeFilesAdded({arg});"
                ));
            }
            _ => {}
        }
    });
}
