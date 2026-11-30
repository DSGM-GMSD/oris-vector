use crate::state::{AppState, DialogKind, DialogResult};
use oris_vector_core::{OrisOptions, TraceMode, UpscaleMode};
use serde::Deserialize;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const INDEX_HTML: &str = include_str!("../web/index.html");
const APP_CSS: &str = include_str!("../web/app.css");
const APP_JS: &str = include_str!("../web/app.js");

#[derive(Deserialize, Default)]
#[serde(default)]
struct IncomingOptions {
    colors: Option<u32>,
    precision: Option<f64>,
    min_area: Option<f64>,
    merge: Option<f64>,
    max_dim: Option<u32>,
    no_background: Option<bool>,
    monochrome: Option<bool>,
    hypotheses: Option<bool>,
    editability: Option<bool>,
    harmonize: Option<bool>,
    detect_strokes: Option<bool>,
    whiten_paper: Option<bool>,
    restore: Option<bool>,
    upscale: Option<UpscaleMode>,
    whole_shapes: Option<bool>,
    keep_aspect: Option<bool>,
    mode: Option<TraceMode>,
}

impl From<IncomingOptions> for OrisOptions {
    fn from(inc: IncomingOptions) -> Self {
        let mut opts = OrisOptions::default();
        if inc.colors.is_some() {
            opts.colors = inc.colors;
        }
        if inc.precision.is_some() {
            opts.precision = inc.precision;
        }
        if inc.min_area.is_some() {
            opts.min_area = inc.min_area;
        }
        if inc.merge.is_some() {
            opts.merge = inc.merge;
        }
        if let Some(v) = inc.max_dim {
            opts.max_dim = v;
        }
        if let Some(v) = inc.no_background {
            opts.no_background = v;
        }
        if let Some(v) = inc.monochrome {
            opts.monochrome = v;
        }
        if let Some(v) = inc.hypotheses {
            opts.hypotheses = v;
        }
        if inc.editability.is_some() {
            opts.editability = inc.editability;
        }
        if let Some(v) = inc.harmonize {
            opts.harmonize = v;
        }
        if let Some(v) = inc.detect_strokes {
            opts.detect_strokes = v;
        }
        if let Some(v) = inc.whiten_paper {
            opts.whiten_paper = v;
        }
        if let Some(v) = inc.restore {
            opts.restore = v;
        }
        if let Some(v) = inc.upscale {
            opts.upscale = v;
        }
        if let Some(v) = inc.whole_shapes {
            opts.whole_shapes = v;
        }
        if let Some(v) = inc.keep_aspect {
            opts.keep_aspect = v;
        }
        if let Some(v) = inc.mode {
            opts.mode = v;
        }
        opts
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct BulkStartRequest {
    options: IncomingOptions,
    export_to_folder: bool,
}

pub struct ServerHandle {
    pub port: u16,
    server: Arc<Server>,
}

impl ServerHandle {
    pub fn stop(&self) {
        self.server.unblock();
    }
}

pub fn start_server(state: Arc<AppState>, requested_port: u16) -> Result<ServerHandle, String> {
    let bind_addr = format!("127.0.0.1:{requested_port}");
    let server = Server::http(&bind_addr)
        .map_err(|e| format!("Failed to bind {bind_addr}: {e}"))?;
    let port = server
        .server_addr()
        .to_ip()
        .map(|a| a.port())
        .ok_or_else(|| "Unable to determine bound HTTP port".to_string())?;
    let server = Arc::new(server);

    for idx in 0..4 {
        let srv = Arc::clone(&server);
        let st = Arc::clone(&state);
        std::thread::Builder::new()
            .name(format!("oris-http-{idx}"))
            .spawn(move || {
                while let Ok(req) = srv.recv() {
                    handle_request(req, &st);
                }
            })
            .map_err(|e| format!("Failed spawning HTTP worker: {e}"))?;
    }

    Ok(ServerHandle { port, server })
}

fn handle_request(req: Request, state: &Arc<AppState>) {
    let raw_url = req.url().to_string();
    let (path, query) = match raw_url.split_once('?') {
        Some((p, q)) => (p, q),
        None => (raw_url.as_str(), ""),
    };
    let method = req.method().clone();

    if method == Method::Get && (path == "/" || path == "/index.html") {
        let html = INDEX_HTML.replace("{{ORIS_TOKEN}}", &state.token);
        let resp = Response::from_string(html)
            .with_header(header("Content-Type", "text/html; charset=utf-8"))
            .with_header(header("Cache-Control", "no-store"));
        let _ = req.respond(resp);
        return;
    }

    if method == Method::Get && path == "/app.css" {
        let resp = Response::from_string(APP_CSS)
            .with_header(header("Content-Type", "text/css; charset=utf-8"))
            .with_header(header("Cache-Control", "no-store"));
        let _ = req.respond(resp);
        return;
    }

    if method == Method::Get && path == "/app.js" {
        let resp = Response::from_string(APP_JS)
            .with_header(header("Content-Type", "application/javascript; charset=utf-8"))
            .with_header(header("Cache-Control", "no-store"));
        let _ = req.respond(resp);
        return;
    }

    if path.starts_with("/api/") {
        if !is_authorized(&req, query, &state.token) {
            respond_json_error(req, 401, "Unauthorized");
            return;
        }
        route_api(req, method, path, state);
        return;
    }

    respond_json_error(req, 404, "Not found");
}

fn route_api(mut req: Request, method: Method, path: &str, state: &Arc<AppState>) {
    match (method.clone(), path) {
        (Method::Get, "/api/status") => {
            respond_json(req, 200, &state.status());
        }
        (Method::Post, "/api/upload") => {
            let filename = req
                .headers()
                .iter()
                .find(|h| h.field.equiv("X-Filename"))
                .map(|h| percent_decode_header(h.value.as_str()))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "pasted-image.png".to_string());
            let body = read_body_bytes(&mut req, 64 * 1024 * 1024);
            match body {
                Ok(bytes) => match state.add_bytes(filename, bytes) {
                    Ok(item) => respond_json(req, 200, &item),
                    Err(e) => respond_json_error(req, 400, &e),
                },
                Err(e) => respond_json_error(req, 400, &e),
            }
        }
        (Method::Post, "/api/pick-files") => match state.run_dialog(DialogKind::PickFiles) {
            DialogResult::Files(paths) => {
                let added = state.add_paths(&paths);
                respond_json(req, 200, &serde_json::json!({ "added": added }));
            }
            _ => respond_json(req, 200, &serde_json::json!({ "added": [] })),
        },
        (Method::Post, "/api/pick-folder") => match state.run_dialog(DialogKind::PickFolder) {
            DialogResult::Folder(Some(folder)) => {
                let added = state.add_paths(std::slice::from_ref(&folder));
                respond_json(
                    req,
                    200,
                    &serde_json::json!({
                        "folder": folder.to_string_lossy(),
                        "added": added
                    }),
                );
            }
            _ => respond_json(
                req,
                200,
                &serde_json::json!({ "folder": null, "added": [] }),
            ),
        },
        (Method::Post, "/api/queue/clear") => {
            state.clear_queue(true);
            respond_json(req, 200, &state.status());
        }
        (Method::Post, "/api/bulk/start") => {
            let body_str = read_body_string(&mut req, 1024 * 1024).unwrap_or_default();
            let parsed: BulkStartRequest = serde_json::from_str(&body_str).unwrap_or_default();
            let opts: OrisOptions = parsed.options.into();
            let export_dir: Option<PathBuf> = if parsed.export_to_folder {
                match state.run_dialog(DialogKind::PickFolder) {
                    DialogResult::Folder(Some(dir)) => Some(dir),
                    _ => {
                        respond_json(req, 200, &serde_json::json!({ "cancelled": true }));
                        return;
                    }
                }
            } else {
                None
            };
            let export_dir_str = export_dir
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned());
            match state.start_bulk(opts, export_dir) {
                Ok(total) => respond_json(
                    req,
                    200,
                    &serde_json::json!({
                        "started": true,
                        "total": total,
                        "export_dir": export_dir_str
                    }),
                ),
                Err(e) => respond_json_error(req, 409, &e),
            }
        }
        (Method::Post, "/api/bulk/cancel") => {
            state.cancel_bulk();
            respond_json(req, 200, &serde_json::json!({ "cancelled": true }));
        }
        (Method::Post, "/api/bulk/export") => match state.run_dialog(DialogKind::PickFolder) {
            DialogResult::Folder(Some(dir)) => match state.export_all_traced(&dir) {
                Ok(count) => respond_json(
                    req,
                    200,
                    &serde_json::json!({
                        "exported_count": count,
                        "folder": dir.to_string_lossy()
                    }),
                ),
                Err(e) => respond_json_error(req, 500, &e),
            },
            _ => respond_json(req, 200, &serde_json::json!({ "cancelled": true })),
        },
        _ => {
            if let Some(rest) = path.strip_prefix("/api/items/") {
                let parts: Vec<&str> = rest.split('/').collect();
                let Ok(id) = parts[0].parse::<u64>() else {
                    respond_json_error(req, 400, "Invalid item id");
                    return;
                };
                match (method.clone(), parts.as_slice()) {
                    (Method::Get, [_, "image"]) => {
                        if let Some((bytes, mime)) = state.get_image(id) {
                            let resp = Response::from_data(bytes)
                                .with_header(header("Content-Type", mime))
                                .with_header(header("Cache-Control", "private, max-age=3600"));
                            let _ = req.respond(resp);
                        } else {
                            respond_json_error(req, 404, "Image not found");
                        }
                    }
                    (Method::Get, [_, "svg"]) => {
                        if let Some((_, svg)) = state.get_svg(id) {
                            let resp = Response::from_string(svg)
                                .with_header(header("Content-Type", "image/svg+xml; charset=utf-8"))
                                .with_header(header("Cache-Control", "no-store"));
                            let _ = req.respond(resp);
                        } else {
                            respond_json_error(req, 404, "SVG not traced yet");
                        }
                    }
                    (Method::Post, [_, "trace"]) => {
                        let body_str = read_body_string(&mut req, 1024 * 1024).unwrap_or_default();
                        let inc: IncomingOptions =
                            serde_json::from_str(&body_str).unwrap_or_default();
                        let opts: OrisOptions = inc.into();
                        match state.trace_item_single(id, &opts) {
                            Ok(tr) => respond_json(req, 200, &tr),
                            Err(e) => respond_json_error(req, 500, &e),
                        }
                    }
                    (Method::Post, [_, "remove"]) | (Method::Delete, [_]) => {
                        let removed = state.remove_item(id);
                        respond_json(req, 200, &serde_json::json!({ "removed": removed }));
                    }
                    _ => respond_json_error(req, 404, "Unknown item endpoint"),
                }
                return;
            }

            if let Some(id_str) = path.strip_prefix("/api/save-svg/") {
                if method == Method::Post {
                    let Ok(id) = id_str.parse::<u64>() else {
                        respond_json_error(req, 400, "Invalid item id");
                        return;
                    };
                    let Some((_, svg)) = state.get_svg(id) else {
                        respond_json_error(req, 404, "No SVG available to save");
                        return;
                    };
                    let default_name = state.default_svg_filename(id);
                    match state.run_dialog(DialogKind::SaveSvg { default_name }) {
                        DialogResult::Save(Some(out_path)) => {
                            if let Err(e) = std::fs::write(&out_path, &svg) {
                                respond_json_error(req, 500, &format!("Write failed: {e}"));
                            } else {
                                respond_json(
                                    req,
                                    200,
                                    &serde_json::json!({
                                        "saved_path": out_path.to_string_lossy()
                                    }),
                                );
                            }
                        }
                        _ => respond_json(req, 200, &serde_json::json!({ "cancelled": true })),
                    }
                    return;
                }
            }

            respond_json_error(req, 404, "Unknown API route");
        }
    }
}

fn is_authorized(req: &Request, query: &str, token: &str) -> bool {
    if let Some(hdr) = req
        .headers()
        .iter()
        .find(|h| h.field.equiv("X-Oris-Token"))
    {
        if hdr.value.as_str() == token {
            return true;
        }
    }
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == "token" && v == token {
                return true;
            }
        }
    }
    false
}

fn read_body_bytes(req: &mut Request, max_len: usize) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let mut limited = req.as_reader().take((max_len + 1) as u64);
    limited
        .read_to_end(&mut buf)
        .map_err(|e| format!("Failed reading request body: {e}"))?;
    if buf.len() > max_len {
        return Err("Payload exceeds maximum allowed size".into());
    }
    Ok(buf)
}

fn read_body_string(req: &mut Request, max_len: usize) -> Result<String, String> {
    let bytes = read_body_bytes(req, max_len)?;
    String::from_utf8(bytes).map_err(|e| format!("Invalid UTF-8 body: {e}"))
}

fn percent_decode_header(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn header(name: &str, val: &str) -> Header {
    Header::from_bytes(name.as_bytes(), val.as_bytes()).expect("valid HTTP header")
}

fn respond_json<T: serde::Serialize>(req: Request, status: u16, payload: &T) {
    let body = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string());
    let resp = Response::from_string(body)
        .with_status_code(StatusCode(status))
        .with_header(header("Content-Type", "application/json; charset=utf-8"))
        .with_header(header("Cache-Control", "no-store"));
    let _ = req.respond(resp);
}

fn respond_json_error(req: Request, status: u16, msg: &str) {
    respond_json(req, status, &serde_json::json!({ "error": msg }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use oris_vector_core::OrisEngine;
    use std::io::Write;
    use std::net::TcpStream;

    fn http_get(port: u16, path_and_query: &str, token: Option<&str>) -> (u16, String) {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let auth = token
            .map(|t| format!("X-Oris-Token: {t}\r\n"))
            .unwrap_or_default();
        let req = format!("GET {path_and_query} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n{auth}\r\n");
        stream.write_all(req.as_bytes()).unwrap();
        let mut raw = String::new();
        stream.read_to_string(&mut raw).unwrap();
        let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        (status, body.to_string())
    }

    #[test]
    fn http_api_requires_token_and_serves_samples() {
        let engine = Arc::new(OrisEngine::new(None, None));
        let state = AppState::new(engine, true);
        let srv = start_server(Arc::clone(&state), 0).unwrap();

        let (unauth_status, _) = http_get(srv.port, "/api/status", None);
        assert_eq!(unauth_status, 401);

        let (ok_status, body) = http_get(srv.port, "/api/status", Some(&state.token));
        assert_eq!(ok_status, 200);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["items"].as_array().unwrap().len(), 4);

        srv.stop();
    }
}
