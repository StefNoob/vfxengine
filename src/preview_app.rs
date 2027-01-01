use crate::gpu::GpuContext;
use crate::pipeline::render_recipe;
use crate::recipe::Recipe;
use crate::refine::auto_refine;
use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use serde_json::json;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use tiny_http::{Header, Method, Response, Server};

const PREVIEW_HTML: &str = include_str!("assets/preview_app.html");
const MAX_POST_BODY_BYTES: usize = 2 * 1024 * 1024;
const MAX_SCAN_DEPTH: usize = 4;

fn safe_rel_segment(s: &str) -> bool {
    if s.is_empty() || s.contains('\\') || s.contains('/') || s.contains('\0') {
        return false;
    }
    let p = Path::new(s);
    let mut comps = p.components();
    matches!(
        (comps.next(), comps.next()),
        (Some(Component::Normal(_)), None)
    )
}

/// Strict RFC 3986 percent-decoder rejecting malformed hex escapes and NUL bytes.
pub fn percent_decode(input: &str) -> std::result::Result<String, &'static str> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err("truncated percent escape");
                }
                let hi = (bytes[i + 1] as char).to_digit(16).ok_or("invalid hex")?;
                let lo = (bytes[i + 2] as char).to_digit(16).ok_or("invalid hex")?;
                let b = ((hi << 4) | lo) as u8;
                if b == 0 {
                    return Err("nul byte not allowed");
                }
                out.push(b);
                i += 3;
            }
            0 => return Err("nul byte not allowed"),
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| "invalid utf-8")
}

/// Validates that the HTTP `Host` header belongs strictly to loopback (`127.0.0.1`, `localhost`, `[::1]`)
/// to block DNS rebinding attacks against local POST render/refine endpoints.
pub fn is_valid_localhost_host(host: &str) -> bool {
    let h = host.trim().to_ascii_lowercase();
    if h.is_empty() {
        return false;
    }
    if let Some(rest) = h.strip_prefix("[::1]") {
        return rest.is_empty()
            || rest
                .strip_prefix(':')
                .map(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
                .unwrap_or(false);
    }
    let name = match h.split_once(':') {
        Some((n, port)) => {
            if port.is_empty() || !port.chars().all(|c| c.is_ascii_digit()) {
                return false;
            }
            n
        }
        None => h.as_str(),
    };
    name == "127.0.0.1" || name == "localhost"
}

fn is_allowed_extension(p: &Path) -> bool {
    matches!(
        p.extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .as_deref(),
        Some("png" | "gif" | "mp4" | "json" | "luau" | "rbxmx")
    )
}

/// Safely resolves a percent-encoded relative folder (supporting nested `foo_refine%2Fround_1`)
/// and single filename strictly inside `root`, verifying canonicalized containment (blocks `..`,
/// `%2e%2e`, backslashes, disallowed extensions, and symlink escapes).
pub fn resolve_safe_take_file(
    root: &Path,
    encoded_folder: &str,
    encoded_file: &str,
) -> Option<PathBuf> {
    let folder = percent_decode(encoded_folder).ok()?;
    let file = percent_decode(encoded_file).ok()?;
    if folder.is_empty() || !safe_rel_segment(&file) {
        return None;
    }
    let mut rel_dir = PathBuf::new();
    for seg in folder.split('/') {
        if !safe_rel_segment(seg) {
            return None;
        }
        rel_dir.push(seg);
    }
    let fp = root.join(rel_dir).join(&file);
    if !is_allowed_extension(&fp) {
        return None;
    }
    let canon_root = std::fs::canonicalize(root).ok()?;
    let canon_fp = std::fs::canonicalize(&fp).ok()?;
    if !canon_fp.starts_with(&canon_root) || !canon_fp.is_file() {
        return None;
    }
    Some(canon_fp)
}

fn relative_folder_under(root: &Path, take_dir: &Path) -> Option<String> {
    let canon_root = std::fs::canonicalize(root).ok()?;
    let canon_dir = std::fs::canonicalize(take_dir).ok()?;
    let rel = canon_dir.strip_prefix(&canon_root).ok()?;
    let s = rel.to_string_lossy().replace('\\', "/");
    let trimmed = s.trim_matches('/').to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

fn scan_takes_recursive(root: &Path, dir: &Path, depth: usize, out: &mut Vec<serde_json::Value>) {
    if depth > MAX_SCAN_DEPTH {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let mp = path.join("manifest.json");
        if mp.is_file() {
            if let Ok(txt) = std::fs::read_to_string(&mp) {
                if let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&txt) {
                    if let (Some(obj), Some(folder)) =
                        (val.as_object_mut(), relative_folder_under(root, &path))
                    {
                        obj.insert("_folder".to_string(), json!(folder));
                        out.push(val);
                    }
                }
            }
        }
        scan_takes_recursive(root, &path, depth + 1, out);
    }
}

pub fn scan_takes_json(root: &Path) -> String {
    let mut out = Vec::new();
    scan_takes_recursive(root, root, 0, &mut out);
    out.sort_by(|a, b| {
        let ta = a.get("created_unix").and_then(|v| v.as_u64()).unwrap_or(0);
        let tb = b.get("created_unix").and_then(|v| v.as_u64()).unwrap_or(0);
        tb.cmp(&ta)
    });
    serde_json::to_string(&out).unwrap_or_else(|_| "[]".to_string())
}

fn content_type(p: &Path) -> &'static [u8] {
    match p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => b"image/png",
        Some("gif") => b"image/gif",
        Some("mp4") => b"video/mp4",
        Some("json") => b"application/json",
        Some("luau" | "rbxmx") => b"text/plain; charset=utf-8",
        _ => b"application/octet-stream",
    }
}

fn json_response(status: u16, body: String, no_store: bool) -> Response<std::io::Cursor<Vec<u8>>> {
    let ct = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    let mut resp = Response::from_string(body)
        .with_status_code(status)
        .with_header(ct);
    if no_store {
        let cc = Header::from_bytes(&b"Cache-Control"[..], &b"no-store"[..]).unwrap();
        resp = resp.with_header(cc);
    }
    resp
}

#[derive(Deserialize)]
struct RenderApiReq {
    recipe: Recipe,
    #[serde(default)]
    out_name: Option<String>,
}

#[derive(Deserialize)]
struct RefineApiReq {
    recipe: Recipe,
    #[serde(default)]
    rounds: Option<u32>,
    #[serde(default)]
    target_score: Option<u32>,
}

struct ServerShared {
    root: RwLock<PathBuf>,
    gpu: Mutex<Option<GpuContext>>,
}

impl ServerShared {
    fn new(dir: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            root: RwLock::new(dir),
            gpu: Mutex::new(None),
        })
    }

    fn current_root(&self) -> PathBuf {
        self.root
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| PathBuf::from("takes"))
    }
}

fn read_request_body_capped(req: &mut tiny_http::Request, limit: usize) -> Result<String> {
    use std::io::Read;
    let mut buf = Vec::new();
    req.as_reader()
        .take((limit + 1) as u64)
        .read_to_end(&mut buf)?;
    if buf.len() > limit {
        return Err(anyhow!("Request body exceeds {} bytes limit", limit));
    }
    Ok(String::from_utf8(buf)?)
}

fn handle_request(mut req: tiny_http::Request, shared: Arc<ServerShared>) {
    // Reject non-loopback Host headers (DNS rebinding mitigation)
    if let Some(host_hdr) = req
        .headers()
        .iter()
        .find(|h| h.field.equiv("Host"))
        .map(|h| h.value.as_str())
    {
        if !is_valid_localhost_host(host_hdr) {
            let _ = req.respond(json_response(
                403,
                json!({ "ok": false, "error": "Forbidden Host header" }).to_string(),
                true,
            ));
            return;
        }
    }

    let root = shared.current_root();
    let method = req.method().clone();
    let path_only = req.url().split('?').next().unwrap_or("/").to_string();

    if path_only == "/" || path_only == "/index.html" {
        if method != Method::Get {
            let _ = req.respond(Response::from_string("method not allowed").with_status_code(405));
            return;
        }
        let ct =
            Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..]).unwrap();
        let _ = req.respond(Response::from_string(PREVIEW_HTML).with_header(ct));
        return;
    }

    if path_only == "/api/takes" {
        if method != Method::Get {
            let _ = req.respond(json_response(
                405,
                json!({ "ok": false, "error": "Method not allowed" }).to_string(),
                true,
            ));
            return;
        }
        let _ = req.respond(json_response(200, scan_takes_json(&root), true));
        return;
    }

    if let Some(encoded_folder) = path_only.strip_prefix("/api/recipe/") {
        if method != Method::Get {
            let _ = req.respond(json_response(
                405,
                json!({ "ok": false, "error": "Method not allowed" }).to_string(),
                true,
            ));
            return;
        }
        if let Some(fp) = resolve_safe_take_file(&root, encoded_folder, "recipe.json") {
            if let Ok(text) = std::fs::read_to_string(&fp) {
                let _ = req.respond(json_response(200, text, true));
                return;
            }
        }
        let _ = req.respond(json_response(
            404,
            json!({ "error": "recipe.json not found" }).to_string(),
            true,
        ));
        return;
    }

    if let Some(rest) = path_only.strip_prefix("/api/file/") {
        if method != Method::Get {
            let _ = req.respond(Response::from_string("method not allowed").with_status_code(405));
            return;
        }
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() == 2 {
            if let Some(fp) = resolve_safe_take_file(&root, parts[0], parts[1]) {
                if let Ok(bytes) = std::fs::read(&fp) {
                    let ct = Header::from_bytes(&b"Content-Type"[..], content_type(&fp)).unwrap();
                    let _ = req.respond(Response::from_data(bytes).with_header(ct));
                    return;
                }
            }
        }
        let _ = req.respond(Response::from_string("not found").with_status_code(404));
        return;
    }

    if path_only == "/api/render" {
        if method != Method::Post {
            let _ = req.respond(json_response(
                405,
                json!({ "ok": false, "error": "POST required" }).to_string(),
                true,
            ));
            return;
        }
        let body = match read_request_body_capped(&mut req, MAX_POST_BODY_BYTES) {
            Ok(b) => b,
            Err(e) => {
                let _ = req.respond(json_response(
                    400,
                    json!({ "ok": false, "error": e.to_string() }).to_string(),
                    true,
                ));
                return;
            }
        };
        let parsed: RenderApiReq = match serde_json::from_str(&body) {
            Ok(v) => v,
            Err(e) => {
                let _ = req.respond(json_response(
                    400,
                    json!({ "ok": false, "error": format!("Invalid render JSON: {e}") })
                        .to_string(),
                    true,
                ));
                return;
            }
        };

        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let slug = match parsed.out_name.as_deref() {
            Some(s) if safe_rel_segment(s) => s.to_string(),
            _ => format!("{}_{}", crate::takes::slugify(&parsed.recipe.name), ts),
        };
        let out_dir = root.join(&slug);

        let result = (|| -> Result<serde_json::Value> {
            let mut guard = shared
                .gpu
                .lock()
                .map_err(|_| anyhow!("GPU context lock poisoned"))?;
            if guard.is_none() {
                *guard = Some(GpuContext::new()?);
            }
            let gpu = guard.as_ref().unwrap();
            let res = render_recipe(gpu, &parsed.recipe, Some(&out_dir))?;
            let folder = relative_folder_under(&root, Path::new(&res.manifest.dir))
                .unwrap_or_else(|| slug.clone());
            let mut man_val = serde_json::to_value(&res.manifest)?;
            if let Some(obj) = man_val.as_object_mut() {
                obj.insert("_folder".to_string(), json!(folder));
            }
            Ok(json!({
                "ok": true,
                "folder": folder,
                "manifest": man_val,
                "audit": res.audit,
                "total_ms": res.total_ms
            }))
        })();

        match result {
            Ok(val) => {
                let _ = req.respond(json_response(200, val.to_string(), true));
            }
            Err(e) => {
                let _ = req.respond(json_response(
                    500,
                    json!({ "ok": false, "error": e.to_string() }).to_string(),
                    true,
                ));
            }
        }
        return;
    }

    if path_only == "/api/refine" {
        if method != Method::Post {
            let _ = req.respond(json_response(
                405,
                json!({ "ok": false, "error": "POST required" }).to_string(),
                true,
            ));
            return;
        }
        let body = match read_request_body_capped(&mut req, MAX_POST_BODY_BYTES) {
            Ok(b) => b,
            Err(e) => {
                let _ = req.respond(json_response(
                    400,
                    json!({ "ok": false, "error": e.to_string() }).to_string(),
                    true,
                ));
                return;
            }
        };
        let parsed: RefineApiReq = match serde_json::from_str(&body) {
            Ok(v) => v,
            Err(e) => {
                let _ = req.respond(json_response(
                    400,
                    json!({ "ok": false, "error": format!("Invalid refine JSON: {e}") })
                        .to_string(),
                    true,
                ));
                return;
            }
        };

        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let refine_root = root.join(format!(
            "{}_refine_{}",
            crate::takes::slugify(&parsed.recipe.name),
            ts
        ));
        let rounds = parsed.rounds.unwrap_or(3).clamp(1, 5);
        let target = parsed.target_score.unwrap_or(92).clamp(60, 100);

        let result = (|| -> Result<serde_json::Value> {
            let mut guard = shared
                .gpu
                .lock()
                .map_err(|_| anyhow!("GPU context lock poisoned"))?;
            if guard.is_none() {
                *guard = Some(GpuContext::new()?);
            }
            let gpu = guard.as_ref().unwrap();
            let (report, winner) =
                auto_refine(gpu, &parsed.recipe, rounds, target, Some(&refine_root))?;
            let folder =
                relative_folder_under(&root, Path::new(&winner.manifest.dir)).unwrap_or_default();
            let mut man_val = serde_json::to_value(&winner.manifest)?;
            if let Some(obj) = man_val.as_object_mut() {
                obj.insert("_folder".to_string(), json!(folder));
            }
            Ok(json!({
                "ok": true,
                "folder": folder,
                "report": report,
                "manifest": man_val,
                "audit": winner.audit
            }))
        })();

        match result {
            Ok(val) => {
                let _ = req.respond(json_response(200, val.to_string(), true));
            }
            Err(e) => {
                let _ = req.respond(json_response(
                    500,
                    json!({ "ok": false, "error": e.to_string() }).to_string(),
                    true,
                ));
            }
        }
        return;
    }

    let _ = req.respond(Response::from_string("not found").with_status_code(404));
}

pub fn serve_preview_blocking(dir: &Path, port: u16, open_browser: bool) -> Result<()> {
    let root_dir = crate::util::ensure_abs_dir(dir)
        .with_context(|| format!("Cannot create takes directory '{}'", dir.display()))?;
    let addr = format!("127.0.0.1:{port}");
    let server = match Server::http(&addr) {
        Ok(s) => s,
        Err(e) if port != 0 => {
            eprintln!(
                "[vfxengine] Port {port} busy or unavailable ({e}); switching to a free port."
            );
            Server::http("127.0.0.1:0")
                .map_err(|e2| anyhow!("Failed to bind 127.0.0.1 on a free port: {e2}"))?
        }
        Err(e) => return Err(anyhow!("Failed to bind {addr}: {e}")),
    };
    let actual_port = server
        .server_addr()
        .to_ip()
        .map(|a| a.port())
        .unwrap_or(port);
    let url = format!("http://127.0.0.1:{actual_port}/");
    println!("vfxengine V4 Live Roblox Sandbox: {url}");
    println!("Serving takes from: {}", root_dir.display());
    println!("Press Ctrl+C to stop.");

    if open_browser {
        crate::util::open_in_browser(&url);
    }

    let shared = ServerShared::new(root_dir);
    for req in server.incoming_requests() {
        let s = Arc::clone(&shared);
        thread::spawn(move || handle_request(req, s));
    }
    Ok(())
}

pub struct BackgroundPreviewServer {
    pub url: String,
    shared: Arc<ServerShared>,
}

impl BackgroundPreviewServer {
    pub fn start(dir: PathBuf) -> Result<Self> {
        let server = Server::http("127.0.0.1:0")
            .map_err(|e| anyhow!("Failed to start live preview server: {e}"))?;
        let port = server
            .server_addr()
            .to_ip()
            .map(|a| a.port())
            .ok_or_else(|| anyhow!("Failed to read preview server port"))?;
        let url = format!("http://127.0.0.1:{port}/");
        let dir = crate::util::ensure_abs_dir(&dir).unwrap_or(dir);
        let shared = ServerShared::new(dir);
        let shared_bg = Arc::clone(&shared);

        thread::spawn(move || {
            for req in server.incoming_requests() {
                let s = Arc::clone(&shared_bg);
                thread::spawn(move || handle_request(req, s));
            }
        });

        Ok(Self { url, shared })
    }

    /// Hot-switches the served takes directory on subsequent MCP `vfx_start_preview_app` calls.
    pub fn set_root_dir(&self, dir: PathBuf) {
        if let Ok(mut guard) = self.shared.root.write() {
            *guard = dir;
        }
    }

    pub fn root_dir(&self) -> PathBuf {
        self.shared.current_root()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_decode_handles_nested_and_rejects_malformed_and_nul() {
        assert_eq!(
            percent_decode("foo_refine%2Fround_1").unwrap(),
            "foo_refine/round_1"
        );
        assert_eq!(percent_decode("my%20take").unwrap(), "my take");
        assert!(percent_decode("bad%2").is_err());
        assert!(percent_decode("bad%ZZ").is_err());
        assert!(percent_decode("nul%00byte").is_err());
    }

    #[test]
    fn localhost_host_header_validation_blocks_dns_rebinding() {
        assert!(is_valid_localhost_host("127.0.0.1:7860"));
        assert!(is_valid_localhost_host("127.0.0.1"));
        assert!(is_valid_localhost_host("localhost:7860"));
        assert!(is_valid_localhost_host("LOCALHOST"));
        assert!(is_valid_localhost_host("[::1]:7860"));
        assert!(is_valid_localhost_host("[::1]"));

        assert!(!is_valid_localhost_host("evil.com"));
        assert!(!is_valid_localhost_host("127.0.0.1.evil.com:7860"));
        assert!(!is_valid_localhost_host("localhost.attacker.test"));
        assert!(!is_valid_localhost_host("127.0.0.1:abc"));
        assert!(!is_valid_localhost_host(""));
    }

    #[test]
    fn resolve_safe_take_file_allows_nested_and_blocks_traversal_and_bad_ext() {
        let base = std::env::temp_dir().join("vfxengine_test_preview_sec");
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("takes");
        let nested = root.join("fx_refine").join("round_1");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("flipbook.png"), b"pngdata").unwrap();
        std::fs::write(nested.join("recipe.json"), b"{}").unwrap();
        std::fs::write(nested.join("secret.txt"), b"nope").unwrap();
        std::fs::write(base.join("outside.png"), b"outside").unwrap();

        // Nested encoded folder works
        let ok_png = resolve_safe_take_file(&root, "fx_refine%2Fround_1", "flipbook.png");
        assert!(ok_png.is_some());
        let ok_json = resolve_safe_take_file(&root, "fx_refine%2Fround_1", "recipe.json");
        assert!(ok_json.is_some());

        // Disallowed extension rejected
        assert!(resolve_safe_take_file(&root, "fx_refine%2Fround_1", "secret.txt").is_none());

        // Path traversal variants rejected
        assert!(resolve_safe_take_file(&root, "..", "outside.png").is_none());
        assert!(resolve_safe_take_file(&root, "%2e%2e", "outside.png").is_none());
        assert!(resolve_safe_take_file(&root, "fx_refine%2F..%2F..", "outside.png").is_none());
        assert!(resolve_safe_take_file(&root, "fx_refine\\..\\..", "outside.png").is_none());
        assert!(resolve_safe_take_file(&root, "fx_refine", "..%2Foutside.png").is_none());

        // Symlink escape check (if OS privileges allow creating symlink, ensure it is rejected)
        #[cfg(windows)]
        let sym_ok =
            std::os::windows::fs::symlink_file(base.join("outside.png"), nested.join("escape.png"))
                .is_ok();
        #[cfg(unix)]
        let sym_ok =
            std::os::unix::fs::symlink(base.join("outside.png"), nested.join("escape.png")).is_ok();
        if sym_ok {
            assert!(
                resolve_safe_take_file(&root, "fx_refine%2Fround_1", "escape.png").is_none(),
                "symlink escaping root must be rejected by canonicalize containment"
            );
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn scan_takes_json_discovers_nested_refine_rounds() {
        let base = std::env::temp_dir().join("vfxengine_test_scan_nested");
        let _ = std::fs::remove_dir_all(&base);
        let r1 = base.join("fire_refine").join("round_1");
        std::fs::create_dir_all(&r1).unwrap();
        std::fs::write(
            r1.join("manifest.json"),
            r#"{"name":"fire","created_unix":100,"audit_score":95}"#,
        )
        .unwrap();

        let json_str = scan_takes_json(&base);
        let arr: Vec<serde_json::Value> = serde_json::from_str(&json_str).unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["_folder"].as_str(), Some("fire_refine/round_1"));

        let _ = std::fs::remove_dir_all(&base);
    }
}
