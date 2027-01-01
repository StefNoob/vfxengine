use anyhow::{anyhow, Context, Result};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use tiny_http::{Header, Request, Response, Server};

const ALLOWED_EXTENSIONS: &[&str] = &["png", "gif", "mp4", "json", "luau", "rbxmx", "html"];
const MAX_REGISTERED_FILES: usize = 256;

/// Returns true only for safe VFX asset/export extensions allowed by the local HTTP bridge.
pub fn is_allowed_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|ext| {
            let lower = ext.to_ascii_lowercase();
            ALLOWED_EXTENSIONS.iter().any(|&a| a == lower)
        })
        .unwrap_or(false)
}

fn is_localhost_origin(origin: &str) -> bool {
    let lower = origin.trim().to_ascii_lowercase();
    for prefix in [
        "http://127.0.0.1",
        "http://localhost",
        "https://127.0.0.1",
        "https://localhost",
    ] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            if rest.is_empty() || rest.starts_with(':') {
                return true;
            }
        }
    }
    false
}

fn attach_localhost_cors<R: std::io::Read>(mut resp: Response<R>, req: &Request) -> Response<R> {
    if let Some(origin_hdr) = req
        .headers()
        .iter()
        .find(|h| h.field.as_str().as_str().eq_ignore_ascii_case("origin"))
    {
        let origin_val = origin_hdr.value.as_str();
        if is_localhost_origin(origin_val) {
            if let Ok(acao) =
                Header::from_bytes(&b"Access-Control-Allow-Origin"[..], origin_val.as_bytes())
            {
                resp = resp.with_header(acao);
            }
            if let Ok(vary) = Header::from_bytes(&b"Vary"[..], &b"Origin"[..]) {
                resp = resp.with_header(vary);
            }
        }
    }
    resp
}

/// Blocking single-file HTTP server for CLI `vfxengine serve`.
pub fn serve_file_blocking(file: &Path, port: u16) -> Result<()> {
    if !is_allowed_extension(file) {
        return Err(anyhow!(
            "Disallowed file extension for '{}'; allowed: {}",
            file.display(),
            ALLOWED_EXTENSIONS.join(", ")
        ));
    }
    let abs = std::fs::canonicalize(file)
        .with_context(|| format!("Cannot find file '{}'", file.display()))?;
    if !abs.is_file() {
        return Err(anyhow!("'{}' is not a regular file", abs.display()));
    }
    let bytes = std::fs::read(&abs)?;
    let addr = format!("127.0.0.1:{port}");
    let server = Server::http(&addr).map_err(|e| anyhow!("Failed to bind {addr}: {e}"))?;
    let actual_port = server
        .server_addr()
        .to_ip()
        .map(|a| a.port())
        .unwrap_or(port);
    let fname = abs
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("flipbook.png");
    let url = format!("http://127.0.0.1:{actual_port}/{fname}");
    println!("{url}");

    for request in server.incoming_requests() {
        let ct = Header::from_bytes(&b"Content-Type"[..], content_type(&abs)).unwrap();
        let resp =
            attach_localhost_cors(Response::from_data(bytes.clone()).with_header(ct), &request);
        let _ = request.respond(resp);
    }
    Ok(())
}

struct FileRegistry {
    map: HashMap<String, PathBuf>,
    order: VecDeque<String>,
    next_id: u64,
}

impl FileRegistry {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            next_id: 1,
        }
    }

    fn insert_bounded(&mut self, abs: PathBuf, ext: &str) -> String {
        let id = format!("asset_{}.{}", self.next_id, ext);
        self.next_id += 1;
        self.map.insert(id.clone(), abs);
        self.order.push_back(id.clone());
        while self.order.len() > MAX_REGISTERED_FILES {
            if let Some(evicted) = self.order.pop_front() {
                self.map.remove(&evicted);
            }
        }
        id
    }
}

/// Shared background HTTP bridge used by the MCP server to serve assets to Roblox Studio.
pub struct BackgroundFileServer {
    port: u16,
    registry: Arc<Mutex<FileRegistry>>,
}

impl BackgroundFileServer {
    pub fn start() -> Result<Self> {
        let server = Server::http("127.0.0.1:0")
            .map_err(|e| anyhow!("Failed to start local HTTP bridge: {e}"))?;
        let port = server
            .server_addr()
            .to_ip()
            .map(|a| a.port())
            .ok_or_else(|| anyhow!("Failed to read bound port"))?;
        let registry = Arc::new(Mutex::new(FileRegistry::new()));
        let reg_bg = Arc::clone(&registry);

        thread::spawn(move || {
            for req in server.incoming_requests() {
                let raw_url = req.url().split('?').next().unwrap_or("/");
                let key = raw_url.trim_start_matches('/');
                let path_opt = reg_bg.lock().ok().and_then(|r| r.map.get(key).cloned());
                if let Some(p) = path_opt {
                    match std::fs::read(&p) {
                        Ok(data) => {
                            let ct =
                                Header::from_bytes(&b"Content-Type"[..], content_type(&p)).unwrap();
                            let resp = attach_localhost_cors(
                                Response::from_data(data).with_header(ct),
                                &req,
                            );
                            let _ = req.respond(resp);
                        }
                        Err(_) => {
                            let _ = req
                                .respond(Response::from_string("read error").with_status_code(500));
                        }
                    }
                } else {
                    let _ = req.respond(Response::from_string("not found").with_status_code(404));
                }
            }
        });

        Ok(Self { port, registry })
    }

    pub fn register(&self, path: &Path) -> Result<String> {
        if !is_allowed_extension(path) {
            return Err(anyhow!(
                "Disallowed file extension for '{}'; allowed: {}",
                path.display(),
                ALLOWED_EXTENSIONS.join(", ")
            ));
        }
        let abs = std::fs::canonicalize(path)
            .with_context(|| format!("File not found: '{}'", path.display()))?;
        if !abs.is_file() {
            return Err(anyhow!("'{}' is not a regular file", abs.display()));
        }
        if !is_allowed_extension(&abs) {
            return Err(anyhow!(
                "Resolved path '{}' has a disallowed extension",
                abs.display()
            ));
        }
        let ext = abs
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_else(|| "png".to_string());
        let mut reg = self
            .registry
            .lock()
            .map_err(|_| anyhow!("HTTP bridge lock poisoned"))?;
        let id = reg.insert_bounded(abs, &ext);
        Ok(format!("http://127.0.0.1:{}/{id}", self.port))
    }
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
        Some("luau") => b"text/plain; charset=utf-8",
        Some("rbxmx") => b"application/xml; charset=utf-8",
        Some("html") => b"text/html; charset=utf-8",
        _ => b"application/octet-stream",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_disallowed_extensions_and_allows_vfx_assets() {
        for ok in [
            "flipbook.png",
            "preview.GIF",
            "preview.mp4",
            "audit.json",
            "roblox_ability.luau",
            "roblox_model.rbxmx",
            "index.html",
        ] {
            assert!(is_allowed_extension(Path::new(ok)), "should allow {ok}");
        }
        for bad in [
            "main.rs",
            "vfxengine.exe",
            ".env",
            "secrets.txt",
            "script.ps1",
        ] {
            assert!(!is_allowed_extension(Path::new(bad)), "should reject {bad}");
        }

        let srv = BackgroundFileServer::start().expect("start bridge");
        assert!(
            srv.register(Path::new("src/main.rs")).is_err(),
            "BackgroundFileServer must reject .rs files"
        );
        assert!(
            srv.register(Path::new("Cargo.toml")).is_err(),
            "BackgroundFileServer must reject .toml files"
        );
    }

    #[test]
    fn registry_evicts_fifo_past_max_capacity() {
        let mut reg = FileRegistry::new();
        let first_id = reg.insert_bounded(PathBuf::from("a.png"), "png");
        for i in 0..MAX_REGISTERED_FILES {
            reg.insert_bounded(PathBuf::from(format!("f_{i}.png")), "png");
        }
        assert_eq!(reg.map.len(), MAX_REGISTERED_FILES);
        assert!(
            !reg.map.contains_key(&first_id),
            "oldest entry must be evicted FIFO"
        );
    }

    #[test]
    fn localhost_origin_validation_blocks_external_origins() {
        assert!(is_localhost_origin("http://127.0.0.1:7860"));
        assert!(is_localhost_origin("http://localhost:3000"));
        assert!(!is_localhost_origin("https://evil.com"));
        assert!(!is_localhost_origin("http://localhost.evil.com"));
    }
}
