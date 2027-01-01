use crate::audit::{audit_flipbook_with_blend, audit_take_dir};
use crate::export::roblox_luau;
use crate::gpu::{GpuContext, VFX_PRELUDE_WGSL};
use crate::pipeline::{ffmpeg_available, render_recipe, ASSET_PLACEHOLDER};
use crate::preview_app::BackgroundPreviewServer;
use crate::recipe::{
    list_presets, preset_recipe, BlendMode, ColorMode, CustomWgslConfig, EngineConfig, GridSpec,
    PlaybackMode, Recipe, StyleMode,
};
use crate::refine::auto_refine;
use crate::server::BackgroundFileServer;
use crate::takes::{list_takes, resolve_takes_root, TakeManifest};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

const PROTOCOL_VERSION: &str = "2024-11-05";

pub const SKILL_MD: &str = include_str!("../skills/roblox-vfx-flipbook/SKILL.md");

struct McpState {
    gpu: Option<GpuContext>,
    http_bridge: Option<BackgroundFileServer>,
    preview_server: Option<BackgroundPreviewServer>,
}

impl McpState {
    fn get_gpu(&mut self) -> Result<&GpuContext> {
        if self.gpu.is_none() {
            self.gpu = Some(GpuContext::new()?);
        }
        Ok(self.gpu.as_ref().unwrap())
    }

    fn get_http(&mut self) -> Result<&BackgroundFileServer> {
        if self.http_bridge.is_none() {
            self.http_bridge = Some(BackgroundFileServer::start()?);
        }
        Ok(self.http_bridge.as_ref().unwrap())
    }
}

pub fn run_stdio_server() -> Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut state = McpState {
        gpu: None,
        http_bridge: None,
        preview_server: None,
    };

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("[vfxengine-mcp] stdin read error: {e}");
                break;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                writeln!(out, "{err_resp}")?;
                out.flush()?;
                continue;
            }
        };

        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = req.get("params").cloned().unwrap_or(json!({}));

        if id.is_none() {
            continue;
        }
        let req_id = id.unwrap();

        let response = match dispatch(&mut state, method, &params) {
            Ok(result) => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": result
            }),
            Err(e) => json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": { "code": -32000, "message": e.to_string() }
            }),
        };

        writeln!(out, "{response}")?;
        out.flush()?;
    }

    Ok(())
}

fn dispatch(state: &mut McpState, method: &str, params: &Value) -> Result<Value> {
    match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {
                "tools": { "listChanged": false },
                "resources": { "subscribe": false, "listChanged": false }
            },
            "serverInfo": {
                "name": "vfxengine",
                "version": env!("CARGO_PKG_VERSION")
            }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_definitions() })),
        "tools/call" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or(json!({}));
            match call_tool(state, name, &args) {
                Ok(val) => Ok(json!({ "content": tool_content(val)?, "isError": false })),
                Err(e) => Ok(json!({
                    "content": [{ "type": "text", "text": format!("Error: {e}") }],
                    "isError": true
                })),
            }
        }
        "resources/list" => Ok(json!({
            "resources": [
                {
                    "uri": "vfxengine://skill",
                    "name": "Roblox VFX Flipbook AI Skill (V4)",
                    "description": "Best practices for generating smooth, daylight-readable Roblox ParticleEmitter flipbooks with vfxengine V4.",
                    "mimeType": "text/markdown"
                },
                {
                    "uri": "vfxengine://wgsl-prelude",
                    "name": "WGSL Smooth VFX Prelude",
                    "description": "Full WGSL source of vfx_prelude.wgsl (OKLab, noise_loop2, curl2, domain_warp2, SDFs, blackbody).",
                    "mimeType": "text/plain"
                }
            ]
        })),
        "resources/read" => {
            let uri = params.get("uri").and_then(|v| v.as_str()).unwrap_or("");
            match uri {
                "vfxengine://skill" => Ok(json!({
                    "contents": [{ "uri": uri, "mimeType": "text/markdown", "text": SKILL_MD }]
                })),
                "vfxengine://wgsl-prelude" => Ok(json!({
                    "contents": [{ "uri": uri, "mimeType": "text/plain", "text": VFX_PRELUDE_WGSL }]
                })),
                _ => Err(anyhow!("Unknown resource URI '{uri}'")),
            }
        }
        _ => Err(anyhow!("Unsupported MCP method '{method}'")),
    }
}

/// Sends each payload once: scripts as raw text, images as MCP image blocks, the rest as compact JSON.
fn tool_content(mut val: Value) -> Result<Value> {
    if let Some(obj) = val.as_object_mut() {
        if let Some(data) = obj.remove("image_png_base64") {
            return Ok(json!([
                { "type": "image", "data": data, "mimeType": "image/png" },
                { "type": "text", "text": serde_json::to_string(obj)? }
            ]));
        }
        if let Some(Value::String(script)) = obj.remove("luau") {
            let mut blocks = vec![json!({ "type": "text", "text": script })];
            if !obj.is_empty() {
                blocks.push(json!({ "type": "text", "text": serde_json::to_string(obj)? }));
            }
            return Ok(Value::Array(blocks));
        }
    }
    Ok(json!([{ "type": "text", "text": serde_json::to_string(&val)? }]))
}

/// Recipe from `take_dir`, inline `recipe` or `preset`, in that order.
fn recipe_from_args(args: &Value) -> Result<Recipe> {
    if let Some(dir) = args.get("take_dir").and_then(|v| v.as_str()) {
        let p = Path::new(dir).join("recipe.json");
        let text = std::fs::read_to_string(&p)
            .map_err(|e| anyhow!("Failed to read '{}': {e}", p.display()))?;
        Ok(serde_json::from_str(&text)?)
    } else if let Some(rv) = args.get("recipe") {
        Ok(serde_json::from_value(rv.clone())?)
    } else if let Some(p) = args.get("preset").and_then(|v| v.as_str()) {
        preset_recipe(p)
    } else {
        Err(anyhow!("Provide 'take_dir', 'recipe' or 'preset'"))
    }
}

fn call_tool(state: &mut McpState, name: &str, args: &Value) -> Result<Value> {
    match name {
        "vfx_doctor" => Ok(match state.get_gpu() {
            Ok(gpu) => json!({
                "healthy": true,
                "gpu": gpu.info,
                "ffmpeg_available": ffmpeg_available(),
                "version": env!("CARGO_PKG_VERSION"),
                "presets_count": list_presets().len()
            }),
            Err(e) => json!({
                "healthy": false,
                "gpu": Value::Null,
                "gpu_error": format!("{e:#}"),
                "hints": [
                    "Update GPU drivers or install Vulkan drivers (Linux: mesa-vulkan-drivers).",
                    "Set VFXENGINE_BACKEND=dx12|vulkan|metal|gl or VFXENGINE_ADAPTER=fallback."
                ],
                "ffmpeg_available": ffmpeg_available(),
                "version": env!("CARGO_PKG_VERSION"),
                "presets_count": list_presets().len()
            }),
        }),
        "vfx_list_presets" => Ok(json!({ "presets": list_presets() })),
        "vfx_render_preset" => {
            let preset = args
                .get("preset")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing required argument 'preset'"))?;
            let mut recipe = preset_recipe(preset)?;
            if let Some(g) = args.get("grid").and_then(|v| v.as_str()) {
                recipe.grid = GridSpec::parse_str(g)?;
            }
            if let Some(s) = args.get("atlas_size").and_then(|v| v.as_u64()) {
                recipe.atlas_size = s as u32;
            }
            if let Some(seed) = args.get("seed").and_then(|v| v.as_u64()) {
                recipe.seed = seed as u32;
            }
            if let Some(m) = args.get("playback").and_then(|v| v.as_str()) {
                recipe.playback = PlaybackMode::parse_str(m)?;
            }
            if let Some(st) = args.get("style").and_then(|v| v.as_str()) {
                recipe.style = StyleMode::parse_str(st)?;
            }
            if let Some(cm) = args.get("color_mode").and_then(|v| v.as_str()) {
                recipe.color_mode = ColorMode::parse_str(cm)?;
            }
            if let Some(af) = args.get("auto_frame").and_then(|v| v.as_bool()) {
                recipe.post.auto_frame = af;
            }
            if let Some(tr) = args.get("trim_empty_frames").and_then(|v| v.as_bool()) {
                recipe.post.trim_empty_frames = tr;
            }
            let c1 = args.get("color").and_then(|v| v.as_str());
            let c2 = args.get("color2").and_then(|v| v.as_str());
            recipe.apply_color_overrides(c1, c2)?;
            let out_dir = args
                .get("out_dir")
                .and_then(|v| v.as_str())
                .map(PathBuf::from);
            let gpu = state.get_gpu()?;
            let res = render_recipe(gpu, &recipe, out_dir.as_deref())?;
            Ok(serde_json::to_value(res)?)
        }
        "vfx_render_recipe" => {
            let recipe_val = args
                .get("recipe")
                .ok_or_else(|| anyhow!("Missing required argument 'recipe'"))?;
            let recipe: Recipe = serde_json::from_value(recipe_val.clone())?;
            let out_dir = args
                .get("out_dir")
                .and_then(|v| v.as_str())
                .map(PathBuf::from);
            let gpu = state.get_gpu()?;
            let res = render_recipe(gpu, &recipe, out_dir.as_deref())?;
            Ok(serde_json::to_value(res)?)
        }
        "vfx_render_wgsl" => {
            let source = args
                .get("source")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing required argument 'source'"))?;
            let name = args
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("custom_wgsl_vfx");
            let grid = match args.get("grid").and_then(|v| v.as_str()) {
                Some(g) => GridSpec::parse_str(g)?,
                None => GridSpec::Grid8x8,
            };
            let atlas_size = args
                .get("atlas_size")
                .and_then(|v| v.as_u64())
                .unwrap_or(1024) as u32;
            let playback = match args.get("playback").and_then(|v| v.as_str()) {
                Some(m) => PlaybackMode::parse_str(m)?,
                None => PlaybackMode::OneShot,
            };
            let style = match args.get("style").and_then(|v| v.as_str()) {
                Some(st) => StyleMode::parse_str(st)?,
                None => StyleMode::Realistic,
            };
            let mut params = [0.0f32; 16];
            if let Some(arr) = args.get("params").and_then(|v| v.as_array()) {
                for (i, val) in arr.iter().take(16).enumerate() {
                    params[i] = val.as_f64().unwrap_or(0.0) as f32;
                }
            }
            let recipe = Recipe {
                name: name.to_string(),
                seed: args.get("seed").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                output_kind: crate::recipe::OutputKind::Flipbook,
                grid,
                atlas_size,
                allow_oversize: false,
                fps: args.get("fps").and_then(|v| v.as_f64()).unwrap_or(30.0) as f32,
                playback,
                blend: crate::recipe::BlendMode::PremultipliedFire,
                style,
                color_mode: ColorMode::Baked,
                palette: crate::recipe::default_palette(),
                engine: EngineConfig::CustomWgsl(CustomWgslConfig {
                    source: Some(source.to_string()),
                    file: None,
                    params,
                    ssaa: 2,
                    motion_blur_samples: 3,
                    border_margin: 0.08,
                }),
                post: crate::recipe::PostConfig::default(),
                roblox: crate::recipe::RobloxEmitterConfig::default(),
            };
            let out_dir = args
                .get("out_dir")
                .and_then(|v| v.as_str())
                .map(PathBuf::from);
            let gpu = state.get_gpu()?;
            let res = render_recipe(gpu, &recipe, out_dir.as_deref())?;
            Ok(serde_json::to_value(res)?)
        }
        "vfx_audit_flipbook" => {
            if let Some(dir) = args.get("take_dir").and_then(|v| v.as_str()) {
                return Ok(serde_json::to_value(audit_take_dir(Path::new(dir))?)?);
            }
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Provide 'take_dir' or 'path'"))?;
            let grid = match args.get("grid").and_then(|v| v.as_str()) {
                Some(g) => GridSpec::parse_str(g)?,
                None => GridSpec::Grid8x8,
            };
            let playback = match args.get("playback").and_then(|v| v.as_str()) {
                Some(m) => PlaybackMode::parse_str(m)?,
                None => PlaybackMode::OneShot,
            };
            let blend = match args.get("blend").and_then(|v| v.as_str()) {
                Some(b) => BlendMode::parse_str(b)?,
                None => BlendMode::PremultipliedFire,
            };
            let img = image::open(path)?.to_rgba8();
            let report = audit_flipbook_with_blend(&img, grid, playback, blend);
            Ok(serde_json::to_value(report)?)
        }
        "vfx_export_roblox_luau" => {
            let asset_id = args.get("asset_id").and_then(|v| v.as_str());
            let kind = args
                .get("kind")
                .and_then(|v| v.as_str())
                .unwrap_or("ability");
            let recipe = recipe_from_args(args)?;
            let luau = match kind {
                "emitter" => roblox_luau::generate_roblox_luau(&recipe, asset_id),
                "ability" => roblox_luau::generate_roblox_ability_luau(&recipe, asset_id),
                "rbxmx" => {
                    roblox_luau::generate_rbxmx(&recipe, asset_id.unwrap_or(ASSET_PLACEHOLDER))
                }
                other => {
                    return Err(anyhow!(
                        "Unknown kind '{other}'. Use emitter, ability, or rbxmx."
                    ))
                }
            };
            Ok(json!({ "kind": kind, "luau": luau }))
        }
        "vfx_get_preset_recipe" => {
            let preset = args
                .get("preset")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing required argument 'preset'"))?;
            Ok(json!({ "recipe": preset_recipe(preset)? }))
        }
        "vfx_inspect_take" => {
            let dir = args
                .get("take_dir")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing required argument 'take_dir'"))?;
            let view = args
                .get("view")
                .and_then(|v| v.as_str())
                .unwrap_or("vision_board");
            let file = match view {
                "vision_board" => "preview_board.png",
                "contact_sheet" => "contact_sheet.png",
                "daylight" => "preview_daylight.png",
                "flipbook" => "flipbook.png",
                other => {
                    return Err(anyhow!(
                        "Unknown view '{other}'. Use vision_board, contact_sheet, daylight, or flipbook."
                    ))
                }
            };
            let p = Path::new(dir).join(file);
            let bytes =
                std::fs::read(&p).map_err(|e| anyhow!("Failed to read '{}': {e}", p.display()))?;
            Ok(json!({
                "path": p.to_string_lossy(),
                "view": view,
                "image_png_base64": roblox_luau::encode_base64(&bytes)
            }))
        }
        "vfx_get_editable_preview_luau" => {
            if let Some(dir_s) = args.get("take_dir").and_then(|v| v.as_str()) {
                let p = Path::new(dir_s).join("roblox_editable_preview.luau");
                let text = std::fs::read_to_string(&p)
                    .map_err(|e| anyhow!("Failed to read '{}': {e}", p.display()))?;
                Ok(json!({ "path": p.to_string_lossy(), "luau": text }))
            } else if let Some(preset) = args.get("preset").and_then(|v| v.as_str()) {
                let recipe = preset_recipe(preset)?;
                let gpu = state.get_gpu()?;
                let res = render_recipe(gpu, &recipe, None)?;
                let text = std::fs::read_to_string(&res.manifest.roblox_editable_preview_path)?;
                Ok(json!({ "path": res.manifest.roblox_editable_preview_path, "luau": text }))
            } else {
                Err(anyhow!("Provide either 'take_dir' or 'preset'"))
            }
        }
        "vfx_list_takes" => {
            let root = args.get("root").and_then(|v| v.as_str()).map(Path::new);
            let takes = list_takes(&resolve_takes_root(root))?;
            Ok(json!({ "takes": takes }))
        }
        "vfx_serve_file" => {
            let path = args
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Missing required argument 'path'"))?;
            let url = state.get_http()?.register(Path::new(path))?;
            Ok(json!({
                "url": url,
                "path": path,
                "note": "Pass this localhost URL directly to Roblox_Studio/upload_image."
            }))
        }
        "vfx_auto_refine" => {
            let rec: Recipe = if let Some(rv) = args.get("recipe") {
                serde_json::from_value(rv.clone())?
            } else if let Some(p) = args.get("preset").and_then(|v| v.as_str()) {
                preset_recipe(p)?
            } else {
                return Err(anyhow!("Provide either 'preset' or 'recipe'"));
            };
            let rounds = args.get("rounds").and_then(|v| v.as_u64()).unwrap_or(3) as u32;
            let target = args
                .get("target_score")
                .and_then(|v| v.as_u64())
                .unwrap_or(92) as u32;
            let out_dir = args
                .get("out_dir")
                .and_then(|v| v.as_str())
                .map(PathBuf::from);
            let gpu = state.get_gpu()?;
            let (report, winner) = auto_refine(gpu, &rec, rounds, target, out_dir.as_deref())?;
            Ok(json!({ "report": report, "winner": winner }))
        }
        "vfx_start_preview_app" => {
            let requested = args.get("dir").and_then(|v| v.as_str()).map(Path::new);
            let server = match state.preview_server.take() {
                Some(s) => {
                    if requested.is_some() {
                        s.set_root_dir(resolve_takes_root(requested));
                    }
                    s
                }
                None => BackgroundPreviewServer::start(resolve_takes_root(requested))?,
            };
            let out = json!({
                "url": server.url.clone(),
                "dir": server.root_dir().to_string_lossy(),
                "note": "Interactive Live Roblox ParticleEmitter Web Sandbox is running on localhost."
            });
            state.preview_server = Some(server);
            Ok(out)
        }
        "vfx_ab_editable_preview_luau" => {
            let dir_a = PathBuf::from(
                args.get("take_a")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("Missing 'take_a'"))?,
            );
            let dir_b = PathBuf::from(
                args.get("take_b")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("Missing 'take_b'"))?,
            );
            let rec_a: Recipe =
                serde_json::from_str(&std::fs::read_to_string(dir_a.join("recipe.json"))?)?;
            let rec_b: Recipe =
                serde_json::from_str(&std::fs::read_to_string(dir_b.join("recipe.json"))?)?;
            let man_a: TakeManifest =
                serde_json::from_str(&std::fs::read_to_string(dir_a.join("manifest.json"))?)?;
            let man_b: TakeManifest =
                serde_json::from_str(&std::fs::read_to_string(dir_b.join("manifest.json"))?)?;
            let img_a = image::open(dir_a.join("flipbook.png"))?.to_rgba8();
            let img_b = image::open(dir_b.join("flipbook.png"))?.to_rgba8();
            let luau = roblox_luau::generate_ab_editable_preview_luau(
                &img_a,
                &rec_a,
                man_a.audit_score,
                man_a.lineiness_score,
                &img_b,
                &rec_b,
                man_b.audit_score,
                man_b.lineiness_score,
            );
            Ok(json!({ "luau": luau }))
        }
        other => Err(anyhow!("Unknown tool '{other}'")),
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "vfx_doctor",
            "description": "Check GPU adapter, wgpu backend, fallback status, and ffmpeg availability.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "vfx_list_presets",
            "description": "List all curated Roblox VFX presets (flipbook, beam/trail strip, decal) (coupled_vfx, sim3d, fluid2d, volumetric3d, field_vfx, layered).",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "vfx_render_preset",
            "description": "Render a curated smooth Roblox flipbook preset on GPU with optional style (realistic|stylized_anime|painterly_ink), tintable mode, auto_frame, and trim_empty_frames.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": { "type": "string" },
                    "grid": { "type": "string" },
                    "atlas_size": { "type": "integer" },
                    "seed": { "type": "integer" },
                    "color": { "type": "string" },
                    "color2": { "type": "string" },
                    "playback": { "type": "string", "enum": ["oneshot", "loop", "pingpong"] },
                    "style": { "type": "string", "enum": ["realistic", "stylized_anime", "painterly_ink"] },
                    "color_mode": { "type": "string", "enum": ["baked", "tintable"] },
                    "auto_frame": { "type": "boolean" },
                    "trim_empty_frames": { "type": "boolean" },
                    "out_dir": { "type": "string" }
                },
                "required": ["preset"]
            }
        },
        {
            "name": "vfx_render_recipe",
            "description": "Render a full typed vfxengine V4 JSON recipe (coupled_vfx, sim3d, fluid2d, volumetric3d, field_vfx, custom_wgsl, or layered).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "recipe": { "type": "object" },
                    "out_dir": { "type": "string" }
                },
                "required": ["recipe"]
            }
        },
        {
            "name": "vfx_render_wgsl",
            "description": "Compile and render a custom WGSL snippet defining `fn vfx_sample(uv: vec2<f32>, t: f32, frame_idx: u32, p: CustomParams) -> vec4<f32>`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "source": { "type": "string" },
                    "grid": { "type": "string" },
                    "atlas_size": { "type": "integer" },
                    "playback": { "type": "string", "enum": ["oneshot", "loop", "pingpong"] },
                    "style": { "type": "string", "enum": ["realistic", "stylized_anime", "painterly_ink"] },
                    "params": { "type": "array", "items": { "type": "number" }, "maxItems": 16 },
                    "seed": { "type": "integer" },
                    "fps": { "type": "number" },
                    "out_dir": { "type": "string" }
                },
                "required": ["source"]
            }
        },
        {
            "name": "vfx_audit_flipbook",
            "description": "Run anti-lineiness, daylight visibility, border clip, temporal smoothness, and Roblox mobile budget checks on a take directory (preferred, uses its recipe) or any flipbook PNG.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "take_dir": { "type": "string" },
                    "path": { "type": "string" },
                    "blend": { "type": "string", "enum": ["premultiplied_fire", "additive", "alpha"] },
                    "grid": { "type": "string" },
                    "playback": { "type": "string", "enum": ["oneshot", "loop", "pingpong"] }
                }
            }
        },
        {
            "name": "vfx_export_roblox_luau",
            "description": "Generate a Roblox Studio Luau script (`emitter` single ParticleEmitter `ability` client module, or `rbxmx` model XML).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": { "type": "string" },
                    "recipe": { "type": "object" },
                    "take_dir": { "type": "string" },
                    "asset_id": { "type": "string" },
                    "kind": { "type": "string", "enum": ["emitter", "ability", "rbxmx"] }
                }
            }
        },
        {
            "name": "vfx_get_editable_preview_luau",
            "description": "Return a self-contained zero-upload Roblox Studio EditableImage preview Luau script (Zstd+Base64) to pass directly to Roblox_Studio/execute_luau.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "take_dir": { "type": "string" },
                    "preset": { "type": "string" }
                }
            }
        },
        {
            "name": "vfx_get_preset_recipe",
            "description": "Return the full JSON recipe of a preset, ready to edit and pass to vfx_render_recipe or vfx_auto_refine.",
            "inputSchema": {
                "type": "object",
                "properties": { "preset": { "type": "string" } },
                "required": ["preset"]
            }
        },
        {
            "name": "vfx_inspect_take",
            "description": "Return a take's PNG inline (vision_board, contact_sheet, daylight or flipbook) so the agent can look at the render.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "take_dir": { "type": "string" },
                    "view": { "type": "string", "enum": ["vision_board", "contact_sheet", "daylight", "flipbook"] }
                },
                "required": ["take_dir"]
            }
        },
        {
            "name": "vfx_list_takes",
            "description": "List saved versioned VFX flipbook takes sorted newest first.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "root": { "type": "string" }
                }
            }
        },
        {
            "name": "vfx_serve_file",
            "description": "Serve a local PNG over http://127.0.0.1:<port>/... so Roblox_Studio/upload_image can upload it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "vfx_auto_refine",
            "description": "Iteratively render, audit (lineiness, thickness mass hierarchy, daylight visibility, border clip), adjust parameters, and return the best refined flipbook take.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "preset": { "type": "string" },
                    "recipe": { "type": "object" },
                    "rounds": { "type": "integer" },
                    "target_score": { "type": "integer" },
                    "out_dir": { "type": "string" }
                }
            }
        },
        {
            "name": "vfx_start_preview_app",
            "description": "Launch the interactive Live Roblox ParticleEmitter Web Sandbox on localhost (with A/B split, live ColorSequence tinting, Onion-Skin, Thickness Heatmap, and Vision Board viewer).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dir": { "type": "string" }
                }
            }
        },
        {
            "name": "vfx_ab_editable_preview_luau",
            "description": "Generate a side-by-side 3D A/B zero-upload EditableImage comparator Luau script for two take directories in Roblox Studio.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "take_a": { "type": "string" },
                    "take_b": { "type": "string" }
                },
                "required": ["take_a", "take_b"]
            }
        }
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_content_sends_each_payload_once() {
        let script = tool_content(json!({ "kind": "ability", "luau": "print(1)" })).unwrap();
        assert_eq!(script[0]["text"], "print(1)");
        assert!(!script[1]["text"].as_str().unwrap().contains("print(1)"));

        let image =
            tool_content(json!({ "view": "daylight", "image_png_base64": "AAAA" })).unwrap();
        assert_eq!(image[0]["type"], "image");
        assert!(!image[1]["text"].as_str().unwrap().contains("AAAA"));
    }

    #[test]
    fn every_listed_tool_is_dispatched() {
        let mut state = McpState {
            gpu: None,
            http_bridge: None,
            preview_server: None,
        };
        for tool in tool_definitions().as_array().unwrap() {
            let name = tool["name"].as_str().unwrap();
            // Invalid arguments on purpose: we only care that the name is routed.
            if matches!(
                name,
                "vfx_doctor" | "vfx_start_preview_app" | "vfx_list_takes" | "vfx_list_presets"
            ) {
                continue;
            }
            let err = call_tool(&mut state, name, &json!({}))
                .unwrap_err()
                .to_string();
            assert!(!err.starts_with("Unknown tool"), "{name} is not dispatched");
        }
    }

    #[test]
    fn skill_resource_is_embedded() {
        assert!(SKILL_MD.contains("vfxengine"));
    }
}
