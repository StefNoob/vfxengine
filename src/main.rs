mod audit;
mod export;
mod gpu;
mod mcp;
mod pipeline;
mod preview_app;
mod recipe;
mod refine;
mod server;
mod takes;
mod util;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "vfxengine",
    version,
    about = "Cross-device GPU VFX flipbook engine for Roblox Studio and AI agents (V4)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect GPU adapter, wgpu backend, and ffmpeg status
    Doctor {
        #[arg(long)]
        json: bool,
    },
    /// List all curated Roblox VFX presets
    Presets {
        #[arg(long)]
        json: bool,
    },
    /// Render a full JSON recipe file
    Render {
        recipe: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Quickly render a preset with optional overrides
    Quick {
        preset: String,
        #[arg(long)]
        grid: Option<String>,
        #[arg(long)]
        size: Option<u32>,
        #[arg(long)]
        seed: Option<u32>,
        #[arg(long)]
        color: Option<String>,
        #[arg(long)]
        color2: Option<String>,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long)]
        style: Option<String>,
        #[arg(long)]
        color_mode: Option<String>,
        #[arg(long)]
        auto_frame: bool,
        #[arg(long)]
        trim: bool,
        #[arg(long)]
        no_mp4: bool,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Automatically refine a preset or recipe JSON until audit targets are met
    Refine {
        input: String,
        #[arg(long, default_value_t = 3)]
        rounds: u32,
        #[arg(long, default_value_t = 92)]
        target: u32,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        json: bool,
        /// Exit with code 2 when the target score is not met
        #[arg(long)]
        strict: bool,
    },
    /// Launch the interactive Live Roblox ParticleEmitter Web Sandbox
    Preview {
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long, default_value_t = 7860)]
        port: u16,
        #[arg(long)]
        open: bool,
    },
    /// Generate a zero-upload side-by-side 3D A/B EditableImage Luau comparator
    AbLuau {
        take_a: PathBuf,
        take_b: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Render a custom WGSL shader snippet with vfx_prelude.wgsl
    Shader {
        file: PathBuf,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        params: Option<String>,
        #[arg(long, default_value = "8x8")]
        grid: String,
        #[arg(long, default_value_t = 1024)]
        size: u32,
        #[arg(long, default_value = "oneshot")]
        mode: String,
        #[arg(long)]
        style: Option<String>,
        #[arg(long)]
        seed: Option<u32>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Audit an existing flipbook PNG for lineiness, thickness hierarchy, daylight vis & mobile budget
    Audit {
        image: PathBuf,
        #[arg(long, default_value = "8x8")]
        grid: String,
        #[arg(long, default_value = "oneshot")]
        mode: String,
        /// premultiplied_fire | additive | alpha (ignored when auditing a take directory)
        #[arg(long, default_value = "premultiplied_fire")]
        blend: String,
        #[arg(long)]
        json: bool,
        /// Exit with code 2 when the audit does not pass
        #[arg(long)]
        strict: bool,
    },
    /// Manage saved versioned takes
    Takes {
        #[command(subcommand)]
        action: TakesAction,
    },
    /// Serve a flipbook PNG on 127.0.0.1 for Roblox Studio upload_image
    Serve {
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value_t = 0)]
        port: u16,
    },
    /// Run native stdio JSON-RPC 2.0 MCP server for AI agents
    Mcp,
    /// Print or install the embedded AI Agent Skill (SKILL.md)
    Skill {
        /// Install into ~/.claude/skills/roblox-vfx-flipbook/SKILL.md (or under --dir)
        #[arg(long)]
        install: bool,
        /// Custom parent skills directory (implies installation)
        #[arg(long)]
        dir: Option<PathBuf>,
    },
    /// Print ready-to-paste MCP server JSON config (Claude Code, Cursor, Antigravity)
    McpConfig {
        /// Use `npx -y vfxengine` instead of the current executable path
        #[arg(long)]
        npx: bool,
    },
}

#[derive(Subcommand)]
enum TakesAction {
    List {
        #[arg(long)]
        root: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    Show {
        id: String,
        #[arg(long)]
        root: Option<PathBuf>,
    },
    Restore {
        id: String,
        #[arg(long)]
        to: PathBuf,
        #[arg(long)]
        root: Option<PathBuf>,
    },
    /// Delete all but the newest N takes
    Prune {
        #[arg(long)]
        keep: usize,
        #[arg(long)]
        root: Option<PathBuf>,
    },
}

fn print_render_summary(res: &pipeline::RenderResult, as_json: bool) -> Result<()> {
    if as_json {
        println!("{}", serde_json::to_string_pretty(res)?);
        return Ok(());
    }
    let m = &res.manifest;
    let a = &res.audit;
    println!(
        "Rendered '{}' ({} | {} | {} {} @ {}px) in {:.0}ms (sim {:.0}ms | frame {:.0}ms | post {:.0}ms | export {:.0}ms)",
        m.name,
        m.engine,
        m.style,
        m.color_mode,
        m.grid,
        m.atlas_size,
        res.total_ms,
        res.sim_ms,
        res.frame_ms,
        res.post_ms,
        res.export_ms
    );
    println!(
        "Audit: {} ({}/100) | line={:.1} | mass={:.0} | neg_space={:.0} | daylight={:.0} | border={} | mobile={} | passed={}",
        a.grade,
        a.score,
        a.lineiness_score,
        a.thickness.mass_hierarchy_score,
        a.negative_space_score,
        a.daylight_visibility_score,
        a.border.max_border_alpha,
        a.mobile_budget.cost_tier,
        a.passed
    );
    for issue in &a.issues {
        println!(
            "  [{}] {}: {}",
            issue.severity.to_uppercase(),
            issue.code,
            issue.message
        );
    }
    println!("Take dir: {}", m.dir);
    println!("  flipbook:         {}", m.flipbook_path);
    println!("  contact_sheet:    {}", m.contact_sheet_path);
    println!("  vision_board:     {}", m.preview_board_path);
    println!("  preview_daylight: {}", m.preview_daylight_path);
    println!("  roblox_ability:   {}", m.roblox_ability_luau_path);
    println!("  editable_preview: {}", m.roblox_editable_preview_path);
    Ok(())
}

fn load_recipe_or_preset(input: &str) -> Result<recipe::Recipe> {
    let p = Path::new(input);
    if p.exists() {
        let text = std::fs::read_to_string(p)
            .with_context(|| format!("Failed to read recipe '{}'", p.display()))?;
        Ok(serde_json::from_str(&text)
            .with_context(|| format!("Invalid JSON recipe in '{}'", p.display()))?)
    } else {
        recipe::preset_recipe(input)
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.cmd {
        Commands::Doctor { json } => {
            let gpu_res = gpu::GpuContext::new();
            let has_ffmpeg = pipeline::ffmpeg_available();
            let presets_count = recipe::list_presets().len();
            let (healthy, gpu_json, err_str) = match &gpu_res {
                Ok(g) => (
                    true,
                    serde_json::to_value(&g.info)?,
                    serde_json::Value::Null,
                ),
                Err(e) => (
                    false,
                    serde_json::Value::Null,
                    serde_json::Value::String(format!("{e:#}")),
                ),
            };
            if json {
                let out = serde_json::json!({
                    "healthy": healthy,
                    "version": env!("CARGO_PKG_VERSION"),
                    "os": std::env::consts::OS,
                    "arch": std::env::consts::ARCH,
                    "gpu": gpu_json,
                    "gpu_error": err_str,
                    "ffmpeg_available": has_ffmpeg,
                    "presets_count": presets_count,
                    "takes_dir": takes::resolve_takes_root(None).to_string_lossy(),
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!(
                    "vfxengine V4 v{} ({}-{})",
                    env!("CARGO_PKG_VERSION"),
                    std::env::consts::OS,
                    std::env::consts::ARCH
                );
                match &gpu_res {
                    Ok(g) => {
                        println!("GPU Adapter:   {} ({})", g.info.name, g.info.device_type);
                        println!(
                            "Backend:       {} (fallback={})",
                            g.info.backend, g.info.is_fallback
                        );
                        println!("Driver:        {} {}", g.info.driver, g.info.driver_info);
                        println!(
                            "Max Storage:   {} MB",
                            g.info.max_storage_buffer_binding_size / (1024 * 1024)
                        );
                    }
                    Err(e) => {
                        println!("GPU Adapter:   NOT AVAILABLE ({e:#})");
                        println!("Hints:");
                        println!("  - Update your GPU driver or install Vulkan drivers (Linux: mesa-vulkan-drivers / vulkan-tools).");
                        println!("  - Force a backend: set VFXENGINE_BACKEND=dx12 (Windows), vulkan, metal (macOS) or gl.");
                        println!("  - Force software adapter: set VFXENGINE_ADAPTER=fallback.");
                    }
                }
                println!(
                    "ffmpeg:        {}",
                    if has_ffmpeg {
                        "available (MP4 export enabled)"
                    } else {
                        "not found (optional: PNG/GIF/Luau still work)"
                    }
                );
                println!("Presets:       {presets_count}");
            }
        }
        Commands::Presets { json } => {
            let list = recipe::list_presets();
            if json {
                println!("{}", serde_json::to_string_pretty(&list)?);
            } else {
                for p in list {
                    println!(
                        "{:<26} {:<13} {:<5} {:<8} {}",
                        p.name, p.engine, p.default_grid, p.playback, p.description
                    );
                }
            }
        }
        Commands::Render {
            recipe: path,
            out,
            json,
        } => {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("Failed to read recipe '{}'", path.display()))?;
            let rec: recipe::Recipe = serde_json::from_str(&text)
                .with_context(|| format!("Invalid JSON recipe in '{}'", path.display()))?;
            let gpu = gpu::GpuContext::new()?;
            let res = pipeline::render_recipe(&gpu, &rec, out.as_deref())?;
            print_render_summary(&res, json)?;
        }
        Commands::Quick {
            preset,
            grid,
            size,
            seed,
            color,
            color2,
            mode,
            style,
            color_mode,
            auto_frame,
            trim,
            no_mp4,
            out,
            json,
        } => {
            let mut rec = recipe::preset_recipe(&preset)?;
            if let Some(g) = grid {
                rec.grid = recipe::GridSpec::parse_str(&g)?;
            }
            if let Some(s) = size {
                rec.atlas_size = s;
            }
            if let Some(s) = seed {
                rec.seed = s;
            }
            if let Some(m) = mode {
                rec.playback = recipe::PlaybackMode::parse_str(&m)?;
            }
            if let Some(st) = style {
                rec.style = recipe::StyleMode::parse_str(&st)?;
            }
            if let Some(cm) = color_mode {
                rec.color_mode = recipe::ColorMode::parse_str(&cm)?;
            }
            if auto_frame {
                rec.post.auto_frame = true;
            }
            if trim {
                rec.post.trim_empty_frames = true;
            }
            if no_mp4 {
                rec.post.skip_mp4 = true;
            }
            rec.apply_color_overrides(color.as_deref(), color2.as_deref())?;
            let gpu = gpu::GpuContext::new()?;
            let res = pipeline::render_recipe(&gpu, &rec, out.as_deref())?;
            print_render_summary(&res, json)?;
        }
        Commands::Refine {
            input,
            rounds,
            target,
            out,
            json,
            strict,
        } => {
            let rec = load_recipe_or_preset(&input)?;
            let gpu = gpu::GpuContext::new()?;
            let (report, winner) = refine::auto_refine(&gpu, &rec, rounds, target, out.as_deref())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &serde_json::json!({ "report": report, "winner": winner })
                    )?
                );
            } else {
                println!(
                    "Auto-Refine: {} -> {} (best round {}/{}, target_met={})",
                    report.initial_score,
                    report.best_score,
                    report.best_round,
                    report.rounds.len(),
                    report.target_met
                );
                for rd in &report.rounds {
                    println!(
                        "  Round {}: {} ({}/100) line={:.1} mass={:.0} neg={:.0} day={:.0} | {}",
                        rd.round,
                        rd.grade,
                        rd.score,
                        rd.lineiness,
                        rd.mass_hierarchy,
                        rd.negative_space,
                        rd.daylight_vis,
                        rd.adjustments.join("; ")
                    );
                }
                println!("Winner: {}", report.best_dir);
            }
            if strict && !report.target_met {
                std::process::exit(2);
            }
        }
        Commands::Preview { dir, port, open } => {
            let dir = takes::resolve_takes_root(dir.as_deref());
            preview_app::serve_preview_blocking(&dir, port, open)?;
        }
        Commands::AbLuau {
            take_a,
            take_b,
            out,
        } => {
            let rec_a: recipe::Recipe =
                serde_json::from_str(&std::fs::read_to_string(take_a.join("recipe.json"))?)?;
            let rec_b: recipe::Recipe =
                serde_json::from_str(&std::fs::read_to_string(take_b.join("recipe.json"))?)?;
            let man_a: takes::TakeManifest =
                serde_json::from_str(&std::fs::read_to_string(take_a.join("manifest.json"))?)?;
            let man_b: takes::TakeManifest =
                serde_json::from_str(&std::fs::read_to_string(take_b.join("manifest.json"))?)?;
            let img_a = image::open(take_a.join("flipbook.png"))?.to_rgba8();
            let img_b = image::open(take_b.join("flipbook.png"))?.to_rgba8();
            let luau = export::roblox_luau::generate_ab_editable_preview_luau(
                &img_a,
                &rec_a,
                man_a.audit_score,
                man_a.lineiness_score,
                &img_b,
                &rec_b,
                man_b.audit_score,
                man_b.lineiness_score,
            );
            std::fs::write(&out, luau)?;
            println!(
                "Wrote A/B Roblox Studio preview script to {}",
                out.display()
            );
        }
        Commands::Shader {
            file,
            name,
            params,
            grid,
            size,
            mode,
            style,
            seed,
            out,
            json,
        } => {
            let src = std::fs::read_to_string(&file)
                .with_context(|| format!("Failed to read WGSL file '{}'", file.display()))?;
            let mut p_arr = [0.0f32; 16];
            if let Some(pj) = params {
                let v: Vec<f32> = serde_json::from_str(&pj)
                    .context("--params must be a JSON array of floats, e.g. [1.0, 0.5]")?;
                for (i, val) in v.iter().take(16).enumerate() {
                    p_arr[i] = *val;
                }
            }
            let default_name = file
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("custom_shader")
                .to_string();
            let style_mode = match style {
                Some(ref s) => recipe::StyleMode::parse_str(s)?,
                None => recipe::StyleMode::Realistic,
            };
            let rec = recipe::Recipe {
                name: name.unwrap_or(default_name),
                seed: seed.unwrap_or(0),
                output_kind: recipe::OutputKind::Flipbook,
                grid: recipe::GridSpec::parse_str(&grid)?,
                atlas_size: size,
                allow_oversize: false,
                fps: 30.0,
                playback: recipe::PlaybackMode::parse_str(&mode)?,
                blend: recipe::BlendMode::PremultipliedFire,
                style: style_mode,
                color_mode: recipe::ColorMode::Baked,
                palette: recipe::default_palette(),
                engine: recipe::EngineConfig::CustomWgsl(recipe::CustomWgslConfig {
                    source: Some(src),
                    file: None,
                    params: p_arr,
                    ssaa: 2,
                    motion_blur_samples: 3,
                    border_margin: 0.08,
                }),
                post: recipe::PostConfig {
                    bloom_strength: 0.55,
                    bloom_threshold: 0.62,
                    bloom_radius: 7,
                    exposure: 1.2,
                    border_margin: 0.08,
                    alpha_bleed_px: 16,
                    ..recipe::PostConfig::default()
                },
                roblox: recipe::RobloxEmitterConfig::default(),
            };
            let gpu = gpu::GpuContext::new()?;
            let res = pipeline::render_recipe(&gpu, &rec, out.as_deref())?;
            print_render_summary(&res, json)?;
        }
        Commands::Audit {
            image: img_path,
            grid,
            mode,
            blend,
            json,
            strict,
        } => {
            let report = if img_path.is_dir() {
                audit::audit_take_dir(&img_path)?
            } else {
                let img = image::open(&img_path)
                    .with_context(|| format!("Failed to open image '{}'", img_path.display()))?
                    .to_rgba8();
                audit::audit_flipbook_with_blend(
                    &img,
                    recipe::GridSpec::parse_str(&grid)?,
                    recipe::PlaybackMode::parse_str(&mode)?,
                    recipe::BlendMode::parse_str(&blend)?,
                )
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Audit: {} ({}/100) | line={:.1} | mass={:.0} | neg_space={:.0} | daylight={:.0} | mobile={}",
                    report.grade,
                    report.score,
                    report.lineiness_score,
                    report.thickness.mass_hierarchy_score,
                    report.negative_space_score,
                    report.daylight_visibility_score,
                    report.mobile_budget.cost_tier
                );
                for issue in &report.issues {
                    println!(
                        "  [{}] {}: {}",
                        issue.severity.to_uppercase(),
                        issue.code,
                        issue.message
                    );
                }
            }
            if strict && !report.passed {
                std::process::exit(2);
            }
        }
        Commands::Takes { action } => match action {
            TakesAction::List { root, json } => {
                let root = takes::resolve_takes_root(root.as_deref());
                let list = takes::list_takes(&root)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&list)?);
                } else if list.is_empty() {
                    println!("No takes found under {}", root.display());
                } else {
                    for t in list {
                        println!(
                            "{:<30} {:<11} {:<12} {:<4} {:>3}/100 ({}) line={:.1} mass={:.0}",
                            t.take_id,
                            t.engine,
                            t.style,
                            t.grid,
                            t.audit_score,
                            t.audit_grade,
                            t.lineiness_score,
                            t.mass_hierarchy_score
                        );
                    }
                }
            }
            TakesAction::Show { id, root } => {
                let root = takes::resolve_takes_root(root.as_deref());
                let m = takes::load_take(&root, &id)?;
                println!("{}", serde_json::to_string_pretty(&m)?);
            }
            TakesAction::Prune { keep, root } => {
                let root = takes::resolve_takes_root(root.as_deref());
                let report = takes::prune_takes(&root, keep)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
            TakesAction::Restore { id, to, root } => {
                let root = takes::resolve_takes_root(root.as_deref());
                let m = takes::load_take(&root, &id)?;
                let src_dir = Path::new(&m.dir);
                std::fs::create_dir_all(&to)?;
                for fname in [
                    "flipbook.png",
                    "contact_sheet.png",
                    "preview_board.png",
                    "preview_daylight.png",
                    "preview.gif",
                    "preview_slow.gif",
                    "roblox_emitter.luau",
                    "roblox_ability.luau",
                    "roblox_editable_preview.luau",
                    "roblox_model.rbxmx",
                    "flowmap.png",
                    "normal_map.png",
                    "preview.mp4",
                    "audit.json",
                    "recipe.json",
                    "manifest.json",
                ] {
                    let s = src_dir.join(fname);
                    if s.exists() {
                        std::fs::copy(&s, to.join(fname))?;
                    }
                }
                println!("Restored take '{id}' to {}", to.display());
            }
        },
        Commands::Serve { file, port } => {
            server::serve_file_blocking(&file, port)?;
        }
        Commands::Mcp => {
            mcp::run_stdio_server()?;
        }
        Commands::Skill { install, dir } => {
            let install_dir = dir.or_else(|| {
                if install {
                    util::home_dir().map(|h| h.join(".claude").join("skills"))
                } else {
                    None
                }
            });
            if let Some(base) = install_dir {
                let skill_dir = base.join("roblox-vfx-flipbook");
                std::fs::create_dir_all(&skill_dir)
                    .with_context(|| format!("Failed to create '{}'", skill_dir.display()))?;
                let out = skill_dir.join("SKILL.md");
                std::fs::write(&out, mcp::SKILL_MD)
                    .with_context(|| format!("Failed to write '{}'", out.display()))?;
                println!("Installed AI skill to {}", out.display());
                println!("Restart your AI coding agent so it picks up the new skill.");
            } else {
                print!("{}", mcp::SKILL_MD);
            }
        }
        Commands::McpConfig { npx } => {
            let server = if npx {
                serde_json::json!({
                    "command": "npx",
                    "args": ["-y", "vfxengine", "mcp"]
                })
            } else {
                let exe =
                    std::env::current_exe().context("Cannot resolve current executable path")?;
                let clean = takes::strip_unc_prefix(&exe);
                serde_json::json!({
                    "command": clean,
                    "args": ["mcp"]
                })
            };
            let cfg = serde_json::json!({ "mcpServers": { "vfxengine": server } });
            println!("{}", serde_json::to_string_pretty(&cfg)?);
        }
    }

    Ok(())
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn cli_parses_new_skill_and_mcp_config_commands() {
        let cli = Cli::try_parse_from(["vfxengine", "skill", "--install"]).unwrap();
        assert!(matches!(
            cli.cmd,
            Commands::Skill {
                install: true,
                dir: None
            }
        ));

        let cli = Cli::try_parse_from(["vfxengine", "mcp-config", "--npx"]).unwrap();
        assert!(matches!(cli.cmd, Commands::McpConfig { npx: true }));
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::*;

    #[test]
    fn gpu_compiles_all_v3_shaders_and_rejects_bad_wgsl_gracefully() {
        if std::env::var_os("VFXENGINE_SKIP_GPU_TESTS").is_some() {
            return;
        }
        let gpu = gpu::GpuContext::new().expect("GPU or fallback adapter must initialize");
        for (name, src) in [
            (
                "coupled_vfx",
                format!(
                    "{}\n{}",
                    gpu::VFX_PRELUDE_WGSL,
                    include_str!("shaders/coupled_vfx.wgsl")
                ),
            ),
            (
                "fluid2d",
                format!(
                    "{}\n{}",
                    gpu::VFX_PRELUDE_WGSL,
                    include_str!("shaders/fluid2d.wgsl")
                ),
            ),
            (
                "sim3d",
                format!(
                    "{}\n{}",
                    gpu::VFX_PRELUDE_WGSL,
                    include_str!("shaders/sim3d.wgsl")
                ),
            ),
            (
                "volumetric3d",
                format!(
                    "{}\n{}",
                    gpu::VFX_PRELUDE_WGSL,
                    include_str!("shaders/volumetric3d.wgsl")
                ),
            ),
            (
                "field_vfx",
                format!(
                    "{}\n{}",
                    gpu::VFX_PRELUDE_WGSL,
                    include_str!("shaders/field_vfx.wgsl")
                ),
            ),
            (
                "layer_compose",
                include_str!("shaders/layer_compose.wgsl").to_string(),
            ),
            (
                "post_bloom",
                include_str!("shaders/post_bloom.wgsl").to_string(),
            ),
        ] {
            let _ = gpu
                .compile_shader_checked(name, &src)
                .unwrap_or_else(|e| panic!("{name} shader must compile: {e}"));
        }

        let (bad_src, _) = gpu::custom_wgsl::build_full_source(
            "fn vfx_sample(uv: vec2<f32>, t: f32, frame_idx: u32, p: CustomParams) -> vec4<f32> { SYNTAX ERROR !!! }",
        );
        let res = gpu.compile_shader_checked("bad_custom", &bad_src);
        assert!(
            res.is_err(),
            "invalid custom WGSL must return Err without panicking"
        );
    }
}
