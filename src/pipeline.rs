use crate::audit::{audit_flipbook_for_recipe, AuditReport};
use crate::export::{alpha_bleed, preview, roblox_luau};
use crate::gpu::{render_atlas_v4, GpuContext, GpuRenderV4};
use crate::recipe::{BlendMode, Recipe};
use crate::takes::{make_take_dir, save_metadata, TakeManifest};
use anyhow::Result;
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

/// Placeholder written into generated `.rbxmx` files until the flipbook is uploaded.
pub const ASSET_PLACEHOLDER: &str = "rbxassetid://0";

#[derive(Debug, Clone, Serialize)]
pub struct RenderResult {
    pub manifest: TakeManifest,
    pub audit: AuditReport,
    pub sim_ms: f64,
    pub frame_ms: f64,
    pub post_ms: f64,
    pub export_ms: f64,
    pub total_ms: f64,
}

/// GPU render + audit, nothing written to disk yet.
pub struct Evaluated {
    pub render: GpuRenderV4,
    pub audit: AuditReport,
    started: Instant,
}

/// Fast path used by `auto_refine` to rank candidates without paying for the full export.
pub fn evaluate_recipe(gpu: &GpuContext, recipe: &Recipe) -> Result<Evaluated> {
    let started = Instant::now();
    let mut render = render_atlas_v4(gpu, recipe)?;

    let t_bleed = Instant::now();
    if recipe.output_kind.is_strip() {
        alpha_bleed::alpha_bleed_strip(&mut render.atlas, recipe.post.alpha_bleed_px);
    } else {
        let (cols, rows) = recipe.effective_dims();
        alpha_bleed::bleed_atlas_tiles(&mut render.atlas, cols, rows, recipe.post.alpha_bleed_px);
    }
    render.post_ms += t_bleed.elapsed().as_secs_f64() * 1000.0;

    let audit = audit_flipbook_for_recipe(&render.atlas, recipe);
    Ok(Evaluated {
        render,
        audit,
        started,
    })
}

pub fn render_recipe(
    gpu: &GpuContext,
    recipe: &Recipe,
    out_dir: Option<&Path>,
) -> Result<RenderResult> {
    let evaluated = evaluate_recipe(gpu, recipe)?;
    export_evaluated(evaluated, recipe, out_dir)
}

/// Writes every take artifact (atlas, previews, Roblox scripts/model, metadata).
pub fn export_evaluated(
    evaluated: Evaluated,
    recipe: &Recipe,
    out_dir: Option<&Path>,
) -> Result<RenderResult> {
    let Evaluated {
        render,
        audit,
        started,
    } = evaluated;
    let atlas = &render.atlas;
    let (cols, rows) = recipe.effective_dims();
    let light_emission = match recipe.blend {
        BlendMode::Additive => recipe.roblox.light_emission.max(0.85),
        _ => recipe.roblox.light_emission,
    };

    let t_exp = Instant::now();
    let (take_id, dir) = make_take_dir(out_dir, &recipe.name)?;

    // A reused out_dir must not keep companion files from an earlier render.
    for stale in ["preview.mp4", "flowmap.png", "normal_map.png"] {
        let _ = std::fs::remove_file(dir.join(stale));
    }

    let gif_path = dir.join("preview.gif");
    let slow_gif_path = dir.join("preview_slow.gif");
    let mp4_path = dir.join("preview.mp4");
    let want_mp4 = !recipe.post.skip_mp4 && cols * rows > 1;
    let mut has_mp4 = false;

    std::thread::scope(|s| -> Result<()> {
        let j_png = s.spawn(|| atlas.save(dir.join("flipbook.png")));
        let j_sheet = s.spawn(|| {
            preview::build_contact_sheet_dims(
                atlas,
                cols,
                rows,
                &recipe.name,
                audit.score,
                audit.lineiness_score,
                light_emission,
                recipe.roblox.brightness,
            )
            .save(dir.join("contact_sheet.png"))
        });
        let j_day = s.spawn(|| {
            preview::build_daylight_comparison_v4(atlas, recipe, audit.daylight_visibility_score)
                .save(dir.join("preview_daylight.png"))
        });
        let j_board = s.spawn(|| {
            preview::build_vision_board_v4(atlas, recipe, &audit)
                .save(dir.join("preview_board.png"))
        });
        let j_gif = s.spawn(|| {
            preview::save_animated_gifs_pair(
                atlas,
                cols,
                rows,
                recipe.fps,
                recipe.blend,
                &gif_path,
                &slow_gif_path,
            )
        });
        let j_mp4 = s.spawn(|| {
            want_mp4
                && preview::try_export_mp4_from_atlas(
                    atlas,
                    cols,
                    rows,
                    recipe.fps,
                    recipe.blend,
                    &mp4_path,
                )
        });
        let j_roblox = s.spawn(|| {
            std::fs::write(
                dir.join("roblox_emitter.luau"),
                roblox_luau::generate_roblox_luau(recipe, None),
            )?;
            std::fs::write(
                dir.join("roblox_ability.luau"),
                roblox_luau::generate_roblox_ability_luau(recipe, None),
            )?;
            std::fs::write(
                dir.join("roblox_editable_preview.luau"),
                roblox_luau::generate_editable_image_preview_luau(atlas, recipe),
            )?;
            std::fs::write(
                dir.join("roblox_model.rbxmx"),
                roblox_luau::generate_rbxmx(recipe, ASSET_PLACEHOLDER),
            )?;
            if let Some(flow) = &render.flowmap {
                flow.save(dir.join("flowmap.png"))?;
            }
            if let Some(normal) = &render.normal_map {
                normal.save(dir.join("normal_map.png"))?;
            }
            Ok::<(), anyhow::Error>(())
        });

        j_png.join().expect("png thread")?;
        j_sheet.join().expect("sheet thread")?;
        j_day.join().expect("daylight thread")?;
        j_board.join().expect("vision board thread")?;
        j_gif.join().expect("gif thread")?;
        has_mp4 = j_mp4.join().expect("mp4 thread");
        j_roblox.join().expect("roblox thread")?;
        Ok(())
    })?;

    let export_ms = t_exp.elapsed().as_secs_f64() * 1000.0;
    let total_ms = started.elapsed().as_secs_f64() * 1000.0;

    let manifest = save_metadata(&dir, &take_id, recipe, &audit, total_ms, has_mp4)?;

    Ok(RenderResult {
        manifest,
        audit,
        sim_ms: render.sim_ms,
        frame_ms: render.frame_ms,
        post_ms: render.post_ms,
        export_ms,
        total_ms,
    })
}

pub fn ffmpeg_available() -> bool {
    crate::util::quiet_command("ffmpeg")
        .arg("-version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}
