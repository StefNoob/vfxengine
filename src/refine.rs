use crate::audit::AuditReport;
use crate::gpu::GpuContext;
use crate::pipeline::{evaluate_recipe, export_evaluated, render_recipe, Evaluated, RenderResult};
use crate::recipe::{BlendMode, EngineConfig, Recipe};
use anyhow::Result;
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub struct RefineRound {
    pub round: u32,
    pub dir: String,
    pub score: u32,
    pub grade: String,
    pub lineiness: f32,
    pub mass_hierarchy: f32,
    pub negative_space: f32,
    pub daylight_vis: f32,
    pub adjustments: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RefineReport {
    pub initial_score: u32,
    pub best_score: u32,
    pub best_round: u32,
    pub best_dir: String,
    pub target_score: u32,
    pub target_met: bool,
    pub rounds: Vec<RefineRound>,
}

/// Full floating-point composite quality score (replaces truncating `as i32` tie-breaker).
/// Higher is strictly better across every Roblox VFX quality axis.
pub fn quality_rank(a: &AuditReport) -> f64 {
    let has_err = a.issues.iter().any(|i| i.severity == "error");
    let pass_bonus = if !has_err { 1000.0 } else { 0.0 };
    pass_bonus + (a.score as f64) * 10.0 + (a.thickness.mass_hierarchy_score as f64) * 0.65
        - (a.lineiness_score as f64) * 0.90
        + (a.negative_space_score.min(70.0) as f64) * 0.55
        + (a.daylight_visibility_score as f64) * 0.50
        + (a.silhouette_evolution_score.min(75.0) as f64) * 0.30
        - (a.border.clipped_frames.len() as f64) * 12.0
        - (a.issues.len() as f64) * 6.0
}

fn meets_refine_goal(a: &AuditReport, target_score: u32) -> bool {
    let has_major_shape_flaw = a.issues.iter().any(|i| {
        matches!(
            i.code,
            "thin_line_silhouette"
                | "flat_disc_silhouette"
                | "dead_frames"
                | "empty_flipbook"
                | "high_lineiness"
        )
    });
    a.passed
        && a.score >= target_score
        && a.lineiness_score < 22.0
        && a.daylight_visibility_score >= 48.0
        && a.thickness.mass_hierarchy_score >= 70.0
        && a.border.clipped_frames.is_empty()
        && !has_major_shape_flaw
}

fn has_issue(a: &AuditReport, code: &str) -> bool {
    a.issues.iter().any(|i| i.code == code)
}

/// Applies thickness/mass/anti-line refinements across ALL 7 engine types.
fn refine_engine_mass(engine: &mut EngineConfig, intensity: f32) {
    match engine {
        EngineConfig::FieldVfx(f) => {
            f.thickness = (f.thickness * (1.0 + 0.35 * intensity)).min(0.45);
            f.warp_strength = (f.warp_strength + 0.10 * intensity).min(0.70);
            f.erosion_softness = (f.erosion_softness + 0.08 * intensity).min(0.55);
            f.motion_blur_samples = (f.motion_blur_samples + 1).min(4);
            f.ssaa = f.ssaa.max(2);
        }
        EngineConfig::CoupledVfx(c) => {
            c.optical_density = (c.optical_density + 0.45 * intensity).min(4.8);
            c.curl_strength = (c.curl_strength + 0.35 * intensity).min(3.5);
            c.vorticity = (c.vorticity + 1.2 * intensity).min(16.0);
        }
        EngineConfig::Fluid2d(f) => {
            f.optical_density = (f.optical_density + 0.45 * intensity).min(4.8);
            f.curl_strength = (f.curl_strength + 0.35 * intensity).min(3.5);
            f.vorticity = (f.vorticity + 1.2 * intensity).min(15.0);
        }
        EngineConfig::Sim3d(s) => {
            s.density_scale = (s.density_scale + 0.55 * intensity).min(6.5);
            s.curl_strength = (s.curl_strength + 0.30 * intensity).min(3.2);
            s.vorticity = (s.vorticity + 1.0 * intensity).min(14.0);
            s.ssaa = s.ssaa.max(2);
        }
        EngineConfig::Volumetric3d(v) => {
            v.density_scale = (v.density_scale + 0.45 * intensity).min(5.5);
            v.warp_strength = (v.warp_strength + 0.10 * intensity).min(0.75);
            v.erosion_softness = (v.erosion_softness + 0.08 * intensity).min(0.55);
            v.ssaa = v.ssaa.max(2);
        }
        EngineConfig::CustomWgsl(w) => {
            w.ssaa = (w.ssaa + 1).min(3);
            w.motion_blur_samples = (w.motion_blur_samples + 1).min(4);
        }
        EngineConfig::Layered(l) => {
            for item in &mut l.layers {
                refine_engine_mass(&mut item.engine, intensity);
            }
        }
    }
}

/// Applies negative-space / anti-cookie-cutter disc breakup across ALL 7 engine types.
fn refine_engine_breakup(engine: &mut EngineConfig, intensity: f32) {
    match engine {
        EngineConfig::CoupledVfx(c) => {
            c.cavity_strength = (c.cavity_strength + 0.18 * intensity).min(0.95);
            c.cavity_softness = (c.cavity_softness + 0.06 * intensity).min(0.50);
            c.curl_strength = (c.curl_strength + 0.40 * intensity).min(3.6);
            c.vorticity = (c.vorticity + 1.5 * intensity).min(18.0);
        }
        EngineConfig::Fluid2d(f) => {
            f.curl_strength = (f.curl_strength + 0.45 * intensity).min(3.8);
            f.vorticity = (f.vorticity + 1.8 * intensity).min(18.0);
            f.dissipation_density = (f.dissipation_density - 0.008 * intensity).max(0.92);
        }
        EngineConfig::Sim3d(s) => {
            s.curl_strength = (s.curl_strength + 0.35 * intensity).min(3.4);
            s.vorticity = (s.vorticity + 1.5 * intensity).min(16.0);
            s.expansion_force = (s.expansion_force + 0.20 * intensity).min(2.6);
        }
        EngineConfig::Volumetric3d(v) => {
            v.turbulence_amp = (v.turbulence_amp + 0.14 * intensity).min(1.1);
            v.warp_strength = (v.warp_strength + 0.12 * intensity).min(0.8);
            v.erosion_softness = (v.erosion_softness + 0.06 * intensity).min(0.55);
        }
        EngineConfig::FieldVfx(f) => {
            f.turbulence = (f.turbulence + 0.16 * intensity).min(1.1);
            f.warp_strength = (f.warp_strength + 0.14 * intensity).min(0.75);
        }
        EngineConfig::CustomWgsl(w) => {
            w.border_margin = (w.border_margin + 0.02 * intensity).min(0.14);
        }
        EngineConfig::Layered(l) => {
            for item in &mut l.layers {
                refine_engine_breakup(&mut item.engine, intensity);
            }
        }
    }
}

/// Tightens tail decay for clean OneShot alpha=0 finish across ALL 7 engine types.
fn refine_engine_tail_fade(engine: &mut EngineConfig, intensity: f32) {
    match engine {
        EngineConfig::CoupledVfx(c) => {
            c.fade_out_start = (c.fade_out_start - 0.08 * intensity).max(0.52);
        }
        EngineConfig::Fluid2d(f) => {
            f.fade_out_start = (f.fade_out_start - 0.08 * intensity).max(0.52);
        }
        EngineConfig::Sim3d(s) => {
            s.fade_out_start = (s.fade_out_start - 0.08 * intensity).max(0.52);
        }
        EngineConfig::FieldVfx(f) => {
            f.decay = (f.decay - 0.10 * intensity).max(0.45);
        }
        EngineConfig::Volumetric3d(v) => {
            v.heat_decay = (v.heat_decay + 0.25 * intensity).min(2.6);
        }
        EngineConfig::CustomWgsl(_) => {}
        EngineConfig::Layered(l) => {
            for item in &mut l.layers {
                refine_engine_tail_fade(&mut item.engine, intensity);
            }
        }
    }
}

/// Boosts visibility on nearly empty flipbooks across ALL 7 engine types.
fn refine_engine_boost_density(engine: &mut EngineConfig) {
    match engine {
        EngineConfig::CoupledVfx(c) => {
            c.optical_density = (c.optical_density * 1.45).min(5.0);
            c.impact_punch = (c.impact_punch + 0.25).min(2.0);
        }
        EngineConfig::Fluid2d(f) => {
            f.optical_density = (f.optical_density * 1.45).min(5.0);
            f.emission_strength = (f.emission_strength * 1.35).min(5.0);
        }
        EngineConfig::Sim3d(s) => {
            s.density_scale = (s.density_scale * 1.4).min(6.5);
            s.emission_strength = (s.emission_strength * 1.35).min(5.5);
        }
        EngineConfig::Volumetric3d(v) => {
            v.density_scale = (v.density_scale * 1.4).min(5.5);
            v.emission_strength = (v.emission_strength * 1.35).min(5.0);
        }
        EngineConfig::FieldVfx(f) => {
            f.thickness = (f.thickness * 1.4).min(0.45);
            f.core_hotness = (f.core_hotness * 1.25).min(2.2);
        }
        EngineConfig::CustomWgsl(_) => {}
        EngineConfig::Layered(l) => {
            for item in &mut l.layers {
                refine_engine_boost_density(&mut item.engine);
            }
        }
    }
}

/// Deepens dark shadow palette stops and lowers Roblox `light_emission` for daylight readability
/// WITHOUT destructively overwriting the user's chosen `StyleMode`.
fn refine_daylight_preserving_style(rec: &mut Recipe, strong: bool, notes: &mut Vec<String>) {
    if matches!(rec.blend, BlendMode::Additive) {
        rec.blend = BlendMode::PremultipliedFire;
        notes.push("Switched blend Additive -> PremultipliedFire for daylight contrast".into());
    }
    let target_le = if strong { 0.28 } else { 0.42 };
    let next_le = (rec.roblox.light_emission * if strong { 0.55 } else { 0.72 }).min(target_le);
    if next_le + 0.01 < rec.roblox.light_emission {
        rec.roblox.light_emission = next_le.max(0.05);
        notes.push(format!(
            "Lowered roblox.light_emission -> {:.2} to curb bright-sky washout",
            rec.roblox.light_emission
        ));
    }
    // Deepen low-end palette shadow stop while preserving user's StyleMode
    if let Some(first) = rec.palette.first_mut() {
        let scale = if strong { 0.55 } else { 0.72 };
        first.color = [
            (first.color[0] * scale).clamp(0.02, 0.35),
            (first.color[1] * scale).clamp(0.02, 0.35),
            (first.color[2] * scale).clamp(0.03, 0.40),
        ];
    }
    if rec.post.ink_rim_strength > 0.01 || !matches!(rec.style, crate::recipe::StyleMode::Realistic)
    {
        rec.post.ink_rim_strength = (rec.post.ink_rim_strength + 0.25).clamp(0.45, 0.85);
    }
    notes.push("Deepened shadow stop contrast (preserving original style)".into());
}

/// Generates 3–4 targeted candidate mutations from `base` given its audit report.
pub fn build_candidates(base: &Recipe, a: &AuditReport, round: u32) -> Vec<(Recipe, Vec<String>)> {
    let mut out: Vec<(Recipe, Vec<String>)> = Vec::with_capacity(4);

    // Candidate 1: Primary targeted fix for all detected issues (moderate step)
    let mut c1 = base.clone();
    let mut n1 = Vec::new();
    apply_targeted_fixes(&mut c1, a, 1.0, false, &mut n1);
    out.push((c1, n1));

    // Candidate 2: Stronger structural fix (1.6x intensity + deeper daylight/breakup push)
    let mut c2 = base.clone();
    let mut n2 = Vec::new();
    apply_targeted_fixes(&mut c2, a, 1.65, true, &mut n2);
    out.push((c2, n2));

    // Candidate 3: Seed variation + auto_frame/trim + organic turbulence exploration
    let mut c3 = base.clone();
    let mut n3 = Vec::new();
    apply_targeted_fixes(&mut c3, a, 1.0, false, &mut n3);
    c3.seed = base.seed.wrapping_add(round * 31 + 17);
    c3.post.auto_frame = true;
    c3.post.trim_empty_frames = true;
    refine_engine_breakup(&mut c3.engine, 0.65);
    n3.push(format!(
        "Explored seed={} + auto_frame/trim + organic breakup",
        c3.seed
    ));
    out.push((c3, n3));

    // Candidate 4 (when shape/clip/flicker/daylight issues are present): focused corrective variant
    if has_issue(a, "flat_disc_silhouette")
        || has_issue(a, "low_negative_space")
        || has_issue(a, "white_clipping")
        || has_issue(a, "temporal_flicker")
    {
        let mut c4 = base.clone();
        let mut n4 = Vec::new();
        if has_issue(a, "flat_disc_silhouette") || has_issue(a, "low_negative_space") {
            refine_engine_breakup(&mut c4.engine, 1.9);
            c4.post.border_margin = (c4.post.border_margin + 0.02).min(0.14);
            n4.push("Aggressive cavity/curl silhouette breakup".into());
        }
        if has_issue(a, "white_clipping") {
            c4.post.exposure = (c4.post.exposure * 0.84).max(0.65);
            c4.post.bloom_strength = (c4.post.bloom_strength * 0.75).max(0.10);
            n4.push("Reduced exposure & bloom to eliminate white clipping".into());
        }
        if has_issue(a, "temporal_flicker") {
            match &mut c4.engine {
                EngineConfig::FieldVfx(f) => {
                    f.motion_blur_samples = (f.motion_blur_samples + 1).min(4)
                }
                EngineConfig::CustomWgsl(w) => {
                    w.motion_blur_samples = (w.motion_blur_samples + 1).min(4)
                }
                EngineConfig::CoupledVfx(c) => {
                    c.substeps_per_frame = (c.substeps_per_frame + 1).min(6)
                }
                EngineConfig::Fluid2d(f) => {
                    f.substeps_per_frame = (f.substeps_per_frame + 1).min(8)
                }
                EngineConfig::Sim3d(s) => s.substeps_per_frame = (s.substeps_per_frame + 1).min(4),
                _ => {}
            }
            n4.push("Raised temporal smoothing/substeps against flicker".into());
        }
        if !n4.is_empty() {
            out.push((c4, n4));
        }
    }

    out
}

fn apply_targeted_fixes(
    rec: &mut Recipe,
    a: &AuditReport,
    intensity: f32,
    strong_daylight: bool,
    notes: &mut Vec<String>,
) {
    if has_issue(a, "empty_flipbook") {
        refine_engine_boost_density(&mut rec.engine);
        rec.post.exposure = (rec.post.exposure * 1.25).min(1.8);
        notes.push("Boosted density & exposure for empty flipbook".into());
    }

    if a.lineiness_score >= 25.0
        || has_issue(a, "thin_line_silhouette")
        || has_issue(a, "weak_mass_hierarchy")
    {
        rec.post.bloom_strength = (rec.post.bloom_strength + 0.14 * intensity).min(0.85);
        refine_engine_mass(&mut rec.engine, intensity);
        notes.push("Widened silhouette mass, warp & soft bloom".into());
    }

    if has_issue(a, "flat_disc_silhouette") || a.negative_space_score < 22.0 {
        refine_engine_breakup(&mut rec.engine, intensity);
        notes.push("Increased curl/vorticity/cavity breakup for organic silhouette".into());
    }

    if a.daylight_visibility_score < 48.0 || has_issue(a, "low_daylight_contrast") {
        refine_daylight_preserving_style(rec, strong_daylight, notes);
    }

    if has_issue(a, "white_clipping") {
        rec.post.exposure = (rec.post.exposure * (1.0 - 0.12 * intensity.min(1.5))).max(0.65);
        notes.push("Lowered exposure to recover clipped highlight hues".into());
    }

    if !a.border.clipped_frames.is_empty() || has_issue(a, "mipmap_border_bleed") {
        rec.post.border_margin = (rec.post.border_margin + 0.03 * intensity).min(0.14);
        rec.post.auto_frame = true;
        rec.post.target_fill = (rec.post.target_fill - 0.05 * intensity).clamp(0.62, 0.78);
        notes.push("Expanded border_margin & safe auto_frame".into());
    }

    if has_issue(a, "under_framed") {
        rec.post.auto_frame = true;
        rec.post.target_fill = 0.78;
        notes.push("Enabled auto_frame to fix under-framed sprite".into());
    }

    if a.lifecycle.end_alpha_max > 28 || has_issue(a, "hard_end") {
        rec.post.trim_empty_frames = true;
        refine_engine_tail_fade(&mut rec.engine, intensity);
        notes.push("Tightened tail fade for clean alpha=0 finish".into());
    }

    if has_issue(a, "dead_frames")
        || has_issue(a, "dead_middle")
        || has_issue(a, "temporal_pop")
        || has_issue(a, "frozen_frames")
    {
        rec.post.trim_empty_frames = true;
        notes.push("Enabled trim_empty_frames to remove dead/popping frames".into());
    }

    if has_issue(a, "high_mobile_overdraw") {
        rec.post.auto_frame = true;
        rec.post.target_fill = rec.post.target_fill.min(0.70);
        refine_engine_breakup(&mut rec.engine, 0.7 * intensity);
        notes.push("Trimmed fill & carved negative space for mobile overdraw budget".into());
    }

    if notes.is_empty() {
        rec.post.auto_frame = true;
        refine_engine_breakup(&mut rec.engine, 0.45 * intensity);
        notes.push("Subtle framing & silhouette polish".into());
    }
}

/// Closed-loop multi-candidate auto-refiner:
/// Evaluates 3–4 targeted candidates per round across ALL 7 engines, ranks with a full
/// floating-point multi-axis quality score, and strictly rolls back to the best recipe so a
/// round can NEVER regress.
pub fn auto_refine(
    gpu: &GpuContext,
    initial_recipe: &Recipe,
    max_rounds: u32,
    target_score: u32,
    out_root: Option<&Path>,
) -> Result<(RefineReport, RenderResult)> {
    let rounds_limit = max_rounds.clamp(1, 5);
    let mut rounds_log = Vec::new();

    let root = match out_root {
        Some(p) => p.to_path_buf(),
        None => crate::takes::resolve_takes_root(None).join(format!(
            "{}_refine",
            crate::takes::slugify(&initial_recipe.name)
        )),
    };
    std::fs::create_dir_all(&root)?;

    // Round 1: Baseline render
    let base_dir = root.join("round_1");
    let base_res = render_recipe(gpu, initial_recipe, Some(&base_dir))?;
    let mut best_recipe = initial_recipe.clone();
    let mut best_res = base_res.clone();
    let mut best_rank = quality_rank(&base_res.audit);
    let mut best_round = 1u32;

    rounds_log.push(RefineRound {
        round: 1,
        dir: base_res.manifest.dir.clone(),
        score: base_res.audit.score,
        grade: base_res.audit.grade.to_string(),
        lineiness: base_res.audit.lineiness_score,
        mass_hierarchy: base_res.audit.thickness.mass_hierarchy_score,
        negative_space: base_res.audit.negative_space_score,
        daylight_vis: base_res.audit.daylight_visibility_score,
        adjustments: vec!["Initial baseline render".to_string()],
    });

    if !meets_refine_goal(&best_res.audit, target_score) && rounds_limit > 1 {
        for r in 2..=rounds_limit {
            // Always branch from `best_recipe` (strict rollback-to-best!)
            let candidates = build_candidates(&best_recipe, &best_res.audit, r);

            let mut round_best_eval: Option<Evaluated> = None;
            let mut round_best_recipe: Option<Recipe> = None;
            let mut round_best_rank = f64::NEG_INFINITY;
            let mut round_best_index = 0usize;
            let mut round_best_notes: Vec<String> = Vec::new();

            for (ci, (cand_rec, cand_notes)) in candidates.into_iter().enumerate() {
                let Ok(eval) = evaluate_recipe(gpu, &cand_rec) else {
                    continue;
                };
                let rank = quality_rank(&eval.audit);
                if rank > round_best_rank {
                    round_best_rank = rank;
                    round_best_eval = Some(eval);
                    round_best_recipe = Some(cand_rec);
                    round_best_notes = cand_notes;
                    round_best_index = ci + 1;
                }
            }

            let (Some(eval), Some(cand_recipe)) = (round_best_eval, round_best_recipe) else {
                break;
            };
            let cand_dir = root.join(format!("round_{r}_cand_{round_best_index}"));
            let cand_winner = export_evaluated(eval, &cand_recipe, Some(&cand_dir))?;

            let improved = round_best_rank > best_rank + 1e-4;
            let mut logged_notes = round_best_notes;
            if improved {
                best_rank = round_best_rank;
                best_res = cand_winner.clone();
                best_recipe = cand_recipe;
                best_round = r;
            } else {
                logged_notes
                    .push("Rolled back to previous best (no candidate improved rank)".into());
            }

            let a = &cand_winner.audit;
            rounds_log.push(RefineRound {
                round: r,
                dir: cand_winner.manifest.dir.clone(),
                score: a.score,
                grade: a.grade.to_string(),
                lineiness: a.lineiness_score,
                mass_hierarchy: a.thickness.mass_hierarchy_score,
                negative_space: a.negative_space_score,
                daylight_vis: a.daylight_visibility_score,
                adjustments: logged_notes,
            });

            if meets_refine_goal(&best_res.audit, target_score) {
                break;
            }
        }
    }

    let report = RefineReport {
        initial_score: rounds_log[0].score,
        best_score: best_res.audit.score,
        best_round,
        best_dir: best_res.manifest.dir.clone(),
        target_score,
        target_met: best_res.audit.score >= target_score && best_res.audit.passed,
        rounds: rounds_log,
    };

    std::fs::write(
        root.join("refine_report.json"),
        serde_json::to_string_pretty(&report)?,
    )?;

    Ok((report, best_res))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::{
        AuditIssue, BorderReport, LifecycleReport, RobloxMobileBudget, RobloxReadiness,
        TemporalReport, ThicknessSpectrum,
    };
    use crate::recipe::{preset_recipe, StyleMode};

    fn dummy_report(score: u32, lineiness: f32, mass: f32, neg: f32, day: f32) -> AuditReport {
        AuditReport {
            score,
            grade: "B",
            passed: score >= 70,
            lineiness_score: lineiness,
            smoothness_score: 100.0 - lineiness,
            daylight_visibility_score: day,
            negative_space_score: neg,
            silhouette_evolution_score: 50.0,
            thickness: ThicknessSpectrum {
                thin_fraction: 0.2,
                medium_fraction: 0.4,
                thick_fraction: 0.4,
                mass_hierarchy_score: mass,
            },
            mean_coherence: 0.5,
            thin_ridge_ratio: 0.05,
            border: BorderReport {
                max_border_alpha: 0,
                clipped_frames: vec![],
            },
            temporal: TemporalReport {
                mean_frame_delta: 0.05,
                median_frame_delta: 0.05,
                max_frame_delta: 0.08,
                popping_ratio: 1.6,
                frozen_frames: vec![],
                loop_seam_ratio: None,
            },
            lifecycle: LifecycleReport {
                start_alpha_max: 10,
                peak_coverage: 0.35,
                end_alpha_max: 0,
                dead_middle_frames: vec![],
            },
            mobile_budget: RobloxMobileBudget {
                vram_mipmapped_mb: 5.3,
                avg_overdraw_coverage: 0.2,
                peak_overdraw_coverage: 0.35,
                cost_tier: "low",
                recommended_mobile_rate: "ok".into(),
            },
            roblox: RobloxReadiness {
                is_power_of_two: true,
                within_1024: true,
                valid_grid: true,
                atlas_size: "1024x1024".into(),
                frame_count: 16,
            },
            issues: vec![],
            recommendations: vec![],
            frame_coverages: vec![0.2; 16],
        }
    }

    #[test]
    fn quality_rank_distinguishes_fractional_lineiness_and_neg_space() {
        let a = dummy_report(100, 4.3, 95.0, 40.0, 80.0);
        let b = dummy_report(100, 4.5, 95.0, 15.0, 80.0);
        assert!(quality_rank(&a) > quality_rank(&b));
    }

    #[test]
    fn daylight_refinement_preserves_realistic_style_mode() {
        let mut rec = preset_recipe("sim3d_fire_explosion").expect("preset");
        rec.style = StyleMode::Realistic;
        rec.blend = BlendMode::Additive;
        rec.roblox.light_emission = 0.85;
        let mut rep = dummy_report(78, 12.0, 82.0, 35.0, 24.0);
        rep.issues.push(AuditIssue {
            severity: "warn",
            code: "low_daylight_contrast",
            message: "low daylight".into(),
            frames: vec![],
        });
        let cands = build_candidates(&rec, &rep, 2);
        assert!(cands.len() >= 3);
        for (cand, _) in &cands {
            assert_eq!(
                cand.style,
                StyleMode::Realistic,
                "auto_refine must NOT blindly overwrite Realistic to StylizedAnime"
            );
            assert_eq!(cand.blend, BlendMode::PremultipliedFire);
            assert!(cand.roblox.light_emission < rec.roblox.light_emission);
        }
    }

    #[test]
    fn candidates_handle_sim3d_and_volumetric_and_layered_engines() {
        for preset in ["sim3d_fire_explosion", "fire_to_smoke", "boss_impact_nova"] {
            let rec = preset_recipe(preset).expect("preset");
            let mut rep = dummy_report(60, 52.0, 48.0, 12.0, 30.0);
            rep.lifecycle.end_alpha_max = 120;
            rep.issues.push(AuditIssue {
                severity: "warn",
                code: "flat_disc_silhouette",
                message: "disc".into(),
                frames: vec![],
            });
            let cands = build_candidates(&rec, &rep, 2);
            assert!(cands.len() >= 3, "expected >=3 candidates for {preset}");
            assert_ne!(cands[2].0.seed, rec.seed, "candidate 3 must vary seed");
        }
    }
}
