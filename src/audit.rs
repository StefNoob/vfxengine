use crate::recipe::{BlendMode, ColorMode, GridSpec, OutputKind, PlaybackMode, Recipe};
use image::RgbaImage;
use rayon::prelude::*;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct AuditIssue {
    pub severity: &'static str, // "error" | "warn"
    pub code: &'static str,
    pub message: String,
    pub frames: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BorderReport {
    pub max_border_alpha: u8,
    pub clipped_frames: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TemporalReport {
    pub mean_frame_delta: f32,
    pub median_frame_delta: f32,
    pub max_frame_delta: f32,
    pub popping_ratio: f32,
    pub frozen_frames: Vec<u32>,
    pub loop_seam_ratio: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LifecycleReport {
    pub start_alpha_max: u8,
    pub peak_coverage: f32,
    pub end_alpha_max: u8,
    pub dead_middle_frames: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ThicknessSpectrum {
    /// Fraction of medial-axis foreground pixels with local diameter < 4.5% of tile width.
    pub thin_fraction: f32,
    /// Fraction of medial-axis foreground pixels with local diameter in [4.5%, 14%).
    pub medium_fraction: f32,
    /// Fraction of medial-axis foreground pixels with local diameter >= 14% of tile width.
    pub thick_fraction: f32,
    /// Big/Medium/Small hierarchy score (0..100). Penalizes "just thin lines" AND flat solid discs.
    pub mass_hierarchy_score: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct RobloxMobileBudget {
    pub vram_mipmapped_mb: f32,
    pub avg_overdraw_coverage: f32,
    pub peak_overdraw_coverage: f32,
    pub cost_tier: &'static str,
    pub recommended_mobile_rate: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RobloxReadiness {
    pub is_power_of_two: bool,
    pub within_1024: bool,
    pub valid_grid: bool,
    pub atlas_size: String,
    pub frame_count: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct AuditReport {
    pub score: u32,
    pub grade: &'static str,
    pub passed: bool,
    /// Lower is smoother & less "lineato" (0..100).
    pub lineiness_score: f32,
    /// Higher is smoother (100 - lineiness_score).
    pub smoothness_score: f32,
    /// Contrast visibility on Roblox daytime skybox & bright overcast/snow (0..100).
    pub daylight_visibility_score: f32,
    /// Organic interior cavities + concave curl perimeter complexity (0..100).
    pub negative_space_score: f32,
    /// How strongly the silhouette transforms from birth/peak to decay (0..100, IoU-based).
    pub silhouette_evolution_score: f32,
    pub thickness: ThicknessSpectrum,
    pub mean_coherence: f32,
    pub thin_ridge_ratio: f32,
    pub border: BorderReport,
    pub temporal: TemporalReport,
    pub lifecycle: LifecycleReport,
    pub mobile_budget: RobloxMobileBudget,
    pub roblox: RobloxReadiness,
    pub issues: Vec<AuditIssue>,
    pub recommendations: Vec<String>,
    /// Per-frame coverage (0..1) for Vision Board sparkline.
    pub frame_coverages: Vec<f32>,
}

struct FrameStats {
    coherence_weighted: f32,
    thin_ridge_ratio: f32,
    max_border_alpha: u8,
    max_mip_border_alpha: u8,
    coverage: f32,
    max_alpha: u8,
    daylight_contrast: f32,
    thin_frac: f32,
    med_frac: f32,
    thick_frac: f32,
    neg_space: f32,
    flat_disc_score: f32,
    white_clip_fraction: f32,
    strip_seam_delta: f32,
    thumb: Vec<f32>,
    thumb_alpha: Vec<f32>,
}

fn luma_rgb(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Exact 2-pass Chamfer 3-4 distance transform on foreground alpha mask (`alpha > alpha_thresh`).
/// Returns normalized local diameter per pixel (`0.0` for background, `2*dist / (3*min(cw,ch))`).
fn compute_thickness_norm_thresh(
    atlas: &RgbaImage,
    ox: u32,
    oy: u32,
    cw: u32,
    ch: u32,
    alpha_thresh: u8,
) -> (Vec<i32>, Vec<f32>) {
    let w = cw as usize;
    let h = ch as usize;
    let inf = 1_000_000i32;
    let mut dist = vec![inf; w * h];

    for y in 0..h {
        for x in 0..w {
            let a = atlas.get_pixel(ox + x as u32, oy + y as u32).0[3];
            if a <= alpha_thresh || x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                dist[y * w + x] = 0;
            }
        }
    }

    // Forward pass (Chamfer 3-4 approximation of Euclidean distance)
    for y in 1..h {
        for x in 1..w {
            let i = y * w + x;
            let mut d = dist[i];
            if d == 0 {
                continue;
            }
            d = d.min(dist[i - 1] + 3);
            d = d.min(dist[i - w] + 3);
            d = d.min(dist[i - w - 1] + 4);
            if x + 1 < w {
                d = d.min(dist[i - w + 1] + 4);
            }
            dist[i] = d;
        }
    }

    // Backward pass
    for y in (0..h.saturating_sub(1)).rev() {
        for x in (0..w.saturating_sub(1)).rev() {
            let i = y * w + x;
            let mut d = dist[i];
            if d == 0 {
                continue;
            }
            d = d.min(dist[i + 1] + 3);
            d = d.min(dist[i + w] + 3);
            d = d.min(dist[i + w + 1] + 4);
            if x > 0 {
                d = d.min(dist[i + w - 1] + 4);
            }
            dist[i] = d;
        }
    }

    let denom = (w.min(h).max(1) as f32 * 3.0).max(1.0);
    let norm = dist
        .iter()
        .map(|&d| {
            if d <= 0 || d >= inf {
                0.0
            } else {
                // Local diameter = 2 * radius_to_edge
                (2.0 * d as f32 / denom).clamp(0.0, 1.0)
            }
        })
        .collect();
    (dist, norm)
}

/// Exact 2-pass Chamfer 3-4 distance transform on foreground alpha mask (`alpha > 24`).
/// Returns normalized local diameter per pixel (`0.0` for background, `2*dist / (3*min(cw,ch))` for foreground).
pub fn compute_frame_thickness_norm(
    atlas: &RgbaImage,
    ox: u32,
    oy: u32,
    cw: u32,
    ch: u32,
) -> Vec<f32> {
    compute_thickness_norm_thresh(atlas, ox, oy, cw, ch, 24).1
}

fn eval_daylight_against_bg(
    rf: f32,
    gf: f32,
    bf: f32,
    af: f32,
    bg: [f32; 3],
    light_emission: f32,
    brightness: f32,
) -> f32 {
    let le = light_emission.clamp(0.0, 1.0);
    let br = brightness.clamp(0.4, 3.0);
    let sr = (rf * br).min(2.5);
    let sg = (gf * br).min(2.5);
    let sb = (bf * br).min(2.5);

    // Exact Roblox ParticleEmitter LightEmission mix:
    // out = (1 - le) * (src * a + bg * (1 - a)) + le * (bg + src * a)
    let ar = sr * af + bg[0] * (1.0 - af);
    let ag = sg * af + bg[1] * (1.0 - af);
    let ab = sb * af + bg[2] * (1.0 - af);
    let dr = bg[0] + sr * af;
    let dg = bg[1] + sg * af;
    let db = bg[2] + sb * af;

    let rr = ar * (1.0 - le) + dr * le;
    let rg = ag * (1.0 - le) + dg * le;
    let rb = ab * (1.0 - le) + db * le;

    let cr = rr.clamp(0.0, 1.0);
    let cg = rg.clamp(0.0, 1.0);
    let cb = rb.clamp(0.0, 1.0);

    let bg_luma = luma_rgb(bg[0], bg[1], bg[2]);
    let c_luma = luma_rgb(cr, cg, cb);
    let chroma_diff = ((cr - bg[0]).abs() + (cg - bg[1]).abs() + (cb - bg[2]).abs()) / 3.0;
    let raw_diff = (c_luma - bg_luma).abs() * 1.35 + chroma_diff * 1.05;

    // Penalize additive / high-brightness white washout over bright skies:
    // clipping channels above 1.0 washes color into pale white fog against bright daylight!
    let c_max = cr.max(cg).max(cb);
    let c_min = cr.min(cg).min(cb);
    let c_chroma = c_max - c_min;
    let clip_excess = ((rr - 1.0).max(0.0) + (rg - 1.0).max(0.0) + (rb - 1.0).max(0.0)) / 3.0;
    let wash_luma = ((c_luma - 0.84) / 0.16).clamp(0.0, 1.0);
    let desat = (1.0 - c_chroma * 2.2).clamp(0.0, 1.0);
    let wash_factor = if le > 0.35 && bg_luma > 0.55 {
        let penalty = (wash_luma * desat * 0.62 + (clip_excess * 0.45).min(0.32)).clamp(0.0, 0.78);
        1.0 - penalty * ((le - 0.30) / 0.70).clamp(0.0, 1.0)
    } else {
        1.0
    };

    (raw_diff * wash_factor).clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn analyze_frame(
    atlas: &RgbaImage,
    ox: u32,
    oy: u32,
    cw: u32,
    ch: u32,
    output_kind: OutputKind,
    light_emission: f32,
    brightness: f32,
) -> FrameStats {
    let tw = cw as usize;
    let th = ch as usize;
    let mut sig = vec![0.0f32; tw * th];
    let mut mask = vec![false; tw * th];
    let mut max_border = 0u8;
    let mut max_mip_border = 0u8;
    let mut active_px = 0usize;
    let mut max_alpha = 0u8;
    let mut core_opaque_px = 0usize;
    let mut outer_fg_px = 0usize;
    let mut white_clip_px = 0usize;
    let mut opaque_px = 0usize;
    let mut min_x = tw;
    let mut max_x = 0usize;
    let mut min_y = th;
    let mut max_y = 0usize;

    let is_strip = output_kind.is_strip();
    let mip_margin = (cw.min(ch) / 32).clamp(4, 8);

    // Dual Roblox daylight environments: mid-blue skybox + bright overcast/snow horizon
    let sky = [0.478f32, 0.659, 0.863];
    let overcast = [0.86f32, 0.90, 0.94];
    let mut sky_sum = 0.0f32;
    let mut snow_sum = 0.0f32;
    let mut contrast_w = 0.0f32;

    for y in 0..ch {
        for x in 0..cw {
            let p = atlas.get_pixel(ox + x, oy + y).0;
            let a = p[3];
            if a > max_alpha {
                max_alpha = a;
            }
            if a > 8 {
                active_px += 1;
            }
            if a > 24 {
                outer_fg_px += 1;
                let xi = x as usize;
                let yi = y as usize;
                mask[yi * tw + xi] = true;
                min_x = min_x.min(xi);
                max_x = max_x.max(xi);
                min_y = min_y.min(yi);
                max_y = max_y.max(yi);
            }
            if a > 180 {
                core_opaque_px += 1;
            }
            if a > 64 {
                opaque_px += 1;
                if p[0] >= 250 && p[1] >= 250 && p[2] >= 250 {
                    white_clip_px += 1;
                }
            }

            let near_lr = !is_strip && (x < 2 || x >= cw.saturating_sub(2));
            let near_tb = y < 2 || y >= ch.saturating_sub(2);
            if near_lr || near_tb {
                if a > max_border {
                    max_border = a;
                }
            } else {
                let mip_lr = !is_strip && (x < mip_margin || x >= cw.saturating_sub(mip_margin));
                let mip_tb = y < mip_margin || y >= ch.saturating_sub(mip_margin);
                if (mip_lr || mip_tb) && a > max_mip_border {
                    max_mip_border = a;
                }
            }

            let rf = p[0] as f32 / 255.0;
            let gf = p[1] as f32 / 255.0;
            let bf = p[2] as f32 / 255.0;
            let af = a as f32 / 255.0;
            let luma = luma_rgb(rf, gf, bf);
            sig[y as usize * tw + x as usize] = (luma * af).max(af * 0.65);

            if af > 0.10 {
                let c_sky =
                    eval_daylight_against_bg(rf, gf, bf, af, sky, light_emission, brightness);
                let c_snow =
                    eval_daylight_against_bg(rf, gf, bf, af, overcast, light_emission, brightness);
                sky_sum += c_sky * af;
                snow_sum += c_snow * af;
                contrast_w += af;
            }
        }
    }

    let daylight_contrast = if contrast_w > 1.0 {
        let cs = (sky_sum / contrast_w).clamp(0.0, 1.0);
        let cw_s = (snow_sum / contrast_w).clamp(0.0, 1.0);
        // Bottleneck-weighted: if effect vanishes on EITHER blue sky OR overcast snow, score drops!
        let min_c = cs.min(cw_s);
        let avg_c = 0.5 * (cs + cw_s);
        (0.60 * min_c + 0.40 * avg_c).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Strip horizontal seamless seam check (left edge vs right edge)
    let strip_seam_delta = if is_strip && cw >= 4 {
        let mut sum = 0.0f32;
        for y in 0..ch {
            let pl = atlas.get_pixel(ox, oy + y).0;
            let pr = atlas.get_pixel(ox + cw - 1, oy + y).0;
            for k in 0..4 {
                let d = (pl[k] as f32 - pr[k] as f32) / 255.0;
                sum += d * d;
            }
        }
        (sum / (ch.max(1) * 4) as f32).sqrt()
    } else {
        0.0
    };

    // Medial-axis thickness spectrum on alpha-weighted core mask (a > 96, falling back to 48 if faint)
    let core_thresh = if max_alpha >= 120 { 96u8 } else { 40u8 };
    let (core_dist, core_diam) = compute_thickness_norm_thresh(atlas, ox, oy, cw, ch, core_thresh);

    let mut perim_cnt = 0usize;
    for y in 0..th {
        for x in 0..tw {
            let i = y * tw + x;
            if mask[i]
                && (x == 0
                    || y == 0
                    || x + 1 == tw
                    || y + 1 == th
                    || !mask[i - 1]
                    || !mask[i + 1]
                    || !mask[i - tw]
                    || !mask[i + tw])
            {
                perim_cnt += 1;
            }
        }
    }

    // Extract medial-axis (local distance-transform ridge) pixels weighted by alpha so boundary skin
    // around a thick disc does not pollute thin/medium fractions!
    let mut thin_w = 0.0f32;
    let mut med_w = 0.0f32;
    let mut thick_w = 0.0f32;
    let mut medial_w = 0.0f32;

    if tw >= 3 && th >= 3 {
        for y in 1..(th - 1) {
            for x in 1..(tw - 1) {
                let i = y * tw + x;
                let d0 = core_dist[i];
                if d0 <= 0 {
                    continue;
                }
                // Ridge criterion: local maximum along at least one cardinal/diagonal pair
                let ridge_h = d0 >= core_dist[i - 1] && d0 >= core_dist[i + 1];
                let ridge_v = d0 >= core_dist[i - tw] && d0 >= core_dist[i + tw];
                let ridge_d1 = d0 >= core_dist[i - tw - 1] && d0 >= core_dist[i + tw + 1];
                let ridge_d2 = d0 >= core_dist[i - tw + 1] && d0 >= core_dist[i + tw - 1];
                let ridge_axes =
                    (ridge_h as u8) + (ridge_v as u8) + (ridge_d1 as u8) + (ridge_d2 as u8);
                if ridge_axes >= 2 {
                    let a_w = atlas.get_pixel(ox + x as u32, oy + y as u32).0[3] as f32 / 255.0;
                    let diam = core_diam[i];
                    if diam < 0.055 {
                        thin_w += a_w;
                    } else if diam < 0.145 {
                        med_w += a_w;
                    } else {
                        thick_w += a_w;
                    }
                    medial_w += a_w;
                }
            }
        }
    }

    let (thin_frac, med_frac, thick_frac) = if medial_w > 1.0 {
        let inv = 1.0 / medial_w;
        (thin_w * inv, med_w * inv, thick_w * inv)
    } else if outer_fg_px > 12 {
        // Fallback for 1px ultra-thin strokes that have zero interior > 96 ridge pixels
        (1.0, 0.0, 0.0)
    } else {
        (0.0, 0.0, 0.0)
    };

    // Negative space & circularity / cookie-cutter flat disc detection
    let mut compact_ratio = 2.0f32;
    let neg_space = if outer_fg_px > 20 && max_x > min_x && max_y > min_y {
        let bbox_area = ((max_x - min_x + 1) * (max_y - min_y + 1)) as f32;
        let emptiness = (1.0 - (outer_fg_px as f32 / bbox_area.max(1.0))).clamp(0.0, 1.0);
        // Isoperimetric quotient: circle ~ 1.0, intricate curled/hollow VFX >> 1.5
        compact_ratio = (perim_cnt as f32 * perim_cnt as f32)
            / (4.0 * std::f32::consts::PI * outer_fg_px as f32);
        let complexity = ((compact_ratio - 1.15).max(0.0) / 4.2).clamp(0.0, 1.0);
        ((emptiness * 0.52 + complexity * 0.48) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };

    // Hard cookie-cutter flat disc detector:
    // High circularity (compact_ratio < 1.24) + hard opaque fill (core_opaque / outer > 0.66)
    // Soft Gaussian puffs have low hard_fill (~0.10-0.30) and are NOT penalized as cookie-cutter discs!
    let hard_fill_ratio = if outer_fg_px > 20 {
        core_opaque_px as f32 / outer_fg_px as f32
    } else {
        0.0
    };
    let flat_disc_score = if !is_strip && outer_fg_px > 64 {
        let circ_term = ((1.26 - compact_ratio) / 0.24).clamp(0.0, 1.0);
        let hard_term = ((hard_fill_ratio - 0.60) / 0.28).clamp(0.0, 1.0);
        (circ_term * hard_term).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Sobel gradients & structure tensor coherence
    let mut gx = vec![0.0f32; tw * th];
    let mut gy = vec![0.0f32; tw * th];
    if tw >= 5 && th >= 5 {
        for y in 1..(th - 1) {
            for x in 1..(tw - 1) {
                let i = y * tw + x;
                let s00 = sig[(y - 1) * tw + (x - 1)];
                let s10 = sig[(y - 1) * tw + x];
                let s20 = sig[(y - 1) * tw + (x + 1)];
                let s01 = sig[y * tw + (x - 1)];
                let s21 = sig[y * tw + (x + 1)];
                let s02 = sig[(y + 1) * tw + (x - 1)];
                let s12 = sig[(y + 1) * tw + x];
                let s22 = sig[(y + 1) * tw + (x + 1)];

                gx[i] = (s20 + 2.0 * s21 + s22) - (s00 + 2.0 * s01 + s02);
                gy[i] = (s02 + 2.0 * s12 + s22) - (s00 + 2.0 * s10 + s20);
            }
        }
    }

    let mut coh_sum = 0.0f32;
    let mut w_sum = 0.0f32;
    if tw >= 7 && th >= 7 {
        for y in 2..(th - 2) {
            for x in 2..(tw - 2) {
                let i = y * tw + x;
                let gmag = (gx[i] * gx[i] + gy[i] * gy[i]).sqrt();
                if gmag < 0.08 {
                    continue;
                }
                let mut jxx = 0.0f32;
                let mut jyy = 0.0f32;
                let mut jxy = 0.0f32;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let ni = (y as i32 + dy) as usize * tw + (x as i32 + dx) as usize;
                        jxx += gx[ni] * gx[ni];
                        jyy += gy[ni] * gy[ni];
                        jxy += gx[ni] * gy[ni];
                    }
                }
                let trace = jxx + jyy;
                let diff = jxx - jyy;
                let disc = (diff * diff + 4.0 * jxy * jxy).sqrt();
                let l1 = 0.5 * (trace + disc);
                let l2 = 0.5 * (trace - disc);
                let coh = ((l1 - l2) / (l1 + l2 + 1e-5)).powi(2);

                coh_sum += coh * gmag;
                w_sum += gmag;
            }
        }
    }

    // Scale-normalized multi-scale anisotropic ridge detector (1.2%, 2.8%, 4.8% of tile width).
    // Reliably detects BOTH 1px binary lines AND anti-aliased thin glowing rings across any atlas
    // resolution, without falsely flagging smooth Gaussian puffs or isotropic spark beads!
    let dim = tw.min(th).max(1) as f32;
    let scales = [
        (dim * 0.012).round().max(1.0) as i32,
        (dim * 0.028).round().max(2.0) as i32,
        (dim * 0.048).round().max(3.0) as i32,
    ];
    let mut ridge_hits = 0.0f32;
    let mut sig_fg_total = 0.0f32;

    let sample_sig = |x: i32, y: i32| -> f32 {
        if x < 0 || y < 0 || x >= tw as i32 || y >= th as i32 {
            0.0
        } else {
            sig[y as usize * tw + x as usize]
        }
    };

    if tw >= 8 && th >= 8 {
        for y in 0..th as i32 {
            for x in 0..tw as i32 {
                let s0 = sig[y as usize * tw + x as usize];
                if s0 < 0.14 {
                    continue;
                }
                sig_fg_total += 1.0;

                let mut best_aniso = 0.0f32;
                let mut best_rel = 0.0f32;
                for &k in &scales {
                    let rh = s0 - 0.5 * (sample_sig(x - k, y) + sample_sig(x + k, y));
                    let rv = s0 - 0.5 * (sample_sig(x, y - k) + sample_sig(x, y + k));
                    let kd = ((k as f32) * std::f32::consts::FRAC_1_SQRT_2)
                        .round()
                        .max(1.0) as i32;
                    let rd1 = s0 - 0.5 * (sample_sig(x - kd, y - kd) + sample_sig(x + kd, y + kd));
                    let rd2 = s0 - 0.5 * (sample_sig(x - kd, y + kd) + sample_sig(x + kd, y - kd));

                    let max_ax = rh.max(rv).max(rd1).max(rd2);
                    let min_ax = rh.min(rv).min(rd1).min(rd2).max(0.0);
                    let aniso = (max_ax - min_ax).max(0.0);
                    let rel = aniso / s0.max(0.15);
                    if aniso > best_aniso {
                        best_aniso = aniso;
                        best_rel = rel;
                    }
                }

                if best_aniso > 0.095 && best_rel > 0.38 {
                    ridge_hits += 1.0;
                }
            }
        }
    }

    // 32x32 thumbnail (premul RGBA + pure alpha mask for IoU silhouette evolution)
    let td = 32usize;
    let mut thumb = vec![0.0f32; td * td * 4];
    let mut thumb_alpha = vec![0.0f32; td * td];
    for ty in 0..td {
        let sy = oy + ((ty as u32) * ch) / (td as u32);
        for tx in 0..td {
            let sx = ox + ((tx as u32) * cw) / (td as u32);
            let p = atlas.get_pixel(sx.min(ox + cw - 1), sy.min(oy + ch - 1)).0;
            let a = p[3] as f32 / 255.0;
            let ti = (ty * td + tx) * 4;
            thumb[ti] = (p[0] as f32 / 255.0) * a;
            thumb[ti + 1] = (p[1] as f32 / 255.0) * a;
            thumb[ti + 2] = (p[2] as f32 / 255.0) * a;
            thumb[ti + 3] = a;
            thumb_alpha[ty * td + tx] = a;
        }
    }

    FrameStats {
        coherence_weighted: if w_sum > 1e-4 { coh_sum / w_sum } else { 0.0 },
        thin_ridge_ratio: if sig_fg_total > 12.0 {
            ridge_hits / sig_fg_total
        } else {
            0.0
        },
        max_border_alpha: max_border,
        max_mip_border_alpha: max_mip_border,
        coverage: active_px as f32 / (cw * ch).max(1) as f32,
        max_alpha,
        daylight_contrast,
        thin_frac,
        med_frac,
        thick_frac,
        neg_space,
        flat_disc_score,
        white_clip_fraction: if opaque_px > 24 {
            white_clip_px as f32 / opaque_px as f32
        } else {
            0.0
        },
        strip_seam_delta,
        thumb,
        thumb_alpha,
    }
}

fn thumb_l2_delta(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        sum += d * d;
    }
    (sum / a.len().max(1) as f32).sqrt()
}

fn alpha_mask_iou(a: &[f32], b: &[f32]) -> f32 {
    let mut inter = 0u32;
    let mut uni = 0u32;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let ma = va > 0.12;
        let mb = vb > 0.12;
        if ma && mb {
            inter += 1;
        }
        if ma || mb {
            uni += 1;
        }
    }
    if uni == 0 {
        1.0
    } else {
        inter as f32 / uni as f32
    }
}

#[cfg(test)]
pub fn audit_flipbook(atlas: &RgbaImage, grid: GridSpec, playback: PlaybackMode) -> AuditReport {
    audit_flipbook_with_blend(atlas, grid, playback, BlendMode::PremultipliedFire)
}

pub fn audit_flipbook_with_blend(
    atlas: &RgbaImage,
    grid: GridSpec,
    playback: PlaybackMode,
    blend: BlendMode,
) -> AuditReport {
    let (cols, rows) = grid.dims();
    let (le, br) = match blend {
        BlendMode::Additive => (1.0, 1.0),
        BlendMode::Alpha => (0.0, 1.0),
        BlendMode::PremultipliedFire => (0.35, 1.2),
    };
    audit_flipbook_detailed(
        atlas,
        cols,
        rows,
        playback,
        OutputKind::Flipbook,
        ColorMode::Baked,
        le,
        br,
    )
}

/// Full V4 audit taking every Roblox property (`light_emission`, `brightness`, `output_kind`,
/// `color_mode`, `effective_dims`) directly from the `Recipe`.
pub fn audit_flipbook_for_recipe(atlas: &RgbaImage, recipe: &Recipe) -> AuditReport {
    let (cols, rows) = recipe.effective_dims();
    let le = match recipe.blend {
        BlendMode::Additive => recipe.roblox.light_emission.max(0.85),
        _ => recipe.roblox.light_emission,
    };
    audit_flipbook_detailed(
        atlas,
        cols,
        rows,
        recipe.playback,
        recipe.output_kind,
        recipe.color_mode,
        le,
        recipe.roblox.brightness,
    )
}

/// Audits `<take_dir>/flipbook.png` using the `recipe.json` saved next to it.
pub fn audit_take_dir(dir: &std::path::Path) -> anyhow::Result<AuditReport> {
    let recipe: Recipe = serde_json::from_str(&std::fs::read_to_string(dir.join("recipe.json"))?)?;
    let atlas = image::open(dir.join("flipbook.png"))?.to_rgba8();
    Ok(audit_flipbook_for_recipe(&atlas, &recipe))
}

/// Silhouette of one tile cut into a box: `Some(true)` when at least two sides of its bounding box
/// are flat, `None` when the frame is too small to judge. Tile-border alpha cannot see this,
/// because the cut can sit well inside the tile.
fn frame_is_box_cut(atlas: &RgbaImage, ox: u32, oy: u32, cw: u32, ch: u32) -> Option<bool> {
    const N: usize = 64;
    const SOLID: u32 = 48;
    const BAND_FRAC: f32 = 0.04;
    const FLAT: f32 = 0.70;

    // Box-filter the tile alpha down to N x N so grain and mip size do not matter.
    let span = |i: usize, len: u32| {
        let a = (i as u32 * len) / N as u32;
        let b = ((i as u32 + 1) * len) / N as u32;
        a..b.max(a + 1).min(len)
    };
    let mut mask = [[false; N]; N];
    for (my, row) in mask.iter_mut().enumerate() {
        for (mx, cell) in row.iter_mut().enumerate() {
            let (mut sum, mut n) = (0u32, 0u32);
            for y in span(my, ch) {
                for x in span(mx, cw) {
                    sum += u32::from(atlas.get_pixel(ox + x, oy + y)[3]);
                    n += 1;
                }
            }
            *cell = n > 0 && sum / n >= SOLID;
        }
    }

    // First and last solid cell of every column and every row.
    let extents = |get: &dyn Fn(usize, usize) -> bool| -> Vec<(usize, usize, usize)> {
        (0..N)
            .filter_map(|line| {
                let first = (0..N).find(|&k| get(line, k))?;
                let last = (0..N).rev().find(|&k| get(line, k))?;
                Some((line, first, last))
            })
            .collect()
    };
    let cols = extents(&|x, y| mask[y][x]);
    let rows = extents(&|y, x| mask[y][x]);

    let (x0, x1) = (cols.first()?.0, cols.last()?.0);
    let (y0, y1) = (rows.first()?.0, rows.last()?.0);
    let (bw, bh) = (x1 - x0 + 1, y1 - y0 + 1);
    if bw * 100 < N * 35 || bh * 100 < N * 35 {
        return None;
    }

    // Scales with the shape, otherwise small round blobs read as flat.
    let band = ((bw.max(bh) as f32 * BAND_FRAC).round() as usize).max(2);
    let share = |count: usize, len: usize| count as f32 / len as f32 >= FLAT;
    let flat_sides = [
        share(cols.iter().filter(|c| c.1 <= y0 + band).count(), bw),
        share(cols.iter().filter(|c| c.2 + band >= y1).count(), bw),
        share(rows.iter().filter(|r| r.1 <= x0 + band).count(), bh),
        share(rows.iter().filter(|r| r.2 + band >= x1).count(), bh),
    ];
    Some(flat_sides.iter().filter(|&&f| f).count() >= 2)
}

/// Frames that are box-cut, returned only when they are a meaningful share of the judged frames.
fn box_cut_frames(atlas: &RgbaImage, cols: u32, rows: u32) -> Vec<u32> {
    let cw = (atlas.width() / cols).max(1);
    let ch = (atlas.height() / rows).max(1);
    let judged: Vec<(u32, bool)> = (0..cols * rows)
        .into_par_iter()
        .filter_map(|fi| {
            let (ox, oy) = ((fi % cols) * cw, (fi / cols) * ch);
            frame_is_box_cut(atlas, ox, oy, cw, ch).map(|cut| (fi, cut))
        })
        .collect();
    let cut: Vec<u32> = judged.iter().filter(|j| j.1).map(|j| j.0).collect();
    if cut.len() >= 2 && cut.len() * 5 >= judged.len() {
        cut
    } else {
        Vec::new()
    }
}

#[allow(clippy::too_many_arguments)]
fn audit_flipbook_detailed(
    atlas: &RgbaImage,
    cols: u32,
    rows: u32,
    playback: PlaybackMode,
    output_kind: OutputKind,
    color_mode: ColorMode,
    light_emission: f32,
    brightness: f32,
) -> AuditReport {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let frame_count = cols * rows;
    let is_single_frame = output_kind.is_single_frame() || frame_count <= 1;
    let aw = atlas.width();
    let ah = atlas.height();
    let cw = (aw / cols).max(1);
    let ch = (ah / rows).max(1);

    let frame_stats: Vec<FrameStats> = (0..frame_count)
        .into_par_iter()
        .map(|fi| {
            let c = fi % cols;
            let r = fi / cols;
            analyze_frame(
                atlas,
                c * cw,
                r * ch,
                cw,
                ch,
                output_kind,
                light_emission,
                brightness,
            )
        })
        .collect();

    let mut coh_acc = 0.0f32;
    let mut ridge_acc = 0.0f32;
    let mut day_acc = 0.0f32;
    let mut cov_acc = 0.0f32;
    let mut thin_acc = 0.0f32;
    let mut med_acc = 0.0f32;
    let mut thick_acc = 0.0f32;
    let mut neg_acc = 0.0f32;
    let mut disc_acc = 0.0f32;
    let mut white_acc = 0.0f32;
    let mut vis_count = 0.0f32;
    let mut max_border_alpha = 0u8;
    let mut clipped_frames = Vec::new();
    let mut mip_clipped_frames = Vec::new();
    let mut peak_coverage = 0.0f32;
    let mut peak_fi = 0usize;
    let mut frame_coverages = Vec::with_capacity(frame_stats.len());

    for (fi, st) in frame_stats.iter().enumerate() {
        frame_coverages.push(st.coverage);
        cov_acc += st.coverage;
        if st.max_border_alpha > max_border_alpha {
            max_border_alpha = st.max_border_alpha;
        }
        if st.max_border_alpha > 16 {
            clipped_frames.push(fi as u32);
        } else if st.max_mip_border_alpha > 72 {
            mip_clipped_frames.push(fi as u32);
        }
        if st.coverage > peak_coverage {
            peak_coverage = st.coverage;
            peak_fi = fi;
        }
        if st.coverage > 0.008 {
            coh_acc += st.coherence_weighted;
            ridge_acc += st.thin_ridge_ratio;
            day_acc += st.daylight_contrast;
            thin_acc += st.thin_frac;
            med_acc += st.med_frac;
            thick_acc += st.thick_frac;
            neg_acc += st.neg_space;
            disc_acc += st.flat_disc_score;
            white_acc += st.white_clip_fraction;
            vis_count += 1.0;
        }
    }

    let mean_coherence = if vis_count > 0.0 {
        coh_acc / vis_count
    } else {
        0.0
    };
    let thin_ridge_ratio = if vis_count > 0.0 {
        ridge_acc / vis_count
    } else {
        0.0
    };
    let daylight_visibility_score = if vis_count > 0.0 {
        ((day_acc / vis_count) / 0.42 * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let thin_fraction = if vis_count > 0.0 {
        thin_acc / vis_count
    } else {
        0.0
    };
    let medium_fraction = if vis_count > 0.0 {
        med_acc / vis_count
    } else {
        0.0
    };
    let thick_fraction = if vis_count > 0.0 {
        thick_acc / vis_count
    } else {
        0.0
    };
    let negative_space_score = if vis_count > 0.0 {
        neg_acc / vis_count
    } else {
        0.0
    };
    let mean_flat_disc = if vis_count > 0.0 {
        disc_acc / vis_count
    } else {
        0.0
    };
    let mean_white_clip = if vis_count > 0.0 {
        white_acc / vis_count
    } else {
        0.0
    };

    // Big/Medium/Small medial-axis mass hierarchy score:
    // Penalizes skinny "just lines" AND hard flat cookie-cutter discs!
    let line_penalty = ((thin_fraction - 0.50).max(0.0) / 0.45 * 72.0).clamp(0.0, 72.0);
    let disc_penalty = ((mean_flat_disc - 0.42).max(0.0) / 0.50 * 44.0).clamp(0.0, 44.0);
    let balance_bonus =
        (medium_fraction.min(0.45) / 0.25 * 14.0) + (thick_fraction.min(0.65) / 0.25 * 14.0);
    let mass_hierarchy_score =
        (76.0 - line_penalty - disc_penalty + balance_bonus).clamp(0.0, 100.0);

    let thickness = ThicknessSpectrum {
        thin_fraction,
        medium_fraction,
        thick_fraction,
        mass_hierarchy_score,
    };

    // IoU-based active silhouette evolution: compares peak active frame against early/decay active frame
    // (immune to static shapes that merely brighten/fade in place!)
    let silhouette_evolution_score = if is_single_frame || frame_stats.len() < 3 {
        100.0
    } else {
        let mut best_dissim = 0.0f32;
        let active_indices: Vec<usize> = frame_stats
            .iter()
            .enumerate()
            .filter(|(_, s)| s.coverage > (peak_coverage * 0.18).max(0.01))
            .map(|(i, _)| i)
            .collect();
        if active_indices.len() >= 2 {
            let first_act = active_indices[0];
            let last_act = *active_indices.last().unwrap();
            for &other in &[first_act, last_act] {
                if other != peak_fi {
                    let iou = alpha_mask_iou(
                        &frame_stats[peak_fi].thumb_alpha,
                        &frame_stats[other].thumb_alpha,
                    );
                    best_dissim = best_dissim.max(1.0 - iou);
                }
            }
            if first_act != last_act {
                let iou = alpha_mask_iou(
                    &frame_stats[first_act].thumb_alpha,
                    &frame_stats[last_act].thumb_alpha,
                );
                best_dissim = best_dissim.max(1.0 - iou);
            }
        }
        (best_dissim / 0.65 * 100.0).clamp(0.0, 100.0)
    };

    let avg_overdraw = cov_acc / frame_count.max(1) as f32;
    let vram_mipmapped_mb = (aw as f32 * ah as f32 * 4.0 * 1.333) / (1024.0 * 1024.0);
    let cost_tier = if avg_overdraw > 0.58 || peak_coverage > 0.85 {
        "high"
    } else if avg_overdraw > 0.34 || peak_coverage > 0.60 {
        "medium"
    } else {
        "low"
    };
    let recommended_mobile_rate = match cost_tier {
        "high" => "Emit(1) bursts only (Rate 0, max 2-4 simultaneous on mobile)".to_string(),
        "medium" => "Emit(1-2) or Rate <= 6/s on mobile".to_string(),
        _ => "Emit(1-4) or Rate <= 18/s safe on mobile".to_string(),
    };
    let mobile_budget = RobloxMobileBudget {
        vram_mipmapped_mb,
        avg_overdraw_coverage: avg_overdraw,
        peak_overdraw_coverage: peak_coverage,
        cost_tier,
        recommended_mobile_rate,
    };

    // Scale-normalized multi-scale lineiness score (0..100; lower = smoother)
    let ridge_term = (thin_ridge_ratio * 165.0).min(100.0);
    let ridge_coh_gate = (thin_ridge_ratio / 0.12).clamp(0.0, 1.0);
    let coh_term = ((mean_coherence - 0.55).max(0.0) / 0.42 * 100.0).min(100.0) * ridge_coh_gate;
    // Extreme coherence + thin medial axis cannot hide behind a zero gate
    let extreme_line_floor =
        if mean_coherence > 0.88 && thin_fraction > 0.68 && thin_ridge_ratio > 0.15 {
            ((thin_fraction - 0.55) * 90.0).clamp(0.0, 45.0)
        } else {
            0.0
        };
    let lineiness_score = (ridge_term * 0.78 + coh_term * 0.22)
        .max(extreme_line_floor)
        .clamp(0.0, 100.0);
    let smoothness_score = (100.0 - lineiness_score).clamp(0.0, 100.0);

    // Temporal continuity, flicker & frozen frames
    let mut deltas = Vec::new();
    let mut active_deltas = Vec::new();
    let mut frozen_frames = Vec::new();
    let mut cov_sign_flips = 0u32;
    let mut prev_cov_sign = 0i8;

    if !is_single_frame {
        for i in 1..frame_stats.len() {
            let d = thumb_l2_delta(&frame_stats[i - 1].thumb, &frame_stats[i].thumb);
            deltas.push(d);
            if frame_stats[i - 1].coverage > 0.01 || frame_stats[i].coverage > 0.01 {
                active_deltas.push(d);
            }
            if d < 0.0012 && frame_stats[i].coverage > 0.02 {
                frozen_frames.push(i as u32);
            }
            let dc = frame_stats[i].coverage - frame_stats[i - 1].coverage;
            if dc.abs() > 0.035 {
                let s = if dc > 0.0 { 1 } else { -1 };
                if prev_cov_sign != 0 && s != prev_cov_sign {
                    cov_sign_flips += 1;
                }
                prev_cov_sign = s;
            }
        }
    }
    let mean_delta = if !deltas.is_empty() {
        deltas.iter().sum::<f32>() / deltas.len() as f32
    } else {
        0.0
    };
    let mut sorted = if !active_deltas.is_empty() {
        active_deltas.clone()
    } else {
        deltas.clone()
    };
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_delta = if !sorted.is_empty() {
        sorted[sorted.len() / 2]
    } else {
        0.0
    };
    let max_delta = sorted.last().copied().unwrap_or(0.0);
    let popping_ratio = if median_delta > 1e-4 {
        max_delta / median_delta
    } else {
        1.0
    };

    // Sustained flicker: frequent large coverage/intensity oscillations OR sustained huge frame jumps
    let mut delta_oscillations = 0u32;
    for i in 1..deltas.len() {
        if (deltas[i] - deltas[i - 1]).abs() > 0.05 && deltas[i] > 0.06 {
            delta_oscillations += 1;
        }
    }
    let sustained_flicker = !is_single_frame
        && frame_count >= 6
        && ((cov_sign_flips >= (frame_count / 3).max(3))
            || (median_delta > 0.17 && active_deltas.len() >= 4)
            || (delta_oscillations >= (frame_count / 2).max(4) && median_delta > 0.09));

    let loop_seam_ratio = if !is_single_frame
        && playback.is_looping()
        && frame_stats.len() >= 2
        && median_delta > 1e-4
    {
        let seam = thumb_l2_delta(&frame_stats.last().unwrap().thumb, &frame_stats[0].thumb);
        Some(seam / median_delta)
    } else {
        None
    };

    // PingPong turnaround check (first/last steps shouldn't jump abruptly)
    let pingpong_bad_turnaround = !is_single_frame
        && playback == PlaybackMode::PingPong
        && deltas.len() >= 4
        && median_delta > 1e-4
        && ((deltas[0] / median_delta > 3.2) || (*deltas.last().unwrap() / median_delta > 3.2));

    let start_alpha_max = frame_stats.first().map(|s| s.max_alpha).unwrap_or(0);
    let end_alpha_max = frame_stats.last().map(|s| s.max_alpha).unwrap_or(0);
    let mut dead_middle_frames = Vec::new();
    if !is_single_frame && playback == PlaybackMode::OneShot && frame_stats.len() >= 6 {
        let lo = frame_stats.len() / 6;
        let hi = (frame_stats.len() * 2) / 3;
        for (i, st) in frame_stats.iter().enumerate().take(hi).skip(lo) {
            if st.coverage < 0.004 {
                dead_middle_frames.push(i as u32);
            }
        }
    }

    // Whole-sequence dead leading/trailing frames check (allow 1 intentional fade-out final frame on OneShot)
    let mut dead_all_frames = Vec::new();
    if !is_single_frame && frame_stats.len() >= 6 {
        for (i, st) in frame_stats.iter().enumerate() {
            if st.coverage < 0.004 {
                let is_expected_oneshot_end =
                    playback == PlaybackMode::OneShot && i + 1 == frame_stats.len();
                if !is_expected_oneshot_end {
                    dead_all_frames.push(i as u32);
                }
            }
        }
    }

    let valid_dims = if output_kind.is_strip() {
        aw.is_power_of_two() && ah.is_power_of_two() && aw <= 1024 && ah <= 1024
    } else if cols != rows {
        aw <= 1024
            && ah <= 1024
            && aw.is_multiple_of(cols)
            && ah.is_multiple_of(rows)
            && (aw / cols) == (ah / rows)
    } else {
        aw == ah && aw.is_power_of_two()
    };

    let roblox = RobloxReadiness {
        is_power_of_two: valid_dims,
        within_1024: aw <= 1024 && ah <= 1024,
        valid_grid: frame_count <= 64 && aw.is_multiple_of(cols) && ah.is_multiple_of(rows),
        atlas_size: format!("{aw}x{ah}"),
        frame_count,
    };

    let mut issues = Vec::new();
    let mut recs = Vec::new();
    let mut score = 100i32;

    if peak_coverage < 0.01 {
        issues.push(AuditIssue {
            severity: "error",
            code: "empty_flipbook",
            message: "Flipbook appears nearly empty (peak coverage < 1%).".into(),
            frames: vec![],
        });
        recs.push("Increase optical_density, emission_strength, or exposure.".into());
        score -= 55;
    } else if !output_kind.is_strip() && peak_coverage < 0.08 {
        issues.push(AuditIssue {
            severity: "warn",
            code: "under_framed",
            message: format!(
                "Effect is under-framed (peak coverage={:.1}% < 8%), wasting atlas resolution.",
                peak_coverage * 100.0
            ),
            frames: vec![peak_fi as u32],
        });
        recs.push(
            "Enable post.auto_frame = true (target_fill ~0.78) to maximize sprite detail.".into(),
        );
        score -= 10;
    }

    if lineiness_score >= 48.0 {
        issues.push(AuditIssue {
            severity: "error",
            code: "high_lineiness",
            message: format!(
                "Flipbook looks sharply lined/streaky (lineiness={lineiness_score:.1}, thin_ridge={thin_ridge_ratio:.3})."
            ),
            frames: vec![],
        });
        recs.push("Increase warp_strength, erosion_softness, thickness, bloom_strength, or switch to coupled_vfx/sim3d.".into());
        score -= 35;
    } else if lineiness_score >= 30.0 {
        issues.push(AuditIssue {
            severity: "warn",
            code: "moderate_lineiness",
            message: format!("Crisp directional ridges detected (lineiness={lineiness_score:.1})."),
            frames: vec![],
        });
        recs.push(
            "Raise ssaa/motion_blur_samples, thickness, or erosion_softness for silkier edges."
                .into(),
        );
        score -= 14;
    }

    let mut flagged_thin = false;
    if peak_coverage >= 0.01 && thin_fraction > 0.68 && thick_fraction < 0.12 {
        flagged_thin = true;
        issues.push(AuditIssue {
            severity: "warn",
            code: "thin_line_silhouette",
            message: format!(
                "Medial-axis silhouette reads like mostly thin lines (thin={:.0}%, thick={:.0}%).",
                thin_fraction * 100.0,
                thick_fraction * 100.0
            ),
            frames: vec![],
        });
        recs.push("Increase thickness / optical_density / bloom_strength or use coupled_vfx for Big/Medium/Small mass hierarchy.".into());
        score -= 18;
    }

    if peak_coverage >= 0.18 && mean_flat_disc > 0.55 {
        issues.push(AuditIssue {
            severity: "warn",
            code: "flat_disc_silhouette",
            message: format!(
                "Hard cookie-cutter circular disc silhouette detected (disc_score={:.2}, neg_space={negative_space_score:.0}).",
                mean_flat_disc
            ),
            frames: vec![peak_fi as u32],
        });
        recs.push("Increase curl_strength, vorticity, cavity_strength, or erosion_softness to break circular boundaries.".into());
        score -= 18;
    } else if peak_coverage >= 0.01 && !flagged_thin && mass_hierarchy_score < 60.0 {
        issues.push(AuditIssue {
            severity: "warn",
            code: "weak_mass_hierarchy",
            message: format!(
                "Weak Big/Medium/Small mass hierarchy (mass={mass_hierarchy_score:.0}/100)."
            ),
            frames: vec![],
        });
        recs.push("Balance primary body mass with medium curls and wispy tapering tails.".into());
        score -= 10;
    }

    if peak_coverage >= 0.12 && !output_kind.is_strip() && negative_space_score < 16.0 {
        issues.push(AuditIssue {
            severity: "warn",
            code: "low_negative_space",
            message: format!(
                "Low silhouette negative space / concavity (neg_space={negative_space_score:.1}/100)."
            ),
            frames: vec![],
        });
        recs.push("Raise cavity_strength, turbulence, or warp_strength for organic negative-space cutouts.".into());
        score -= 6;
    }

    if daylight_visibility_score < 38.0 && peak_coverage >= 0.01 {
        issues.push(AuditIssue {
            severity: "warn",
            code: "low_daylight_contrast",
            message: format!(
                "Low contrast or additive washout on Roblox daytime sky/overcast (daylight_vis={daylight_visibility_score:.1}/100)."
            ),
            frames: vec![],
        });
        recs.push("Lower roblox.light_emission, switch Additive -> PremultipliedFire, deepen shadow palette, or enable dark rim contrast.".into());
        score -= 10;
    }

    if color_mode != ColorMode::Tintable && peak_coverage >= 0.02 && mean_white_clip > 0.35 {
        issues.push(AuditIssue {
            severity: "warn",
            code: "white_clipping",
            message: format!(
                "Excessive blown-out white clipping ({:.0}% of opaque area >= 250 RGB).",
                mean_white_clip * 100.0
            ),
            frames: vec![],
        });
        recs.push(
            "Lower post.exposure, core_hotness, or emission_strength to preserve hue richness."
                .into(),
        );
        score -= 8;
    }

    if !clipped_frames.is_empty() {
        issues.push(AuditIssue {
            severity: if max_border_alpha > 64 { "error" } else { "warn" },
            code: "border_clip",
            message: format!(
                "Tile border clipping detected on {} frame(s) (max border alpha={max_border_alpha}).",
                clipped_frames.len()
            ),
            frames: clipped_frames.clone(),
        });
        recs.push("Increase post.border_margin (e.g. 0.09) or enable post.auto_frame.".into());
        score -= if max_border_alpha > 64 { 24 } else { 10 };
    } else if !mip_clipped_frames.is_empty() {
        issues.push(AuditIssue {
            severity: "warn",
            code: "mipmap_border_bleed",
            message: format!(
                "High opacity inside 4-8px mipmap margin on {} frame(s) risks neighbor tile bleed at distance.",
                mip_clipped_frames.len()
            ),
            frames: mip_clipped_frames.clone(),
        });
        recs.push("Raise post.border_margin or lower post.target_fill (e.g. 0.74).".into());
        score -= 6;
    }

    if output_kind.is_strip() && !frame_stats.is_empty() && frame_stats[0].strip_seam_delta > 0.14 {
        issues.push(AuditIssue {
            severity: "warn",
            code: "strip_horizontal_seam",
            message: format!(
                "Beam/Trail strip has visible left-to-right tiling seam (delta={:.3}).",
                frame_stats[0].strip_seam_delta
            ),
            frames: vec![0],
        });
        recs.push(
            "Ensure periodic horizontal noise (fbm3_tile_x) and zero L/R fade for seamless strips."
                .into(),
        );
        score -= 12;
    }

    if !is_single_frame {
        if popping_ratio > 3.8 && frame_count >= 8 {
            issues.push(AuditIssue {
                severity: "warn",
                code: "temporal_pop",
                message: format!("Abrupt motion jump detected (popping_ratio={popping_ratio:.2})."),
                frames: vec![],
            });
            recs.push("Raise grid density to 8x8, enable trim_empty_frames, or increase motion_blur_samples.".into());
            score -= 8;
        }

        if sustained_flicker {
            issues.push(AuditIssue {
                severity: "warn",
                code: "temporal_flicker",
                message: format!(
                    "Sustained frame-to-frame flicker/oscillation detected (median_delta={median_delta:.3}, flips={cov_sign_flips})."
                ),
                frames: vec![],
            });
            recs.push("Increase substeps_per_frame, motion_blur_samples, or reduce high-frequency noise speed.".into());
            score -= 14;
        }

        if frozen_frames.len() >= 2 {
            issues.push(AuditIssue {
                severity: "warn",
                code: "frozen_frames",
                message: format!(
                    "{} duplicate/frozen frame(s) detected with no motion.",
                    frozen_frames.len()
                ),
                frames: frozen_frames.clone(),
            });
            recs.push("Check animation speed, warmup_steps, or enable trim_empty_frames.".into());
            score -= 10;
        }

        if peak_coverage >= 0.02 && silhouette_evolution_score < 15.0 {
            issues.push(AuditIssue {
                severity: "warn",
                code: "static_silhouette",
                message: format!(
                    "Silhouette barely evolves across animation (evolution={silhouette_evolution_score:.1}/100)."
                ),
                frames: vec![],
            });
            recs.push("Increase expansion, swirl, curl_strength, or erosion over lifetime.".into());
            score -= 8;
        }

        if let Some(seam) = loop_seam_ratio {
            if seam > 2.2 {
                issues.push(AuditIssue {
                    severity: "warn",
                    code: "loop_seam",
                    message: format!(
                        "Visible loop seam between last and first frame (ratio={seam:.2})."
                    ),
                    frames: vec![frame_count - 1, 0],
                });
                recs.push("Use periodic loop shaders (noise_loop2/fbm_loop2) or dual-cycle HDR crossfade.".into());
                score -= 12;
            }
        }

        if pingpong_bad_turnaround {
            issues.push(AuditIssue {
                severity: "warn",
                code: "pingpong_turnaround",
                message: "PingPong flipbook has an abrupt velocity jump at turnaround endpoints."
                    .into(),
                frames: vec![0, frame_count - 1],
            });
            recs.push("Ease motion near t=0 and t=1 for smooth PingPong reversal.".into());
            score -= 8;
        }

        if playback == PlaybackMode::OneShot && end_alpha_max > 28 {
            issues.push(AuditIssue {
                severity: "warn",
                code: "hard_end",
                message: format!(
                    "Final frame has visible opacity (end_alpha_max={end_alpha_max})."
                ),
                frames: vec![frame_count - 1],
            });
            recs.push(
                "Lower fade_out_start or decay so OneShot finishes cleanly at alpha=0.".into(),
            );
            score -= 8;
        }

        if !dead_middle_frames.is_empty() {
            issues.push(AuditIssue {
                severity: "warn",
                code: "dead_middle",
                message: format!(
                    "{} middle frame(s) have almost no visible content.",
                    dead_middle_frames.len()
                ),
                frames: dead_middle_frames.clone(),
            });
            score -= 10;
        }

        if frame_count >= 6
            && (dead_all_frames.len() as f32 / frame_count as f32) > 0.20
            && peak_coverage >= 0.01
        {
            issues.push(AuditIssue {
                severity: "warn",
                code: "dead_frames",
                message: format!(
                    "{}/{} frames ({:.0}%) are empty dead leading/trailing frames.",
                    dead_all_frames.len(),
                    frame_count,
                    dead_all_frames.len() as f32 / frame_count as f32 * 100.0
                ),
                frames: dead_all_frames,
            });
            recs.push("Enable post.trim_empty_frames = true or widen active lifecycle.".into());
            score -= 10;
        }
    }

    if mobile_budget.cost_tier == "high" {
        issues.push(AuditIssue {
            severity: "warn",
            code: "high_mobile_overdraw",
            message: format!(
                "High mobile fill-rate/overdraw (avg={:.0}%, peak={:.0}%).",
                avg_overdraw * 100.0,
                peak_coverage * 100.0
            ),
            frames: vec![],
        });
        recs.push(
            "Keep Rate=0 with Emit(1-2) bursts or increase negative space to cut mobile overdraw."
                .into(),
        );
        score -= 6;
    }

    // Strips and decals are flat-edged by design.
    let box_cut = if is_single_frame {
        Vec::new()
    } else {
        box_cut_frames(atlas, cols, rows)
    };
    if !box_cut.is_empty() {
        issues.push(AuditIssue {
            severity: "error",
            code: "rectangular_clip",
            message: format!(
                "Silhouette is cut into a box (flat straight sides) in {} frames.",
                box_cut.len()
            ),
            frames: box_cut,
        });
        recs.push("Matter is hitting the simulation domain or a fade edge: widen border_margin, lower forces, or erode the edge with noise.".into());
        score -= 30;
    }

    if !roblox.is_power_of_two || !roblox.within_1024 || !roblox.valid_grid {
        issues.push(AuditIssue {
            severity: "error",
            code: "roblox_constraints",
            message: format!(
                "Roblox constraints failed (valid_dims={}, <=1024={}, valid_grid={}).",
                roblox.is_power_of_two, roblox.within_1024, roblox.valid_grid
            ),
            frames: vec![],
        });
        recs.push("Use power-of-two atlas <= 1024 and <= 64 frames (2x2, 4x4, 8x8, or rectangular Custom).".into());
        score -= 25;
    }

    let final_score = score.clamp(0, 100) as u32;
    let grade = match final_score {
        92..=100 => "A",
        82..=91 => "B",
        70..=81 => "C",
        55..=69 => "D",
        _ => "F",
    };
    let has_error = issues.iter().any(|i| i.severity == "error");

    AuditReport {
        score: final_score,
        grade,
        passed: !has_error && final_score >= 70,
        lineiness_score,
        smoothness_score,
        daylight_visibility_score,
        negative_space_score,
        silhouette_evolution_score,
        thickness,
        mean_coherence,
        thin_ridge_ratio,
        border: BorderReport {
            max_border_alpha,
            clipped_frames,
        },
        temporal: TemporalReport {
            mean_frame_delta: mean_delta,
            median_frame_delta: median_delta,
            max_frame_delta: max_delta,
            popping_ratio,
            frozen_frames,
            loop_seam_ratio,
        },
        lifecycle: LifecycleReport {
            start_alpha_max,
            peak_coverage,
            end_alpha_max,
            dead_middle_frames,
        },
        mobile_budget,
        roblox,
        issues,
        recommendations: recs,
        frame_coverages,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn flags_harsh_ai_radial_lines_as_high_lineiness_and_thin_silhouette() {
        let mut img = RgbaImage::from_pixel(512, 512, Rgba([0, 0, 0, 0]));
        let cell = 128i32;
        for r in 0..4 {
            for c in 0..4 {
                let cx = c * cell + cell / 2;
                let cy = r * cell + cell / 2;
                for k in 0..18 {
                    let ang = (k as f32) * std::f32::consts::TAU / 18.0;
                    for d in 8..54 {
                        let px = cx + (ang.cos() * d as f32) as i32;
                        let py = cy + (ang.sin() * d as f32) as i32;
                        if px >= c * cell
                            && px < (c + 1) * cell
                            && py >= r * cell
                            && py < (r + 1) * cell
                        {
                            img.put_pixel(px as u32, py as u32, Rgba([255, 220, 120, 255]));
                        }
                    }
                }
            }
        }
        let report = audit_flipbook(&img, GridSpec::Grid4x4, PlaybackMode::OneShot);
        assert!(
            report.lineiness_score > 40.0,
            "expected high lineiness on 1px spokes, got {}",
            report.lineiness_score
        );
        assert!(report.issues.iter().any(|i| i.code.contains("lineiness")));
        assert!(
            report
                .issues
                .iter()
                .any(|i| i.code == "thin_line_silhouette"),
            "expected thin_line_silhouette issue on 1px radial burst, got {:?}",
            report.issues
        );
        assert!(report.thickness.thin_fraction > 0.85);
    }

    #[test]
    fn flags_antialiased_thin_glowing_ring_like_thin_bad_recipe() {
        // Simulates a 4x4 1024px anti-aliased thin shockwave ring with wide faint alpha halo
        let mut img = RgbaImage::from_pixel(1024, 1024, Rgba([0, 0, 0, 0]));
        let cell = 256i32;
        for r in 0..4 {
            for c in 0..4 {
                let fi = (r * 4 + c) as f32 / 15.0;
                let env = (fi * std::f32::consts::PI).sin();
                if env < 0.05 {
                    continue;
                }
                let radius = 32.0 + fi * 62.0;
                for y in 0..cell {
                    for x in 0..cell {
                        let dx = (x - cell / 2) as f32;
                        let dy = (y - cell / 2) as f32;
                        let dr = (dx * dx + dy * dy).sqrt() - radius;
                        // Thin 4px core + soft wide halo (like field_vfx shockwave_ring thickness=0.03)
                        let core = (-dr * dr / (2.0 * 3.5 * 3.5)).exp();
                        let halo = (-dr.abs() / 12.0).exp() * 0.28;
                        let a = ((core + halo) * env).clamp(0.0, 1.0);
                        if a > 0.02 {
                            let rr = (245.0 * (0.5 + 0.5 * core)).min(255.0) as u8;
                            let gg = (130.0 * core).min(255.0) as u8;
                            let bb = (35.0 * core).min(255.0) as u8;
                            img.put_pixel(
                                (c * cell + x) as u32,
                                (r * cell + y) as u32,
                                Rgba([rr, gg, bb, (a * 255.0) as u8]),
                            );
                        }
                    }
                }
            }
        }
        let report = audit_flipbook_with_blend(
            &img,
            GridSpec::Grid4x4,
            PlaybackMode::OneShot,
            BlendMode::Additive,
        );
        assert!(
            report.lineiness_score >= 48.0,
            "anti-aliased thin ring must trigger high lineiness, got {} (thin_ridge={})",
            report.lineiness_score,
            report.thin_ridge_ratio
        );
        assert!(!report.passed, "thin glowing additive ring must fail audit");
        assert!(
            report
                .issues
                .iter()
                .any(|i| i.code == "thin_line_silhouette"),
            "expected thin_line_silhouette on AA thin ring, got {:?}",
            report.issues
        );
    }

    #[test]
    fn penalizes_solid_cookie_cutter_disc_silhouette() {
        let mut img = RgbaImage::from_pixel(512, 512, Rgba([0, 0, 0, 0]));
        let cell = 128i32;
        for r in 0..4 {
            for c in 0..4 {
                let fi = (r * 4 + c) as f32 / 15.0;
                if fi > 0.92 {
                    continue;
                }
                let radius = 44.0f32;
                for y in 0..cell {
                    for x in 0..cell {
                        let dx = (x - cell / 2) as f32;
                        let dy = (y - cell / 2) as f32;
                        if dx * dx + dy * dy <= radius * radius {
                            img.put_pixel(
                                (c * cell + x) as u32,
                                (r * cell + y) as u32,
                                Rgba([180, 90, 220, 255]),
                            );
                        }
                    }
                }
            }
        }
        let report = audit_flipbook(&img, GridSpec::Grid4x4, PlaybackMode::OneShot);
        assert!(
            report
                .issues
                .iter()
                .any(|i| i.code == "flat_disc_silhouette"),
            "solid circular puck must trigger flat_disc_silhouette, got {:?}",
            report.issues
        );
        assert!(
            report.score < 85,
            "cookie-cutter disc should lose significant score, got {}",
            report.score
        );
    }

    #[test]
    fn flags_sustained_flicker() {
        let mut img = RgbaImage::from_pixel(512, 512, Rgba([0, 0, 0, 0]));
        let cell = 128i32;
        for r in 0..4 {
            for c in 0..4 {
                let idx = r * 4 + c;
                let big = idx % 2 == 0;
                let rad = if big { 46.0f32 } else { 14.0f32 };
                for y in 0..cell {
                    for x in 0..cell {
                        let dx = (x - cell / 2) as f32;
                        let dy = (y - cell / 2) as f32;
                        let d2 = dx * dx + dy * dy;
                        let v = (-d2 / (2.0 * (rad * 0.5) * (rad * 0.5))).exp();
                        if v > 0.05 {
                            img.put_pixel(
                                (c * cell + x) as u32,
                                (r * cell + y) as u32,
                                Rgba([240, 140, 50, (v * 255.0) as u8]),
                            );
                        }
                    }
                }
            }
        }
        let report = audit_flipbook(&img, GridSpec::Grid4x4, PlaybackMode::Loop);
        assert!(
            report.issues.iter().any(|i| i.code == "temporal_flicker"),
            "alternating frames must trigger temporal_flicker, got {:?}",
            report.issues
        );
    }

    #[test]
    fn flags_bright_sky_additive_washout() {
        let mut img = RgbaImage::from_pixel(256, 256, Rgba([0, 0, 0, 0]));
        for r in 0..2 {
            for c in 0..2 {
                for y in 24..104 {
                    for x in 24..104 {
                        img.put_pixel(c * 128 + x, r * 128 + y, Rgba([255, 195, 110, 210]));
                    }
                }
            }
        }
        let report = audit_flipbook_with_blend(
            &img,
            GridSpec::Grid2x2,
            PlaybackMode::OneShot,
            BlendMode::Additive,
        );
        assert!(
            report.daylight_visibility_score < 38.0,
            "additive bright yellow-orange washout should score < 38 on daylight, got {}",
            report.daylight_visibility_score
        );
        assert!(report
            .issues
            .iter()
            .any(|i| i.code == "low_daylight_contrast"));
    }

    #[test]
    fn flags_wasted_dead_leading_and_trailing_frames() {
        let mut img = RgbaImage::from_pixel(512, 512, Rgba([0, 0, 0, 0]));
        let cell = 128i32;
        // Only frames 4..10 have content; 9/16 frames are completely empty
        for idx in 4..10 {
            let r = idx / 4;
            let c = idx % 4;
            for y in 30..98 {
                for x in 30..98 {
                    img.put_pixel(
                        (c * cell + x) as u32,
                        (r * cell + y) as u32,
                        Rgba([220, 90, 30, 190]),
                    );
                }
            }
        }
        let report = audit_flipbook(&img, GridSpec::Grid4x4, PlaybackMode::OneShot);
        assert!(
            report.issues.iter().any(|i| i.code == "dead_frames"),
            "wasted leading/trailing empty frames must trigger dead_frames, got {:?}",
            report.issues
        );
    }

    #[test]
    fn flags_clipped_tile_borders() {
        let mut img = RgbaImage::from_pixel(256, 256, Rgba([0, 0, 0, 0]));
        for y in 0..128 {
            img.put_pixel(128, y, Rgba([255, 100, 50, 255]));
        }
        let report = audit_flipbook(&img, GridSpec::Grid2x2, PlaybackMode::OneShot);
        assert!(report.border.clipped_frames.contains(&1));
        assert!(report.issues.iter().any(|i| i.code == "border_clip"));
    }

    #[test]
    fn smooth_gaussian_sequence_scores_high() {
        let mut img = RgbaImage::from_pixel(512, 512, Rgba([0, 0, 0, 0]));
        let cell = 128i32;
        for r in 0..4 {
            for c in 0..4 {
                let fi = (r * 4 + c) as f32 / 15.0;
                let rad = 18.0 + fi * 22.0;
                let env = (fi * std::f32::consts::PI).sin();
                for y in 0..cell {
                    for x in 0..cell {
                        let dx = (x - cell / 2) as f32;
                        let dy = (y - cell / 2) as f32;
                        let d2 = dx * dx + dy * dy;
                        let v = (-d2 / (2.0 * (rad * 0.48) * (rad * 0.48))).exp() * env;
                        if v > 0.01 {
                            let a = (v.min(1.0) * 255.0) as u8;
                            let rr = (255.0 * (0.4 + 0.6 * v)).min(255.0) as u8;
                            let gg = (160.0 * v).min(255.0) as u8;
                            let bb = (60.0 * v).min(255.0) as u8;
                            img.put_pixel(
                                (c * cell + x) as u32,
                                (r * cell + y) as u32,
                                Rgba([rr, gg, bb, a]),
                            );
                        }
                    }
                }
            }
        }
        let report = audit_flipbook(&img, GridSpec::Grid4x4, PlaybackMode::OneShot);
        assert!(
            report.lineiness_score < 20.0,
            "smooth gaussian should have low lineiness, got {}",
            report.lineiness_score
        );
        assert!(
            report.thickness.mass_hierarchy_score > 75.0,
            "smooth gaussian should have strong mass hierarchy, got {}",
            report.thickness.mass_hierarchy_score
        );
        assert!(
            report.passed,
            "smooth gaussian must pass, issues={:?}",
            report.issues
        );
    }

    /// 4x4 atlas where every tile holds a soft-edged shape given by `inside(dx, dy)` in -1..1.
    fn atlas_of(inside: impl Fn(f32, f32) -> f32) -> RgbaImage {
        let mut img = RgbaImage::new(512, 512);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let dx = ((x % 128) as f32 - 63.5) / 64.0;
            let dy = ((y % 128) as f32 - 63.5) / 64.0;
            let a = (inside(dx, dy) * 16.0).clamp(0.0, 1.0);
            *px = Rgba([220, 160, 90, (a * 255.0) as u8]);
        }
        img
    }

    fn box_cut(img: &RgbaImage) -> bool {
        audit_flipbook(img, GridSpec::Grid4x4, PlaybackMode::OneShot)
            .issues
            .iter()
            .any(|i| i.code == "rectangular_clip")
    }

    #[test]
    fn flags_shape_cut_into_a_box_well_inside_the_tile() {
        let square = atlas_of(|dx, dy| 0.7 - dx.abs().max(dy.abs()));
        assert!(box_cut(&square));
    }

    #[test]
    fn does_not_flag_round_lumpy_or_single_flat_side_shapes() {
        let disc = atlas_of(|dx, dy| 0.7 - (dx * dx + dy * dy).sqrt());
        assert!(!box_cut(&disc), "disc has no straight sides");

        let lumpy = atlas_of(|dx, dy| {
            let angle = dy.atan2(dx);
            0.65 + 0.12 * (angle * 5.0).sin() - (dx * dx + dy * dy).sqrt()
        });
        assert!(!box_cut(&lumpy), "lumpy blob has no straight sides");

        // A dome on flat ground is a legitimate silhouette.
        let dome = atlas_of(|dx, dy| (0.7 - (dx * dx + dy * dy).sqrt()).min(0.3 - dy));
        assert!(!box_cut(&dome), "one flat side is allowed");
    }

    #[test]
    fn flags_low_daylight_contrast_on_pale_sky_additive_blob() {
        let mut img = RgbaImage::from_pixel(256, 256, Rgba([0, 0, 0, 0]));
        for r in 0..2 {
            for c in 0..2 {
                for y in 24..104 {
                    for x in 24..104 {
                        img.put_pixel(c * 128 + x, r * 128 + y, Rgba([130, 175, 225, 110]));
                    }
                }
            }
        }
        let report = audit_flipbook_with_blend(
            &img,
            GridSpec::Grid2x2,
            PlaybackMode::OneShot,
            BlendMode::Alpha,
        );
        assert!(
            report.daylight_visibility_score < 35.0,
            "pale sky blob should score < 35, got {}",
            report.daylight_visibility_score
        );
    }
}
