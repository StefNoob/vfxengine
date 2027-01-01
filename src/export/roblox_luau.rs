use crate::recipe::{ColorMode, GridSpec, OutputKind, PlaybackMode, Recipe, RobloxEmitterConfig};
use anyhow::{anyhow, Result};
use image::RgbaImage;

const ROBLOX_MAX_SEQ_KEYPOINTS: usize = 20;
const ROBLOX_MAX_FLIPBOOK_FPS: f32 = 30.0;

fn safe_ident(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if s.is_empty() {
        "VFX".to_string()
    } else {
        s
    }
}

fn escape_luau_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Normalizes keypoint timestamps for Roblox `ColorSequence` / `NumberSequence`:
/// - Drops NaN timestamps, clamps to `[0.0, 1.0]`, quantizes to 3 decimals (`0..=1000`),
/// - Deduplicates colliding timestamps, guarantees exact `0.000` start and `1.000` end,
/// - Enforces Roblox's hard maximum of 20 keypoints.
fn normalize_sequence_points<T: Clone>(raw: Vec<(f32, T)>) -> Vec<(u32, T)> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut pts: Vec<(u32, T)> = raw
        .into_iter()
        .filter(|(t, _)| t.is_finite())
        .map(|(t, v)| ((t.clamp(0.0, 1.0) * 1000.0).round() as u32, v))
        .collect();
    if pts.is_empty() {
        return Vec::new();
    }
    pts.sort_by_key(|(t, _)| *t);

    // Deduplicate colliding quantized timestamps (keep last value at the same millisecond).
    let mut dedup: Vec<(u32, T)> = Vec::with_capacity(pts.len());
    for (t, v) in pts {
        if let Some(last) = dedup.last_mut() {
            if last.0 == t {
                last.1 = v;
                continue;
            }
        }
        dedup.push((t, v));
    }

    // Guarantee exact 0.000 first keypoint and 1.000 last keypoint.
    if dedup[0].0 > 0 {
        let first_val = dedup[0].1.clone();
        dedup.insert(0, (0, first_val));
    }
    if dedup.last().unwrap().0 < 1000 {
        let last_val = dedup.last().unwrap().1.clone();
        dedup.push((1000, last_val));
    }
    if dedup.len() == 1 {
        let only = dedup[0].1.clone();
        dedup[0].0 = 0;
        dedup.push((1000, only));
    }

    // Enforce Roblox's 20-keypoint cap while preserving exact start and end endpoints.
    if dedup.len() > ROBLOX_MAX_SEQ_KEYPOINTS {
        let n = dedup.len();
        let mut capped = Vec::with_capacity(ROBLOX_MAX_SEQ_KEYPOINTS);
        capped.push(dedup[0].clone());
        let inner_slots = ROBLOX_MAX_SEQ_KEYPOINTS - 2;
        for i in 1..=inner_slots {
            let idx = (i * (n - 1)) / (ROBLOX_MAX_SEQ_KEYPOINTS - 1);
            let idx = idx.clamp(1, n - 2);
            if capped.last().map(|p| p.0) != Some(dedup[idx].0) {
                capped.push(dedup[idx].clone());
            }
        }
        capped.push(dedup[n - 1].clone());
        dedup = capped;
    }

    dedup
}

fn color_sequence_points(recipe: &Recipe) -> Vec<(u32, [f32; 3])> {
    if !recipe.roblox.color_curve.is_empty() {
        return normalize_sequence_points(recipe.roblox.color_curve.clone());
    }
    if recipe.color_mode != ColorMode::Tintable || recipe.palette.is_empty() {
        return Vec::new();
    }
    // Recipe palette maps spatial temperature (0=dark edge -> 1=hot core), while Roblox
    // ColorSequence maps particle age (0=birth -> 1=death). Reversing stops produces a
    // physically plausible cooling lifetime curve (bright/hot birth -> cool/smoky death).
    let cooling: Vec<(f32, [f32; 3])> = recipe
        .palette
        .iter()
        .map(|s| (1.0 - s.pos.clamp(0.0, 1.0), s.color))
        .collect();
    normalize_sequence_points(cooling)
}

fn fmt_color_seq(recipe: &Recipe) -> String {
    let pts = color_sequence_points(recipe);
    if pts.is_empty() {
        return "ColorSequence.new(Color3.new(1, 1, 1))".to_string();
    }
    let items: Vec<String> = pts
        .into_iter()
        .map(|(t_ms, col)| {
            format!(
                "ColorSequenceKeypoint.new({:.3}, Color3.fromRGB({}, {}, {}))",
                t_ms as f32 / 1000.0,
                (col[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (col[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (col[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            )
        })
        .collect();
    format!("ColorSequence.new({{\n\t{}\n}})", items.join(",\n\t"))
}

fn fmt_number_seq(raw: Vec<(f32, f32)>, default_val: f32, min_val: f32, max_val: f32) -> String {
    let pts = normalize_sequence_points(raw);
    if pts.is_empty() {
        return format!(
            "NumberSequence.new({:.3})",
            default_val.clamp(min_val, max_val)
        );
    }
    let items: Vec<String> = pts
        .into_iter()
        .map(|(t_ms, val)| {
            format!(
                "NumberSequenceKeypoint.new({:.3}, {:.3})",
                t_ms as f32 / 1000.0,
                val.clamp(min_val, max_val)
            )
        })
        .collect();
    format!("NumberSequence.new({{\n\t{}\n}})", items.join(",\n\t"))
}

fn fmt_size_seq(curve: &[[f32; 2]]) -> String {
    let raw: Vec<(f32, f32)> = curve.iter().map(|p| (p[0], p[1])).collect();
    fmt_number_seq(raw, 2.0, 0.0, 1000.0)
}

fn fmt_transparency_seq(curve: &[(f32, f32)]) -> String {
    fmt_number_seq(curve.to_vec(), 0.0, 0.0, 1.0)
}

fn fmt_squash_seq(curve: &[(f32, f32)]) -> String {
    fmt_number_seq(curve.to_vec(), 0.0, -3.0, 3.0)
}

fn accent_rgb(recipe: &Recipe) -> (u8, u8, u8) {
    let pick = if recipe.palette.len() >= 2 {
        &recipe.palette[recipe.palette.len() / 2]
    } else if let Some(first) = recipe.palette.first() {
        first
    } else {
        return (255, 160, 60);
    };
    (
        (pick.color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (pick.color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (pick.color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

fn effective_fps(recipe: &Recipe) -> f32 {
    recipe.fps.clamp(0.1, ROBLOX_MAX_FLIPBOOK_FPS)
}

fn is_velocity_aligned(orientation: &str) -> bool {
    orientation.contains("VelocityPerpendicular") || orientation.contains("VelocityParallel")
}

fn effective_speed(r: &RobloxEmitterConfig, orientation: &str) -> (f32, f32) {
    let floor = if is_velocity_aligned(orientation) {
        0.01
    } else {
        0.0
    };
    let smin = r.speed[0].max(floor);
    let smax = r.speed[1].max(smin);
    (smin, smax)
}

fn normalize_enum_expr(prefix: &str, value: &str, default_variant: &str) -> String {
    let v = value.trim();
    if v.is_empty() {
        return format!("{prefix}.{default_variant}");
    }
    if v.starts_with("Enum.") {
        v.to_string()
    } else {
        format!("{prefix}.{v}")
    }
}

fn effective_orientation(r: &RobloxEmitterConfig) -> String {
    match r.orientation.as_deref() {
        Some(s) if !s.trim().is_empty() => {
            normalize_enum_expr("Enum.ParticleOrientation", s, "FacingCamera")
        }
        _ => "Enum.ParticleOrientation.FacingCamera".to_string(),
    }
}

fn flipbook_layout_spec(recipe: &Recipe) -> (&'static str, Option<(u32, u32)>) {
    if recipe.output_kind.is_single_frame() || recipe.effective_dims() == (1, 1) {
        return ("Enum.ParticleFlipbookLayout.None", None);
    }
    match recipe.grid {
        GridSpec::Grid2x2 => ("Enum.ParticleFlipbookLayout.Grid2x2", None),
        GridSpec::Grid4x4 => ("Enum.ParticleFlipbookLayout.Grid4x4", None),
        GridSpec::Grid8x8 => ("Enum.ParticleFlipbookLayout.Grid8x8", None),
        GridSpec::Custom { cols: 1, rows: 1 } => ("Enum.ParticleFlipbookLayout.None", None),
        GridSpec::Custom { cols, rows } => (
            "Enum.ParticleFlipbookLayout.Custom",
            Some((cols.max(1), rows.max(1))),
        ),
    }
}

fn emit_particle_emitter_props(recipe: &Recipe, var: &str, indent: &str) -> String {
    let r = &recipe.roblox;
    let orientation = effective_orientation(r);
    let emission_dir = normalize_enum_expr("Enum.NormalId", &r.emission_direction, "Top");
    let shape = normalize_enum_expr("Enum.ParticleEmitterShape", &r.shape, "Box");
    let (layout_enum, custom_dims) = flipbook_layout_spec(recipe);
    let is_flipbook = layout_enum != "Enum.ParticleFlipbookLayout.None";
    let fps = effective_fps(recipe);
    let (spd_min, spd_max) = effective_speed(r, &orientation);
    let life_min = r.lifetime[0].max(0.05);
    let life_max = r.lifetime[1].max(life_min);
    let rate = if recipe.playback.is_looping() { 1 } else { 0 };
    let rot_min = r.rotation[0];
    let rot_max = r.rotation[1].max(rot_min);
    let rspd_min = r.rot_speed[0];
    let rspd_max = r.rot_speed[1].max(rspd_min);

    let mut out = String::new();
    out.push_str(&format!("{indent}{var}.FlipbookLayout = {layout_enum}\n"));
    if let Some((cols, rows)) = custom_dims {
        out.push_str(&format!("{indent}{var}.FlipbookSizeX = {cols}\n"));
        out.push_str(&format!("{indent}{var}.FlipbookSizeY = {rows}\n"));
    }
    if is_flipbook {
        out.push_str(&format!(
            "{indent}{var}.FlipbookMode = {}\n",
            recipe.playback.roblox_enum_name()
        ));
        if recipe.playback == PlaybackMode::OneShot {
            out.push_str(&format!(
                "{indent}{var}.FlipbookFramerate = NumberRange.new({fps:.1}, {fps:.1}) -- Note: OneShot stretches frames over Lifetime\n"
            ));
        } else {
            out.push_str(&format!(
                "{indent}{var}.FlipbookFramerate = NumberRange.new({fps:.1}, {fps:.1})\n"
            ));
        }
        out.push_str(&format!(
            "{indent}{var}.FlipbookStartRandom = {}\n",
            if r.flipbook_start_random {
                "true"
            } else {
                "false"
            }
        ));
    }
    out.push_str(&format!(
        "{indent}{var}.LightEmission = {:.3}\n",
        r.light_emission.clamp(0.0, 1.0)
    ));
    out.push_str(&format!(
        "{indent}{var}.LightInfluence = {:.3}\n",
        r.light_influence.clamp(0.0, 1.0)
    ));
    out.push_str(&format!(
        "{indent}{var}.Brightness = {:.3}\n",
        r.brightness.clamp(0.0, 10.0)
    ));
    out.push_str(&format!(
        "{indent}{var}.Lifetime = NumberRange.new({life_min:.3}, {life_max:.3})\n"
    ));
    out.push_str(&format!("{indent}{var}.Rate = {rate}\n"));
    out.push_str(&format!(
        "{indent}{var}.Speed = NumberRange.new({spd_min:.3}, {spd_max:.3})\n"
    ));
    out.push_str(&format!(
        "{indent}{var}.SpreadAngle = Vector2.new({:.2}, {:.2})\n",
        r.spread_angle[0], r.spread_angle[1]
    ));
    out.push_str(&format!("{indent}{var}.Drag = {:.3}\n", r.drag));
    out.push_str(&format!(
        "{indent}{var}.LockedToPart = {}\n",
        if r.locked_to_part { "true" } else { "false" }
    ));
    out.push_str(&format!("{indent}{var}.Orientation = {orientation}\n"));
    out.push_str(&format!(
        "{indent}{var}.EmissionDirection = {emission_dir}\n"
    ));
    out.push_str(&format!("{indent}{var}.Shape = {shape}\n"));
    out.push_str(&format!("{indent}{var}.ZOffset = {:.3}\n", r.z_offset));
    out.push_str(&format!(
        "{indent}{var}.Rotation = NumberRange.new({rot_min:.1}, {rot_max:.1})\n"
    ));
    out.push_str(&format!(
        "{indent}{var}.RotSpeed = NumberRange.new({rspd_min:.1}, {rspd_max:.1})\n"
    ));
    out.push_str(&format!(
        "{indent}{var}.Acceleration = Vector3.new({:.3}, {:.3}, {:.3})\n",
        r.acceleration[0], r.acceleration[1], r.acceleration[2]
    ));
    out.push_str(&format!(
        "{indent}{var}.Color = {}\n",
        fmt_color_seq(recipe)
    ));
    out.push_str(&format!(
        "{indent}{var}.Transparency = {}\n",
        fmt_transparency_seq(&r.transparency_curve)
    ));
    out.push_str(&format!(
        "{indent}{var}.Size = {}\n",
        fmt_size_seq(&r.size_curve)
    ));
    out.push_str(&format!(
        "{indent}{var}.Squash = {}\n",
        fmt_squash_seq(&r.squash_curve)
    ));
    out
}

pub fn generate_roblox_luau(recipe: &Recipe, asset_id_override: Option<&str>) -> String {
    let asset_id =
        escape_luau_str(asset_id_override.unwrap_or("rbxassetid://REPLACE_WITH_UPLOADED_ID"));
    let name_esc = escape_luau_str(&recipe.name);
    let safe_name = safe_ident(&recipe.name);
    let (atlas_w, atlas_h, _, _) = recipe.atlas_dimensions();
    let r = &recipe.roblox;

    match recipe.output_kind {
        OutputKind::BeamStrip => {
            let color_seq = fmt_color_seq(recipe);
            let trans_seq = fmt_transparency_seq(&r.transparency_curve);
            let width = r.size_curve.first().map(|p| p[1]).unwrap_or(2.0).max(0.2);
            return format!(
                r#"-- Generated by vfxengine V4 for Roblox Studio (BeamStrip)
-- Recipe: {name_esc} | Output: beam_strip | Texture: {atlas_w}x{atlas_h} | Style: {style}
-- Replace VFX_ASSET_ID after uploading flipbook.png via Roblox Studio Asset Manager or Open Cloud.

local VFX_ASSET_ID = "{asset_id}"

local part = Instance.new("Part")
part.Name = "VFXBeam_{safe_name}"
part.Anchored = true
part.CanCollide = false
part.CanQuery = false
part.CanTouch = false
part.Transparency = 1
part.Size = Vector3.new(1, 1, 1)
part.Position = Vector3.new(0, 6, 0)
part.Parent = workspace

local att0 = Instance.new("Attachment")
att0.Name = "BeamStart"
att0.Position = Vector3.new(-6, 0, 0)
att0.Parent = part

local att1 = Instance.new("Attachment")
att1.Name = "BeamEnd"
att1.Position = Vector3.new(6, 0, 0)
att1.Parent = part

local beam = Instance.new("Beam")
beam.Name = "{safe_name}"
beam.Attachment0 = att0
beam.Attachment1 = att1
beam.Texture = VFX_ASSET_ID
beam.TextureMode = Enum.TextureMode.Wrap
beam.TextureLength = 2.0
beam.TextureSpeed = 2.4
beam.FaceCamera = true
beam.Width0 = {width:.3}
beam.Width1 = {width:.3}
beam.LightEmission = {light_em:.3}
beam.LightInfluence = {light_inf:.3}
beam.Brightness = {brightness:.3}
beam.ZOffset = {z_off:.3}
beam.Color = {color_seq}
beam.Transparency = {trans_seq}
beam.Parent = part

print("[vfxengine] Spawned Beam '{name_esc}' at", part.Position)
return beam
"#,
                style = recipe.style.name(),
                light_em = r.light_emission.clamp(0.0, 1.0),
                light_inf = r.light_influence.clamp(0.0, 1.0),
                brightness = r.brightness.clamp(0.0, 10.0),
                z_off = r.z_offset,
            );
        }
        OutputKind::TrailStrip => {
            let color_seq = fmt_color_seq(recipe);
            let trans_seq = fmt_transparency_seq(&r.transparency_curve);
            let trail_life = r.lifetime[0].clamp(0.05, 5.0);
            return format!(
                r#"-- Generated by vfxengine V4 for Roblox Studio (TrailStrip)
-- Recipe: {name_esc} | Output: trail_strip | Texture: {atlas_w}x{atlas_h} | Style: {style}
-- Attach TrailTop & TrailBottom to a weapon blade or moving Part to see the ribbon!

local VFX_ASSET_ID = "{asset_id}"

local part = Instance.new("Part")
part.Name = "VFXTrail_{safe_name}"
part.Anchored = true
part.CanCollide = false
part.CanQuery = false
part.CanTouch = false
part.Transparency = 1
part.Size = Vector3.new(0.4, 3.2, 0.4)
part.Position = Vector3.new(0, 6, 0)
part.Parent = workspace

local att0 = Instance.new("Attachment")
att0.Name = "TrailTop"
att0.Position = Vector3.new(0, 1.6, 0)
att0.Parent = part

local att1 = Instance.new("Attachment")
att1.Name = "TrailBottom"
att1.Position = Vector3.new(0, -1.6, 0)
att1.Parent = part

local trail = Instance.new("Trail")
trail.Name = "{safe_name}"
trail.Attachment0 = att0
trail.Attachment1 = att1
trail.Texture = VFX_ASSET_ID
trail.TextureMode = Enum.TextureMode.Stretch
trail.TextureLength = 1.0
trail.Lifetime = {trail_life:.3}
trail.MinLength = 0.05
trail.FaceCamera = true
trail.LightEmission = {light_em:.3}
trail.LightInfluence = {light_inf:.3}
trail.Brightness = {brightness:.3}
trail.Color = {color_seq}
trail.Transparency = {trans_seq}
trail.Parent = part

print("[vfxengine] Spawned Trail '{name_esc}' at", part.Position)
return trail
"#,
                style = recipe.style.name(),
                light_em = r.light_emission.clamp(0.0, 1.0),
                light_inf = r.light_influence.clamp(0.0, 1.0),
                brightness = r.brightness.clamp(0.0, 10.0),
            );
        }
        OutputKind::Decal => {
            let (ar, ag, ab) = if recipe.color_mode == ColorMode::Tintable {
                accent_rgb(recipe)
            } else {
                (255, 255, 255)
            };
            let size_studs = r.size_curve.first().map(|p| p[1]).unwrap_or(6.0).max(1.0);
            return format!(
                r#"-- Generated by vfxengine V4 for Roblox Studio (Decal)
-- Recipe: {name_esc} | Output: decal | Texture: {atlas_w}x{atlas_h} | Style: {style}

local VFX_ASSET_ID = "{asset_id}"

local part = Instance.new("Part")
part.Name = "VFXDecal_{safe_name}"
part.Anchored = true
part.CanCollide = false
part.CanQuery = false
part.CanTouch = false
part.Transparency = 1
part.Size = Vector3.new({size_studs:.2}, 0.2, {size_studs:.2})
part.Position = Vector3.new(0, 0.2, 0)
part.Parent = workspace

local decal = Instance.new("Decal")
decal.Name = "{safe_name}"
decal.Face = Enum.NormalId.Top
decal.Texture = VFX_ASSET_ID
decal.Color3 = Color3.fromRGB({ar}, {ag}, {ab})
decal.Transparency = 0
decal.ZIndex = 2
decal.Parent = part

print("[vfxengine] Spawned Decal '{name_esc}' at", part.Position)
return decal
"#,
                style = recipe.style.name(),
            );
        }
        OutputKind::Flipbook => {}
    }

    let props = emit_particle_emitter_props(recipe, "emitter", "");
    format!(
        r#"-- Generated by vfxengine V4 for Roblox Studio
-- Recipe: {name_esc} | Grid: {grid} | Atlas: {atlas_w}x{atlas_h} | Style: {style} | ColorMode: {cmode}
-- Replace VFX_ASSET_ID after uploading flipbook.png via Roblox Studio Asset Manager or Open Cloud.

local VFX_ASSET_ID = "{asset_id}"

local part = Instance.new("Part")
part.Name = "VFXPreview_{safe_name}"
part.Anchored = true
part.CanCollide = false
part.CanQuery = false
part.CanTouch = false
part.Transparency = 1
part.Size = Vector3.new(1, 1, 1)
part.Position = Vector3.new(0, 6, 0)
part.Parent = workspace

local attachment = Instance.new("Attachment")
attachment.Name = "VFXAttachment"
attachment.Parent = part

local emitter = Instance.new("ParticleEmitter")
emitter.Name = "{safe_name}"
emitter.Texture = VFX_ASSET_ID
{props}emitter.Parent = attachment

emitter:Emit(1)
print("[vfxengine] Spawned emitter '{name_esc}' at", part.Position)
return emitter
"#,
        grid = recipe.grid.label(),
        style = recipe.style.name(),
        cmode = recipe.color_mode.name(),
    )
}

/// Complete multiplayer-ready Roblox Client ModuleScript spawning a full VFX ability stack:
/// Supports `AbilityVFX.playAt(cframeOrPartOrAttachment, options)` + backwards-compatible `AbilityVFX.Cast(origin, assetId)`,
/// opt-in CoreFlash & animated PointLight, and graceful `Enabled = false` loop shutdown before `Debris:AddItem`.
pub fn generate_roblox_ability_luau(recipe: &Recipe, asset_id_override: Option<&str>) -> String {
    let asset_id =
        escape_luau_str(asset_id_override.unwrap_or("rbxassetid://REPLACE_WITH_UPLOADED_ID"));
    let name_esc = escape_luau_str(&recipe.name);
    let safe_name = safe_ident(&recipe.name);
    let (ar, ag, ab) = accent_rgb(recipe);
    let r = &recipe.roblox;
    let is_loop = recipe.playback.is_looping() || recipe.playback == PlaybackMode::PingPong;
    let life_max = r.lifetime[1].max(r.lifetime[0].max(0.05));
    let default_duration = if is_loop { 2.5 } else { life_max };
    let light_fade = (life_max * 0.65).max(0.22);
    let flash_z = r.z_offset + 0.5;

    let main_setup = match recipe.output_kind {
        OutputKind::BeamStrip => {
            let color_seq = fmt_color_seq(recipe);
            let trans_seq = fmt_transparency_seq(&r.transparency_curve);
            let width = r.size_curve.first().map(|p| p[1]).unwrap_or(2.0).max(0.2);
            format!(
                r#"	local att0 = Instance.new("Attachment")
	att0.Position = Vector3.new(-6 * scale, 0, 0)
	att0.Parent = host
	local att1 = Instance.new("Attachment")
	att1.Position = Vector3.new(6 * scale, 0, 0)
	att1.Parent = host
	local main = Instance.new("Beam")
	main.Name = "MainBeam"
	main.Attachment0 = att0
	main.Attachment1 = att1
	main.Texture = assetId
	main.TextureMode = Enum.TextureMode.Wrap
	main.TextureLength = 2.0
	main.TextureSpeed = 2.4
	main.FaceCamera = true
	main.Width0 = {width:.3} * scale
	main.Width1 = {width:.3} * scale
	main.LightEmission = {le:.3}
	main.LightInfluence = {li:.3}
	main.Brightness = {br:.3}
	main.ZOffset = {z:.3}
	main.Color = colorOverride or {color_seq}
	main.Transparency = {trans_seq}
	main.Parent = host"#,
                le = r.light_emission.clamp(0.0, 1.0),
                li = r.light_influence.clamp(0.0, 1.0),
                br = r.brightness.clamp(0.0, 10.0),
                z = r.z_offset,
            )
        }
        OutputKind::TrailStrip => {
            let color_seq = fmt_color_seq(recipe);
            let trans_seq = fmt_transparency_seq(&r.transparency_curve);
            let trail_life = r.lifetime[0].clamp(0.05, 5.0);
            format!(
                r#"	local att0 = Instance.new("Attachment")
	att0.Position = Vector3.new(0, 1.5 * scale, 0)
	att0.Parent = host
	local att1 = Instance.new("Attachment")
	att1.Position = Vector3.new(0, -1.5 * scale, 0)
	att1.Parent = host
	local main = Instance.new("Trail")
	main.Name = "MainTrail"
	main.Attachment0 = att0
	main.Attachment1 = att1
	main.Texture = assetId
	main.TextureMode = Enum.TextureMode.Stretch
	main.TextureLength = 1.0
	main.Lifetime = {trail_life:.3}
	main.MinLength = 0.05
	main.FaceCamera = true
	main.LightEmission = {le:.3}
	main.LightInfluence = {li:.3}
	main.Brightness = {br:.3}
	main.Color = colorOverride or {color_seq}
	main.Transparency = {trans_seq}
	main.Parent = host"#,
                le = r.light_emission.clamp(0.0, 1.0),
                li = r.light_influence.clamp(0.0, 1.0),
                br = r.brightness.clamp(0.0, 10.0),
            )
        }
        OutputKind::Decal => {
            let size_studs = r.size_curve.first().map(|p| p[1]).unwrap_or(6.0).max(1.0);
            format!(
                r#"	if anchor then
		anchor.Size = Vector3.new({size_studs:.2} * scale, 0.2, {size_studs:.2} * scale)
	end
	local main = Instance.new("Decal")
	main.Name = "MainDecal"
	main.Face = Enum.NormalId.Top
	main.Texture = assetId
	main.Transparency = 0
	main.ZIndex = 2
	main.Parent = host"#
            )
        }
        OutputKind::Flipbook => {
            let props = emit_particle_emitter_props(recipe, "main", "\t");
            format!(
                r#"	local main = Instance.new("ParticleEmitter")
	main.Name = "MainFlipbook"
	main.Texture = assetId
{props}	if colorOverride then
		main.Color = colorOverride
	end
	if scale ~= 1 then
		local kps = {{}}
		for _, kp in ipairs(main.Size.Keypoints) do
			table.insert(kps, NumberSequenceKeypoint.new(kp.Time, kp.Value * scale, kp.Envelope * scale))
		end
		main.Size = NumberSequence.new(kps)
	end
	main.Parent = att"#
            )
        }
    };

    let core_flash_block = if r.ability_core_flash && recipe.output_kind == OutputKind::Flipbook {
        format!(
            r#"
	-- 2. Opt-in complementary core flash for impact punch (layered cleanly with ZOffset)
	local flash = Instance.new("ParticleEmitter")
	flash.Name = "CoreFlash"
	flash.Texture = "rbxasset://textures/particles/sparkles_main.dds"
	flash.Color = ColorSequence.new(Color3.fromRGB(255, 255, 255), Color3.fromRGB({ar}, {ag}, {ab}))
	flash.LightEmission = 1
	flash.LightInfluence = 0
	flash.Brightness = 2.5
	flash.ZOffset = {flash_z:.3}
	flash.Lifetime = NumberRange.new(0.10, 0.16)
	flash.Speed = NumberRange.new(0, 0)
	flash.Rate = 0
	flash.Size = NumberSequence.new({{
		NumberSequenceKeypoint.new(0, 2.2 * scale),
		NumberSequenceKeypoint.new(1, 0.2 * scale),
	}})
	flash.Transparency = NumberSequence.new({{
		NumberSequenceKeypoint.new(0, 0.2),
		NumberSequenceKeypoint.new(1, 1),
	}})
	flash.Parent = att
	flash:Emit(1)
"#
        )
    } else {
        String::new()
    };

    let point_light_block = if r.ability_point_light {
        format!(
            r#"
	-- 3. Opt-in dynamic PointLight illuminating floor & nearby characters
	local light = Instance.new("PointLight")
	light.Color = Color3.fromRGB({ar}, {ag}, {ab})
	light.Range = 18 * scale
	light.Brightness = 4.2
	light.Shadows = false
	light.Parent = host

	local fadeTween = TweenService:Create(
		light,
		TweenInfo.new({light_fade:.3}, Enum.EasingStyle.Quad, Enum.EasingDirection.Out),
		{{ Brightness = 0, Range = 6 * scale }}
	)
	fadeTween:Play()
"#
        )
    } else {
        String::new()
    };

    let emit_and_cleanup = if recipe.output_kind == OutputKind::Flipbook {
        if is_loop {
            format!(
                r#"	main:Emit(1)
	-- Graceful loop shutdown: disable emission first, then destroy after particles expire
	task.delay(duration, function()
		if main.Parent then
			main.Enabled = false
		end
	end)
	Debris:AddItem(cleanupTarget, duration + {life_max:.3} + 0.35)"#
            )
        } else {
            format!(
                r#"	main:Emit(1)
	Debris:AddItem(cleanupTarget, math.max(duration, {life_max:.3}) + 0.45)"#
            )
        }
    } else {
        r#"	task.delay(duration, function()
		if main.Parent and main:IsA("Beam") or main:IsA("Trail") then
			main.Enabled = false
		end
	end)
	Debris:AddItem(cleanupTarget, duration + 0.5)"#
            .to_string()
    };

    format!(
        r#"-- Generated by vfxengine V4: Multiplayer-Ready Client Roblox Ability VFX Module
-- Recipe: {name_esc} | Output: {okind} | Grid: {grid} | Style: {style} | ColorMode: {cmode}
-- Multiplayer pattern:
--   Server: VFXRemote:FireAllClients("Play_{safe_name}", originCFrame)
--   Client: AbilityVFX.playAt(originCFrame, {{ scale = 1.0 }}) -- or pass a BasePart/Attachment!

local Debris = game:GetService("Debris")
local RunService = game:GetService("RunService")
local TweenService = game:GetService("TweenService")

export type PlayOptions = {{
	assetId: string?,
	scale: number?,
	color: ColorSequence?,
	duration: number?,
	maxDistance: number?,
}}

local AbilityVFX = {{}}
AbilityVFX.DefaultAssetId = "{asset_id}"

function AbilityVFX.playAt(target: CFrame | BasePart | Attachment, options: PlayOptions?)
	local opts = options or {{}}
	local assetId = opts.assetId or AbilityVFX.DefaultAssetId
	local scale = opts.scale or 1.0
	local colorOverride = opts.color
	local duration = opts.duration or {default_duration:.3}

	-- Client distance culling (skips far-away VFX automatically on clients)
	if RunService:IsClient() and opts.maxDistance then
		local cam = workspace.CurrentCamera
		if cam then
			local worldPos = if typeof(target) == "CFrame"
				then target.Position
				elseif target:IsA("BasePart") then target.Position
				else target.WorldPosition
			if (cam.CFrame.Position - worldPos).Magnitude > opts.maxDistance then
				return nil
			end
		end
	end

	local anchor: Part? = nil
	local host: Instance
	local att: Attachment
	local cleanupTarget: Instance

	if typeof(target) == "CFrame" then
		local p = Instance.new("Part")
		p.Name = "VFXAbility_{safe_name}"
		p.Anchored = true
		p.CanCollide = false
		p.CanQuery = false
		p.CanTouch = false
		p.Transparency = 1
		p.Size = Vector3.new(1, 1, 1)
		p.CFrame = target
		p.Parent = workspace
		anchor = p
		host = p
		att = Instance.new("Attachment")
		att.Name = "VFXAttachment"
		att.Parent = p
		cleanupTarget = p
	elseif target:IsA("BasePart") then
		host = target
		att = Instance.new("Attachment")
		att.Name = "VFXAttachment_{safe_name}"
		att.Parent = target
		cleanupTarget = att
	else
		host = target.Parent or workspace
		att = target
		local holder = Instance.new("Folder")
		holder.Name = "VFXAbility_{safe_name}"
		holder.Parent = target
		cleanupTarget = holder
	end

	-- 1. Primary GPU-baked VFX layer
{main_setup}
{core_flash_block}{point_light_block}
{emit_and_cleanup}
	return cleanupTarget
end

-- Backwards-compatible wrapper for V2/V3 callers
function AbilityVFX.Cast(origin: CFrame, assetIdOverride: string?)
	return AbilityVFX.playAt(origin, {{ assetId = assetIdOverride }})
end

return AbilityVFX
"#,
        okind = recipe.output_kind.name(),
        grid = recipe.grid.label(),
        style = recipe.style.name(),
        cmode = recipe.color_mode.name(),
    )
}

// ---------------------------------------------------------------------------
// Roblox Studio Drag-and-Drop XML Model Exporter (.rbxmx)
// ---------------------------------------------------------------------------

fn fmt_rbxmx_number_seq(
    raw: Vec<(f32, f32)>,
    default_val: f32,
    min_val: f32,
    max_val: f32,
) -> String {
    let pts = normalize_sequence_points(raw);
    if pts.is_empty() {
        let v = default_val.clamp(min_val, max_val);
        return format!("0 {v:.3} 0 1 {v:.3} 0 ");
    }
    let mut s = String::new();
    for (t_ms, val) in pts {
        s.push_str(&format!(
            "{:.3} {:.3} 0 ",
            t_ms as f32 / 1000.0,
            val.clamp(min_val, max_val)
        ));
    }
    s
}

fn fmt_rbxmx_color_seq(recipe: &Recipe) -> String {
    let pts = color_sequence_points(recipe);
    if pts.is_empty() {
        return "0 1 1 1 0 1 1 1 1 0 ".to_string();
    }
    let mut s = String::new();
    for (t_ms, col) in pts {
        s.push_str(&format!(
            "{:.3} {:.4} {:.4} {:.4} 0 ",
            t_ms as f32 / 1000.0,
            col[0].clamp(0.0, 1.0),
            col[1].clamp(0.0, 1.0),
            col[2].clamp(0.0, 1.0),
        ));
    }
    s
}

fn rbxmx_layout_token(recipe: &Recipe) -> u32 {
    if recipe.output_kind.is_single_frame() || recipe.effective_dims() == (1, 1) {
        return 0; // None
    }
    match recipe.grid {
        GridSpec::Grid2x2 => 1,
        GridSpec::Grid4x4 => 2,
        GridSpec::Grid8x8 => 3,
        GridSpec::Custom { cols: 1, rows: 1 } => 0,
        GridSpec::Custom { .. } => 4,
    }
}

fn rbxmx_mode_token(mode: PlaybackMode) -> u32 {
    match mode {
        PlaybackMode::Loop => 0,
        PlaybackMode::OneShot => 1,
        PlaybackMode::PingPong => 2,
    }
}

fn rbxmx_orientation_token(orientation: &str) -> u32 {
    if orientation.contains("VelocityPerpendicular") {
        3
    } else if orientation.contains("VelocityParallel") {
        2
    } else if orientation.contains("FacingCameraWorldUp") {
        1
    } else {
        0
    }
}

fn rbxmx_normal_id_token(dir: &str) -> u32 {
    let d = dir.trim().to_ascii_lowercase();
    if d.ends_with("right") {
        0
    } else if d.ends_with("back") {
        2
    } else if d.ends_with("left") {
        3
    } else if d.ends_with("bottom") {
        4
    } else if d.ends_with("front") {
        5
    } else {
        1 // Top
    }
}

fn rbxmx_shape_token(shape: &str) -> u32 {
    let s = shape.trim().to_ascii_lowercase();
    if s.ends_with("sphere") {
        1
    } else if s.ends_with("cylinder") {
        2
    } else if s.ends_with("disc") {
        3
    } else {
        0 // Box
    }
}

/// Generates a valid Roblox Studio XML model (`.rbxmx`) ready for direct drag-and-drop import.
pub fn generate_rbxmx(recipe: &Recipe, asset_id_placeholder: &str) -> String {
    let asset = escape_xml(asset_id_placeholder);
    let safe_name = escape_xml(&safe_ident(&recipe.name));
    let r = &recipe.roblox;
    let color_xml = fmt_rbxmx_color_seq(recipe);
    let trans_xml = fmt_rbxmx_number_seq(r.transparency_curve.clone(), 0.0, 0.0, 1.0);
    let size_raw: Vec<(f32, f32)> = r.size_curve.iter().map(|p| (p[0], p[1])).collect();
    let size_xml = fmt_rbxmx_number_seq(size_raw, 2.0, 0.0, 1000.0);
    let squash_xml = fmt_rbxmx_number_seq(r.squash_curve.clone(), 0.0, -3.0, 3.0);

    let (part_sx, part_sy, part_sz, children_xml) = match recipe.output_kind {
        OutputKind::BeamStrip => {
            let width = r.size_curve.first().map(|p| p[1]).unwrap_or(2.0).max(0.2);
            let xml = format!(
                r#"      <Item class="Attachment" referent="RBXATT0">
        <Properties>
          <string name="Name">BeamStart</string>
          <CoordinateFrame name="CFrame">
            <X>-6</X><Y>0</Y><Z>0</Z>
            <R00>1</R00><R01>0</R01><R02>0</R02>
            <R10>0</R10><R11>1</R11><R12>0</R12>
            <R20>0</R20><R21>0</R21><R22>1</R22>
          </CoordinateFrame>
        </Properties>
      </Item>
      <Item class="Attachment" referent="RBXATT1">
        <Properties>
          <string name="Name">BeamEnd</string>
          <CoordinateFrame name="CFrame">
            <X>6</X><Y>0</Y><Z>0</Z>
            <R00>1</R00><R01>0</R01><R02>0</R02>
            <R10>0</R10><R11>1</R11><R12>0</R12>
            <R20>0</R20><R21>0</R21><R22>1</R22>
          </CoordinateFrame>
        </Properties>
      </Item>
      <Item class="Beam" referent="RBXBEAM0">
        <Properties>
          <string name="Name">{safe_name}</string>
          <Ref name="Attachment0">RBXATT0</Ref>
          <Ref name="Attachment1">RBXATT1</Ref>
          <Content name="Texture"><url>{asset}</url></Content>
          <token name="TextureMode">1</token>
          <float name="TextureLength">2</float>
          <float name="TextureSpeed">2.4</float>
          <bool name="FaceCamera">true</bool>
          <float name="Width0">{width:.3}</float>
          <float name="Width1">{width:.3}</float>
          <float name="LightEmission">{le:.3}</float>
          <float name="LightInfluence">{li:.3}</float>
          <float name="Brightness">{br:.3}</float>
          <float name="ZOffset">{z:.3}</float>
          <ColorSequence name="Color">{color_xml}</ColorSequence>
          <NumberSequence name="Transparency">{trans_xml}</NumberSequence>
        </Properties>
      </Item>"#,
                le = r.light_emission.clamp(0.0, 1.0),
                li = r.light_influence.clamp(0.0, 1.0),
                br = r.brightness.clamp(0.0, 10.0),
                z = r.z_offset,
            );
            (1.0, 1.0, 1.0, xml)
        }
        OutputKind::TrailStrip => {
            let trail_life = r.lifetime[0].clamp(0.05, 5.0);
            let xml = format!(
                r#"      <Item class="Attachment" referent="RBXATT0">
        <Properties>
          <string name="Name">TrailTop</string>
          <CoordinateFrame name="CFrame">
            <X>0</X><Y>1.6</Y><Z>0</Z>
            <R00>1</R00><R01>0</R01><R02>0</R02>
            <R10>0</R10><R11>1</R11><R12>0</R12>
            <R20>0</R20><R21>0</R21><R22>1</R22>
          </CoordinateFrame>
        </Properties>
      </Item>
      <Item class="Attachment" referent="RBXATT1">
        <Properties>
          <string name="Name">TrailBottom</string>
          <CoordinateFrame name="CFrame">
            <X>0</X><Y>-1.6</Y><Z>0</Z>
            <R00>1</R00><R01>0</R01><R02>0</R02>
            <R10>0</R10><R11>1</R11><R12>0</R12>
            <R20>0</R20><R21>0</R21><R22>1</R22>
          </CoordinateFrame>
        </Properties>
      </Item>
      <Item class="Trail" referent="RBXTRAIL0">
        <Properties>
          <string name="Name">{safe_name}</string>
          <Ref name="Attachment0">RBXATT0</Ref>
          <Ref name="Attachment1">RBXATT1</Ref>
          <Content name="Texture"><url>{asset}</url></Content>
          <token name="TextureMode">0</token>
          <float name="TextureLength">1</float>
          <float name="Lifetime">{trail_life:.3}</float>
          <float name="MinLength">0.05</float>
          <bool name="FaceCamera">true</bool>
          <float name="LightEmission">{le:.3}</float>
          <float name="LightInfluence">{li:.3}</float>
          <float name="Brightness">{br:.3}</float>
          <ColorSequence name="Color">{color_xml}</ColorSequence>
          <NumberSequence name="Transparency">{trans_xml}</NumberSequence>
        </Properties>
      </Item>"#,
                le = r.light_emission.clamp(0.0, 1.0),
                li = r.light_influence.clamp(0.0, 1.0),
                br = r.brightness.clamp(0.0, 10.0),
            );
            (0.4, 3.2, 0.4, xml)
        }
        OutputKind::Decal => {
            let s = r.size_curve.first().map(|p| p[1]).unwrap_or(6.0).max(1.0);
            let xml = format!(
                r#"      <Item class="Decal" referent="RBXDECAL0">
        <Properties>
          <string name="Name">{safe_name}</string>
          <token name="Face">1</token>
          <Content name="Texture"><url>{asset}</url></Content>
          <float name="Transparency">0</float>
          <int name="ZIndex">2</int>
        </Properties>
      </Item>"#
            );
            (s, 0.2, s, xml)
        }
        OutputKind::Flipbook => {
            let orientation = effective_orientation(r);
            let (spd_min, spd_max) = effective_speed(r, &orientation);
            let fps = effective_fps(recipe);
            let life_min = r.lifetime[0].max(0.05);
            let life_max = r.lifetime[1].max(life_min);
            let rate = if recipe.playback.is_looping() { 1 } else { 0 };
            let layout_tok = rbxmx_layout_token(recipe);
            let mode_tok = rbxmx_mode_token(recipe.playback);
            let orient_tok = rbxmx_orientation_token(&orientation);
            let dir_tok = rbxmx_normal_id_token(&r.emission_direction);
            let shape_tok = rbxmx_shape_token(&r.shape);
            let (cols, rows) = recipe.effective_dims();
            let custom_xml = if layout_tok == 4 {
                format!(
                    "\n            <int name=\"FlipbookSizeX\">{cols}</int>\n            <int name=\"FlipbookSizeY\">{rows}</int>"
                )
            } else {
                String::new()
            };
            let rot_min = r.rotation[0];
            let rot_max = r.rotation[1].max(rot_min);
            let rspd_min = r.rot_speed[0];
            let rspd_max = r.rot_speed[1].max(rspd_min);

            let xml = format!(
                r#"      <Item class="Attachment" referent="RBXATT0">
        <Properties>
          <string name="Name">VFXAttachment</string>
        </Properties>
        <Item class="ParticleEmitter" referent="RBXEMIT0">
          <Properties>
            <string name="Name">{safe_name}</string>
            <Content name="Texture"><url>{asset}</url></Content>
            <token name="FlipbookLayout">{layout_tok}</token>{custom_xml}
            <token name="FlipbookMode">{mode_tok}</token>
            <NumberRange name="FlipbookFramerate">{fps:.1} {fps:.1} </NumberRange>
            <bool name="FlipbookStartRandom">{start_rand}</bool>
            <float name="LightEmission">{le:.3}</float>
            <float name="LightInfluence">{li:.3}</float>
            <float name="Brightness">{br:.3}</float>
            <NumberRange name="Lifetime">{life_min:.3} {life_max:.3} </NumberRange>
            <float name="Rate">{rate}</float>
            <NumberRange name="Speed">{spd_min:.3} {spd_max:.3} </NumberRange>
            <Vector2 name="SpreadAngle"><X>{spr_x:.2}</X><Y>{spr_y:.2}</Y></Vector2>
            <float name="Drag">{drag:.3}</float>
            <bool name="LockedToPart">{locked}</bool>
            <token name="Orientation">{orient_tok}</token>
            <token name="EmissionDirection">{dir_tok}</token>
            <token name="Shape">{shape_tok}</token>
            <float name="ZOffset">{z:.3}</float>
            <NumberRange name="Rotation">{rot_min:.1} {rot_max:.1} </NumberRange>
            <NumberRange name="RotSpeed">{rspd_min:.1} {rspd_max:.1} </NumberRange>
            <Vector3 name="Acceleration"><X>{ax:.3}</X><Y>{ay:.3}</Y><Z>{az:.3}</Z></Vector3>
            <ColorSequence name="Color">{color_xml}</ColorSequence>
            <NumberSequence name="Transparency">{trans_xml}</NumberSequence>
            <NumberSequence name="Size">{size_xml}</NumberSequence>
            <NumberSequence name="Squash">{squash_xml}</NumberSequence>
          </Properties>
        </Item>
      </Item>"#,
                start_rand = if r.flipbook_start_random {
                    "true"
                } else {
                    "false"
                },
                le = r.light_emission.clamp(0.0, 1.0),
                li = r.light_influence.clamp(0.0, 1.0),
                br = r.brightness.clamp(0.0, 10.0),
                spr_x = r.spread_angle[0],
                spr_y = r.spread_angle[1],
                drag = r.drag,
                locked = if r.locked_to_part { "true" } else { "false" },
                z = r.z_offset,
                ax = r.acceleration[0],
                ay = r.acceleration[1],
                az = r.acceleration[2],
            );
            (1.0, 1.0, 1.0, xml)
        }
    };

    format!(
        r#"<roblox xmlns:xmime="http://www.w3.org/2005/05/xmlmime" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://www.roblox.com/roblox.xsd" version="4">
  <External>null</External>
  <External>nil</External>
  <Item class="Part" referent="RBXPART0">
    <Properties>
      <string name="Name">VFXModel_{safe_name}</string>
      <bool name="Anchored">true</bool>
      <bool name="CanCollide">false</bool>
      <bool name="CanQuery">false</bool>
      <bool name="CanTouch">false</bool>
      <float name="Transparency">1</float>
      <Vector3 name="size"><X>{part_sx:.2}</X><Y>{part_sy:.2}</Y><Z>{part_sz:.2}</Z></Vector3>
      <CoordinateFrame name="CFrame">
        <X>0</X><Y>6</Y><Z>0</Z>
        <R00>1</R00><R01>0</R01><R02>0</R02>
        <R10>0</R10><R11>1</R11><R12>0</R12>
        <R20>0</R20><R21>0</R21><R22>1</R22>
      </CoordinateFrame>
    </Properties>
{children_xml}
  </Item>
</roblox>
"#
    )
}

// ---------------------------------------------------------------------------
// Zero-Upload Roblox Studio EditableImage Preview (V4: 256x256 Zstd + Base64)
// ---------------------------------------------------------------------------

const B64_CHARS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn encode_base64(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i < input.len() {
        let b0 = input[i] as u32;
        let b1 = if i + 1 < input.len() {
            input[i + 1] as u32
        } else {
            0
        };
        let b2 = if i + 2 < input.len() {
            input[i + 2] as u32
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_CHARS[((triple >> 18) & 63) as usize] as char);
        out.push(B64_CHARS[((triple >> 12) & 63) as usize] as char);
        if i + 1 < input.len() {
            out.push(B64_CHARS[((triple >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if i + 2 < input.len() {
            out.push(B64_CHARS[(triple & 63) as usize] as char);
        } else {
            out.push('=');
        }
        i += 3;
    }
    out
}

#[cfg(test)]
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut table = [255u8; 128];
    for (i, &c) in B64_CHARS.iter().enumerate() {
        table[c as usize] = i as u8;
    }
    let bytes: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !bytes.len().is_multiple_of(4) {
        return Err(anyhow!("Invalid Base64 length {}", bytes.len()));
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let v0 = *table.get(chunk[0] as usize).unwrap_or(&255);
        let v1 = *table.get(chunk[1] as usize).unwrap_or(&255);
        if v0 == 255 || v1 == 255 {
            return Err(anyhow!("Invalid Base64 character"));
        }
        let v2 = if chunk[2] == b'=' {
            0
        } else {
            *table.get(chunk[2] as usize).unwrap_or(&255)
        };
        let v3 = if chunk[3] == b'=' {
            0
        } else {
            *table.get(chunk[3] as usize).unwrap_or(&255)
        };
        if (chunk[2] != b'=' && v2 == 255) || (chunk[3] != b'=' && v3 == 255) {
            return Err(anyhow!("Invalid Base64 character"));
        }
        let n = ((v0 as u32) << 18) | ((v1 as u32) << 12) | ((v2 as u32) << 6) | (v3 as u32);
        out.push(((n >> 16) & 0xFF) as u8);
        if chunk[2] != b'=' {
            out.push(((n >> 8) & 0xFF) as u8);
        }
        if chunk[3] != b'=' {
            out.push((n & 0xFF) as u8);
        }
    }
    Ok(out)
}

/// Compresses raw RGBA8 pixel bytes with Zstd level 9 and encodes as Base64 for
/// Roblox Studio's native `EncodingService:Base64Decode` + `EncodingService:DecompressBuffer`.
pub fn encode_rgba_zstd_b64(rgba: &[u8]) -> Result<String> {
    let compressed =
        zstd::bulk::compress(rgba, 9).map_err(|e| anyhow!("Zstd compression failed: {e}"))?;
    Ok(encode_base64(&compressed))
}

#[cfg(test)]
pub fn decode_rgba_zstd_b64(b64: &str, max_size: usize) -> Result<Vec<u8>> {
    let compressed = decode_base64(b64)?;
    zstd::bulk::decompress(&compressed, max_size)
        .map_err(|e| anyhow!("Zstd decompression failed: {e}"))
}

#[cfg(test)]
/// Legacy RGBA8 RLE stream retained for backwards compatibility.
pub fn encode_rgba_rle(rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len() / 2);
    let px_count = rgba.len() / 4;
    let mut i = 0usize;
    while i < px_count {
        let o = i * 4;
        let (r, g, b, a) = (rgba[o], rgba[o + 1], rgba[o + 2], rgba[o + 3]);
        let (qr, qg, qb, qa) = if a < 4 {
            (0, 0, 0, 0)
        } else {
            (r & 0xFC, g & 0xFC, b & 0xFC, a & 0xFC)
        };
        let mut run = 1u8;
        while i + (run as usize) < px_count && run < 255 {
            let no = (i + run as usize) * 4;
            let na = rgba[no + 3];
            let (nr, ng, nb, nqa) = if na < 4 {
                (0, 0, 0, 0)
            } else {
                (
                    rgba[no] & 0xFC,
                    rgba[no + 1] & 0xFC,
                    rgba[no + 2] & 0xFC,
                    na & 0xFC,
                )
            };
            if nr == qr && ng == qg && nb == qb && nqa == qa {
                run += 1;
            } else {
                break;
            }
        }
        out.push(run);
        out.push(qr);
        out.push(qg);
        out.push(qb);
        out.push(qa);
        i += run as usize;
    }
    out
}

#[cfg(test)]
pub fn decode_rgba_rle(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 4 < data.len() {
        let run = data[i] as usize;
        let px = &data[i + 1..i + 5];
        for _ in 0..run {
            out.extend_from_slice(px);
        }
        i += 5;
    }
    out
}

/// Computes exact tile-aligned preview dimensions targeting ~256px max edge.
fn editable_preview_dims(atlas: &RgbaImage, recipe: &Recipe) -> (u32, u32) {
    if recipe.output_kind.is_strip() {
        return (256, 64);
    }
    if recipe.output_kind == OutputKind::Decal {
        return (256, 256);
    }
    let (cols, rows) = recipe.effective_dims();
    let max_dim = cols.max(rows).max(1);
    let cell = (256 / max_dim).max(16);
    let pw = (cols * cell).min(256).max(cols);
    let ph = (rows * cell).min(256).max(rows);
    if atlas.width() == atlas.height() && cols == rows {
        (pw, pw)
    } else {
        (pw, ph)
    }
}

/// High-quality box downsample that PRESERVES alpha-bled RGB on `a == 0` pixels
/// (never zeroes RGB on transparent pixels, eliminating black bilinear halos in Studio!).
fn downsample_box_preserve_bleed(img: &RgbaImage, target_w: u32, target_h: u32) -> RgbaImage {
    let sw = img.width().max(1);
    let sh = img.height().max(1);
    let mut out = RgbaImage::new(target_w, target_h);
    for ty in 0..target_h {
        let y0 = (ty * sh) / target_h;
        let y1 = (((ty + 1) * sh) / target_h).max(y0 + 1).min(sh);
        for tx in 0..target_w {
            let x0 = (tx * sw) / target_w;
            let x1 = (((tx + 1) * sw) / target_w).max(x0 + 1).min(sw);
            let mut sr_a = 0u32;
            let mut sg_a = 0u32;
            let mut sb_a = 0u32;
            let mut sa = 0u32;
            let mut w_a = 0u32;

            let mut sr_all = 0u32;
            let mut sg_all = 0u32;
            let mut sb_all = 0u32;
            let mut cnt = 0u32;

            for y in y0..y1 {
                for x in x0..x1 {
                    let p = img.get_pixel(x, y).0;
                    let a = p[3] as u32;
                    sr_a += p[0] as u32 * a;
                    sg_a += p[1] as u32 * a;
                    sb_a += p[2] as u32 * a;
                    sa += a;
                    w_a += a;

                    sr_all += p[0] as u32;
                    sg_all += p[1] as u32;
                    sb_all += p[2] as u32;
                    cnt += 1;
                }
            }
            let cnt = cnt.max(1);
            let a_out = (sa / cnt) as u8;
            let (r_out, g_out, b_out) = match (
                sr_a.checked_div(w_a),
                sg_a.checked_div(w_a),
                sb_a.checked_div(w_a),
            ) {
                (Some(r), Some(g), Some(b)) => (r as u8, g as u8, b as u8),
                _ => (
                    // Preserve alpha-bled RGB even where a_out == 0!
                    (sr_all / cnt) as u8,
                    (sg_all / cnt) as u8,
                    (sb_all / cnt) as u8,
                ),
            };
            out.put_pixel(tx, ty, image::Rgba([r_out, g_out, b_out, a_out]));
        }
    }
    out
}

pub fn generate_editable_image_preview_luau(atlas: &RgbaImage, recipe: &Recipe) -> String {
    let (pw, ph) = editable_preview_dims(atlas, recipe);
    let small = downsample_box_preserve_bleed(atlas, pw, ph);
    let b64 =
        encode_rgba_zstd_b64(small.as_raw()).unwrap_or_else(|_| encode_base64(small.as_raw()));
    let name_esc = escape_luau_str(&recipe.name);
    let safe_name = safe_ident(&recipe.name);
    let r = &recipe.roblox;
    let life_max = r.lifetime[1].max(r.lifetime[0].max(0.05));
    let replay_wait = (life_max + 0.35).max(0.6);

    let instance_setup = match recipe.output_kind {
        OutputKind::BeamStrip => {
            let color_seq = fmt_color_seq(recipe);
            let trans_seq = fmt_transparency_seq(&r.transparency_curve);
            let width = r.size_curve.first().map(|p| p[1]).unwrap_or(2.0).max(0.2);
            format!(
                r#"local att0 = Instance.new("Attachment")
att0.Position = Vector3.new(-6, 0, 0)
att0.Parent = part
local att1 = Instance.new("Attachment")
att1.Position = Vector3.new(6, 0, 0)
att1.Parent = part

local emitter = Instance.new("Beam")
emitter.Name = "{safe_name}_Preview"
emitter.Attachment0 = att0
emitter.Attachment1 = att1
emitter.TextureContent = Content.fromObject(editable)
emitter.TextureMode = Enum.TextureMode.Wrap
emitter.TextureLength = 2.0
emitter.TextureSpeed = 2.4
emitter.FaceCamera = true
emitter.Width0 = {width:.3}
emitter.Width1 = {width:.3}
emitter.LightEmission = {le:.3}
emitter.LightInfluence = {li:.3}
emitter.Brightness = {br:.3}
emitter.ZOffset = {z:.3}
emitter.Color = {color_seq}
emitter.Transparency = {trans_seq}
emitter.Parent = part"#,
                le = r.light_emission.clamp(0.0, 1.0),
                li = r.light_influence.clamp(0.0, 1.0),
                br = r.brightness.clamp(0.0, 10.0),
                z = r.z_offset,
            )
        }
        OutputKind::TrailStrip => {
            let color_seq = fmt_color_seq(recipe);
            let trans_seq = fmt_transparency_seq(&r.transparency_curve);
            let trail_life = r.lifetime[0].clamp(0.05, 5.0);
            format!(
                r#"local att0 = Instance.new("Attachment")
att0.Position = Vector3.new(0, 1.5, 0)
att0.Parent = part
local att1 = Instance.new("Attachment")
att1.Position = Vector3.new(0, -1.5, 0)
att1.Parent = part

local emitter = Instance.new("Trail")
emitter.Name = "{safe_name}_Preview"
emitter.Attachment0 = att0
emitter.Attachment1 = att1
emitter.TextureContent = Content.fromObject(editable)
emitter.TextureMode = Enum.TextureMode.Stretch
emitter.Lifetime = {trail_life:.3}
emitter.FaceCamera = true
emitter.LightEmission = {le:.3}
emitter.LightInfluence = {li:.3}
emitter.Brightness = {br:.3}
emitter.Color = {color_seq}
emitter.Transparency = {trans_seq}
emitter.Parent = part"#,
                le = r.light_emission.clamp(0.0, 1.0),
                li = r.light_influence.clamp(0.0, 1.0),
                br = r.brightness.clamp(0.0, 10.0),
            )
        }
        OutputKind::Decal => {
            let size_studs = r.size_curve.first().map(|p| p[1]).unwrap_or(6.0).max(1.0);
            format!(
                r#"part.Size = Vector3.new({size_studs:.2}, 0.2, {size_studs:.2})
part.Position = Vector3.new(0, 0.2, 0)

local emitter = Instance.new("Decal")
emitter.Name = "{safe_name}_Preview"
emitter.Face = Enum.NormalId.Top
emitter.TextureContent = Content.fromObject(editable)
emitter.Transparency = 0
emitter.Parent = part"#
            )
        }
        OutputKind::Flipbook => {
            let props = emit_particle_emitter_props(recipe, "emitter", "");
            let replay_loop = if !recipe.playback.is_looping() {
                format!(
                    r#"
-- Keep OneShot VFX continuously replaying while preview Part stays in Workspace
task.spawn(function()
	while part.Parent do
		emitter:Emit(1)
		task.wait({replay_wait:.2})
	end
end)"#
                )
            } else {
                "emitter:Emit(1)".to_string()
            };
            format!(
                r#"local att = Instance.new("Attachment")
att.Parent = part

local emitter = Instance.new("ParticleEmitter")
emitter.Name = "{safe_name}_Preview"
emitter.TextureContent = Content.fromObject(editable)
{props}emitter.Parent = att
{replay_loop}"#
            )
        }
    };

    format!(
        r#"-- Generated by vfxengine V4: Zero-Upload Roblox Studio EditableImage Preview (Zstd + Base64)
-- Requires "Allow Mesh / Image APIs" enabled in Home > Game Settings > Security.
-- Resolution: {pw}x{ph} full 8-bit RGBA with preserved alpha-bleed (payload: {kb:.1} KB)

local AssetService = game:GetService("AssetService")
local EncodingService = game:GetService("EncodingService")

local B64_ZSTD = "{b64}"
local WIDTH, HEIGHT = {pw}, {ph}
local PART_NAME = "VFXEditablePreview_{safe_name}"

local existing = workspace:FindFirstChild(PART_NAME)
if existing then
	existing:Destroy()
end

local okDecode, pixels = pcall(function()
	local compressed = EncodingService:Base64Decode(buffer.fromstring(B64_ZSTD))
	return EncodingService:DecompressBuffer(compressed, Enum.CompressionAlgorithm.Zstd)
end)
if not okDecode or not pixels then
	error("[vfxengine] Failed to decode Zstd EditableImage payload: " .. tostring(pixels))
end

local okCreate, editable = pcall(function()
	return AssetService:CreateEditableImage({{ Size = Vector2.new(WIDTH, HEIGHT) }})
end)
if not okCreate or not editable then
	error("[vfxengine] CreateEditableImage failed (" .. tostring(editable) .. "). Enable Home > Game Settings > Security > Allow Mesh / Image APIs, or import roblox_model.rbxmx instead.")
end
editable:WritePixelsBuffer(Vector2.zero, Vector2.new(WIDTH, HEIGHT), pixels)

local part = Instance.new("Part")
part.Name = PART_NAME
part.Anchored = true
part.CanCollide = false
part.CanQuery = false
part.CanTouch = false
part.Transparency = 1
part.Size = Vector3.new(1, 1, 1)
part.Position = Vector3.new(0, 6, 0)
part.Parent = workspace

{instance_setup}

print("[vfxengine] EditableImage V4 preview ({pw}x{ph}) spawned for '{name_esc}' (ZERO upload needed!)")
return {{ emitter = emitter, editable = editable, part = part }}
"#,
        kb = b64.len() as f32 / 1024.0,
    )
}

/// Zero-upload side-by-side 3D A/B comparator inside Roblox Studio using 256x256 Zstd+Base64 EditableImages.
/// Preserves full per-take Roblox properties (Color, LightInfluence, Brightness, Orientation, Custom grids)
/// and replays OneShot effects synchronized side-by-side until deleted!
#[allow(clippy::too_many_arguments)]
pub fn generate_ab_editable_preview_luau(
    atlas_a: &RgbaImage,
    recipe_a: &Recipe,
    score_a: u32,
    line_a: f32,
    atlas_b: &RgbaImage,
    recipe_b: &Recipe,
    score_b: u32,
    line_b: f32,
) -> String {
    let (wa, ha) = editable_preview_dims(atlas_a, recipe_a);
    let (wb, hb) = editable_preview_dims(atlas_b, recipe_b);
    let small_a = downsample_box_preserve_bleed(atlas_a, wa, ha);
    let small_b = downsample_box_preserve_bleed(atlas_b, wb, hb);
    let b64_a =
        encode_rgba_zstd_b64(small_a.as_raw()).unwrap_or_else(|_| encode_base64(small_a.as_raw()));
    let b64_b =
        encode_rgba_zstd_b64(small_b.as_raw()).unwrap_or_else(|_| encode_base64(small_b.as_raw()));

    let label_a = escape_luau_str(&format!(
        "A: {} ({}/100 | line {:.1})",
        recipe_a.name, score_a, line_a
    ));
    let label_b = escape_luau_str(&format!(
        "B: {} ({}/100 | line {:.1})",
        recipe_b.name, score_b, line_b
    ));

    let props_a = emit_particle_emitter_props(recipe_a, "emA", "");
    let props_b = emit_particle_emitter_props(recipe_b, "emB", "");
    let life_a = recipe_a.roblox.lifetime[1].max(recipe_a.roblox.lifetime[0].max(0.05));
    let life_b = recipe_b.roblox.lifetime[1].max(recipe_b.roblox.lifetime[0].max(0.05));
    let replay_wait = (life_a.max(life_b) + 0.4).max(0.8);
    let loop_a = recipe_a.playback.is_looping();
    let loop_b = recipe_b.playback.is_looping();

    format!(
        r#"-- Generated by vfxengine V4: Side-by-Side 3D A/B EditableImage Comparator (256x256 Zstd + Base64)
-- Requires "Allow Mesh / Image APIs" enabled in Home > Game Settings > Security.

local AssetService = game:GetService("AssetService")
local EncodingService = game:GetService("EncodingService")

local function createEditableFromZstdB64(b64: string, w: number, h: number)
	local compressed = EncodingService:Base64Decode(buffer.fromstring(b64))
	local pixels = EncodingService:DecompressBuffer(compressed, Enum.CompressionAlgorithm.Zstd)
	local ok, ed = pcall(function()
		return AssetService:CreateEditableImage({{ Size = Vector2.new(w, h) }})
	end)
	if not ok or not ed then
		error("[vfxengine] CreateEditableImage failed (" .. tostring(ed) .. "). Enable Home > Game Settings > Security > Allow Mesh / Image APIs.")
	end
	ed:WritePixelsBuffer(Vector2.zero, Vector2.new(w, h), pixels)
	return ed
end

local function createSlotPart(name: string, pos: Vector3, label: string)
	local old = workspace:FindFirstChild(name)
	if old then old:Destroy() end
	local p = Instance.new("Part")
	p.Name = name
	p.Anchored = true; p.CanCollide = false; p.CanQuery = false; p.CanTouch = false
	p.Transparency = 1; p.Size = Vector3.new(1, 1, 1); p.Position = pos; p.Parent = workspace

	local bb = Instance.new("BillboardGui")
	bb.Size = UDim2.fromOffset(290, 38); bb.StudsOffset = Vector3.new(0, 4.8, 0); bb.AlwaysOnTop = true; bb.Parent = p
	local tl = Instance.new("TextLabel")
	tl.Size = UDim2.fromScale(1, 1); tl.BackgroundTransparency = 0.22; tl.BackgroundColor3 = Color3.fromRGB(16, 20, 30)
	tl.TextColor3 = Color3.fromRGB(235, 240, 250); tl.Font = Enum.Font.GothamBold; tl.TextSize = 14
	tl.Text = label; tl.Parent = bb

	local att = Instance.new("Attachment"); att.Parent = p
	return p, att
end

local edA = createEditableFromZstdB64("{b64_a}", {wa}, {ha})
local partA, attA = createSlotPart("VFX_AB_Slot_A", Vector3.new(-6, 6, 0), "{label_a}")
local emA = Instance.new("ParticleEmitter")
emA.Name = "TakeA"
emA.TextureContent = Content.fromObject(edA)
{props_a}emA.Parent = attA

local edB = createEditableFromZstdB64("{b64_b}", {wb}, {hb})
local partB, attB = createSlotPart("VFX_AB_Slot_B", Vector3.new(6, 6, 0), "{label_b}")
local emB = Instance.new("ParticleEmitter")
emB.Name = "TakeB"
emB.TextureContent = Content.fromObject(edB)
{props_b}emB.Parent = attB

task.spawn(function()
	while partA.Parent and partB.Parent do
		if not {loop_a_str} then emA:Emit(1) end
		if not {loop_b_str} then emB:Emit(1) end
		task.wait({replay_wait:.2})
	end
end)
if {loop_a_str} then emA:Emit(1) end
if {loop_b_str} then emB:Emit(1) end

print("[vfxengine] Spawned V4 256x256 A/B comparison in Studio!")
return {{ A = emA, B = emB, editables = {{ edA, edB }}, parts = {{ partA, partB }} }}
"#,
        loop_a_str = if loop_a { "true" } else { "false" },
        loop_b_str = if loop_b { "true" } else { "false" },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::{preset_recipe, ColorStop};

    #[test]
    fn rle_roundtrip_preserves_transparent_and_opaque_quantized() {
        let mut rgba = vec![0u8; 64 * 4];
        for i in 10..20 {
            rgba[i * 4] = 252;
            rgba[i * 4 + 1] = 128;
            rgba[i * 4 + 2] = 64;
            rgba[i * 4 + 3] = 252;
        }
        let encoded = encode_rgba_rle(&rgba);
        assert!(
            encoded.len() < rgba.len(),
            "RLE should compress significantly"
        );
        let decoded = decode_rgba_rle(&encoded);
        assert_eq!(decoded, rgba);
    }

    #[test]
    fn zstd_b64_roundtrip_decompresses_exact_256x256_rgba_and_preserves_bleed() {
        let mut img = RgbaImage::from_pixel(512, 512, image::Rgba([255, 120, 40, 0]));
        for y in 200..312 {
            for x in 200..312 {
                img.put_pixel(x, y, image::Rgba([255, 120, 40, 255]));
            }
        }
        let small = downsample_box_preserve_bleed(&img, 256, 256);
        // Transparent outer pixel must preserve alpha-bled RGB (255, 120, 40) with alpha 0!
        assert_eq!(*small.get_pixel(0, 0), image::Rgba([255, 120, 40, 0]));

        let b64 = encode_rgba_zstd_b64(small.as_raw()).expect("zstd encode");
        assert!(
            b64.len() < 4096,
            "uniform + square 256x256 should compress very small, got {} bytes",
            b64.len()
        );
        let restored = decode_rgba_zstd_b64(&b64, 256 * 256 * 4).expect("zstd decode");
        assert_eq!(restored, small.as_raw().as_slice());
    }

    #[test]
    fn sequences_enforce_exact_0_and_1_endpoints_dedup_and_20_cap() {
        // Near-boundary endpoints 0.0006 and 0.9994 previously broke Roblox runtime!
        let mut pts = vec![(0.0006, 1.0), (0.5001, 2.0), (0.5004, 2.5), (0.9994, 3.0)];
        let norm = normalize_sequence_points(pts.clone());
        assert_eq!(norm.first().unwrap().0, 0);
        assert_eq!(norm.last().unwrap().0, 1000);
        // 0.5001 and 0.5004 both quantize to 500 -> must deduplicate!
        assert_eq!(norm.iter().filter(|(t, _)| *t == 500).count(), 1);

        // 35 keypoints -> must cap to 20 with exact 0 and 1000 endpoints
        pts = (0..35).map(|i| (i as f32 / 34.0, i as f32)).collect();
        let capped = normalize_sequence_points(pts);
        assert!(capped.len() <= 20, "got {} keypoints", capped.len());
        assert_eq!(capped.first().unwrap().0, 0);
        assert_eq!(capped.last().unwrap().0, 1000);
        for w in capped.windows(2) {
            assert!(w[0].0 < w[1].0, "timestamps must be strictly increasing");
        }
    }

    #[test]
    fn velocity_perpendicular_clamps_speed_and_fps_clamps_to_30() {
        let mut r = preset_recipe("coupled_sakuga_slash").unwrap();
        r.roblox.speed = [0.0, 0.0];
        r.fps = 60.0;
        let luau = generate_roblox_luau(&r, None);
        assert!(
            luau.contains("Speed = NumberRange.new(0.010, 0.010)"),
            "VelocityPerpendicular must enforce >= 0.01 speed:\n{luau}"
        );
        assert!(
            luau.contains("FlipbookFramerate = NumberRange.new(30.0, 30.0)"),
            "FlipbookFramerate must clamp to <= 30.0:\n{luau}"
        );
        assert!(luau.contains("EmissionDirection = Enum.NormalId.Front"));
        assert!(luau.contains("FlipbookStartRandom = "));
        assert!(luau.contains("Squash = "));
    }

    #[test]
    fn custom_grid_and_1x1_decal_emit_proper_flipbook_layout() {
        let mut r = preset_recipe("energy_burst").unwrap();
        r.grid = GridSpec::Custom { cols: 4, rows: 2 };
        let luau = generate_roblox_luau(&r, None);
        assert!(luau.contains("FlipbookLayout = Enum.ParticleFlipbookLayout.Custom"));
        assert!(luau.contains("FlipbookSizeX = 4"));
        assert!(luau.contains("FlipbookSizeY = 2"));

        let img = RgbaImage::from_pixel(64, 32, image::Rgba([255, 255, 255, 255]));
        let ed = generate_editable_image_preview_luau(&img, &r);
        assert!(ed.contains("FlipbookSizeX = 4"));
        assert!(ed.contains("FlipbookSizeY = 2"));
        assert!(ed.contains("EncodingService:DecompressBuffer"));
        assert!(ed.contains("pcall(function()"));
        assert!(ed.contains("while part.Parent do"));

        r.grid = GridSpec::Custom { cols: 1, rows: 1 };
        let luau_1x1 = generate_roblox_luau(&r, None);
        assert!(luau_1x1.contains("FlipbookLayout = Enum.ParticleFlipbookLayout.None"));
    }

    #[test]
    fn tintable_reverses_palette_to_cooling_curve_when_no_color_curve() {
        let mut r = preset_recipe("fire_burst").unwrap();
        r.color_mode = ColorMode::Tintable;
        r.roblox.color_curve.clear();
        r.palette = vec![
            ColorStop {
                pos: 0.0,
                color: [0.05, 0.05, 0.05],
            }, // cool soot
            ColorStop {
                pos: 1.0,
                color: [1.0, 0.95, 0.80],
            }, // white-hot core
        ];
        let luau = generate_roblox_luau(&r, None);
        // Birth (0.000) must start white-hot (255, 242, 204), death (1.000) dark soot (13, 13, 13)
        assert!(luau.contains("ColorSequenceKeypoint.new(0.000, Color3.fromRGB(255, 242, 204))"));
        assert!(luau.contains("ColorSequenceKeypoint.new(1.000, Color3.fromRGB(13, 13, 13))"));
    }

    #[test]
    fn beam_trail_decal_luau_and_rbxmx_generate_valid_outputs() {
        let beam = preset_recipe("energy_beam_strip").unwrap();
        let beam_luau = generate_roblox_luau(&beam, Some("rbxassetid://12345"));
        assert!(beam_luau.contains("Instance.new(\"Beam\")"));
        assert!(beam_luau.contains("TextureMode = Enum.TextureMode.Wrap"));
        let beam_xml = generate_rbxmx(&beam, "rbxassetid://12345");
        assert!(beam_xml.contains("<Item class=\"Beam\""));
        assert!(beam_xml.contains("<url>rbxassetid://12345</url>"));

        let trail = preset_recipe("sword_trail_strip").unwrap();
        let trail_luau = generate_roblox_luau(&trail, Some("rbxassetid://23456"));
        assert!(trail_luau.contains("Instance.new(\"Trail\")"));
        let trail_xml = generate_rbxmx(&trail, "rbxassetid://23456");
        assert!(trail_xml.contains("<Item class=\"Trail\""));

        let decal = preset_recipe("arcane_rune_decal").unwrap();
        let decal_luau = generate_roblox_luau(&decal, Some("rbxassetid://34567"));
        assert!(decal_luau.contains("Instance.new(\"Decal\")"));
        let decal_xml = generate_rbxmx(&decal, "rbxassetid://34567");
        assert!(decal_xml.contains("<Item class=\"Decal\""));

        let smoke = preset_recipe("rolling_smoke").unwrap();
        let smoke_ability = generate_roblox_ability_luau(&smoke, None);
        assert!(
            !smoke_ability.contains("CoreFlash"),
            "smoke should NOT spawn CoreFlash"
        );
        assert!(
            !smoke_ability.contains("PointLight"),
            "smoke should NOT spawn PointLight"
        );
        assert!(smoke_ability.contains("function AbilityVFX.playAt("));
        let smoke_xml = generate_rbxmx(&smoke, "rbxassetid://999");
        assert!(smoke_xml.contains("<Item class=\"ParticleEmitter\""));
        assert!(smoke_xml.contains("<token name=\"FlipbookLayout\">3</token>"));
    }
}
