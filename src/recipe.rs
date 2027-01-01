use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputKind {
    #[serde(alias = "Flipbook", alias = "particle")]
    Flipbook,
    #[serde(alias = "BeamStrip", alias = "beam")]
    BeamStrip,
    #[serde(alias = "TrailStrip", alias = "trail")]
    TrailStrip,
    #[serde(alias = "Decal", alias = "static", alias = "ring")]
    Decal,
}

impl Default for OutputKind {
    fn default() -> Self {
        Self::Flipbook
    }
}

impl OutputKind {
    pub fn name(&self) -> &'static str {
        match *self {
            Self::Flipbook => "flipbook",
            Self::BeamStrip => "beam_strip",
            Self::TrailStrip => "trail_strip",
            Self::Decal => "decal",
        }
    }

    pub fn is_strip(&self) -> bool {
        matches!(self, Self::BeamStrip | Self::TrailStrip)
    }

    pub fn is_single_frame(&self) -> bool {
        matches!(self, Self::BeamStrip | Self::TrailStrip | Self::Decal)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GridSpec {
    #[serde(rename = "2x2", alias = "grid2x2", alias = "Grid2x2")]
    Grid2x2,
    #[serde(rename = "4x4", alias = "grid4x4", alias = "Grid4x4")]
    Grid4x4,
    #[serde(rename = "8x8", alias = "grid8x8", alias = "Grid8x8")]
    Grid8x8,
    Custom {
        cols: u32,
        rows: u32,
    },
}

impl Default for GridSpec {
    fn default() -> Self {
        Self::Grid8x8
    }
}

impl GridSpec {
    pub fn dims(&self) -> (u32, u32) {
        match *self {
            Self::Grid2x2 => (2, 2),
            Self::Grid4x4 => (4, 4),
            Self::Grid8x8 => (8, 8),
            Self::Custom { cols, rows } => (cols.max(1), rows.max(1)),
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        let clean = s.trim().to_ascii_lowercase();
        match clean.as_str() {
            "2x2" | "grid2x2" => Ok(Self::Grid2x2),
            "4x4" | "grid4x4" => Ok(Self::Grid4x4),
            "8x8" | "grid8x8" => Ok(Self::Grid8x8),
            other => {
                let parts: Vec<&str> = other.split('x').collect();
                if parts.len() == 2 {
                    let cols: u32 = parts[0]
                        .parse()
                        .map_err(|_| anyhow!("Invalid grid columns in '{s}'"))?;
                    let rows: u32 = parts[1]
                        .parse()
                        .map_err(|_| anyhow!("Invalid grid rows in '{s}'"))?;
                    if cols == 0 || rows == 0 || cols > 16 || rows > 16 {
                        return Err(anyhow!(
                            "Custom grid dimensions must be between 1 and 16 (got {cols}x{rows})"
                        ));
                    }
                    Ok(Self::Custom { cols, rows })
                } else {
                    Err(anyhow!(
                        "Invalid grid spec '{s}'. Use 2x2, 4x4, 8x8, or CxR."
                    ))
                }
            }
        }
    }

    pub fn label(&self) -> String {
        let (c, r) = self.dims();
        format!("{c}x{r}")
    }

    /// Returns `(atlas_w, atlas_h, tile_w, tile_h)` for the given `atlas_size` and `output_kind`.
    /// - `BeamStrip` / `TrailStrip`: `1x1` horizontal strip `(atlas_size, (atlas_size / 4).max(128).min(atlas_size))`
    /// - `Decal`: `1x1` square `(atlas_size, atlas_size)`
    /// - `Flipbook`: rectangular `(cols * cell, rows * cell, cell, cell)` where `cell = atlas_size / cols.max(rows)`
    pub fn atlas_dimensions(&self, atlas_size: u32, output_kind: OutputKind) -> (u32, u32, u32, u32) {
        match output_kind {
            OutputKind::BeamStrip | OutputKind::TrailStrip => {
                let tile_w = atlas_size.max(1);
                let tile_h = (atlas_size / 4).max(128).min(tile_w);
                (tile_w, tile_h, tile_w, tile_h)
            }
            OutputKind::Decal => {
                let s = atlas_size.max(1);
                (s, s, s, s)
            }
            OutputKind::Flipbook => {
                let (cols, rows) = self.dims();
                let max_dim = cols.max(rows).max(1);
                let cell = (atlas_size / max_dim).max(1);
                (cols * cell, rows * cell, cell, cell)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaybackMode {
    #[serde(alias = "oneshot", alias = "one_shot", alias = "OneShot")]
    OneShot,
    #[serde(alias = "loop", alias = "Loop")]
    Loop,
    #[serde(alias = "pingpong", alias = "ping_pong", alias = "PingPong")]
    PingPong,
}

impl Default for PlaybackMode {
    fn default() -> Self {
        Self::OneShot
    }
}

impl PlaybackMode {
    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "oneshot" | "one_shot" | "once" => Ok(Self::OneShot),
            "loop" | "seamless" => Ok(Self::Loop),
            "pingpong" | "ping_pong" => Ok(Self::PingPong),
            other => Err(anyhow!(
                "Invalid playback mode '{other}'. Use oneshot, loop, or pingpong."
            )),
        }
    }

    pub fn is_looping(&self) -> bool {
        matches!(self, Self::Loop)
    }

    pub fn roblox_enum_name(&self) -> &'static str {
        match *self {
            Self::OneShot => "Enum.ParticleFlipbookMode.OneShot",
            Self::Loop => "Enum.ParticleFlipbookMode.Loop",
            Self::PingPong => "Enum.ParticleFlipbookMode.PingPong",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    Alpha,
    Additive,
    PremultipliedFire,
}

impl Default for BlendMode {
    fn default() -> Self {
        Self::PremultipliedFire
    }
}

impl BlendMode {
    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "premultiplied_fire" | "premultiplied" | "fire" => Ok(Self::PremultipliedFire),
            "additive" | "add" => Ok(Self::Additive),
            "alpha" => Ok(Self::Alpha),
            other => Err(anyhow!(
                "Invalid blend '{other}'. Use premultiplied_fire, additive, or alpha."
            )),
        }
    }

    pub fn as_u32(&self) -> u32 {
        match *self {
            Self::Alpha => 0,
            Self::Additive => 1,
            Self::PremultipliedFire => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StyleMode {
    Realistic,
    #[serde(alias = "anime")]
    StylizedAnime,
    #[serde(alias = "ink")]
    PainterlyInk,
}

impl Default for StyleMode {
    fn default() -> Self {
        Self::Realistic
    }
}

impl StyleMode {
    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "realistic" | "default" | "soft" => Ok(Self::Realistic),
            "stylized_anime" | "anime" | "cel" => Ok(Self::StylizedAnime),
            "painterly_ink" | "ink" | "sumi" => Ok(Self::PainterlyInk),
            other => Err(anyhow!(
                "Invalid style '{other}'. Use realistic, anime (stylized_anime), or ink (painterly_ink)."
            )),
        }
    }

    pub fn as_u32(&self) -> u32 {
        match *self {
            Self::Realistic => 0,
            Self::StylizedAnime => 1,
            Self::PainterlyInk => 2,
        }
    }

    pub fn name(&self) -> &'static str {
        match *self {
            Self::Realistic => "realistic",
            Self::StylizedAnime => "stylized_anime",
            Self::PainterlyInk => "painterly_ink",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorMode {
    Baked,
    #[serde(alias = "grayscale", alias = "tint")]
    Tintable,
}

impl Default for ColorMode {
    fn default() -> Self {
        Self::Baked
    }
}

impl ColorMode {
    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "baked" | "color" => Ok(Self::Baked),
            "tintable" | "grayscale" | "tint" | "mono" => Ok(Self::Tintable),
            other => Err(anyhow!(
                "Invalid color_mode '{other}'. Use baked or tintable."
            )),
        }
    }

    pub fn name(&self) -> &'static str {
        match *self {
            Self::Baked => "baked",
            Self::Tintable => "tintable",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TonemapMode {
    Aces,
    SoftReinhard,
    None,
}

impl Default for TonemapMode {
    fn default() -> Self {
        Self::Aces
    }
}

impl TonemapMode {
    pub fn as_u32(&self) -> u32 {
        match *self {
            Self::Aces => 0,
            Self::SoftReinhard => 1,
            Self::None => 2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorStop {
    pub pos: f32,
    pub color: [f32; 3],
}

pub fn default_palette() -> Vec<ColorStop> {
    vec![
        ColorStop {
            pos: 0.0,
            color: [0.08, 0.06, 0.07],
        },
        ColorStop {
            pos: 0.35,
            color: [0.72, 0.16, 0.04],
        },
        ColorStop {
            pos: 0.72,
            color: [1.0, 0.56, 0.10],
        },
        ColorStop {
            pos: 1.0,
            color: [1.0, 0.96, 0.78],
        },
    ]
}

pub fn parse_hex_color(s: &str) -> Result<[f32; 3]> {
    let hex = s.trim().trim_start_matches('#');
    if hex.len() != 6 {
        return Err(anyhow!(
            "Hex color must be 6 digits like #ff6a1a (got '{s}')"
        ));
    }
    let r = u8::from_str_radix(&hex[0..2], 16)
        .map_err(|_| anyhow!("Invalid hex color '{s}'"))?;
    let g = u8::from_str_radix(&hex[2..4], 16)
        .map_err(|_| anyhow!("Invalid hex color '{s}'"))?;
    let b = u8::from_str_radix(&hex[4..6], 16)
        .map_err(|_| anyhow!("Invalid hex color '{s}'"))?;
    Ok([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0])
}

/// Packs up to 6 sorted color stops into GPU uniform arrays.
pub fn pack_palette(palette: &[ColorStop]) -> ([[f32; 4]; 6], u32) {
    let mut stops: Vec<ColorStop> = if palette.is_empty() {
        default_palette()
    } else {
        palette.to_vec()
    };
    stops.sort_by(|a, b| a.pos.partial_cmp(&b.pos).unwrap_or(std::cmp::Ordering::Equal));
    stops.truncate(6);
    if stops.len() == 1 {
        let mut second = stops[0].clone();
        second.pos = 1.0;
        stops[0].pos = 0.0;
        stops.push(second);
    }
    let mut packed = [[0.0f32; 4]; 6];
    let count = stops.len() as u32;
    for (i, st) in stops.iter().enumerate() {
        packed[i] = [
            st.color[0].clamp(0.0, 1.0),
            st.color[1].clamp(0.0, 1.0),
            st.color[2].clamp(0.0, 1.0),
            st.pos.clamp(0.0, 1.0),
        ];
    }
    (packed, count)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FluidEmitterPreset {
    Burst,
    Vortex,
    FlameJet,
    RingExpand,
    SlashWake,
    MultiSplat,
}

impl Default for FluidEmitterPreset {
    fn default() -> Self {
        Self::Burst
    }
}

impl FluidEmitterPreset {
    pub fn as_u32(&self) -> u32 {
        match *self {
            Self::Burst => 0,
            Self::Vortex => 1,
            Self::FlameJet => 2,
            Self::RingExpand => 3,
            Self::SlashWake => 4,
            Self::MultiSplat => 5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sim3dPreset {
    FireballExplosion,
    RisingFlame,
    SmokePlume,
    ArcaneNova,
    VoidEruption,
    ShockPuff,
}

impl Default for Sim3dPreset {
    fn default() -> Self {
        Self::FireballExplosion
    }
}

impl Sim3dPreset {
    pub fn as_u32(&self) -> u32 {
        match *self {
            Self::FireballExplosion => 0,
            Self::RisingFlame => 1,
            Self::SmokePlume => 2,
            Self::ArcaneNova => 3,
            Self::VoidEruption => 4,
            Self::ShockPuff => 5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerBlend {
    Add,
    AlphaOver,
    Screen,
    Mask,
}

impl Default for LayerBlend {
    fn default() -> Self {
        Self::Add
    }
}

impl LayerBlend {
    pub fn as_u32(&self) -> u32 {
        match *self {
            Self::Add => 0,
            Self::AlphaOver => 1,
            Self::Screen => 2,
            Self::Mask => 3,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FluidSplat {
    pub pos: [f32; 2],
    pub dir: [f32; 2],
    #[serde(default = "d_splat_radius")]
    pub radius: f32,
    #[serde(default = "d_one")]
    pub density: f32,
    #[serde(default = "d_one")]
    pub temperature: f32,
    #[serde(default = "d_splat_vel")]
    pub velocity_scale: f32,
    #[serde(default)]
    pub start_t: f32,
    #[serde(default = "d_splat_end")]
    pub end_t: f32,
}

fn d_splat_radius() -> f32 {
    0.09
}
fn d_splat_vel() -> f32 {
    1.8
}
fn d_splat_end() -> f32 {
    0.25
}
fn d_one() -> f32 {
    1.0
}
fn d_sim_size() -> u32 {
    256
}
fn d_sim3d_size() -> u32 {
    64
}
fn d_sim3d_substeps() -> u32 {
    2
}
fn d_sim3d_iters() -> u32 {
    12
}
fn d_sim3d_warmup() -> u32 {
    2
}
fn d_sim3d_vort() -> f32 {
    6.5
}
fn d_sim3d_buoy() -> f32 {
    1.6
}
fn d_sim3d_curl() -> f32 {
    1.4
}
fn d_sim3d_exp() -> f32 {
    1.2
}
fn d_sim3d_diss_d() -> f32 {
    0.985
}
fn d_sim3d_diss_t() -> f32 {
    0.955
}
fn d_sim3d_density() -> f32 {
    3.8
}
fn d_sim3d_emit() -> f32 {
    3.2
}
fn d_sim3d_scatter() -> f32 {
    1.35
}
fn d_sim3d_steps() -> u32 {
    52
}
fn d_substeps() -> u32 {
    5
}
fn d_pressure_iters() -> u32 {
    24
}
fn d_warmup() -> u32 {
    0
}
fn d_diss_density() -> f32 {
    0.986
}
fn d_diss_vel() -> f32 {
    0.990
}
fn d_diss_temp() -> f32 {
    0.968
}
fn d_vorticity() -> f32 {
    7.0
}
fn d_buoyancy() -> f32 {
    1.4
}
fn d_curl_strength() -> f32 {
    1.8
}
fn d_curl_scale() -> f32 {
    3.5
}
fn d_optical_density() -> f32 {
    2.4
}
fn d_emission() -> f32 {
    2.2
}
fn d_fade_out_start() -> f32 {
    0.68
}
fn d_ray_steps() -> u32 {
    56
}
fn d_shadow_steps() -> u32 {
    6
}
fn d_density_scale() -> f32 {
    2.6
}
fn d_heat_decay() -> f32 {
    1.35
}
fn d_expansion() -> f32 {
    0.9
}
fn d_rise_speed() -> f32 {
    0.55
}
fn d_turb_amp() -> f32 {
    0.55
}
fn d_turb_freq() -> f32 {
    2.6
}
fn d_warp_strength() -> f32 {
    0.38
}
fn d_warp_scale() -> f32 {
    3.2
}
fn d_erosion_softness() -> f32 {
    0.32
}
fn d_light_dir() -> [f32; 3] {
    [0.55, 0.72, 0.42]
}
fn d_ssaa() -> u32 {
    2
}
fn d_mb_samples() -> u32 {
    3
}
fn d_core_hotness() -> f32 {
    1.35
}
fn d_thickness() -> f32 {
    0.22
}
fn d_arc_span() -> f32 {
    210.0
}
fn d_swirl() -> f32 {
    2.4
}
fn d_lobe_count() -> f32 {
    5.0
}
fn d_attack() -> f32 {
    0.16
}
fn d_decay() -> f32 {
    0.72
}
fn d_border_margin() -> f32 {
    0.07
}
fn d_bloom_strength() -> f32 {
    0.45
}
fn d_bloom_threshold() -> f32 {
    0.72
}
fn d_bloom_radius() -> u32 {
    6
}
fn d_exposure() -> f32 {
    1.15
}
fn d_alpha_bleed() -> u32 {
    16
}
fn d_target_fill() -> f32 {
    0.78
}
fn d_atlas_size() -> u32 {
    1024
}
fn d_fps() -> f32 {
    30.0
}
fn d_lifetime() -> [f32; 2] {
    [0.55, 0.85]
}
fn d_size_curve() -> Vec<[f32; 2]> {
    vec![[0.0, 0.65], [0.25, 1.0], [1.0, 1.25]]
}
fn d_light_emission() -> f32 {
    0.65
}
fn d_light_influence() -> f32 {
    0.25
}
fn d_brightness() -> f32 {
    1.6
}
fn d_drag() -> f32 {
    1.5
}
fn d_spread() -> [f32; 2] {
    [18.0, 18.0]
}
fn d_speed() -> [f32; 2] {
    [0.5, 2.0]
}
fn d_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fluid2dConfig {
    #[serde(default = "d_sim_size")]
    pub sim_size: u32,
    #[serde(default = "d_substeps")]
    pub substeps_per_frame: u32,
    #[serde(default = "d_pressure_iters")]
    pub pressure_iters: u32,
    #[serde(default = "d_warmup")]
    pub warmup_steps: u32,
    #[serde(default)]
    pub viscosity: f32,
    #[serde(default = "d_diss_density")]
    pub dissipation_density: f32,
    #[serde(default = "d_diss_vel")]
    pub dissipation_velocity: f32,
    #[serde(default = "d_diss_temp")]
    pub dissipation_temp: f32,
    #[serde(default = "d_vorticity")]
    pub vorticity: f32,
    #[serde(default = "d_buoyancy")]
    pub buoyancy: f32,
    #[serde(default = "d_curl_strength")]
    pub curl_strength: f32,
    #[serde(default = "d_curl_scale")]
    pub curl_scale: f32,
    #[serde(default = "d_optical_density")]
    pub optical_density: f32,
    #[serde(default = "d_emission")]
    pub emission_strength: f32,
    #[serde(default)]
    pub use_blackbody: bool,
    #[serde(default)]
    pub emitter_preset: FluidEmitterPreset,
    #[serde(default)]
    pub splats: Vec<FluidSplat>,
    #[serde(default = "d_fade_out_start")]
    pub fade_out_start: f32,
    #[serde(default = "d_true")]
    pub smoke_shading: bool,
}

impl Default for Fluid2dConfig {
    fn default() -> Self {
        Self {
            sim_size: d_sim_size(),
            substeps_per_frame: d_substeps(),
            pressure_iters: d_pressure_iters(),
            warmup_steps: d_warmup(),
            viscosity: 0.0,
            dissipation_density: d_diss_density(),
            dissipation_velocity: d_diss_vel(),
            dissipation_temp: d_diss_temp(),
            vorticity: d_vorticity(),
            buoyancy: d_buoyancy(),
            curl_strength: d_curl_strength(),
            curl_scale: d_curl_scale(),
            optical_density: d_optical_density(),
            emission_strength: d_emission(),
            use_blackbody: false,
            emitter_preset: FluidEmitterPreset::Burst,
            splats: Vec::new(),
            fade_out_start: d_fade_out_start(),
            smoke_shading: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sim3dConfig {
    #[serde(default = "d_sim3d_size")]
    pub sim_size: u32,
    #[serde(default = "d_sim3d_substeps")]
    pub substeps_per_frame: u32,
    #[serde(default = "d_sim3d_iters")]
    pub pressure_iters: u32,
    #[serde(default = "d_sim3d_warmup")]
    pub warmup_steps: u32,
    #[serde(default = "d_sim3d_vort")]
    pub vorticity: f32,
    #[serde(default = "d_sim3d_buoy")]
    pub buoyancy: f32,
    #[serde(default = "d_sim3d_curl")]
    pub curl_strength: f32,
    #[serde(default = "d_sim3d_exp")]
    pub expansion_force: f32,
    #[serde(default = "d_sim3d_diss_d")]
    pub dissipation_density: f32,
    #[serde(default = "d_diss_vel")]
    pub dissipation_velocity: f32,
    #[serde(default = "d_sim3d_diss_t")]
    pub dissipation_temp: f32,
    #[serde(default = "d_sim3d_density")]
    pub density_scale: f32,
    #[serde(default = "d_sim3d_emit")]
    pub emission_strength: f32,
    #[serde(default = "d_sim3d_scatter")]
    pub fire_scatter: f32,
    #[serde(default = "d_sim3d_steps")]
    pub ray_steps: u32,
    #[serde(default = "d_shadow_steps")]
    pub shadow_steps: u32,
    #[serde(default = "d_ssaa")]
    pub ssaa: u32,
    #[serde(default = "d_true")]
    pub use_blackbody: bool,
    #[serde(default)]
    pub preset: Sim3dPreset,
    #[serde(default = "d_fade_out_start")]
    pub fade_out_start: f32,
    #[serde(default = "d_light_dir")]
    pub light_dir: [f32; 3],
    #[serde(default)]
    pub cel_shading: bool,
    #[serde(default)]
    pub camera_pitch: f32,
    #[serde(default)]
    pub camera_yaw: f32,
}

impl Default for Sim3dConfig {
    fn default() -> Self {
        Self {
            sim_size: d_sim3d_size(),
            substeps_per_frame: d_sim3d_substeps(),
            pressure_iters: d_sim3d_iters(),
            warmup_steps: d_sim3d_warmup(),
            vorticity: d_sim3d_vort(),
            buoyancy: d_sim3d_buoy(),
            curl_strength: d_sim3d_curl(),
            expansion_force: d_sim3d_exp(),
            dissipation_density: d_sim3d_diss_d(),
            dissipation_velocity: d_diss_vel(),
            dissipation_temp: d_sim3d_diss_t(),
            density_scale: d_sim3d_density(),
            emission_strength: d_sim3d_emit(),
            fire_scatter: d_sim3d_scatter(),
            ray_steps: d_sim3d_steps(),
            shadow_steps: d_shadow_steps(),
            ssaa: d_ssaa(),
            use_blackbody: true,
            preset: Sim3dPreset::FireballExplosion,
            fade_out_start: 0.74,
            light_dir: d_light_dir(),
            cel_shading: false,
            camera_pitch: 0.0,
            camera_yaw: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VolumetricArchetype {
    FireToSmoke,
    PyroclasticExplosion,
    RollingSmoke,
    MagicOrb,
    VoidPlume,
    FrostMist,
}

impl Default for VolumetricArchetype {
    fn default() -> Self {
        Self::FireToSmoke
    }
}

impl VolumetricArchetype {
    pub fn as_u32(&self) -> u32 {
        match *self {
            Self::FireToSmoke => 0,
            Self::PyroclasticExplosion => 1,
            Self::RollingSmoke => 2,
            Self::MagicOrb => 3,
            Self::VoidPlume => 4,
            Self::FrostMist => 5,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Volumetric3dConfig {
    #[serde(default)]
    pub archetype: VolumetricArchetype,
    #[serde(default = "d_ray_steps")]
    pub ray_steps: u32,
    #[serde(default = "d_shadow_steps")]
    pub shadow_steps: u32,
    #[serde(default = "d_density_scale")]
    pub density_scale: f32,
    #[serde(default = "d_emission")]
    pub emission_strength: f32,
    #[serde(default = "d_heat_decay")]
    pub heat_decay: f32,
    #[serde(default = "d_expansion")]
    pub expansion: f32,
    #[serde(default = "d_rise_speed")]
    pub rise_speed: f32,
    #[serde(default = "d_turb_amp")]
    pub turbulence_amp: f32,
    #[serde(default = "d_turb_freq")]
    pub turbulence_freq: f32,
    #[serde(default = "d_warp_strength")]
    pub warp_strength: f32,
    #[serde(default = "d_erosion_softness")]
    pub erosion_softness: f32,
    #[serde(default = "d_light_dir")]
    pub light_dir: [f32; 3],
    #[serde(default = "d_ssaa")]
    pub ssaa: u32,
    #[serde(default = "d_true")]
    pub use_blackbody: bool,
}

impl Default for Volumetric3dConfig {
    fn default() -> Self {
        Self {
            archetype: VolumetricArchetype::FireToSmoke,
            ray_steps: d_ray_steps(),
            shadow_steps: d_shadow_steps(),
            density_scale: d_density_scale(),
            emission_strength: d_emission(),
            heat_decay: d_heat_decay(),
            expansion: d_expansion(),
            rise_speed: d_rise_speed(),
            turbulence_amp: d_turb_amp(),
            turbulence_freq: d_turb_freq(),
            warp_strength: d_warp_strength(),
            erosion_softness: d_erosion_softness(),
            light_dir: d_light_dir(),
            ssaa: d_ssaa(),
            use_blackbody: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldArchetype {
    SlashArc,
    ShockwaveRing,
    EnergyBurst,
    InkSplash,
    WispySmoke,
    PortalVortex,
    VolumetricLightning,
    GroundDust,
}

impl Default for FieldArchetype {
    fn default() -> Self {
        Self::EnergyBurst
    }
}

impl FieldArchetype {
    pub fn as_u32(&self) -> u32 {
        match *self {
            Self::SlashArc => 0,
            Self::ShockwaveRing => 1,
            Self::EnergyBurst => 2,
            Self::InkSplash => 3,
            Self::WispySmoke => 4,
            Self::PortalVortex => 5,
            Self::VolumetricLightning => 6,
            Self::GroundDust => 7,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldVfxConfig {
    #[serde(default)]
    pub archetype: FieldArchetype,
    #[serde(default = "d_warp_strength")]
    pub warp_strength: f32,
    #[serde(default = "d_warp_scale")]
    pub warp_scale: f32,
    #[serde(default = "d_turb_amp")]
    pub turbulence: f32,
    #[serde(default = "d_erosion_softness")]
    pub erosion_softness: f32,
    #[serde(default = "d_core_hotness")]
    pub core_hotness: f32,
    #[serde(default = "d_thickness")]
    pub thickness: f32,
    #[serde(default = "d_arc_span")]
    pub arc_span_deg: f32,
    #[serde(default = "d_swirl")]
    pub swirl: f32,
    #[serde(default = "d_lobe_count")]
    pub lobe_count: f32,
    #[serde(default = "d_ssaa")]
    pub ssaa: u32,
    #[serde(default = "d_mb_samples")]
    pub motion_blur_samples: u32,
    #[serde(default = "d_attack")]
    pub attack: f32,
    #[serde(default = "d_decay")]
    pub decay: f32,
}

impl Default for FieldVfxConfig {
    fn default() -> Self {
        Self {
            archetype: FieldArchetype::EnergyBurst,
            warp_strength: d_warp_strength(),
            warp_scale: d_warp_scale(),
            turbulence: d_turb_amp(),
            erosion_softness: d_erosion_softness(),
            core_hotness: d_core_hotness(),
            thickness: d_thickness(),
            arc_span_deg: d_arc_span(),
            swirl: d_swirl(),
            lobe_count: d_lobe_count(),
            ssaa: d_ssaa(),
            motion_blur_samples: d_mb_samples(),
            attack: d_attack(),
            decay: d_decay(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomWgslConfig {
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub file: Option<String>,
    #[serde(default)]
    pub params: [f32; 16],
    #[serde(default = "d_ssaa")]
    pub ssaa: u32,
    #[serde(default = "d_mb_samples")]
    pub motion_blur_samples: u32,
    #[serde(default = "d_border_margin")]
    pub border_margin: f32,
}

impl Default for CustomWgslConfig {
    fn default() -> Self {
        Self {
            source: None,
            file: None,
            params: [0.0; 16],
            ssaa: d_ssaa(),
            motion_blur_samples: d_mb_samples(),
            border_margin: d_border_margin(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerItem {
    pub engine: Box<EngineConfig>,
    #[serde(default)]
    pub blend: LayerBlend,
    #[serde(default = "d_one")]
    pub opacity: f32,
    #[serde(default)]
    pub time_offset: f32,
    #[serde(default = "d_one")]
    pub time_scale: f32,
    #[serde(default = "d_one")]
    pub scale: f32,
    #[serde(default)]
    pub rotation_deg: f32,
    #[serde(default)]
    pub palette: Option<Vec<ColorStop>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayeredConfig {
    pub layers: Vec<LayerItem>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoupledGesture {
    SlashBraided,
    TwinHelixImpact,
    SakugaBurst,
    CalligraphicFlame,
    VortexMaelstrom,
    LightningPlasmaWake,
}

impl Default for CoupledGesture {
    fn default() -> Self {
        Self::SlashBraided
    }
}

impl CoupledGesture {
    pub fn as_u32(&self) -> u32 {
        match *self {
            Self::SlashBraided => 0,
            Self::TwinHelixImpact => 1,
            Self::SakugaBurst => 2,
            Self::CalligraphicFlame => 3,
            Self::VortexMaelstrom => 4,
            Self::LightningPlasmaWake => 5,
        }
    }
}

fn d_coupled_iters() -> u32 {
    20
}
fn d_coupled_warmup() -> u32 {
    1
}
fn d_coupled_vort() -> f32 {
    9.5
}
fn d_coupled_curl() -> f32 {
    2.1
}
fn d_coupled_buoy() -> f32 {
    0.55
}
fn d_cavity_str() -> f32 {
    0.62
}
fn d_cavity_scale() -> f32 {
    4.2
}
fn d_cavity_soft() -> f32 {
    0.22
}
fn d_flow_uv_str() -> f32 {
    0.34
}
fn d_p_count() -> u32 {
    128
}
fn d_p_coupling() -> f32 {
    0.92
}
fn d_p_glow() -> f32 {
    1.35
}
fn d_hue_shadow() -> [f32; 3] {
    [0.04, 0.05, 0.14]
}
fn d_impact_punch() -> f32 {
    1.45
}
fn d_coupled_opt() -> f32 {
    2.9
}
fn d_coupled_fade() -> f32 {
    0.72
}
fn d_brush_radius() -> f32 {
    0.10
}
fn d_emission_dir() -> String {
    "Top".to_string()
}
fn d_emitter_shape() -> String {
    "Box".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoupledBrushKeyframe {
    pub time: f32,
    pub pos: [f32; 2],
    #[serde(default)]
    pub vel: [f32; 2],
    #[serde(default = "d_brush_radius")]
    pub radius: f32,
    #[serde(default = "d_one")]
    pub ink_amount: f32,
    #[serde(default = "d_one")]
    pub plasma_amount: f32,
    #[serde(default = "d_one")]
    pub force: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoupledVfxConfig {
    #[serde(default = "d_sim_size")]
    pub sim_size: u32,
    #[serde(default = "d_substeps")]
    pub substeps_per_frame: u32,
    #[serde(default = "d_coupled_iters")]
    pub pressure_iters: u32,
    #[serde(default = "d_coupled_warmup")]
    pub warmup_steps: u32,
    #[serde(default)]
    pub gesture: CoupledGesture,
    #[serde(default)]
    pub gestures: Vec<CoupledBrushKeyframe>,
    #[serde(default = "d_coupled_vort")]
    pub vorticity: f32,
    #[serde(default = "d_coupled_curl")]
    pub curl_strength: f32,
    #[serde(default = "d_coupled_buoy")]
    pub buoyancy: f32,
    #[serde(default = "d_diss_density")]
    pub dissipation_mass: f32,
    #[serde(default = "d_diss_temp")]
    pub dissipation_energy: f32,
    #[serde(default = "d_diss_vel")]
    pub dissipation_vel: f32,
    #[serde(default = "d_cavity_str")]
    pub cavity_strength: f32,
    #[serde(default = "d_cavity_scale")]
    pub cavity_scale: f32,
    #[serde(default = "d_cavity_soft")]
    pub cavity_softness: f32,
    #[serde(default = "d_flow_uv_str")]
    pub flow_uv_strength: f32,
    #[serde(default = "d_p_count")]
    pub particle_count: u32,
    #[serde(default = "d_p_coupling")]
    pub particle_coupling: f32,
    #[serde(default = "d_p_glow")]
    pub particle_glow: f32,
    #[serde(default = "d_hue_shadow")]
    pub hue_shift_shadow: [f32; 3],
    #[serde(default = "d_impact_punch")]
    pub impact_punch: f32,
    #[serde(default = "d_coupled_opt")]
    pub optical_density: f32,
    #[serde(default = "d_coupled_fade")]
    pub fade_out_start: f32,
}

impl Default for CoupledVfxConfig {
    fn default() -> Self {
        Self {
            sim_size: d_sim_size(),
            substeps_per_frame: 4,
            pressure_iters: d_coupled_iters(),
            warmup_steps: d_coupled_warmup(),
            gesture: CoupledGesture::SlashBraided,
            gestures: Vec::new(),
            vorticity: d_coupled_vort(),
            curl_strength: d_coupled_curl(),
            buoyancy: d_coupled_buoy(),
            dissipation_mass: d_diss_density(),
            dissipation_energy: d_diss_temp(),
            dissipation_vel: d_diss_vel(),
            cavity_strength: d_cavity_str(),
            cavity_scale: d_cavity_scale(),
            cavity_softness: d_cavity_soft(),
            flow_uv_strength: d_flow_uv_str(),
            particle_count: d_p_count(),
            particle_coupling: d_p_coupling(),
            particle_glow: d_p_glow(),
            hue_shift_shadow: d_hue_shadow(),
            impact_punch: d_impact_punch(),
            optical_density: d_coupled_opt(),
            fade_out_start: d_coupled_fade(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EngineConfig {
    Fluid2d(Fluid2dConfig),
    Sim3d(Sim3dConfig),
    Volumetric3d(Volumetric3dConfig),
    FieldVfx(FieldVfxConfig),
    CustomWgsl(CustomWgslConfig),
    Layered(LayeredConfig),
    CoupledVfx(CoupledVfxConfig),
}

impl EngineConfig {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Fluid2d(_) => "fluid2d",
            Self::Sim3d(_) => "sim3d",
            Self::Volumetric3d(_) => "volumetric3d",
            Self::FieldVfx(_) => "field_vfx",
            Self::CustomWgsl(_) => "custom_wgsl",
            Self::Layered(_) => "layered",
            Self::CoupledVfx(_) => "coupled_vfx",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostConfig {
    #[serde(default = "d_bloom_strength")]
    pub bloom_strength: f32,
    #[serde(default = "d_bloom_threshold")]
    pub bloom_threshold: f32,
    #[serde(default = "d_bloom_radius")]
    pub bloom_radius: u32,
    #[serde(default = "d_exposure")]
    pub exposure: f32,
    #[serde(default)]
    pub tonemap: TonemapMode,
    #[serde(default = "d_border_margin")]
    pub border_margin: f32,
    #[serde(default = "d_alpha_bleed")]
    pub alpha_bleed_px: u32,
    #[serde(default = "d_one")]
    pub alpha_gamma: f32,
    #[serde(default)]
    pub ink_rim_strength: f32,
    #[serde(default)]
    pub cel_bands: f32,
    #[serde(default)]
    pub auto_frame: bool,
    #[serde(default = "d_target_fill")]
    pub target_fill: f32,
    #[serde(default)]
    pub trim_empty_frames: bool,
    #[serde(default)]
    pub skip_mp4: bool,
    #[serde(default)]
    pub export_flowmap: bool,
    #[serde(default)]
    pub export_normal_map: bool,
}

impl Default for PostConfig {
    fn default() -> Self {
        Self {
            bloom_strength: d_bloom_strength(),
            bloom_threshold: d_bloom_threshold(),
            bloom_radius: d_bloom_radius(),
            exposure: d_exposure(),
            tonemap: TonemapMode::Aces,
            border_margin: d_border_margin(),
            alpha_bleed_px: d_alpha_bleed(),
            alpha_gamma: 1.0,
            ink_rim_strength: 0.0,
            cel_bands: 0.0,
            auto_frame: false,
            target_fill: d_target_fill(),
            trim_empty_frames: false,
            skip_mp4: false,
            export_flowmap: false,
            export_normal_map: false,
        }
    }
}

impl PostConfig {
    pub fn effective_ink_rim(&self, style: StyleMode) -> f32 {
        if self.ink_rim_strength > 0.001 {
            self.ink_rim_strength
        } else {
            match style {
                StyleMode::Realistic => 0.0,
                StyleMode::StylizedAnime => 0.62,
                StyleMode::PainterlyInk => 0.78,
            }
        }
    }

    pub fn effective_cel_bands(&self, style: StyleMode) -> f32 {
        if self.cel_bands > 0.5 {
            self.cel_bands
        } else {
            match style {
                StyleMode::Realistic => 0.0,
                StyleMode::StylizedAnime => 4.5,
                StyleMode::PainterlyInk => 3.5,
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobloxEmitterConfig {
    #[serde(default = "d_light_emission")]
    pub light_emission: f32,
    #[serde(default = "d_light_influence")]
    pub light_influence: f32,
    #[serde(default = "d_brightness")]
    pub brightness: f32,
    #[serde(default = "d_lifetime")]
    pub lifetime: [f32; 2],
    #[serde(default = "d_size_curve")]
    pub size_curve: Vec<[f32; 2]>,
    #[serde(default)]
    pub transparency_curve: Vec<(f32, f32)>,
    #[serde(default)]
    pub squash_curve: Vec<(f32, f32)>,
    #[serde(default)]
    pub color_curve: Vec<(f32, [f32; 3])>,
    #[serde(default)]
    pub z_offset: f32,
    #[serde(default)]
    pub flipbook_start_random: bool,
    #[serde(default)]
    pub rotation: [f32; 2],
    #[serde(default)]
    pub rot_speed: [f32; 2],
    #[serde(default)]
    pub acceleration: [f32; 3],
    #[serde(default = "d_emission_dir")]
    pub emission_direction: String,
    #[serde(default = "d_emitter_shape")]
    pub shape: String,
    #[serde(default = "d_true")]
    pub ability_core_flash: bool,
    #[serde(default = "d_true")]
    pub ability_point_light: bool,
    #[serde(default = "d_drag")]
    pub drag: f32,
    #[serde(default = "d_spread")]
    pub spread_angle: [f32; 2],
    #[serde(default = "d_speed")]
    pub speed: [f32; 2],
    #[serde(default)]
    pub locked_to_part: bool,
    #[serde(default)]
    pub orientation: Option<String>,
}

impl Default for RobloxEmitterConfig {
    fn default() -> Self {
        Self {
            light_emission: d_light_emission(),
            light_influence: d_light_influence(),
            brightness: d_brightness(),
            lifetime: d_lifetime(),
            size_curve: d_size_curve(),
            transparency_curve: Vec::new(),
            squash_curve: Vec::new(),
            color_curve: Vec::new(),
            z_offset: 0.0,
            flipbook_start_random: false,
            rotation: [0.0, 0.0],
            rot_speed: [0.0, 0.0],
            acceleration: [0.0, 0.0, 0.0],
            emission_direction: d_emission_dir(),
            shape: d_emitter_shape(),
            ability_core_flash: true,
            ability_point_light: true,
            drag: d_drag(),
            spread_angle: d_spread(),
            speed: d_speed(),
            locked_to_part: false,
            orientation: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Recipe {
    pub name: String,
    #[serde(default)]
    pub seed: u32,
    #[serde(default)]
    pub output_kind: OutputKind,
    #[serde(default)]
    pub grid: GridSpec,
    #[serde(default = "d_atlas_size")]
    pub atlas_size: u32,
    #[serde(default)]
    pub allow_oversize: bool,
    #[serde(default = "d_fps")]
    pub fps: f32,
    #[serde(default)]
    pub playback: PlaybackMode,
    #[serde(default)]
    pub blend: BlendMode,
    #[serde(default)]
    pub style: StyleMode,
    #[serde(default)]
    pub color_mode: ColorMode,
    #[serde(default = "default_palette")]
    pub palette: Vec<ColorStop>,
    pub engine: EngineConfig,
    #[serde(default)]
    pub post: PostConfig,
    #[serde(default)]
    pub roblox: RobloxEmitterConfig,
}

impl Recipe {
    /// Effective `(cols, rows)` accounting for single-frame `OutputKind`s (`BeamStrip`, `TrailStrip`, `Decal`).
    pub fn effective_dims(&self) -> (u32, u32) {
        if self.output_kind.is_single_frame() {
            (1, 1)
        } else {
            self.grid.dims()
        }
    }

    pub fn effective_frame_count(&self) -> u32 {
        let (c, r) = self.effective_dims();
        c * r
    }

    /// Returns `(atlas_w, atlas_h, tile_w, tile_h)` for this recipe.
    pub fn atlas_dimensions(&self) -> (u32, u32, u32, u32) {
        self.grid.atlas_dimensions(self.atlas_size, self.output_kind)
    }

    pub fn cell_size(&self) -> Result<u32> {
        let (cols, rows) = self.effective_dims();
        let max_dim = cols.max(rows);
        if self.atlas_size == 0 || !self.atlas_size.is_power_of_two() {
            return Err(anyhow!(
                "atlas_size must be a power of two (got {})",
                self.atlas_size
            ));
        }
        if !self.allow_oversize && self.atlas_size > 1024 {
            return Err(anyhow!(
                "Roblox ParticleEmitter flipbooks cap at atlas_size 1024 (got {}). Set allow_oversize: true to bypass.",
                self.atlas_size
            ));
        }
        if self.atlas_size > 2048 {
            return Err(anyhow!("Maximum supported atlas_size is 2048"));
        }
        if self.atlas_size % max_dim != 0 {
            return Err(anyhow!(
                "atlas_size ({}) must be evenly divisible by max grid dim ({max_dim})",
                self.atlas_size
            ));
        }
        Ok(self.atlas_size / max_dim)
    }

    pub fn validate(&self) -> Result<()> {
        let _ = self.cell_size()?;
        let (c, r) = self.effective_dims();
        if c == 0 || r == 0 || c * r > 64 {
            if !self.allow_oversize {
                return Err(anyhow!(
                    "Roblox flipbooks support up to 64 frames (got {}x{} = {})",
                    c,
                    r,
                    c * r
                ));
            }
        }
        if self.fps <= 0.0 || self.fps > 120.0 {
            return Err(anyhow!("fps must be in (0, 120], got {}", self.fps));
        }
        self.validate_engine(&self.engine, 0)?;
        Ok(())
    }

    fn validate_engine(&self, eng: &EngineConfig, depth: usize) -> Result<()> {
        if depth > 2 {
            return Err(anyhow!("Nested layered engines cannot exceed depth 2"));
        }
        match eng {
            EngineConfig::Fluid2d(f) => {
                if f.sim_size < 64 || f.sim_size > 512 {
                    return Err(anyhow!(
                        "Fluid2d sim_size must be between 64 and 512 (got {})",
                        f.sim_size
                    ));
                }
            }
            EngineConfig::Sim3d(s) => {
                if s.sim_size < 32 || s.sim_size > 80 {
                    return Err(anyhow!(
                        "Sim3d sim_size must be between 32 and 80 (got {})",
                        s.sim_size
                    ));
                }
            }
            EngineConfig::CustomWgsl(c) => {
                if c.source.is_none() && c.file.is_none() {
                    return Err(anyhow!(
                        "custom_wgsl engine requires either 'source' or 'file'"
                    ));
                }
            }
            EngineConfig::Layered(l) => {
                if l.layers.is_empty() {
                    return Err(anyhow!("layered engine requires at least one layer"));
                }
                if l.layers.len() > 6 {
                    return Err(anyhow!("layered engine supports up to 6 layers"));
                }
                for item in &l.layers {
                    self.validate_engine(&item.engine, depth + 1)?;
                }
            }
            EngineConfig::CoupledVfx(c) => {
                if c.sim_size < 64 || c.sim_size > 384 {
                    return Err(anyhow!(
                        "CoupledVfx sim_size must be between 64 and 384 (got {})",
                        c.sim_size
                    ));
                }
                if c.particle_count > 192 {
                    return Err(anyhow!(
                        "CoupledVfx particle_count must be <= 192 (got {})",
                        c.particle_count
                    ));
                }
                if c.gestures.len() > 64 {
                    return Err(anyhow!(
                        "CoupledVfx gestures timeline supports up to 64 keyframes (got {})",
                        c.gestures.len()
                    ));
                }
            }
            EngineConfig::Volumetric3d(_) | EngineConfig::FieldVfx(_) => {}
        }
        Ok(())
    }

    pub fn with_engine_and_palette(
        &self,
        engine: EngineConfig,
        palette_override: Option<&Vec<ColorStop>>,
    ) -> Recipe {
        let mut r = self.clone();
        r.engine = engine;
        if let Some(pal) = palette_override {
            r.palette = pal.clone();
        }
        r
    }

    pub fn apply_color_overrides(
        &mut self,
        color1: Option<&str>,
        color2: Option<&str>,
    ) -> Result<()> {
        match (color1, color2) {
            (Some(c1), Some(c2)) => {
                let a = parse_hex_color(c1)?;
                let b = parse_hex_color(c2)?;
                let dark = [a[0] * 0.14, a[1] * 0.14, a[2] * 0.14];
                let hot = [
                    (b[0] * 0.55 + 0.45).min(1.0),
                    (b[1] * 0.55 + 0.45).min(1.0),
                    (b[2] * 0.55 + 0.45).min(1.0),
                ];
                self.palette = vec![
                    ColorStop {
                        pos: 0.0,
                        color: dark,
                    },
                    ColorStop {
                        pos: 0.35,
                        color: a,
                    },
                    ColorStop {
                        pos: 0.72,
                        color: b,
                    },
                    ColorStop {
                        pos: 1.0,
                        color: hot,
                    },
                ];
                match &mut self.engine {
                    EngineConfig::Volumetric3d(v) => v.use_blackbody = false,
                    EngineConfig::Fluid2d(f) => f.use_blackbody = false,
                    EngineConfig::Sim3d(s) => s.use_blackbody = false,
                    _ => {}
                }
            }
            (Some(c1), None) => {
                let a = parse_hex_color(c1)?;
                let dark = [a[0] * 0.12, a[1] * 0.12, a[2] * 0.12];
                let mid = [a[0], a[1], a[2]];
                let bright = [
                    (a[0] * 0.5 + 0.5).min(1.0),
                    (a[1] * 0.5 + 0.5).min(1.0),
                    (a[2] * 0.5 + 0.5).min(1.0),
                ];
                self.palette = vec![
                    ColorStop {
                        pos: 0.0,
                        color: dark,
                    },
                    ColorStop {
                        pos: 0.42,
                        color: mid,
                    },
                    ColorStop {
                        pos: 0.80,
                        color: bright,
                    },
                    ColorStop {
                        pos: 1.0,
                        color: [1.0, 0.98, 0.96],
                    },
                ];
                match &mut self.engine {
                    EngineConfig::Volumetric3d(v) => v.use_blackbody = false,
                    EngineConfig::Fluid2d(f) => f.use_blackbody = false,
                    EngineConfig::Sim3d(s) => s.use_blackbody = false,
                    _ => {}
                }
            }
            (None, Some(c2)) => {
                let b = parse_hex_color(c2)?;
                if let Some(last) = self.palette.last_mut() {
                    last.color = b;
                }
            }
            (None, None) => {}
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PresetSummary {
    pub name: &'static str,
    pub engine: &'static str,
    pub default_grid: &'static str,
    pub playback: &'static str,
    pub description: &'static str,
}

pub fn list_presets() -> Vec<PresetSummary> {
    vec![
        PresetSummary {
            name: "coupled_sakuga_slash",
            engine: "coupled_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Interwoven glacial-cyan fluid slash + obsidian ink wake + negative-space cavities + coupled frost beads",
        },
        PresetSummary {
            name: "coupled_crimson_slash",
            engine: "coupled_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Interwoven demon-blade crimson/gold fluid slash + dark soot ink curls + glowing flying embers",
        },
        PresetSummary {
            name: "coupled_twin_helix",
            engine: "coupled_vfx",
            default_grid: "8x8",
            playback: "oneshot",
            description: "Dual opposing braided molten-gold & royal-violet colliding Navier-Stokes spirals + coupled sparks",
        },
        PresetSummary {
            name: "coupled_sakuga_impact",
            engine: "coupled_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Kinetic anime impact burst with curled ink/plasma tendrils, carved negative space & flying droplets",
        },
        PresetSummary {
            name: "coupled_calligraphic_flame",
            engine: "coupled_vfx",
            default_grid: "8x8",
            playback: "oneshot",
            description: "Painterly sumi-e & golden-amber rising flame plume with interwoven soot & rising embers",
        },
        PresetSummary {
            name: "coupled_plasma_tempest",
            engine: "coupled_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Ionized vapor fluid wrapped around electric plasma discharge & velocity-stretched spark beads",
        },
        PresetSummary {
            name: "sim3d_fire_explosion",
            engine: "sim3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "TRUE 64^3 3D Navier-Stokes fireball explosion with combustion expansion & inside-out fire scattering",
        },
        PresetSummary {
            name: "sim3d_blue_inferno",
            engine: "sim3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "TRUE 64^3 3D Navier-Stokes azure soulfire explosion cooling into indigo smoke",
        },
        PresetSummary {
            name: "sim3d_dragon_flame",
            engine: "sim3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "TRUE 64^3 3D Navier-Stokes rising flame plume with rolling mushroom billows",
        },
        PresetSummary {
            name: "anime_slash_cel",
            engine: "field_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Stylized anime cel-banded crescent slash with dark contrast rim & detached spark beads (pops in daylight!)",
        },
        PresetSummary {
            name: "anime_slash_combo",
            engine: "layered",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Multi-layer VFX combining stylized anime blade slash + 2D Navier-Stokes swirling fluid wake",
        },
        PresetSummary {
            name: "boss_impact_nova",
            engine: "layered",
            default_grid: "8x8",
            playback: "oneshot",
            description: "Multi-layer boss impact combining 64^3 3D fire sim + expanding stylized shockwave ring",
        },
        PresetSummary {
            name: "fire_burst",
            engine: "volumetric3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "3D volumetric burning gas explosion cooling smoothly into dark rolling smoke",
        },
        PresetSummary {
            name: "blue_fire_smoke",
            engine: "volumetric3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "Soulfire/azure combustion plume with luminous cyan core fading into indigo smoke",
        },
        PresetSummary {
            name: "pyroclastic_explosion",
            engine: "volumetric3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "High-expansion Worley pyroclastic fireball with crisp billowing self-shadowing",
        },
        PresetSummary {
            name: "rolling_smoke",
            engine: "volumetric3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "Soft shaded volumetric dust/smoke puff with directional sunlight scattering",
        },
        PresetSummary {
            name: "magic_orb",
            engine: "volumetric3d",
            default_grid: "8x8",
            playback: "loop",
            description: "Seamless looping arcane energy plasma sphere with swirling internal currents",
        },
        PresetSummary {
            name: "void_plume",
            engine: "volumetric3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "Shadow/void volumetric eruption with magenta core and dense obsidian smoke",
        },
        PresetSummary {
            name: "fluid_ink_burst",
            engine: "fluid2d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "True 2D Navier-Stokes fluid ink/gold splash with curling vortices and auto-framing",
        },
        PresetSummary {
            name: "fluid_fire_swirl",
            engine: "fluid2d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "2D Navier-Stokes swirling fire-and-ink vortex with auto-framing & empty-frame trimming",
        },
        PresetSummary {
            name: "anime_slash",
            engine: "field_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Sweeping tapered crescent sword slash with curl-warped wispy edges and motion blur",
        },
        PresetSummary {
            name: "ice_slash",
            engine: "field_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Frost blade arc splitting into smooth glacial mist ribbons and flying ice beads",
        },
        PresetSummary {
            name: "void_slash",
            engine: "field_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Dark-matter violet crescent slash with soft plasma erosion",
        },
        PresetSummary {
            name: "shockwave_impact",
            engine: "field_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Smooth expanding volumetric pressure ring with secondary echo and turbulence breakup",
        },
        PresetSummary {
            name: "energy_burst",
            engine: "field_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Anti-line organic plasma burst using domain-warped fields & soft spark droplets",
        },
        PresetSummary {
            name: "ink_splash",
            engine: "field_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Sumi-e painterly ink blossom with soft metaball droplets and ink contrast rim",
        },
        PresetSummary {
            name: "wispy_smoke",
            engine: "field_vfx",
            default_grid: "8x8",
            playback: "oneshot",
            description: "Silky curl-advected smoke wisp expanding and evaporating softly",
        },
        PresetSummary {
            name: "magic_portal",
            engine: "field_vfx",
            default_grid: "8x8",
            playback: "loop",
            description: "Seamless looping spiral energy vortex portal for ground/air rifts",
        },
        PresetSummary {
            name: "plasma_lightning",
            engine: "field_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Soft volumetric plasma arc using distance-glow falloff instead of jagged pixel lines",
        },
        PresetSummary {
            name: "ground_dust",
            engine: "field_vfx",
            default_grid: "8x8",
            playback: "oneshot",
            description: "Low-frequency billowing impact dust puff ideal for dashes, landings, and slam VFX",
        },
        // --- V4 Curated Presets: Tintable, Loops, PingPong, Strips, Decals, Unused Engine Variants & Roblox Staples ---
        PresetSummary {
            name: "tintable_smoke_puff",
            engine: "volumetric3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "[Tintable] Grayscale 3D rolling smoke puff with lifetime ColorSequence for multi-element reuse",
        },
        PresetSummary {
            name: "tintable_ember_burst",
            engine: "coupled_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "[Tintable] Grayscale interwoven sakuga burst + droplets driven by Roblox ColorSequence cooling curve",
        },
        PresetSummary {
            name: "campfire_loop",
            engine: "volumetric3d",
            default_grid: "8x8",
            playback: "loop",
            description: "Seamless looping volumetric campfire/torch flame plume with warm ember glow",
        },
        PresetSummary {
            name: "anime_aura_loop",
            engine: "field_vfx",
            default_grid: "8x8",
            playback: "loop",
            description: "Seamless looping stylized anime power-up ki aura with dark contrast rim & soft transparency fade",
        },
        PresetSummary {
            name: "energy_pulse_pingpong",
            engine: "field_vfx",
            default_grid: "4x4",
            playback: "pingpong",
            description: "Smooth PingPong arcane energy barrier pulse for charging shields, crystals & status buffs",
        },
        PresetSummary {
            name: "energy_beam_strip",
            engine: "field_vfx",
            default_grid: "1x1",
            playback: "loop",
            description: "[BeamStrip 1024x256] Horizontally seamless tiling plasma beam ribbon for Roblox Beam instances",
        },
        PresetSummary {
            name: "sword_trail_strip",
            engine: "field_vfx",
            default_grid: "1x1",
            playback: "loop",
            description: "[TrailStrip 1024x256] Horizontally seamless stylized anime weapon swing ribbon for Roblox Trail instances",
        },
        PresetSummary {
            name: "arcane_rune_decal",
            engine: "field_vfx",
            default_grid: "1x1",
            playback: "oneshot",
            description: "[Decal 1024x1024] Single-frame radial arcane shockwave/rune ring for Roblox Decal or ground SurfaceGui",
        },
        PresetSummary {
            name: "vortex_maelstrom",
            engine: "coupled_vfx",
            default_grid: "8x8",
            playback: "oneshot",
            description: "Interwoven swirling abyssal fluid maelstrom with spiral cavities and orbiting plasma beads",
        },
        PresetSummary {
            name: "sim3d_smoke_plume",
            engine: "sim3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "TRUE 64^3 3D Navier-Stokes rising dense smoke plume with directional self-shadowing",
        },
        PresetSummary {
            name: "sim3d_arcane_nova",
            engine: "sim3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "TRUE 64^3 3D Navier-Stokes violet-cyan arcane nova shockburst with glowing core scatter",
        },
        PresetSummary {
            name: "sim3d_void_eruption",
            engine: "sim3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "TRUE 64^3 3D Navier-Stokes shadow-void geyser eruption with magenta core and obsidian plumes",
        },
        PresetSummary {
            name: "sim3d_shock_puff",
            engine: "sim3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "TRUE 64^3 3D Navier-Stokes dusty impact shockwave puff for heavy landings and explosions",
        },
        PresetSummary {
            name: "frost_mist_vol",
            engine: "volumetric3d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "3D volumetric sub-zero frost mist bloom with icy cyan scatter and crisp billowing edges",
        },
        PresetSummary {
            name: "fluid_burst",
            engine: "fluid2d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "2D Navier-Stokes radial kinetic fluid burst with swirling curls and glowing amber center",
        },
        PresetSummary {
            name: "fluid_flame_jet",
            engine: "fluid2d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "2D Navier-Stokes high-velocity directional flamethrower/thruster jet plume",
        },
        PresetSummary {
            name: "fluid_ring_expand",
            engine: "fluid2d",
            default_grid: "8x8",
            playback: "oneshot",
            description: "2D Navier-Stokes expanding vortex pressure ring with turbulent trailing curls",
        },
        PresetSummary {
            name: "hit_spark_parry",
            engine: "coupled_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Crisp stylized anime melee parry & hit-spark flash with golden-white plasma core and dark contrast rim",
        },
        PresetSummary {
            name: "water_splash",
            engine: "coupled_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Dynamic hydro water splash burst with foamy white crests, cerulean fluid mass & flying droplets",
        },
        PresetSummary {
            name: "poison_miasma",
            engine: "volumetric3d",
            default_grid: "8x8",
            playback: "loop",
            description: "Seamless looping toxic emerald-violet poison gas miasma cloud for hazard zones & debuffs",
        },
        PresetSummary {
            name: "holy_heal_pillar",
            engine: "coupled_vfx",
            default_grid: "8x8",
            playback: "oneshot",
            description: "Luminous golden-emerald divine healing column with rising fluid ribbons and sparkles",
        },
        PresetSummary {
            name: "muzzle_flash",
            engine: "field_vfx",
            default_grid: "4x4",
            playback: "oneshot",
            description: "Ultra-fast high-punch FPS firearm muzzle flash burst with hot incandescent core & brief smoke",
        },
    ]
}

fn pal(stops: &[(f32, [f32; 3])]) -> Vec<ColorStop> {
    stops
        .iter()
        .map(|(p, c)| ColorStop { pos: *p, color: *c })
        .collect()
}

pub fn preset_recipe(name: &str) -> Result<Recipe> {
    let key = name.trim().to_ascii_lowercase().replace('-', "_");
    let recipe = match key.as_str() {
        "coupled_sakuga_slash" => Recipe {
            name: "coupled_sakuga_slash".into(),
            seed: 31,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.04, 0.08, 0.24]),
                (0.32, [0.10, 0.42, 0.96]),
                (0.68, [0.34, 0.90, 1.0]),
                (1.0, [1.0, 1.0, 1.0]),
            ]),
            engine: EngineConfig::CoupledVfx(CoupledVfxConfig {
                gesture: CoupledGesture::SlashBraided,
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 20,
                warmup_steps: 1,
                vorticity: 9.8,
                curl_strength: 2.0,
                buoyancy: 0.25,
                dissipation_mass: 0.985,
                dissipation_energy: 0.968,
                dissipation_vel: 0.992,
                cavity_strength: 0.58,
                cavity_scale: 4.5,
                cavity_softness: 0.24,
                flow_uv_strength: 0.36,
                particle_count: 128,
                particle_coupling: 0.92,
                particle_glow: 1.4,
                hue_shift_shadow: [0.04, 0.06, 0.18],
                impact_punch: 1.45,
                optical_density: 3.0,
                fade_out_start: 0.72,
                ..CoupledVfxConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.46,
                bloom_threshold: 0.62,
                bloom_radius: 6,
                exposure: 1.24,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.62,
                cel_bands: 4.5,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.42,
                light_influence: 0.08,
                brightness: 2.0,
                lifetime: [0.24, 0.40],
                size_curve: vec![[0.0, 2.8], [0.24, 4.0], [1.0, 4.6]],
                drag: 1.2,
                speed: [0.01, 0.01],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: Some("Enum.ParticleOrientation.VelocityPerpendicular".into()),
                emission_direction: "Front".into(),
                ..RobloxEmitterConfig::default()
            },
        },
        "coupled_crimson_slash" => Recipe {
            name: "coupled_crimson_slash".into(),
            seed: 66,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.10, 0.02, 0.06]),
                (0.32, [0.76, 0.08, 0.14]),
                (0.68, [1.0, 0.48, 0.08]),
                (1.0, [1.0, 0.96, 0.78]),
            ]),
            engine: EngineConfig::CoupledVfx(CoupledVfxConfig {
                gesture: CoupledGesture::SlashBraided,
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 20,
                warmup_steps: 1,
                vorticity: 10.5,
                curl_strength: 2.2,
                buoyancy: 0.35,
                dissipation_mass: 0.985,
                dissipation_energy: 0.966,
                dissipation_vel: 0.992,
                cavity_strength: 0.62,
                cavity_scale: 4.4,
                cavity_softness: 0.22,
                flow_uv_strength: 0.38,
                particle_count: 128,
                particle_coupling: 0.94,
                particle_glow: 1.5,
                hue_shift_shadow: [0.09, 0.02, 0.08],
                impact_punch: 1.55,
                optical_density: 3.1,
                fade_out_start: 0.72,
                ..CoupledVfxConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.50,
                bloom_threshold: 0.60,
                bloom_radius: 6,
                exposure: 1.24,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.66,
                cel_bands: 4.5,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.42,
                light_influence: 0.08,
                brightness: 2.1,
                lifetime: [0.24, 0.40],
                size_curve: vec![[0.0, 2.8], [0.24, 4.0], [1.0, 4.6]],
                drag: 1.2,
                speed: [0.01, 0.01],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: Some("Enum.ParticleOrientation.VelocityPerpendicular".into()),
                emission_direction: "Front".into(),
                ..RobloxEmitterConfig::default()
            },
        },
        "coupled_twin_helix" => Recipe {
            name: "coupled_twin_helix".into(),
            seed: 19,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.08, 0.03, 0.18]),
                (0.32, [0.44, 0.12, 0.88]),
                (0.66, [1.0, 0.58, 0.14]),
                (1.0, [1.0, 0.97, 0.84]),
            ]),
            engine: EngineConfig::CoupledVfx(CoupledVfxConfig {
                gesture: CoupledGesture::TwinHelixImpact,
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 20,
                warmup_steps: 1,
                vorticity: 10.2,
                curl_strength: 2.1,
                buoyancy: 0.30,
                dissipation_mass: 0.987,
                dissipation_energy: 0.972,
                dissipation_vel: 0.992,
                cavity_strength: 0.52,
                cavity_scale: 4.0,
                cavity_softness: 0.25,
                flow_uv_strength: 0.35,
                particle_count: 128,
                particle_coupling: 0.94,
                particle_glow: 1.4,
                hue_shift_shadow: [0.06, 0.03, 0.16],
                impact_punch: 1.4,
                optical_density: 3.0,
                fade_out_start: 0.72,
                ..CoupledVfxConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.50,
                bloom_threshold: 0.62,
                bloom_radius: 6,
                exposure: 1.26,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.45,
                light_influence: 0.1,
                brightness: 2.1,
                lifetime: [0.75, 1.2],
                size_curve: vec![[0.0, 1.2], [0.25, 3.0], [1.0, 4.2]],
                drag: 2.0,
                rot_speed: [-25.0, 25.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "coupled_sakuga_impact" => Recipe {
            name: "coupled_sakuga_impact".into(),
            seed: 83,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.05, 0.05, 0.16]),
                (0.30, [0.22, 0.28, 0.94]),
                (0.68, [1.0, 0.62, 0.18]),
                (1.0, [1.0, 0.99, 0.92]),
            ]),
            engine: EngineConfig::CoupledVfx(CoupledVfxConfig {
                gesture: CoupledGesture::SakugaBurst,
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 20,
                warmup_steps: 1,
                vorticity: 9.8,
                curl_strength: 2.4,
                buoyancy: 0.15,
                dissipation_mass: 0.986,
                dissipation_energy: 0.966,
                dissipation_vel: 0.992,
                cavity_strength: 0.64,
                cavity_scale: 4.3,
                cavity_softness: 0.22,
                flow_uv_strength: 0.36,
                particle_count: 144,
                particle_coupling: 0.90,
                particle_glow: 1.55,
                hue_shift_shadow: [0.05, 0.04, 0.14],
                impact_punch: 1.65,
                optical_density: 3.1,
                fade_out_start: 0.72,
                ..CoupledVfxConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.52,
                bloom_threshold: 0.60,
                bloom_radius: 6,
                exposure: 1.24,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.64,
                cel_bands: 4.5,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.45,
                light_influence: 0.08,
                brightness: 2.2,
                lifetime: [0.35, 0.58],
                size_curve: vec![[0.0, 1.5], [0.22, 3.6], [1.0, 4.6]],
                drag: 2.2,
                rotation: [0.0, 360.0],
                z_offset: 0.15,
                ..RobloxEmitterConfig::default()
            },
        },
        "coupled_calligraphic_flame" => Recipe {
            name: "coupled_calligraphic_flame".into(),
            seed: 53,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::PainterlyInk,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.04, 0.03, 0.06]),
                (0.32, [0.46, 0.14, 0.08]),
                (0.68, [1.0, 0.52, 0.10]),
                (1.0, [1.0, 0.96, 0.78]),
            ]),
            engine: EngineConfig::CoupledVfx(CoupledVfxConfig {
                gesture: CoupledGesture::CalligraphicFlame,
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 20,
                warmup_steps: 1,
                vorticity: 9.6,
                curl_strength: 2.3,
                buoyancy: 1.45,
                dissipation_mass: 0.986,
                dissipation_energy: 0.970,
                dissipation_vel: 0.992,
                cavity_strength: 0.60,
                cavity_scale: 4.1,
                cavity_softness: 0.22,
                flow_uv_strength: 0.34,
                particle_count: 128,
                particle_coupling: 0.92,
                particle_glow: 1.45,
                hue_shift_shadow: [0.05, 0.03, 0.07],
                impact_punch: 1.40,
                optical_density: 3.1,
                fade_out_start: 0.74,
                ..CoupledVfxConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.44,
                bloom_threshold: 0.64,
                bloom_radius: 6,
                exposure: 1.24,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.70,
                cel_bands: 4.0,
                auto_frame: true,
                target_fill: 0.78,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.35,
                light_influence: 0.12,
                brightness: 2.0,
                lifetime: [0.75, 1.2],
                size_curve: vec![[0.0, 1.0], [0.28, 2.6], [1.0, 3.8]],
                squash_curve: vec![(0.0, 0.15), (0.5, 0.05), (1.0, -0.05)],
                acceleration: [0.0, 3.5, 0.0],
                drag: 1.8,
                ..RobloxEmitterConfig::default()
            },
        },
        "coupled_plasma_tempest" => Recipe {
            name: "coupled_plasma_tempest".into(),
            seed: 95,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.05, 0.04, 0.22]),
                (0.32, [0.22, 0.34, 1.0]),
                (0.68, [0.44, 0.90, 1.0]),
                (1.0, [1.0, 1.0, 1.0]),
            ]),
            engine: EngineConfig::CoupledVfx(CoupledVfxConfig {
                gesture: CoupledGesture::LightningPlasmaWake,
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 20,
                warmup_steps: 1,
                vorticity: 10.6,
                curl_strength: 2.5,
                buoyancy: 0.25,
                dissipation_mass: 0.985,
                dissipation_energy: 0.968,
                dissipation_vel: 0.992,
                cavity_strength: 0.56,
                cavity_scale: 4.8,
                cavity_softness: 0.22,
                flow_uv_strength: 0.40,
                particle_count: 144,
                particle_coupling: 0.94,
                particle_glow: 1.6,
                hue_shift_shadow: [0.04, 0.03, 0.16],
                impact_punch: 1.65,
                optical_density: 3.0,
                fade_out_start: 0.72,
                ..CoupledVfxConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.58,
                bloom_threshold: 0.58,
                bloom_radius: 7,
                exposure: 1.24,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.58,
                cel_bands: 4.5,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.55,
                light_influence: 0.06,
                brightness: 2.3,
                lifetime: [0.28, 0.46],
                size_curve: vec![[0.0, 2.0], [0.25, 3.0], [1.0, 3.8]],
                drag: 1.4,
                rotation: [0.0, 360.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "sim3d_fire_explosion" => Recipe {
            name: "sim3d_fire_explosion".into(),
            seed: 42,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.05, 0.04, 0.05]),
                (0.30, [0.24, 0.17, 0.15]),
                (0.55, [0.92, 0.28, 0.04]),
                (0.80, [1.0, 0.68, 0.14]),
                (1.0, [1.0, 0.97, 0.85]),
            ]),
            engine: EngineConfig::Sim3d(Sim3dConfig {
                preset: Sim3dPreset::FireballExplosion,
                sim_size: 64,
                substeps_per_frame: 2,
                pressure_iters: 12,
                warmup_steps: 1,
                vorticity: 7.5,
                buoyancy: 1.5,
                curl_strength: 1.4,
                expansion_force: 1.25,
                dissipation_density: 0.986,
                dissipation_velocity: 0.991,
                dissipation_temp: 0.958,
                density_scale: 4.2,
                emission_strength: 3.4,
                fire_scatter: 1.5,
                ray_steps: 52,
                shadow_steps: 6,
                ssaa: 2,
                use_blackbody: true,
                fade_out_start: 0.72,
                light_dir: [0.55, 0.72, 0.42],
                ..Sim3dConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.52,
                bloom_threshold: 0.68,
                bloom_radius: 6,
                exposure: 1.32,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.35,
                light_influence: 0.15,
                brightness: 2.0,
                lifetime: [0.85, 1.3],
                size_curve: vec![[0.0, 1.0], [0.22, 3.0], [1.0, 4.4]],
                drag: 2.4,
                acceleration: [0.0, 4.5, 0.0],
                rotation: [0.0, 360.0],
                rot_speed: [-20.0, 20.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "sim3d_blue_inferno" => Recipe {
            name: "sim3d_blue_inferno".into(),
            seed: 108,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.04, 0.05, 0.12]),
                (0.28, [0.10, 0.20, 0.54]),
                (0.58, [0.14, 0.72, 1.0]),
                (0.84, [0.58, 0.94, 1.0]),
                (1.0, [0.96, 0.99, 1.0]),
            ]),
            engine: EngineConfig::Sim3d(Sim3dConfig {
                preset: Sim3dPreset::FireballExplosion,
                sim_size: 64,
                substeps_per_frame: 2,
                pressure_iters: 12,
                warmup_steps: 1,
                vorticity: 7.8,
                buoyancy: 1.65,
                curl_strength: 1.5,
                expansion_force: 1.2,
                dissipation_density: 0.986,
                dissipation_velocity: 0.991,
                dissipation_temp: 0.960,
                density_scale: 4.1,
                emission_strength: 3.2,
                fire_scatter: 1.4,
                ray_steps: 52,
                shadow_steps: 6,
                ssaa: 2,
                use_blackbody: false,
                fade_out_start: 0.72,
                light_dir: [0.45, 0.78, 0.43],
                ..Sim3dConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.58,
                bloom_threshold: 0.62,
                bloom_radius: 7,
                exposure: 1.32,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.55,
                light_influence: 0.1,
                brightness: 2.1,
                lifetime: [0.8, 1.25],
                size_curve: vec![[0.0, 0.9], [0.24, 2.8], [1.0, 4.2]],
                drag: 2.2,
                acceleration: [0.0, 4.5, 0.0],
                rotation: [0.0, 360.0],
                rot_speed: [-20.0, 20.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "sim3d_dragon_flame" => Recipe {
            name: "sim3d_dragon_flame".into(),
            seed: 51,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.05, 0.04, 0.05]),
                (0.32, [0.28, 0.12, 0.08]),
                (0.60, [1.0, 0.36, 0.04]),
                (0.84, [1.0, 0.78, 0.22]),
                (1.0, [1.0, 0.98, 0.88]),
            ]),
            engine: EngineConfig::Sim3d(Sim3dConfig {
                preset: Sim3dPreset::RisingFlame,
                sim_size: 64,
                substeps_per_frame: 2,
                pressure_iters: 12,
                warmup_steps: 2,
                vorticity: 8.0,
                buoyancy: 2.1,
                curl_strength: 1.5,
                expansion_force: 0.65,
                dissipation_density: 0.986,
                dissipation_velocity: 0.992,
                dissipation_temp: 0.962,
                density_scale: 4.0,
                emission_strength: 3.3,
                fire_scatter: 1.45,
                ray_steps: 52,
                shadow_steps: 6,
                ssaa: 2,
                use_blackbody: true,
                fade_out_start: 0.74,
                light_dir: [0.55, 0.72, 0.42],
                ..Sim3dConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.50,
                bloom_threshold: 0.68,
                bloom_radius: 6,
                exposure: 1.32,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.78,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.45,
                light_influence: 0.12,
                brightness: 2.1,
                lifetime: [0.7, 1.15],
                size_curve: vec![[0.0, 1.0], [0.25, 2.5], [1.0, 3.6]],
                drag: 1.8,
                acceleration: [0.0, 5.0, 0.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "anime_slash_cel" => Recipe {
            name: "anime_slash_cel".into(),
            seed: 29,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.06, 0.14, 0.40]),
                (0.36, [0.16, 0.64, 1.0]),
                (0.76, [0.64, 0.94, 1.0]),
                (1.0, [1.0, 1.0, 1.0]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::SlashArc,
                warp_strength: 0.24,
                warp_scale: 3.4,
                turbulence: 0.52,
                erosion_softness: 0.24,
                core_hotness: 1.6,
                thickness: 0.20,
                arc_span_deg: 225.0,
                swirl: 2.0,
                lobe_count: 6.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.12,
                decay: 0.72,
            }),
            post: PostConfig {
                bloom_strength: 0.40,
                bloom_threshold: 0.66,
                bloom_radius: 5,
                exposure: 1.24,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.68,
                cel_bands: 4.5,
                auto_frame: false,
                trim_empty_frames: false,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.35,
                light_influence: 0.1,
                brightness: 1.8,
                lifetime: [0.22, 0.36],
                size_curve: vec![[0.0, 2.8], [0.25, 3.8], [1.0, 4.4]],
                drag: 1.0,
                speed: [0.01, 0.01],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: Some("Enum.ParticleOrientation.VelocityPerpendicular".into()),
                emission_direction: "Front".into(),
                ..RobloxEmitterConfig::default()
            },
        },
        "anime_slash_combo" => Recipe {
            name: "anime_slash_combo".into(),
            seed: 47,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.05, 0.06, 0.16]),
                (0.36, [0.16, 0.56, 1.0]),
                (0.76, [0.58, 0.92, 1.0]),
                (1.0, [1.0, 0.99, 0.96]),
            ]),
            engine: EngineConfig::Layered(LayeredConfig {
                layers: vec![
                    LayerItem {
                        engine: Box::new(EngineConfig::Fluid2d(Fluid2dConfig {
                            sim_size: 192,
                            substeps_per_frame: 5,
                            pressure_iters: 18,
                            warmup_steps: 1,
                            vorticity: 9.0,
                            buoyancy: 0.35,
                            curl_strength: 1.8,
                            curl_scale: 3.6,
                            optical_density: 2.3,
                            emission_strength: 1.8,
                            emitter_preset: FluidEmitterPreset::SlashWake,
                            fade_out_start: 0.68,
                            ..Fluid2dConfig::default()
                        })),
                        blend: LayerBlend::AlphaOver,
                        opacity: 0.72,
                        time_offset: 0.0,
                        time_scale: 1.0,
                        scale: 1.0,
                        rotation_deg: 0.0,
                        palette: Some(pal(&[
                            (0.0, [0.04, 0.05, 0.14]),
                            (0.45, [0.08, 0.24, 0.62]),
                            (0.85, [0.22, 0.74, 1.0]),
                            (1.0, [0.85, 0.96, 1.0]),
                        ])),
                    },
                    LayerItem {
                        engine: Box::new(EngineConfig::FieldVfx(FieldVfxConfig {
                            archetype: FieldArchetype::SlashArc,
                            warp_strength: 0.22,
                            warp_scale: 3.5,
                            turbulence: 0.50,
                            erosion_softness: 0.24,
                            core_hotness: 1.65,
                            thickness: 0.19,
                            arc_span_deg: 220.0,
                            swirl: 2.0,
                            lobe_count: 5.0,
                            ssaa: 2,
                            motion_blur_samples: 3,
                            attack: 0.12,
                            decay: 0.72,
                        })),
                        blend: LayerBlend::Add,
                        opacity: 1.05,
                        time_offset: 0.0,
                        time_scale: 1.0,
                        scale: 1.0,
                        rotation_deg: 0.0,
                        palette: None,
                    },
                ],
            }),
            post: PostConfig {
                bloom_strength: 0.48,
                bloom_threshold: 0.62,
                bloom_radius: 6,
                exposure: 1.24,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.60,
                cel_bands: 4.5,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.45,
                light_influence: 0.1,
                brightness: 2.0,
                lifetime: [0.25, 0.42],
                size_curve: vec![[0.0, 2.8], [0.25, 3.8], [1.0, 4.5]],
                drag: 1.0,
                speed: [0.01, 0.01],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: Some("Enum.ParticleOrientation.VelocityPerpendicular".into()),
                emission_direction: "Front".into(),
                ..RobloxEmitterConfig::default()
            },
        },
        "boss_impact_nova" => Recipe {
            name: "boss_impact_nova".into(),
            seed: 77,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.05, 0.04, 0.06]),
                (0.30, [0.30, 0.12, 0.06]),
                (0.58, [0.98, 0.34, 0.04]),
                (0.84, [1.0, 0.78, 0.22]),
                (1.0, [1.0, 0.98, 0.88]),
            ]),
            engine: EngineConfig::Layered(LayeredConfig {
                layers: vec![
                    LayerItem {
                        engine: Box::new(EngineConfig::Sim3d(Sim3dConfig {
                            preset: Sim3dPreset::FireballExplosion,
                            sim_size: 56,
                            substeps_per_frame: 2,
                            pressure_iters: 10,
                            warmup_steps: 1,
                            vorticity: 7.2,
                            buoyancy: 1.2,
                            curl_strength: 1.4,
                            expansion_force: 1.25,
                            density_scale: 4.0,
                            emission_strength: 3.2,
                            fire_scatter: 1.45,
                            ray_steps: 44,
                            shadow_steps: 5,
                            ssaa: 1,
                            use_blackbody: true,
                            fade_out_start: 0.72,
                            ..Sim3dConfig::default()
                        })),
                        blend: LayerBlend::AlphaOver,
                        opacity: 1.0,
                        time_offset: 0.0,
                        time_scale: 1.0,
                        scale: 0.92,
                        rotation_deg: 0.0,
                        palette: None,
                    },
                    LayerItem {
                        engine: Box::new(EngineConfig::FieldVfx(FieldVfxConfig {
                            archetype: FieldArchetype::ShockwaveRing,
                            warp_strength: 0.22,
                            warp_scale: 3.2,
                            turbulence: 0.45,
                            erosion_softness: 0.30,
                            core_hotness: 1.5,
                            thickness: 0.14,
                            ssaa: 2,
                            motion_blur_samples: 2,
                            attack: 0.08,
                            decay: 0.65,
                            ..FieldVfxConfig::default()
                        })),
                        blend: LayerBlend::Add,
                        opacity: 0.85,
                        time_offset: 0.0,
                        time_scale: 1.2,
                        scale: 1.0,
                        rotation_deg: 0.0,
                        palette: Some(pal(&[
                            (0.0, [0.45, 0.14, 0.04]),
                            (0.45, [1.0, 0.50, 0.10]),
                            (0.82, [1.0, 0.86, 0.38]),
                            (1.0, [1.0, 0.99, 0.92]),
                        ])),
                    },
                ],
            }),
            post: PostConfig {
                bloom_strength: 0.56,
                bloom_threshold: 0.65,
                bloom_radius: 6,
                exposure: 1.28,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.82,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.42,
                light_influence: 0.12,
                brightness: 2.2,
                lifetime: [0.85, 1.35],
                size_curve: vec![[0.0, 1.4], [0.2, 3.8], [1.0, 5.2]],
                drag: 2.8,
                ..RobloxEmitterConfig::default()
            },
        },
        "fire_burst" | "fire_to_smoke" => Recipe {
            name: "fire_burst".into(),
            seed: 42,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.06, 0.05, 0.06]),
                (0.28, [0.22, 0.14, 0.12]),
                (0.50, [0.85, 0.22, 0.04]),
                (0.75, [1.0, 0.58, 0.10]),
                (1.0, [1.0, 0.96, 0.80]),
            ]),
            engine: EngineConfig::Volumetric3d(Volumetric3dConfig {
                archetype: VolumetricArchetype::FireToSmoke,
                ray_steps: 56,
                shadow_steps: 6,
                density_scale: 3.1,
                emission_strength: 3.2,
                heat_decay: 1.45,
                expansion: 0.95,
                rise_speed: 0.48,
                turbulence_amp: 0.62,
                turbulence_freq: 2.5,
                warp_strength: 0.42,
                erosion_softness: 0.30,
                light_dir: [0.55, 0.72, 0.42],
                ssaa: 2,
                use_blackbody: true,
            }),
            post: PostConfig {
                bloom_strength: 0.55,
                bloom_threshold: 0.68,
                bloom_radius: 6,
                exposure: 1.25,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.35,
                light_influence: 0.15,
                brightness: 1.9,
                lifetime: [0.75, 1.15],
                size_curve: vec![[0.0, 0.9], [0.2, 2.4], [1.0, 3.6]],
                drag: 2.5,
                spread_angle: [15.0, 15.0],
                speed: [1.0, 3.5],
                ..RobloxEmitterConfig::default()
            },
        },
        "blue_fire_smoke" => Recipe {
            name: "blue_fire_smoke".into(),
            seed: 108,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.04, 0.06, 0.13]),
                (0.30, [0.09, 0.22, 0.58]),
                (0.60, [0.12, 0.68, 1.0]),
                (0.84, [0.52, 0.92, 1.0]),
                (1.0, [0.95, 0.99, 1.0]),
            ]),
            engine: EngineConfig::Volumetric3d(Volumetric3dConfig {
                archetype: VolumetricArchetype::FireToSmoke,
                ray_steps: 56,
                shadow_steps: 6,
                density_scale: 3.0,
                emission_strength: 3.0,
                heat_decay: 1.35,
                expansion: 0.92,
                rise_speed: 0.52,
                turbulence_amp: 0.60,
                turbulence_freq: 2.6,
                warp_strength: 0.44,
                erosion_softness: 0.30,
                light_dir: [0.45, 0.78, 0.43],
                ssaa: 2,
                use_blackbody: false,
            }),
            post: PostConfig {
                bloom_strength: 0.62,
                bloom_threshold: 0.62,
                bloom_radius: 7,
                exposure: 1.25,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.55,
                light_influence: 0.1,
                brightness: 2.1,
                lifetime: [0.7, 1.1],
                size_curve: vec![[0.0, 0.8], [0.22, 2.2], [1.0, 3.4]],
                drag: 2.2,
                ..RobloxEmitterConfig::default()
            },
        },
        "pyroclastic_explosion" => Recipe {
            name: "pyroclastic_explosion".into(),
            seed: 77,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.07, 0.05, 0.05]),
                (0.28, [0.35, 0.11, 0.05]),
                (0.58, [0.98, 0.36, 0.05]),
                (0.82, [1.0, 0.74, 0.18]),
                (1.0, [1.0, 0.98, 0.86]),
            ]),
            engine: EngineConfig::Volumetric3d(Volumetric3dConfig {
                archetype: VolumetricArchetype::PyroclasticExplosion,
                ray_steps: 64,
                shadow_steps: 7,
                density_scale: 3.6,
                emission_strength: 3.6,
                heat_decay: 1.65,
                expansion: 1.05,
                rise_speed: 0.25,
                turbulence_amp: 0.68,
                turbulence_freq: 2.8,
                warp_strength: 0.40,
                erosion_softness: 0.26,
                light_dir: [0.58, 0.66, 0.48],
                ssaa: 2,
                use_blackbody: true,
            }),
            post: PostConfig {
                bloom_strength: 0.58,
                bloom_threshold: 0.65,
                bloom_radius: 6,
                exposure: 1.25,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.4,
                light_influence: 0.15,
                brightness: 2.2,
                lifetime: [0.8, 1.3],
                size_curve: vec![[0.0, 1.2], [0.25, 3.2], [1.0, 4.6]],
                drag: 3.0,
                ..RobloxEmitterConfig::default()
            },
        },
        "rolling_smoke" => Recipe {
            name: "rolling_smoke".into(),
            seed: 21,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 24.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Alpha,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.16, 0.17, 0.21]),
                (0.45, [0.46, 0.48, 0.52]),
                (0.82, [0.76, 0.78, 0.80]),
                (1.0, [0.92, 0.93, 0.95]),
            ]),
            engine: EngineConfig::Volumetric3d(Volumetric3dConfig {
                archetype: VolumetricArchetype::RollingSmoke,
                ray_steps: 56,
                shadow_steps: 6,
                density_scale: 2.8,
                emission_strength: 0.15,
                heat_decay: 1.2,
                expansion: 0.88,
                rise_speed: 0.36,
                turbulence_amp: 0.58,
                turbulence_freq: 2.3,
                warp_strength: 0.45,
                erosion_softness: 0.34,
                light_dir: [0.55, 0.72, 0.42],
                ssaa: 2,
                use_blackbody: false,
            }),
            post: PostConfig {
                bloom_strength: 0.08,
                bloom_threshold: 0.95,
                bloom_radius: 4,
                exposure: 1.15,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.0,
                light_influence: 0.75,
                brightness: 1.0,
                lifetime: [1.0, 1.8],
                size_curve: vec![[0.0, 1.0], [0.4, 2.6], [1.0, 3.8]],
                drag: 2.0,
                rotation: [0.0, 360.0],
                rot_speed: [-25.0, 25.0],
                acceleration: [0.0, 3.0, 0.0],
                flipbook_start_random: true,
                ability_core_flash: false,
                ability_point_light: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "magic_orb" => Recipe {
            name: "magic_orb".into(),
            seed: 55,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::Loop,
            blend: BlendMode::Additive,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.08, 0.04, 0.24]),
                (0.35, [0.28, 0.18, 0.92]),
                (0.72, [0.24, 0.82, 1.0]),
                (1.0, [0.95, 0.99, 1.0]),
            ]),
            engine: EngineConfig::Volumetric3d(Volumetric3dConfig {
                archetype: VolumetricArchetype::MagicOrb,
                ray_steps: 52,
                shadow_steps: 4,
                density_scale: 2.6,
                emission_strength: 2.8,
                heat_decay: 1.0,
                expansion: 0.1,
                rise_speed: 0.0,
                turbulence_amp: 0.55,
                turbulence_freq: 2.7,
                warp_strength: 0.48,
                erosion_softness: 0.35,
                light_dir: [0.4, 0.7, 0.6],
                ssaa: 2,
                use_blackbody: false,
            }),
            post: PostConfig {
                bloom_strength: 0.72,
                bloom_threshold: 0.52,
                bloom_radius: 7,
                exposure: 1.25,
                border_margin: 0.08,
                alpha_bleed_px: 12,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 1.0,
                light_influence: 0.0,
                brightness: 2.0,
                lifetime: [1.0, 1.0],
                size_curve: vec![[0.0, 2.0], [1.0, 2.0]],
                transparency_curve: vec![(0.0, 1.0), (0.15, 0.0), (0.85, 0.0), (1.0, 1.0)],
                drag: 0.0,
                speed: [0.0, 0.0],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                flipbook_start_random: true,
                ability_core_flash: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "void_plume" => Recipe {
            name: "void_plume".into(),
            seed: 99,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.04, 0.02, 0.07]),
                (0.32, [0.22, 0.05, 0.38]),
                (0.66, [0.76, 0.16, 0.96]),
                (0.88, [0.98, 0.52, 1.0]),
                (1.0, [1.0, 0.92, 1.0]),
            ]),
            engine: EngineConfig::Volumetric3d(Volumetric3dConfig {
                archetype: VolumetricArchetype::VoidPlume,
                ray_steps: 56,
                shadow_steps: 6,
                density_scale: 3.1,
                emission_strength: 2.9,
                heat_decay: 1.35,
                expansion: 0.90,
                rise_speed: 0.45,
                turbulence_amp: 0.65,
                turbulence_freq: 2.6,
                warp_strength: 0.52,
                erosion_softness: 0.28,
                light_dir: [0.45, 0.72, 0.52],
                ssaa: 2,
                use_blackbody: false,
            }),
            post: PostConfig {
                bloom_strength: 0.58,
                bloom_threshold: 0.62,
                bloom_radius: 7,
                exposure: 1.25,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.45,
                light_influence: 0.1,
                brightness: 2.0,
                lifetime: [0.8, 1.25],
                size_curve: vec![[0.0, 0.9], [0.25, 2.5], [1.0, 3.8]],
                drag: 2.3,
                ..RobloxEmitterConfig::default()
            },
        },
        "fluid_ink_burst" | "fluid_burst_ink" => Recipe {
            name: "fluid_ink_burst".into(),
            seed: 17,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.04, 0.04, 0.08]),
                (0.28, [0.16, 0.12, 0.28]),
                (0.60, [0.76, 0.52, 0.18]),
                (0.84, [1.0, 0.80, 0.34]),
                (1.0, [1.0, 0.97, 0.86]),
            ]),
            engine: EngineConfig::Fluid2d(Fluid2dConfig {
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 24,
                warmup_steps: 2,
                viscosity: 0.0,
                dissipation_density: 0.988,
                dissipation_velocity: 0.992,
                dissipation_temp: 0.972,
                vorticity: 9.5,
                buoyancy: 0.9,
                curl_strength: 2.2,
                curl_scale: 3.8,
                optical_density: 2.8,
                emission_strength: 2.4,
                use_blackbody: false,
                emitter_preset: FluidEmitterPreset::MultiSplat,
                splats: Vec::new(),
                fade_out_start: 0.70,
                smoke_shading: true,
            }),
            post: PostConfig {
                bloom_strength: 0.42,
                bloom_threshold: 0.65,
                bloom_radius: 6,
                exposure: 1.35,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.3,
                light_influence: 0.2,
                brightness: 1.6,
                lifetime: [0.85, 1.3],
                size_curve: vec![[0.0, 1.2], [0.25, 2.8], [1.0, 4.0]],
                drag: 2.0,
                ..RobloxEmitterConfig::default()
            },
        },
        "fluid_fire_swirl" => Recipe {
            name: "fluid_fire_swirl".into(),
            seed: 64,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.06, 0.04, 0.05]),
                (0.32, [0.78, 0.14, 0.04]),
                (0.66, [1.0, 0.48, 0.06]),
                (0.88, [1.0, 0.85, 0.28]),
                (1.0, [1.0, 0.98, 0.86]),
            ]),
            engine: EngineConfig::Fluid2d(Fluid2dConfig {
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 24,
                warmup_steps: 2,
                viscosity: 0.0,
                dissipation_density: 0.987,
                dissipation_velocity: 0.992,
                dissipation_temp: 0.974,
                vorticity: 10.5,
                buoyancy: 1.15,
                curl_strength: 2.0,
                curl_scale: 3.4,
                optical_density: 2.9,
                emission_strength: 2.8,
                use_blackbody: true,
                emitter_preset: FluidEmitterPreset::Vortex,
                splats: Vec::new(),
                fade_out_start: 0.70,
                smoke_shading: true,
            }),
            post: PostConfig {
                bloom_strength: 0.56,
                bloom_threshold: 0.62,
                bloom_radius: 7,
                exposure: 1.35,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.55,
                light_influence: 0.1,
                brightness: 2.1,
                lifetime: [0.8, 1.2],
                size_curve: vec![[0.0, 1.0], [0.3, 2.6], [1.0, 3.8]],
                drag: 2.0,
                ..RobloxEmitterConfig::default()
            },
        },
        "anime_slash" => Recipe {
            name: "anime_slash".into(),
            seed: 12,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Additive,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.18, 0.12, 0.42]),
                (0.42, [0.88, 0.28, 0.18]),
                (0.76, [1.0, 0.76, 0.28]),
                (1.0, [1.0, 0.99, 0.94]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::SlashArc,
                warp_strength: 0.22,
                warp_scale: 3.6,
                turbulence: 0.48,
                erosion_softness: 0.30,
                core_hotness: 1.65,
                thickness: 0.18,
                arc_span_deg: 215.0,
                swirl: 1.8,
                lobe_count: 5.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.14,
                decay: 0.74,
            }),
            post: PostConfig {
                bloom_strength: 0.62,
                bloom_threshold: 0.58,
                bloom_radius: 7,
                exposure: 1.22,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.9,
                light_influence: 0.0,
                brightness: 2.2,
                lifetime: [0.22, 0.34],
                size_curve: vec![[0.0, 2.8], [0.25, 3.8], [1.0, 4.3]],
                drag: 1.0,
                speed: [0.01, 0.01],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: Some("Enum.ParticleOrientation.VelocityPerpendicular".into()),
                emission_direction: "Front".into(),
                ..RobloxEmitterConfig::default()
            },
        },
        "ice_slash" | "anime_slash_ice" => Recipe {
            name: "ice_slash".into(),
            seed: 29,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Additive,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.05, 0.16, 0.46]),
                (0.38, [0.16, 0.62, 1.0]),
                (0.76, [0.62, 0.93, 1.0]),
                (1.0, [0.96, 0.99, 1.0]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::SlashArc,
                warp_strength: 0.24,
                warp_scale: 3.4,
                turbulence: 0.52,
                erosion_softness: 0.30,
                core_hotness: 1.6,
                thickness: 0.19,
                arc_span_deg: 225.0,
                swirl: 2.0,
                lobe_count: 6.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.14,
                decay: 0.72,
            }),
            post: PostConfig {
                bloom_strength: 0.65,
                bloom_threshold: 0.58,
                bloom_radius: 7,
                exposure: 1.24,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.9,
                light_influence: 0.0,
                brightness: 2.2,
                lifetime: [0.22, 0.36],
                size_curve: vec![[0.0, 2.8], [0.25, 3.8], [1.0, 4.4]],
                drag: 1.0,
                speed: [0.01, 0.01],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: Some("Enum.ParticleOrientation.VelocityPerpendicular".into()),
                emission_direction: "Front".into(),
                ..RobloxEmitterConfig::default()
            },
        },
        "void_slash" => Recipe {
            name: "void_slash".into(),
            seed: 88,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.04, 0.02, 0.08]),
                (0.35, [0.30, 0.08, 0.62]),
                (0.75, [0.82, 0.24, 1.0]),
                (1.0, [1.0, 0.90, 1.0]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::SlashArc,
                warp_strength: 0.26,
                warp_scale: 3.5,
                turbulence: 0.55,
                erosion_softness: 0.28,
                core_hotness: 1.55,
                thickness: 0.20,
                arc_span_deg: 220.0,
                swirl: 2.2,
                lobe_count: 5.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.14,
                decay: 0.72,
            }),
            post: PostConfig {
                bloom_strength: 0.54,
                bloom_threshold: 0.60,
                bloom_radius: 6,
                exposure: 1.24,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.55,
                cel_bands: 4.5,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.65,
                light_influence: 0.0,
                brightness: 2.1,
                lifetime: [0.24, 0.36],
                size_curve: vec![[0.0, 2.8], [0.25, 3.8], [1.0, 4.4]],
                drag: 1.0,
                speed: [0.0, 0.0],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: None,
                ..RobloxEmitterConfig::default()
            },
        },
        "shockwave_impact" => Recipe {
            name: "shockwave_impact".into(),
            seed: 14,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Additive,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.18, 0.28, 0.55]),
                (0.42, [0.46, 0.78, 1.0]),
                (0.80, [0.85, 0.95, 1.0]),
                (1.0, [1.0, 1.0, 1.0]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::ShockwaveRing,
                warp_strength: 0.18,
                warp_scale: 3.4,
                turbulence: 0.44,
                erosion_softness: 0.34,
                core_hotness: 1.45,
                thickness: 0.16,
                arc_span_deg: 360.0,
                swirl: 1.2,
                lobe_count: 6.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.10,
                decay: 0.74,
            }),
            post: PostConfig {
                bloom_strength: 0.58,
                bloom_threshold: 0.58,
                bloom_radius: 7,
                exposure: 1.20,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.95,
                light_influence: 0.0,
                brightness: 2.0,
                lifetime: [0.30, 0.48],
                size_curve: vec![[0.0, 1.5], [0.25, 4.2], [1.0, 5.5]],
                drag: 0.0,
                speed: [0.01, 0.01],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: Some("Enum.ParticleOrientation.VelocityPerpendicular".into()),
                emission_direction: "Top".into(),
                z_offset: -0.1,
                ..RobloxEmitterConfig::default()
            },
        },
        "energy_burst" | "energy_burst_smooth" => Recipe {
            name: "energy_burst".into(),
            seed: 202,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Additive,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.12, 0.10, 0.48]),
                (0.36, [0.36, 0.52, 1.0]),
                (0.72, [0.48, 0.94, 1.0]),
                (1.0, [1.0, 0.99, 0.96]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::EnergyBurst,
                warp_strength: 0.34,
                warp_scale: 3.1,
                turbulence: 0.56,
                erosion_softness: 0.38,
                core_hotness: 1.7,
                thickness: 0.24,
                arc_span_deg: 360.0,
                swirl: 1.9,
                lobe_count: 5.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.12,
                decay: 0.72,
            }),
            post: PostConfig {
                bloom_strength: 0.68,
                bloom_threshold: 0.55,
                bloom_radius: 8,
                exposure: 1.25,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 1.0,
                light_influence: 0.0,
                brightness: 2.3,
                lifetime: [0.35, 0.55],
                size_curve: vec![[0.0, 1.2], [0.2, 3.0], [1.0, 3.8]],
                drag: 1.0,
                speed: [0.0, 0.0],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: None,
                rotation: [0.0, 360.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "ink_splash" => Recipe {
            name: "ink_splash".into(),
            seed: 44,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 24.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Alpha,
            style: StyleMode::PainterlyInk,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.03, 0.03, 0.06]),
                (0.45, [0.10, 0.10, 0.18]),
                (0.78, [0.32, 0.34, 0.48]),
                (1.0, [0.76, 0.78, 0.88]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::InkSplash,
                warp_strength: 0.40,
                warp_scale: 3.3,
                turbulence: 0.62,
                erosion_softness: 0.24,
                core_hotness: 0.9,
                thickness: 0.28,
                arc_span_deg: 360.0,
                swirl: 1.6,
                lobe_count: 6.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.10,
                decay: 0.75,
            }),
            post: PostConfig {
                bloom_strength: 0.05,
                bloom_threshold: 0.98,
                bloom_radius: 4,
                exposure: 1.05,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.72,
                cel_bands: 3.5,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.0,
                light_influence: 0.4,
                brightness: 1.0,
                lifetime: [0.45, 0.75],
                size_curve: vec![[0.0, 1.0], [0.2, 2.5], [1.0, 3.2]],
                drag: 2.5,
                rotation: [0.0, 360.0],
                ability_core_flash: false,
                ability_point_light: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "wispy_smoke" => Recipe {
            name: "wispy_smoke".into(),
            seed: 5,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 24.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Alpha,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.22, 0.24, 0.30]),
                (0.45, [0.52, 0.56, 0.62]),
                (0.82, [0.80, 0.83, 0.86]),
                (1.0, [0.95, 0.96, 0.98]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::WispySmoke,
                warp_strength: 0.46,
                warp_scale: 2.8,
                turbulence: 0.60,
                erosion_softness: 0.44,
                core_hotness: 0.85,
                thickness: 0.30,
                arc_span_deg: 360.0,
                swirl: 2.2,
                lobe_count: 4.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.16,
                decay: 0.70,
            }),
            post: PostConfig {
                bloom_strength: 0.06,
                bloom_threshold: 0.95,
                bloom_radius: 4,
                exposure: 1.1,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.0,
                light_influence: 0.7,
                brightness: 1.0,
                lifetime: [1.0, 1.6],
                size_curve: vec![[0.0, 0.9], [0.4, 2.4], [1.0, 3.6]],
                drag: 1.8,
                rotation: [0.0, 360.0],
                rot_speed: [-20.0, 20.0],
                acceleration: [0.0, 2.5, 0.0],
                flipbook_start_random: true,
                ability_core_flash: false,
                ability_point_light: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "magic_portal" | "magic_portal_loop" => Recipe {
            name: "magic_portal".into(),
            seed: 33,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::Loop,
            blend: BlendMode::Additive,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.08, 0.03, 0.24]),
                (0.35, [0.42, 0.12, 0.94]),
                (0.72, [0.18, 0.84, 1.0]),
                (1.0, [0.95, 0.99, 1.0]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::PortalVortex,
                warp_strength: 0.30,
                warp_scale: 2.9,
                turbulence: 0.50,
                erosion_softness: 0.38,
                core_hotness: 1.45,
                thickness: 0.22,
                arc_span_deg: 360.0,
                swirl: 3.4,
                lobe_count: 5.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.0,
                decay: 1.0,
            }),
            post: PostConfig {
                bloom_strength: 0.65,
                bloom_threshold: 0.55,
                bloom_radius: 7,
                exposure: 1.22,
                border_margin: 0.08,
                alpha_bleed_px: 14,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 1.0,
                light_influence: 0.0,
                brightness: 2.0,
                lifetime: [1.5, 1.5],
                size_curve: vec![[0.0, 3.0], [1.0, 3.0]],
                transparency_curve: vec![(0.0, 1.0), (0.15, 0.0), (0.85, 0.0), (1.0, 1.0)],
                drag: 0.0,
                speed: [0.01, 0.01],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: Some("Enum.ParticleOrientation.VelocityPerpendicular".into()),
                emission_direction: "Top".into(),
                flipbook_start_random: true,
                ability_core_flash: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "plasma_lightning" => Recipe {
            name: "plasma_lightning".into(),
            seed: 91,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Additive,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.08, 0.14, 0.58]),
                (0.40, [0.24, 0.68, 1.0]),
                (0.76, [0.68, 0.94, 1.0]),
                (1.0, [1.0, 1.0, 1.0]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::VolumetricLightning,
                warp_strength: 0.28,
                warp_scale: 4.0,
                turbulence: 0.58,
                erosion_softness: 0.42,
                core_hotness: 1.85,
                thickness: 0.12,
                arc_span_deg: 360.0,
                swirl: 1.0,
                lobe_count: 3.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.10,
                decay: 0.72,
            }),
            post: PostConfig {
                bloom_strength: 0.78,
                bloom_threshold: 0.50,
                bloom_radius: 8,
                exposure: 1.25,
                border_margin: 0.08,
                alpha_bleed_px: 14,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 1.0,
                light_influence: 0.0,
                brightness: 2.5,
                lifetime: [0.25, 0.4],
                size_curve: vec![[0.0, 2.0], [0.5, 2.4], [1.0, 2.6]],
                drag: 0.0,
                speed: [0.0, 0.0],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: None,
                rotation: [0.0, 360.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "ground_dust" => Recipe {
            name: "ground_dust".into(),
            seed: 9,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 24.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Alpha,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.24, 0.20, 0.16]),
                (0.45, [0.54, 0.47, 0.39]),
                (0.80, [0.78, 0.72, 0.64]),
                (1.0, [0.92, 0.88, 0.82]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::GroundDust,
                warp_strength: 0.44,
                warp_scale: 2.6,
                turbulence: 0.56,
                erosion_softness: 0.42,
                core_hotness: 0.85,
                thickness: 0.34,
                arc_span_deg: 360.0,
                swirl: 1.4,
                lobe_count: 5.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.14,
                decay: 0.72,
            }),
            post: PostConfig {
                bloom_strength: 0.04,
                bloom_threshold: 0.98,
                bloom_radius: 4,
                exposure: 1.08,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.0,
                light_influence: 0.8,
                brightness: 1.0,
                lifetime: [0.85, 1.4],
                size_curve: vec![[0.0, 1.2], [0.35, 3.0], [1.0, 4.2]],
                drag: 2.6,
                rotation: [0.0, 360.0],
                rot_speed: [-20.0, 20.0],
                flipbook_start_random: true,
                ability_core_flash: false,
                ability_point_light: false,
                ..RobloxEmitterConfig::default()
            },
        },
        // --- V4 Curated Presets ---
        "tintable_smoke_puff" => Recipe {
            name: "tintable_smoke_puff".into(),
            seed: 21,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 24.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Alpha,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Tintable,
            palette: pal(&[
                (0.0, [0.18, 0.28, 0.56]),
                (0.5, [0.35, 0.72, 1.0]),
                (1.0, [0.92, 0.98, 1.0]),
            ]),
            engine: EngineConfig::Volumetric3d(Volumetric3dConfig {
                archetype: VolumetricArchetype::RollingSmoke,
                ray_steps: 52,
                shadow_steps: 6,
                density_scale: 3.0,
                emission_strength: 0.10,
                heat_decay: 1.2,
                expansion: 0.90,
                rise_speed: 0.32,
                turbulence_amp: 0.60,
                turbulence_freq: 2.4,
                warp_strength: 0.46,
                erosion_softness: 0.34,
                light_dir: [0.55, 0.72, 0.42],
                ssaa: 2,
                use_blackbody: false,
            }),
            post: PostConfig {
                bloom_strength: 0.05,
                bloom_threshold: 0.95,
                bloom_radius: 4,
                exposure: 1.22,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.78,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.0,
                light_influence: 0.75,
                brightness: 1.0,
                lifetime: [1.0, 1.8],
                size_curve: vec![[0.0, 1.0], [0.4, 2.6], [1.0, 3.8]],
                transparency_curve: vec![(0.0, 0.25), (0.2, 0.0), (0.8, 0.15), (1.0, 1.0)],
                color_curve: vec![
                    (0.0, [0.92, 0.98, 1.0]),
                    (0.45, [0.35, 0.72, 1.0]),
                    (1.0, [0.18, 0.28, 0.56]),
                ],
                drag: 2.0,
                acceleration: [0.0, 3.0, 0.0],
                rotation: [0.0, 360.0],
                rot_speed: [-25.0, 25.0],
                flipbook_start_random: true,
                ability_core_flash: false,
                ability_point_light: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "tintable_ember_burst" => Recipe {
            name: "tintable_ember_burst".into(),
            seed: 114,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Tintable,
            palette: pal(&[
                (0.0, [0.10, 0.05, 0.04]),
                (0.42, [0.95, 0.36, 0.08]),
                (0.78, [1.0, 0.78, 0.26]),
                (1.0, [1.0, 0.98, 0.92]),
            ]),
            engine: EngineConfig::CoupledVfx(CoupledVfxConfig {
                gesture: CoupledGesture::SakugaBurst,
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 20,
                warmup_steps: 1,
                vorticity: 9.6,
                curl_strength: 2.3,
                buoyancy: 0.45,
                cavity_strength: 0.58,
                cavity_scale: 4.2,
                cavity_softness: 0.24,
                flow_uv_strength: 0.34,
                particle_count: 144,
                particle_coupling: 0.92,
                particle_glow: 1.5,
                impact_punch: 1.55,
                optical_density: 3.0,
                fade_out_start: 0.72,
                ..CoupledVfxConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.42,
                bloom_threshold: 0.64,
                bloom_radius: 6,
                exposure: 1.25,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.45,
                cel_bands: 4.5,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.55,
                light_influence: 0.1,
                brightness: 2.2,
                lifetime: [0.35, 0.60],
                size_curve: vec![[0.0, 1.4], [0.22, 3.4], [1.0, 4.2]],
                color_curve: vec![
                    (0.0, [1.0, 0.98, 0.88]),
                    (0.30, [1.0, 0.62, 0.14]),
                    (0.72, [0.86, 0.20, 0.06]),
                    (1.0, [0.18, 0.10, 0.12]),
                ],
                drag: 2.2,
                rotation: [0.0, 360.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "campfire_loop" => Recipe {
            name: "campfire_loop".into(),
            seed: 73,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 24.0,
            playback: PlaybackMode::Loop,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.08, 0.04, 0.04]),
                (0.32, [0.76, 0.16, 0.03]),
                (0.68, [1.0, 0.56, 0.08]),
                (1.0, [1.0, 0.96, 0.76]),
            ]),
            engine: EngineConfig::Volumetric3d(Volumetric3dConfig {
                archetype: VolumetricArchetype::FireToSmoke,
                ray_steps: 52,
                shadow_steps: 5,
                density_scale: 3.0,
                emission_strength: 3.1,
                heat_decay: 1.05,
                expansion: 0.25,
                rise_speed: 0.65,
                turbulence_amp: 0.58,
                turbulence_freq: 2.6,
                warp_strength: 0.44,
                erosion_softness: 0.34,
                light_dir: [0.45, 0.78, 0.42],
                ssaa: 2,
                use_blackbody: true,
            }),
            post: PostConfig {
                bloom_strength: 0.56,
                bloom_threshold: 0.62,
                bloom_radius: 6,
                exposure: 1.24,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.65,
                light_influence: 0.05,
                brightness: 2.2,
                lifetime: [1.2, 1.8],
                size_curve: vec![[0.0, 1.6], [0.5, 2.2], [1.0, 1.8]],
                transparency_curve: vec![(0.0, 1.0), (0.15, 0.0), (0.85, 0.0), (1.0, 1.0)],
                squash_curve: vec![(0.0, 0.12), (1.0, 0.18)],
                drag: 0.5,
                speed: [0.4, 1.2],
                spread_angle: [8.0, 8.0],
                acceleration: [0.0, 2.5, 0.0],
                flipbook_start_random: true,
                ability_core_flash: false,
                ability_point_light: true,
                ..RobloxEmitterConfig::default()
            },
        },
        "anime_aura_loop" => Recipe {
            name: "anime_aura_loop".into(),
            seed: 137,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::Loop,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.05, 0.06, 0.24]),
                (0.35, [0.18, 0.44, 1.0]),
                (0.72, [0.48, 0.92, 1.0]),
                (1.0, [1.0, 1.0, 1.0]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::PortalVortex,
                warp_strength: 0.34,
                warp_scale: 3.1,
                turbulence: 0.56,
                erosion_softness: 0.32,
                core_hotness: 1.55,
                thickness: 0.26,
                arc_span_deg: 360.0,
                swirl: 2.6,
                lobe_count: 6.0,
                ssaa: 2,
                motion_blur_samples: 3,
                attack: 0.0,
                decay: 1.0,
            }),
            post: PostConfig {
                bloom_strength: 0.58,
                bloom_threshold: 0.58,
                bloom_radius: 7,
                exposure: 1.24,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.58,
                cel_bands: 4.5,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.72,
                light_influence: 0.05,
                brightness: 2.2,
                lifetime: [1.0, 1.4],
                size_curve: vec![[0.0, 2.8], [0.5, 3.6], [1.0, 3.2]],
                transparency_curve: vec![(0.0, 1.0), (0.18, 0.0), (0.82, 0.0), (1.0, 1.0)],
                squash_curve: vec![(0.0, 0.18), (0.5, 0.24), (1.0, 0.14)],
                drag: 0.5,
                speed: [1.0, 2.4],
                spread_angle: [10.0, 10.0],
                locked_to_part: true,
                flipbook_start_random: true,
                ability_core_flash: false,
                ability_point_light: true,
                ..RobloxEmitterConfig::default()
            },
        },
        "energy_pulse_pingpong" => Recipe {
            name: "energy_pulse_pingpong".into(),
            seed: 164,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 24.0,
            playback: PlaybackMode::PingPong,
            blend: BlendMode::Additive,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.08, 0.10, 0.36]),
                (0.38, [0.22, 0.58, 1.0]),
                (0.76, [0.56, 0.96, 1.0]),
                (1.0, [1.0, 1.0, 1.0]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::EnergyBurst,
                warp_strength: 0.28,
                warp_scale: 3.0,
                turbulence: 0.48,
                erosion_softness: 0.36,
                core_hotness: 1.6,
                thickness: 0.26,
                arc_span_deg: 360.0,
                swirl: 1.6,
                lobe_count: 5.0,
                ssaa: 2,
                motion_blur_samples: 2,
                attack: 0.08,
                decay: 0.88,
            }),
            post: PostConfig {
                bloom_strength: 0.62,
                bloom_threshold: 0.56,
                bloom_radius: 7,
                exposure: 1.22,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.45,
                cel_bands: 4.5,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.85,
                light_influence: 0.0,
                brightness: 2.1,
                lifetime: [1.0, 1.4],
                size_curve: vec![[0.0, 2.2], [0.5, 2.8], [1.0, 2.2]],
                transparency_curve: vec![(0.0, 0.8), (0.2, 0.0), (0.8, 0.0), (1.0, 1.0)],
                drag: 0.0,
                speed: [0.0, 0.0],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                flipbook_start_random: true,
                ability_core_flash: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "energy_beam_strip" => Recipe {
            name: "energy_beam_strip".into(),
            seed: 211,
            output_kind: OutputKind::BeamStrip,
            grid: GridSpec::Custom { cols: 1, rows: 1 },
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::Loop,
            blend: BlendMode::Additive,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.06, 0.14, 0.48]),
                (0.38, [0.18, 0.62, 1.0]),
                (0.76, [0.62, 0.96, 1.0]),
                (1.0, [1.0, 1.0, 1.0]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::VolumetricLightning,
                warp_strength: 0.30,
                warp_scale: 3.4,
                turbulence: 0.54,
                erosion_softness: 0.36,
                core_hotness: 1.75,
                thickness: 0.24,
                arc_span_deg: 360.0,
                swirl: 1.4,
                lobe_count: 4.0,
                ssaa: 2,
                motion_blur_samples: 1,
                attack: 0.0,
                decay: 1.0,
            }),
            post: PostConfig {
                bloom_strength: 0.64,
                bloom_threshold: 0.54,
                bloom_radius: 7,
                exposure: 1.24,
                border_margin: 0.04,
                alpha_bleed_px: 12,
                ink_rim_strength: 0.35,
                cel_bands: 4.5,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.95,
                light_influence: 0.0,
                brightness: 2.4,
                lifetime: [0.5, 0.5],
                size_curve: vec![[0.0, 2.0], [1.0, 2.0]],
                ability_core_flash: false,
                ability_point_light: true,
                ..RobloxEmitterConfig::default()
            },
        },
        "sword_trail_strip" => Recipe {
            name: "sword_trail_strip".into(),
            seed: 223,
            output_kind: OutputKind::TrailStrip,
            grid: GridSpec::Custom { cols: 1, rows: 1 },
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::Loop,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.06, 0.04, 0.16]),
                (0.36, [0.78, 0.12, 0.24]),
                (0.74, [1.0, 0.58, 0.16]),
                (1.0, [1.0, 0.98, 0.88]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::SlashArc,
                warp_strength: 0.24,
                warp_scale: 3.6,
                turbulence: 0.50,
                erosion_softness: 0.28,
                core_hotness: 1.65,
                thickness: 0.26,
                arc_span_deg: 240.0,
                swirl: 1.6,
                lobe_count: 5.0,
                ssaa: 2,
                motion_blur_samples: 1,
                attack: 0.0,
                decay: 1.0,
            }),
            post: PostConfig {
                bloom_strength: 0.50,
                bloom_threshold: 0.60,
                bloom_radius: 6,
                exposure: 1.24,
                border_margin: 0.04,
                alpha_bleed_px: 12,
                ink_rim_strength: 0.60,
                cel_bands: 4.5,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.65,
                light_influence: 0.05,
                brightness: 2.2,
                lifetime: [0.22, 0.28],
                size_curve: vec![[0.0, 1.8], [1.0, 1.8]],
                transparency_curve: vec![(0.0, 0.0), (0.7, 0.2), (1.0, 1.0)],
                ability_core_flash: false,
                ability_point_light: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "arcane_rune_decal" => Recipe {
            name: "arcane_rune_decal".into(),
            seed: 241,
            output_kind: OutputKind::Decal,
            grid: GridSpec::Custom { cols: 1, rows: 1 },
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Additive,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.10, 0.06, 0.30]),
                (0.38, [0.46, 0.20, 0.96]),
                (0.76, [0.34, 0.88, 1.0]),
                (1.0, [1.0, 1.0, 1.0]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::ShockwaveRing,
                warp_strength: 0.18,
                warp_scale: 3.0,
                turbulence: 0.42,
                erosion_softness: 0.30,
                core_hotness: 1.55,
                thickness: 0.18,
                arc_span_deg: 360.0,
                swirl: 2.0,
                lobe_count: 8.0,
                ssaa: 2,
                motion_blur_samples: 1,
                attack: 0.0,
                decay: 1.0,
            }),
            post: PostConfig {
                bloom_strength: 0.56,
                bloom_threshold: 0.58,
                bloom_radius: 7,
                exposure: 1.24,
                border_margin: 0.08,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.48,
                cel_bands: 4.5,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.9,
                light_influence: 0.0,
                brightness: 2.0,
                lifetime: [1.5, 1.5],
                size_curve: vec![[0.0, 6.0], [1.0, 6.0]],
                speed: [0.01, 0.01],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: Some("Enum.ParticleOrientation.VelocityPerpendicular".into()),
                emission_direction: "Top".into(),
                ability_core_flash: false,
                ability_point_light: true,
                ..RobloxEmitterConfig::default()
            },
        },
        "vortex_maelstrom" => Recipe {
            name: "vortex_maelstrom".into(),
            seed: 149,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.04, 0.05, 0.16]),
                (0.34, [0.16, 0.24, 0.84]),
                (0.70, [0.24, 0.82, 1.0]),
                (1.0, [0.96, 1.0, 1.0]),
            ]),
            engine: EngineConfig::CoupledVfx(CoupledVfxConfig {
                gesture: CoupledGesture::VortexMaelstrom,
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 20,
                warmup_steps: 1,
                vorticity: 11.0,
                curl_strength: 2.4,
                buoyancy: 0.20,
                cavity_strength: 0.62,
                cavity_scale: 4.4,
                cavity_softness: 0.22,
                flow_uv_strength: 0.38,
                particle_count: 144,
                particle_coupling: 0.94,
                particle_glow: 1.5,
                hue_shift_shadow: [0.04, 0.05, 0.18],
                impact_punch: 1.5,
                optical_density: 3.1,
                fade_out_start: 0.72,
                ..CoupledVfxConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.52,
                bloom_threshold: 0.60,
                bloom_radius: 6,
                exposure: 1.24,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.58,
                cel_bands: 4.5,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.5,
                light_influence: 0.08,
                brightness: 2.1,
                lifetime: [0.8, 1.3],
                size_curve: vec![[0.0, 1.4], [0.3, 3.6], [1.0, 4.8]],
                drag: 1.8,
                rot_speed: [-40.0, 40.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "sim3d_smoke_plume" => Recipe {
            name: "sim3d_smoke_plume".into(),
            seed: 61,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 24.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Alpha,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.14, 0.15, 0.19]),
                (0.42, [0.42, 0.44, 0.49]),
                (0.80, [0.74, 0.76, 0.80]),
                (1.0, [0.92, 0.94, 0.96]),
            ]),
            engine: EngineConfig::Sim3d(Sim3dConfig {
                preset: Sim3dPreset::SmokePlume,
                sim_size: 64,
                substeps_per_frame: 2,
                pressure_iters: 12,
                warmup_steps: 2,
                vorticity: 7.2,
                buoyancy: 1.8,
                curl_strength: 1.5,
                expansion_force: 0.55,
                dissipation_density: 0.988,
                dissipation_velocity: 0.992,
                dissipation_temp: 0.955,
                density_scale: 4.2,
                emission_strength: 0.25,
                fire_scatter: 0.4,
                ray_steps: 52,
                shadow_steps: 6,
                ssaa: 2,
                use_blackbody: false,
                fade_out_start: 0.74,
                light_dir: [0.55, 0.74, 0.38],
                ..Sim3dConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.08,
                bloom_threshold: 0.94,
                bloom_radius: 4,
                exposure: 1.18,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.78,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.0,
                light_influence: 0.78,
                brightness: 1.0,
                lifetime: [1.1, 1.8],
                size_curve: vec![[0.0, 1.1], [0.35, 2.8], [1.0, 4.2]],
                drag: 2.0,
                acceleration: [0.0, 3.8, 0.0],
                rotation: [0.0, 360.0],
                rot_speed: [-20.0, 20.0],
                flipbook_start_random: true,
                ability_core_flash: false,
                ability_point_light: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "sim3d_arcane_nova" => Recipe {
            name: "sim3d_arcane_nova".into(),
            seed: 127,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.06, 0.04, 0.16]),
                (0.32, [0.38, 0.14, 0.88]),
                (0.68, [0.30, 0.82, 1.0]),
                (1.0, [0.98, 0.99, 1.0]),
            ]),
            engine: EngineConfig::Sim3d(Sim3dConfig {
                preset: Sim3dPreset::ArcaneNova,
                sim_size: 64,
                substeps_per_frame: 2,
                pressure_iters: 12,
                warmup_steps: 1,
                vorticity: 8.2,
                buoyancy: 0.6,
                curl_strength: 1.7,
                expansion_force: 1.4,
                density_scale: 4.1,
                emission_strength: 3.3,
                fire_scatter: 1.45,
                ray_steps: 52,
                shadow_steps: 6,
                ssaa: 2,
                use_blackbody: false,
                cel_shading: true,
                fade_out_start: 0.72,
                ..Sim3dConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.56,
                bloom_threshold: 0.60,
                bloom_radius: 7,
                exposure: 1.28,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.52,
                cel_bands: 4.5,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.6,
                light_influence: 0.08,
                brightness: 2.3,
                lifetime: [0.75, 1.2],
                size_curve: vec![[0.0, 1.2], [0.22, 3.4], [1.0, 4.8]],
                drag: 2.4,
                rotation: [0.0, 360.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "sim3d_void_eruption" => Recipe {
            name: "sim3d_void_eruption".into(),
            seed: 131,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.03, 0.02, 0.06]),
                (0.32, [0.20, 0.05, 0.36]),
                (0.68, [0.78, 0.16, 0.96]),
                (1.0, [1.0, 0.90, 1.0]),
            ]),
            engine: EngineConfig::Sim3d(Sim3dConfig {
                preset: Sim3dPreset::VoidEruption,
                sim_size: 64,
                substeps_per_frame: 2,
                pressure_iters: 12,
                warmup_steps: 1,
                vorticity: 8.5,
                buoyancy: 1.5,
                curl_strength: 1.8,
                expansion_force: 1.1,
                density_scale: 4.3,
                emission_strength: 3.1,
                fire_scatter: 1.35,
                ray_steps: 52,
                shadow_steps: 6,
                ssaa: 2,
                use_blackbody: false,
                fade_out_start: 0.72,
                ..Sim3dConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.56,
                bloom_threshold: 0.60,
                bloom_radius: 7,
                exposure: 1.28,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.48,
                light_influence: 0.1,
                brightness: 2.1,
                lifetime: [0.85, 1.35],
                size_curve: vec![[0.0, 1.0], [0.25, 3.0], [1.0, 4.4]],
                drag: 2.2,
                acceleration: [0.0, 3.5, 0.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "sim3d_shock_puff" => Recipe {
            name: "sim3d_shock_puff".into(),
            seed: 141,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 28.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Alpha,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.22, 0.18, 0.15]),
                (0.42, [0.54, 0.47, 0.40]),
                (0.80, [0.80, 0.75, 0.68]),
                (1.0, [0.95, 0.92, 0.88]),
            ]),
            engine: EngineConfig::Sim3d(Sim3dConfig {
                preset: Sim3dPreset::ShockPuff,
                sim_size: 64,
                substeps_per_frame: 2,
                pressure_iters: 12,
                warmup_steps: 1,
                vorticity: 7.4,
                buoyancy: 0.55,
                curl_strength: 1.5,
                expansion_force: 1.45,
                density_scale: 4.0,
                emission_strength: 0.30,
                fire_scatter: 0.35,
                ray_steps: 52,
                shadow_steps: 6,
                ssaa: 2,
                use_blackbody: false,
                fade_out_start: 0.72,
                ..Sim3dConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.06,
                bloom_threshold: 0.95,
                bloom_radius: 4,
                exposure: 1.15,
                border_margin: 0.06,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.0,
                light_influence: 0.82,
                brightness: 1.0,
                lifetime: [0.75, 1.25],
                size_curve: vec![[0.0, 1.2], [0.28, 3.2], [1.0, 4.6]],
                drag: 2.8,
                rotation: [0.0, 360.0],
                rot_speed: [-25.0, 25.0],
                ability_core_flash: false,
                ability_point_light: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "frost_mist_vol" => Recipe {
            name: "frost_mist_vol".into(),
            seed: 157,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 24.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Alpha,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.12, 0.24, 0.44]),
                (0.42, [0.36, 0.72, 0.96]),
                (0.80, [0.78, 0.94, 1.0]),
                (1.0, [0.97, 0.99, 1.0]),
            ]),
            engine: EngineConfig::Volumetric3d(Volumetric3dConfig {
                archetype: VolumetricArchetype::FrostMist,
                ray_steps: 56,
                shadow_steps: 6,
                density_scale: 2.9,
                emission_strength: 0.65,
                heat_decay: 1.15,
                expansion: 0.85,
                rise_speed: -0.18,
                turbulence_amp: 0.56,
                turbulence_freq: 2.5,
                warp_strength: 0.46,
                erosion_softness: 0.36,
                light_dir: [0.50, 0.74, 0.45],
                ssaa: 2,
                use_blackbody: false,
            }),
            post: PostConfig {
                bloom_strength: 0.22,
                bloom_threshold: 0.82,
                bloom_radius: 5,
                exposure: 1.16,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.25,
                light_influence: 0.55,
                brightness: 1.2,
                lifetime: [0.9, 1.5],
                size_curve: vec![[0.0, 1.0], [0.35, 2.8], [1.0, 4.0]],
                drag: 2.2,
                acceleration: [0.0, -1.5, 0.0],
                rotation: [0.0, 360.0],
                rot_speed: [-18.0, 18.0],
                flipbook_start_random: true,
                ability_core_flash: false,
                ability_point_light: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "fluid_burst" => Recipe {
            name: "fluid_burst".into(),
            seed: 167,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.06, 0.05, 0.10]),
                (0.34, [0.76, 0.22, 0.08]),
                (0.70, [1.0, 0.64, 0.14]),
                (1.0, [1.0, 0.98, 0.86]),
            ]),
            engine: EngineConfig::Fluid2d(Fluid2dConfig {
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 24,
                warmup_steps: 1,
                vorticity: 9.2,
                buoyancy: 0.6,
                curl_strength: 2.0,
                curl_scale: 3.6,
                optical_density: 2.8,
                emission_strength: 2.5,
                emitter_preset: FluidEmitterPreset::Burst,
                fade_out_start: 0.70,
                ..Fluid2dConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.48,
                bloom_threshold: 0.64,
                bloom_radius: 6,
                exposure: 1.32,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.45,
                light_influence: 0.12,
                brightness: 2.0,
                lifetime: [0.7, 1.15],
                size_curve: vec![[0.0, 1.2], [0.25, 3.0], [1.0, 4.2]],
                drag: 2.2,
                rotation: [0.0, 360.0],
                ..RobloxEmitterConfig::default()
            },
        },
        "fluid_flame_jet" => Recipe {
            name: "fluid_flame_jet".into(),
            seed: 173,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.06, 0.04, 0.05]),
                (0.32, [0.84, 0.18, 0.04]),
                (0.68, [1.0, 0.54, 0.08]),
                (1.0, [1.0, 0.97, 0.82]),
            ]),
            engine: EngineConfig::Fluid2d(Fluid2dConfig {
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 24,
                warmup_steps: 2,
                vorticity: 9.8,
                buoyancy: 1.5,
                curl_strength: 1.9,
                curl_scale: 3.4,
                optical_density: 2.9,
                emission_strength: 2.8,
                use_blackbody: true,
                emitter_preset: FluidEmitterPreset::FlameJet,
                fade_out_start: 0.72,
                ..Fluid2dConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.54,
                bloom_threshold: 0.62,
                bloom_radius: 6,
                exposure: 1.32,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.78,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.58,
                light_influence: 0.08,
                brightness: 2.2,
                lifetime: [0.55, 0.95],
                size_curve: vec![[0.0, 1.0], [0.25, 2.6], [1.0, 3.8]],
                squash_curve: vec![(0.0, 0.22), (0.6, 0.10), (1.0, 0.0)],
                drag: 1.6,
                speed: [4.0, 8.0],
                spread_angle: [10.0, 10.0],
                emission_direction: "Front".into(),
                ..RobloxEmitterConfig::default()
            },
        },
        "fluid_ring_expand" => Recipe {
            name: "fluid_ring_expand".into(),
            seed: 179,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.06, 0.08, 0.18]),
                (0.36, [0.18, 0.52, 0.96]),
                (0.74, [0.58, 0.92, 1.0]),
                (1.0, [1.0, 1.0, 1.0]),
            ]),
            engine: EngineConfig::Fluid2d(Fluid2dConfig {
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 24,
                warmup_steps: 1,
                vorticity: 9.6,
                buoyancy: 0.15,
                curl_strength: 2.1,
                curl_scale: 3.6,
                optical_density: 2.8,
                emission_strength: 2.4,
                emitter_preset: FluidEmitterPreset::RingExpand,
                fade_out_start: 0.70,
                ..Fluid2dConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.50,
                bloom_threshold: 0.62,
                bloom_radius: 6,
                exposure: 1.32,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.65,
                light_influence: 0.05,
                brightness: 2.0,
                lifetime: [0.45, 0.72],
                size_curve: vec![[0.0, 1.6], [0.28, 4.2], [1.0, 5.6]],
                drag: 0.5,
                speed: [0.01, 0.01],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                orientation: Some("Enum.ParticleOrientation.VelocityPerpendicular".into()),
                emission_direction: "Top".into(),
                z_offset: -0.1,
                ..RobloxEmitterConfig::default()
            },
        },
        "hit_spark_parry" => Recipe {
            name: "hit_spark_parry".into(),
            seed: 191,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.12, 0.05, 0.02]),
                (0.32, [0.96, 0.42, 0.06]),
                (0.70, [1.0, 0.86, 0.28]),
                (1.0, [1.0, 1.0, 0.96]),
            ]),
            engine: EngineConfig::CoupledVfx(CoupledVfxConfig {
                gesture: CoupledGesture::SakugaBurst,
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 20,
                warmup_steps: 1,
                vorticity: 10.4,
                curl_strength: 2.5,
                buoyancy: 0.1,
                cavity_strength: 0.66,
                cavity_scale: 4.6,
                cavity_softness: 0.20,
                flow_uv_strength: 0.40,
                particle_count: 160,
                particle_coupling: 0.90,
                particle_glow: 1.7,
                hue_shift_shadow: [0.10, 0.04, 0.02],
                impact_punch: 1.75,
                optical_density: 3.1,
                fade_out_start: 0.68,
                ..CoupledVfxConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.58,
                bloom_threshold: 0.56,
                bloom_radius: 7,
                exposure: 1.28,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.68,
                cel_bands: 4.0,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.72,
                light_influence: 0.05,
                brightness: 2.6,
                lifetime: [0.16, 0.26],
                size_curve: vec![[0.0, 2.2], [0.22, 3.8], [1.0, 4.4]],
                drag: 1.8,
                speed: [0.0, 0.2],
                spread_angle: [15.0, 15.0],
                locked_to_part: true,
                rotation: [0.0, 360.0],
                z_offset: 0.4,
                ..RobloxEmitterConfig::default()
            },
        },
        "water_splash" => Recipe {
            name: "water_splash".into(),
            seed: 197,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 28.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Alpha,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.06, 0.24, 0.48]),
                (0.38, [0.14, 0.58, 0.88]),
                (0.76, [0.68, 0.92, 1.0]),
                (1.0, [0.98, 0.99, 1.0]),
            ]),
            engine: EngineConfig::CoupledVfx(CoupledVfxConfig {
                gesture: CoupledGesture::SakugaBurst,
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 20,
                warmup_steps: 1,
                vorticity: 9.2,
                curl_strength: 2.1,
                buoyancy: -0.35,
                cavity_strength: 0.62,
                cavity_scale: 4.4,
                cavity_softness: 0.20,
                flow_uv_strength: 0.34,
                particle_count: 152,
                particle_coupling: 0.92,
                particle_glow: 1.0,
                hue_shift_shadow: [0.05, 0.16, 0.36],
                impact_punch: 1.35,
                optical_density: 3.2,
                fade_out_start: 0.72,
                ..CoupledVfxConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.14,
                bloom_threshold: 0.86,
                bloom_radius: 5,
                exposure: 1.18,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.45,
                cel_bands: 4.0,
                auto_frame: true,
                target_fill: 0.80,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.12,
                light_influence: 0.65,
                brightness: 1.2,
                lifetime: [0.45, 0.75],
                size_curve: vec![[0.0, 1.4], [0.25, 3.2], [1.0, 4.0]],
                drag: 1.6,
                speed: [2.0, 5.0],
                spread_angle: [35.0, 35.0],
                acceleration: [0.0, -18.0, 0.0],
                rotation: [0.0, 360.0],
                ability_core_flash: false,
                ability_point_light: false,
                ..RobloxEmitterConfig::default()
            },
        },
        "poison_miasma" => Recipe {
            name: "poison_miasma".into(),
            seed: 229,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 24.0,
            playback: PlaybackMode::Loop,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.08, 0.04, 0.14]),
                (0.36, [0.14, 0.46, 0.16]),
                (0.74, [0.48, 0.94, 0.22]),
                (1.0, [0.88, 1.0, 0.62]),
            ]),
            engine: EngineConfig::Volumetric3d(Volumetric3dConfig {
                archetype: VolumetricArchetype::VoidPlume,
                ray_steps: 52,
                shadow_steps: 5,
                density_scale: 3.0,
                emission_strength: 1.45,
                heat_decay: 1.1,
                expansion: 0.35,
                rise_speed: 0.28,
                turbulence_amp: 0.60,
                turbulence_freq: 2.4,
                warp_strength: 0.50,
                erosion_softness: 0.36,
                light_dir: [0.48, 0.72, 0.50],
                ssaa: 2,
                use_blackbody: false,
            }),
            post: PostConfig {
                bloom_strength: 0.34,
                bloom_threshold: 0.70,
                bloom_radius: 6,
                exposure: 1.20,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.35,
                light_influence: 0.35,
                brightness: 1.5,
                lifetime: [1.4, 2.2],
                size_curve: vec![[0.0, 1.8], [0.45, 3.2], [1.0, 4.0]],
                transparency_curve: vec![(0.0, 1.0), (0.2, 0.1), (0.8, 0.2), (1.0, 1.0)],
                drag: 1.5,
                speed: [0.4, 1.4],
                spread_angle: [40.0, 40.0],
                acceleration: [0.0, 1.2, 0.0],
                rotation: [0.0, 360.0],
                rot_speed: [-18.0, 18.0],
                flipbook_start_random: true,
                ability_core_flash: false,
                ability_point_light: true,
                ..RobloxEmitterConfig::default()
            },
        },
        "holy_heal_pillar" => Recipe {
            name: "holy_heal_pillar".into(),
            seed: 251,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid8x8,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::PremultipliedFire,
            style: StyleMode::StylizedAnime,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.06, 0.20, 0.16]),
                (0.36, [0.18, 0.82, 0.56]),
                (0.74, [0.98, 0.90, 0.44]),
                (1.0, [1.0, 1.0, 0.96]),
            ]),
            engine: EngineConfig::CoupledVfx(CoupledVfxConfig {
                gesture: CoupledGesture::CalligraphicFlame,
                sim_size: 256,
                substeps_per_frame: 4,
                pressure_iters: 20,
                warmup_steps: 1,
                vorticity: 8.8,
                curl_strength: 2.0,
                buoyancy: 1.65,
                cavity_strength: 0.52,
                cavity_scale: 4.0,
                cavity_softness: 0.26,
                flow_uv_strength: 0.32,
                particle_count: 144,
                particle_coupling: 0.92,
                particle_glow: 1.6,
                hue_shift_shadow: [0.05, 0.18, 0.14],
                impact_punch: 1.35,
                optical_density: 2.9,
                fade_out_start: 0.74,
                ..CoupledVfxConfig::default()
            }),
            post: PostConfig {
                bloom_strength: 0.54,
                bloom_threshold: 0.58,
                bloom_radius: 7,
                exposure: 1.24,
                border_margin: 0.07,
                alpha_bleed_px: 16,
                ink_rim_strength: 0.42,
                cel_bands: 4.5,
                auto_frame: true,
                target_fill: 0.78,
                trim_empty_frames: true,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 0.75,
                light_influence: 0.05,
                brightness: 2.2,
                lifetime: [0.8, 1.2],
                size_curve: vec![[0.0, 1.8], [0.35, 3.2], [1.0, 3.6]],
                squash_curve: vec![(0.0, 0.25), (0.5, 0.30), (1.0, 0.15)],
                drag: 1.2,
                speed: [1.0, 2.5],
                spread_angle: [12.0, 12.0],
                acceleration: [0.0, 3.5, 0.0],
                locked_to_part: true,
                ability_core_flash: false,
                ability_point_light: true,
                ..RobloxEmitterConfig::default()
            },
        },
        "muzzle_flash" => Recipe {
            name: "muzzle_flash".into(),
            seed: 263,
            output_kind: OutputKind::Flipbook,
            grid: GridSpec::Grid4x4,
            atlas_size: 1024,
            allow_oversize: false,
            fps: 30.0,
            playback: PlaybackMode::OneShot,
            blend: BlendMode::Additive,
            style: StyleMode::Realistic,
            color_mode: ColorMode::Baked,
            palette: pal(&[
                (0.0, [0.18, 0.07, 0.02]),
                (0.35, [1.0, 0.44, 0.06]),
                (0.74, [1.0, 0.84, 0.36]),
                (1.0, [1.0, 1.0, 0.96]),
            ]),
            engine: EngineConfig::FieldVfx(FieldVfxConfig {
                archetype: FieldArchetype::EnergyBurst,
                warp_strength: 0.26,
                warp_scale: 3.6,
                turbulence: 0.52,
                erosion_softness: 0.34,
                core_hotness: 1.9,
                thickness: 0.24,
                arc_span_deg: 360.0,
                swirl: 0.8,
                lobe_count: 6.0,
                ssaa: 2,
                motion_blur_samples: 2,
                attack: 0.06,
                decay: 0.62,
            }),
            post: PostConfig {
                bloom_strength: 0.72,
                bloom_threshold: 0.50,
                bloom_radius: 7,
                exposure: 1.28,
                border_margin: 0.08,
                alpha_bleed_px: 14,
                ..PostConfig::default()
            },
            roblox: RobloxEmitterConfig {
                light_emission: 1.0,
                light_influence: 0.0,
                brightness: 2.8,
                lifetime: [0.06, 0.11],
                size_curve: vec![[0.0, 1.6], [0.3, 2.2], [1.0, 1.2]],
                drag: 0.5,
                speed: [0.0, 0.0],
                spread_angle: [0.0, 0.0],
                locked_to_part: true,
                rotation: [0.0, 360.0],
                z_offset: 0.3,
                ..RobloxEmitterConfig::default()
            },
        },
        other => {
            let names: Vec<&str> = list_presets().into_iter().map(|p| p.name).collect();
            return Err(anyhow!(
                "Unknown preset '{other}'. Available presets: {}",
                names.join(", ")
            ));
        }
    };
    Ok(recipe)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn all_presets_are_valid_and_roundtrip_json() {
        let presets = list_presets();
        assert!(presets.len() >= 50, "expected >= 50 curated presets, got {}", presets.len());
        for summary in &presets {
            let r = preset_recipe(summary.name).expect("preset must load");
            r.validate().expect("preset must validate");
            let json = serde_json::to_string(&r).expect("serialize");
            let back: Recipe = serde_json::from_str(&json).expect("deserialize");
            back.validate().expect("roundtrip must validate");
            // VelocityPerpendicular must NEVER ship with speed == [0, 0] (renders invisible in Studio)
            if r.roblox
                .orientation
                .as_deref()
                .map(|o| o.contains("VelocityPerpendicular") || o.contains("VelocityParallel"))
                .unwrap_or(false)
            {
                assert!(
                    r.roblox.speed[0] > 0.0 && r.roblox.speed[1] > 0.0,
                    "Preset '{}' uses VelocityPerpendicular/Parallel with zero speed!",
                    summary.name
                );
            }
        }
    }

    #[test]
    fn atlas_dimensions_handles_custom_strips_and_decals() {
        assert_eq!(
            GridSpec::Grid8x8.atlas_dimensions(1024, OutputKind::Flipbook),
            (1024, 1024, 128, 128)
        );
        assert_eq!(
            GridSpec::Custom { cols: 4, rows: 2 }.atlas_dimensions(1024, OutputKind::Flipbook),
            (1024, 512, 256, 256)
        );
        assert_eq!(
            GridSpec::Custom { cols: 1, rows: 1 }.atlas_dimensions(1024, OutputKind::BeamStrip),
            (1024, 256, 1024, 256)
        );
        assert_eq!(
            GridSpec::Grid8x8.atlas_dimensions(512, OutputKind::TrailStrip),
            (512, 128, 512, 128)
        );
        assert_eq!(
            GridSpec::Custom { cols: 1, rows: 1 }.atlas_dimensions(1024, OutputKind::Decal),
            (1024, 1024, 1024, 1024)
        );
    }

    #[test]
    fn all_example_recipe_json_files_deserialize_and_have_roblox_blocks() {
        let dir = Path::new("recipes");
        if !dir.exists() {
            return;
        }
        let mut count = 0;
        for entry in std::fs::read_dir(dir).expect("read recipes/") {
            let p = entry.expect("entry").path();
            if p.extension().and_then(|s| s.to_str()) == Some("json") {
                let text = std::fs::read_to_string(&p).expect("read json");
                assert!(
                    text.contains("\"roblox\""),
                    "Recipe JSON '{}' is missing a curated 'roblox' config block",
                    p.display()
                );
                let rec: Recipe = serde_json::from_str(&text)
                    .unwrap_or_else(|e| panic!("Invalid JSON in '{}': {e}", p.display()));
                rec.validate()
                    .unwrap_or_else(|e| panic!("Validation failed for '{}': {e}", p.display()));
                count += 1;
            }
        }
        assert!(count >= 18, "expected >= 18 recipe JSON files, found {count}");
    }
}
