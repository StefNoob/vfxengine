pub mod coupled_vfx;
pub mod custom_wgsl;
pub mod field_vfx;
pub mod fluid2d;
pub mod framing;
pub mod layered;
pub mod post;
pub mod sim3d;
pub mod volumetric3d;

use crate::recipe::Recipe;
use anyhow::{anyhow, Context, Result};
use bytemuck::Pod;
use image::RgbaImage;
use serde::Serialize;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use wgpu::util::DeviceExt;

pub const VFX_PRELUDE_WGSL: &str = include_str!("../shaders/vfx_prelude.wgsl");

#[derive(Debug, Clone, Serialize)]
pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
    pub max_storage_buffer_binding_size: u64,
    pub max_compute_workgroup_size_x: u32,
    pub is_fallback: bool,
}

/// Output of an individual VFX GPU engine (HDR linear premultiplied frames + optional companion fields).
pub struct EngineOutput {
    pub hdr_frames: wgpu::Buffer,
    pub flow_frames: Option<wgpu::Buffer>,
}

/// Full V4 GPU render output including rectangular/strip dimensions and optional companion maps.
#[derive(Debug, Clone)]
pub struct GpuRenderV4 {
    pub atlas: RgbaImage,
    #[cfg_attr(not(test), allow(dead_code))]
    pub atlas_w: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub atlas_h: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub tile_w: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub tile_h: u32,
    pub flowmap: Option<RgbaImage>,
    pub normal_map: Option<RgbaImage>,
    pub sim_ms: f64,
    pub frame_ms: f64,
    pub post_ms: f64,
}

#[derive(Default)]
struct GpuCache {
    modules: HashMap<String, Arc<wgpu::ShaderModule>>,
    bgls: HashMap<String, Arc<wgpu::BindGroupLayout>>,
    pls: HashMap<String, Arc<wgpu::PipelineLayout>>,
    pipelines: HashMap<String, Arc<wgpu::ComputePipeline>>,
}

pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: GpuInfo,
    cache: Mutex<GpuCache>,
}

/// Aligned dynamic uniform ring buffer: packs all per-substep uniform snapshots into one buffer
/// and uploads them in a single `queue.write_buffer` call per frame.
pub struct DynamicUniformRing {
    pub buffer: wgpu::Buffer,
    pub stride: u64,
    pub elem_size: u64,
    staging: Vec<u8>,
    count: u32,
    capacity: u32,
}

impl DynamicUniformRing {
    pub fn new<T: Pod>(gpu: &GpuContext, label: &str, capacity: u32) -> Self {
        let cap = capacity.max(1);
        let elem_size = std::mem::size_of::<T>() as u64;
        let stride = gpu.aligned_uniform_stride::<T>();
        let total_bytes = stride * (cap as u64);
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: total_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            stride,
            elem_size,
            staging: vec![0u8; total_bytes as usize],
            count: 0,
            capacity: cap,
        }
    }

    pub fn reset(&mut self) {
        self.count = 0;
    }

    pub fn push<T: Pod>(&mut self, data: &T) -> u32 {
        assert!(
            self.count < self.capacity,
            "DynamicUniformRing overflow: {} >= {}",
            self.count,
            self.capacity
        );
        let offset = (self.count as u64) * self.stride;
        let bytes = bytemuck::bytes_of(data);
        let start = offset as usize;
        self.staging[start..start + bytes.len()].copy_from_slice(bytes);
        self.count += 1;
        offset as u32
    }

    pub fn upload(&self, queue: &wgpu::Queue) {
        if self.count == 0 {
            return;
        }
        let used = (self.count as u64) * self.stride;
        queue.write_buffer(&self.buffer, 0, &self.staging[..used as usize]);
    }

    pub fn binding_resource(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: 0,
            size: std::num::NonZeroU64::new(self.elem_size),
        })
    }
}

fn parse_backends_env() -> wgpu::Backends {
    match std::env::var("VFXENGINE_BACKEND")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "dx12" | "d3d12" => wgpu::Backends::DX12,
        "vulkan" | "vk" => wgpu::Backends::VULKAN,
        "metal" | "mtl" => wgpu::Backends::METAL,
        "gl" | "opengl" | "gles" => wgpu::Backends::GL,
        "primary" => wgpu::Backends::PRIMARY,
        _ => wgpu::Backends::all(),
    }
}

/// Safely intersects default limits with what the adapter actually supports so downlevel/WARP
/// adapters never fail `request_device`, while lifting buffer caps on capable GPUs.
fn safe_device_limits(avail: &wgpu::Limits) -> wgpu::Limits {
    let def = wgpu::Limits::default();
    let mut lim = avail.clone();
    // Cap absurdly huge allocations while allowing up to 512 MiB on modern GPUs if supported.
    let target_storage = (512u32 * 1024 * 1024).min(avail.max_storage_buffer_binding_size);
    lim.max_storage_buffer_binding_size = target_storage.max(
        def.max_storage_buffer_binding_size
            .min(avail.max_storage_buffer_binding_size),
    );
    let target_buf = (512u64 * 1024 * 1024).min(avail.max_buffer_size);
    lim.max_buffer_size = target_buf.max(def.max_buffer_size.min(avail.max_buffer_size));
    lim
}

/// Deterministic 64-bit FNV-1a hash for caching dynamic WGSL snippets (e.g. `custom_wgsl`).
pub fn hash_wgsl(src: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in src.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl GpuContext {
    pub fn new() -> Result<Self> {
        pollster::block_on(Self::init_async())
    }

    async fn init_async() -> Result<Self> {
        let backends = parse_backends_env();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });

        let adapter_override = std::env::var("VFXENGINE_ADAPTER")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let (adapter, forced_fallback) = if let Some(ref ov) = adapter_override {
            let low = ov.to_ascii_lowercase();
            if low == "fallback" || low == "warp" || low == "cpu" || low == "software" {
                let fb = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::LowPower,
                        force_fallback_adapter: true,
                        compatible_surface: None,
                    })
                    .await
                    .context("No software fallback adapter found for VFXENGINE_ADAPTER=fallback")?;
                (fb, true)
            } else {
                let mut found = None;
                for cand in instance.enumerate_adapters(backends) {
                    if cand.get_info().name.to_ascii_lowercase().contains(&low) {
                        found = Some(cand);
                        break;
                    }
                }
                let a = found
                    .ok_or_else(|| anyhow!("No wgpu adapter matched VFXENGINE_ADAPTER='{ov}'"))?;
                (a, false)
            }
        } else {
            match instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    compatible_surface: None,
                })
                .await
            {
                Some(a) => (a, false),
                None => {
                    let fallback = instance
                        .request_adapter(&wgpu::RequestAdapterOptions {
                            power_preference: wgpu::PowerPreference::LowPower,
                            force_fallback_adapter: true,
                            compatible_surface: None,
                        })
                        .await
                        .context("No compatible GPU or software fallback adapter found for wgpu")?;
                    (fallback, true)
                }
            }
        };

        let adapter_info = adapter.get_info();
        let limits = safe_device_limits(&adapter.limits());

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("vfxengine-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits.clone(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .context("Failed to request wgpu device")?;

        device.on_uncaptured_error(Box::new(|err| {
            eprintln!("[vfxengine-gpu] uncaptured wgpu error: {err}");
        }));

        let is_fallback = forced_fallback || adapter_info.device_type == wgpu::DeviceType::Cpu;

        let info = GpuInfo {
            name: adapter_info.name,
            backend: format!("{:?}", adapter_info.backend),
            device_type: format!("{:?}", adapter_info.device_type),
            driver: adapter_info.driver,
            driver_info: adapter_info.driver_info,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size as u64,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            is_fallback,
        };

        Ok(Self {
            device,
            queue,
            info,
            cache: Mutex::new(GpuCache::default()),
        })
    }

    pub fn aligned_uniform_stride<T>(&self) -> u64 {
        let align = self
            .device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(16) as u64;
        let sz = std::mem::size_of::<T>() as u64;
        sz.div_ceil(align) * align
    }

    /// Safely compiles a WGSL shader module without panicking on syntax or validation errors.
    pub fn compile_shader_checked(&self, label: &str, wgsl: &str) -> Result<wgpu::ShaderModule> {
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(wgsl)),
            });
        let err = pollster::block_on(self.device.pop_error_scope());
        if let Some(e) = err {
            return Err(anyhow!("WGSL validation error in {label}: {e}"));
        }
        Ok(module)
    }

    /// Returns a cached compiled `ShaderModule`, compiling only on cache miss.
    pub fn get_or_compile_shader(
        &self,
        cache_key: &str,
        label: &str,
        wgsl: &str,
    ) -> Result<Arc<wgpu::ShaderModule>> {
        if let Some(m) = self.cache.lock().unwrap().modules.get(cache_key).cloned() {
            return Ok(m);
        }
        let compiled = Arc::new(self.compile_shader_checked(label, wgsl)?);
        let mut guard = self.cache.lock().unwrap();
        Ok(guard
            .modules
            .entry(cache_key.to_string())
            .or_insert_with(|| compiled)
            .clone())
    }

    pub fn get_or_create_bgl(
        &self,
        cache_key: &str,
        builder: impl FnOnce(&wgpu::Device) -> wgpu::BindGroupLayout,
    ) -> Arc<wgpu::BindGroupLayout> {
        if let Some(b) = self.cache.lock().unwrap().bgls.get(cache_key).cloned() {
            return b;
        }
        let created = Arc::new(builder(&self.device));
        let mut guard = self.cache.lock().unwrap();
        guard
            .bgls
            .entry(cache_key.to_string())
            .or_insert_with(|| created)
            .clone()
    }

    pub fn get_or_create_pipeline_layout(
        &self,
        cache_key: &str,
        builder: impl FnOnce(&wgpu::Device) -> wgpu::PipelineLayout,
    ) -> Arc<wgpu::PipelineLayout> {
        if let Some(pl) = self.cache.lock().unwrap().pls.get(cache_key).cloned() {
            return pl;
        }
        let created = Arc::new(builder(&self.device));
        let mut guard = self.cache.lock().unwrap();
        guard
            .pls
            .entry(cache_key.to_string())
            .or_insert_with(|| created)
            .clone()
    }

    pub fn get_or_create_pipeline(
        &self,
        cache_key: &str,
        label: &str,
        module: &wgpu::ShaderModule,
        entry_point: &str,
        layout: Option<&wgpu::PipelineLayout>,
    ) -> Result<Arc<wgpu::ComputePipeline>> {
        if let Some(p) = self.cache.lock().unwrap().pipelines.get(cache_key).cloned() {
            return Ok(p);
        }
        let created = Arc::new(self.create_compute_pipeline(label, module, entry_point, layout)?);
        let mut guard = self.cache.lock().unwrap();
        Ok(guard
            .pipelines
            .entry(cache_key.to_string())
            .or_insert_with(|| created)
            .clone())
    }

    pub fn create_uniform_buffer<T: Pod>(&self, label: &str, data: &T) -> wgpu::Buffer {
        let size = std::mem::size_of::<T>();
        debug_assert!(
            size.is_multiple_of(16),
            "Uniform buffer {label} size ({size}) must be a multiple of 16 bytes"
        );
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::bytes_of(data),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
    }

    pub fn create_storage_buffer_bytes(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }

    pub fn create_storage_buffer_zeroed(&self, label: &str, size_bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn create_compute_pipeline(
        &self,
        label: &str,
        module: &wgpu::ShaderModule,
        entry_point: &str,
        layout: Option<&wgpu::PipelineLayout>,
    ) -> Result<wgpu::ComputePipeline> {
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout,
                module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let err = pollster::block_on(self.device.pop_error_scope());
        if let Some(e) = err {
            return Err(anyhow!(
                "Compute pipeline error in {label} ({entry_point}): {e}"
            ));
        }
        Ok(pipeline)
    }

    pub fn read_buffer_bytes(&self, buffer: &wgpu::Buffer, size_bytes: u64) -> Result<Vec<u8>> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback-staging"),
            size: size_bytes.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback-encoder"),
            });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size_bytes);
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..size_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .context("GPU readback channel closed")?
            .context("Failed to map GPU staging buffer")?;

        let data = slice.get_mapped_range().to_vec();
        staging.unmap();
        Ok(data)
    }

    pub fn read_buffer_u32(&self, buffer: &wgpu::Buffer, count: usize) -> Result<Vec<u32>> {
        let bytes = self.read_buffer_bytes(buffer, (count * 4) as u64)?;
        let out: Vec<u32> = bytemuck::cast_slice(&bytes).to_vec();
        Ok(out)
    }
}

/// Unified V4 GPU render entrypoint: runs engine(s), computes zero-copy GPU framing plan,
/// executes 4-level Kawase bloom + V4 optical post-processing + `pack4x8unorm` packing,
/// and optionally exports companion flowmap & tangent normal atlases.
pub fn render_atlas_v4(ctx: &GpuContext, recipe: &Recipe) -> Result<GpuRenderV4> {
    recipe.validate()?;
    let t0 = Instant::now();
    let (atlas_w, atlas_h, tile_w, tile_h) = recipe.atlas_dimensions();

    let eng = layered::run_engine_v4(ctx, recipe, &recipe.engine)?;
    let sim_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t_frame = Instant::now();
    let plan = framing::compute_framing_plan(ctx, &eng.hdr_frames, recipe)?;
    let frame_ms = t_frame.elapsed().as_secs_f64() * 1000.0;

    let t_post = Instant::now();
    let (atlas, flowmap, normal_map) = post::process_and_pack_v4(
        ctx,
        &eng.hdr_frames,
        eng.flow_frames.as_ref(),
        &plan,
        recipe,
    )?;

    let post_ms = t_post.elapsed().as_secs_f64() * 1000.0;
    Ok(GpuRenderV4 {
        atlas,
        atlas_w,
        atlas_h,
        tile_w,
        tile_h,
        flowmap,
        normal_map,
        sim_ms,
        frame_ms,
        post_ms,
    })
}

pub fn div_ceil(n: u32, d: u32) -> u32 {
    n.div_ceil(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::{
        preset_recipe, ColorMode, CoupledBrushKeyframe, EngineConfig, GridSpec, OutputKind,
        PlaybackMode,
    };

    #[test]
    fn gpu_pipeline_cache_and_v4_engines_smoke() {
        if std::env::var_os("VFXENGINE_SKIP_GPU_TESTS").is_some() {
            return;
        }
        let gpu = GpuContext::new().expect("GPU or WARP fallback must initialize");

        // 1. Pipeline & shader cache returns identical Arc on repeat lookup
        let m1 = gpu
            .get_or_compile_shader(
                "test_cache_post",
                "post_bloom",
                include_str!("../shaders/post_bloom.wgsl"),
            )
            .expect("post_bloom.wgsl must compile");
        let m2 = gpu
            .get_or_compile_shader(
                "test_cache_post",
                "post_bloom",
                include_str!("../shaders/post_bloom.wgsl"),
            )
            .expect("cached post_bloom must return");
        assert!(
            Arc::ptr_eq(&m1, &m2),
            "Shader module cache must reuse compiled Arc"
        );

        // 2. CoupledVfx with custom gestures + Loop + flowmap + normal map + GPU framing
        let mut r_coupled = preset_recipe("coupled_sakuga_slash").expect("preset exists");
        r_coupled.grid = GridSpec::Grid2x2;
        r_coupled.atlas_size = 256;
        r_coupled.playback = PlaybackMode::Loop;
        r_coupled.post.auto_frame = true;
        r_coupled.post.trim_empty_frames = true;
        r_coupled.post.export_flowmap = true;
        r_coupled.post.export_normal_map = true;
        if let EngineConfig::CoupledVfx(ref mut c) = r_coupled.engine {
            c.sim_size = 64;
            c.substeps_per_frame = 2;
            c.pressure_iters = 8;
            c.gestures = vec![
                CoupledBrushKeyframe {
                    time: 0.0,
                    pos: [0.3, 0.7],
                    vel: [1.5, -1.2],
                    radius: 0.09,
                    ink_amount: 1.0,
                    plasma_amount: 1.0,
                    force: 1.2,
                },
                CoupledBrushKeyframe {
                    time: 0.6,
                    pos: [0.7, 0.3],
                    vel: [1.2, -1.5],
                    radius: 0.08,
                    ink_amount: 0.9,
                    plasma_amount: 1.2,
                    force: 1.1,
                },
            ];
        }
        let out_c = render_atlas_v4(&gpu, &r_coupled).expect("coupled_vfx V4 must render");
        assert_eq!(
            (out_c.atlas_w, out_c.atlas_h, out_c.tile_w, out_c.tile_h),
            (256, 256, 128, 128)
        );
        assert!(out_c.flowmap.is_some(), "flowmap must be exported");
        assert!(out_c.normal_map.is_some(), "normal_map must be exported");
        assert!(
            out_c.atlas.pixels().any(|p| p[3] > 20),
            "coupled atlas must have visible pixels"
        );

        // 3. Sim3d with cel_shading + camera rig + Loop
        let mut r_s3d = preset_recipe("sim3d_fire_explosion").expect("preset exists");
        r_s3d.grid = GridSpec::Grid2x2;
        r_s3d.atlas_size = 256;
        r_s3d.playback = PlaybackMode::Loop;
        if let EngineConfig::Sim3d(ref mut s) = r_s3d.engine {
            s.sim_size = 32;
            s.substeps_per_frame = 1;
            s.pressure_iters = 6;
            s.ray_steps = 28;
            s.shadow_steps = 4;
            s.ssaa = 1;
            s.cel_shading = true;
            s.camera_yaw = 22.0;
            s.camera_pitch = 15.0;
        }
        let out_s3d = render_atlas_v4(&gpu, &r_s3d).expect("sim3d V4 must render");
        assert!(
            out_s3d.atlas.pixels().any(|p| p[3] > 20),
            "sim3d cel atlas must have visible pixels"
        );

        // 4. Fluid2d with viscosity + Loop + bloom disabled (no bloom buffer alloc!)
        let mut r_fl = preset_recipe("fluid_burst_ink").expect("preset exists");
        r_fl.grid = GridSpec::Grid2x2;
        r_fl.atlas_size = 256;
        r_fl.playback = PlaybackMode::Loop;
        r_fl.post.bloom_strength = 0.0;
        r_fl.post.export_flowmap = true;
        if let EngineConfig::Fluid2d(ref mut f) = r_fl.engine {
            f.sim_size = 64;
            f.substeps_per_frame = 2;
            f.pressure_iters = 8;
            f.viscosity = 0.35;
        }
        let out_fl = render_atlas_v4(&gpu, &r_fl).expect("fluid2d V4 must render");
        assert!(out_fl.flowmap.is_some());
        assert!(
            out_fl.atlas.pixels().any(|p| p[3] > 20),
            "fluid2d atlas must have visible pixels"
        );

        // 5. BeamStrip (512x128 seamless horizontal tiling) + Decal (1x1 non-empty) + Custom 4x2 rectangular
        let mut r_beam = preset_recipe("energy_beam_strip").expect("preset exists");
        r_beam.atlas_size = 512;
        r_beam.output_kind = OutputKind::BeamStrip;
        let out_beam = render_atlas_v4(&gpu, &r_beam).expect("beam strip must render");
        assert_eq!((out_beam.atlas_w, out_beam.atlas_h), (512, 128));
        assert!(
            out_beam.atlas.pixels().any(|p| p[3] > 40),
            "beam strip must be visible"
        );
        // Verify horizontal seamlessness: left edge col 0 vs right edge col w-1
        let mut edge_diff_sum = 0.0f64;
        for y in 0..out_beam.atlas_h {
            let l = out_beam.atlas.get_pixel(0, y);
            let r = out_beam.atlas.get_pixel(out_beam.atlas_w - 1, y);
            for c in 0..4 {
                edge_diff_sum += (l[c] as f64 - r[c] as f64).abs();
            }
        }
        let mean_edge_diff = edge_diff_sum / (out_beam.atlas_h as f64 * 4.0);
        assert!(
            mean_edge_diff < 12.0,
            "BeamStrip left/right seam too large: mean_edge_diff={mean_edge_diff:.2}"
        );

        let mut r_decal = preset_recipe("arcane_rune_decal").expect("preset exists");
        r_decal.atlas_size = 256;
        r_decal.output_kind = OutputKind::Decal;
        let out_decal = render_atlas_v4(&gpu, &r_decal).expect("decal must render");
        assert_eq!((out_decal.atlas_w, out_decal.atlas_h), (256, 256));
        assert!(
            out_decal.atlas.pixels().any(|p| p[3] > 40),
            "1x1 decal must not be blank"
        );

        // 6. Volumetric3d Loop + Tintable peak normalization + rectangular Custom 4x2
        let mut r_vol = preset_recipe("tintable_smoke_puff").expect("preset exists");
        r_vol.grid = GridSpec::Custom { cols: 4, rows: 2 };
        r_vol.atlas_size = 512;
        r_vol.playback = PlaybackMode::Loop;
        r_vol.color_mode = ColorMode::Tintable;
        if let EngineConfig::Volumetric3d(ref mut v) = r_vol.engine {
            v.ray_steps = 24;
            v.shadow_steps = 4;
            v.ssaa = 1;
        }
        let out_vol = render_atlas_v4(&gpu, &r_vol).expect("volumetric3d V4 must render");
        assert_eq!(
            (
                out_vol.atlas_w,
                out_vol.atlas_h,
                out_vol.tile_w,
                out_vol.tile_h
            ),
            (512, 256, 128, 128)
        );
        let max_rgb = out_vol
            .atlas
            .pixels()
            .filter(|p| p[3] > 40)
            .map(|p| p[0].max(p[1]).max(p[2]))
            .max()
            .unwrap_or(0);
        assert!(
            max_rgb >= 210,
            "Tintable peak normalization should lift peak brightness near white, got max_rgb={max_rgb}"
        );
    }
}
