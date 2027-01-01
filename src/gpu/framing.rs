use crate::gpu::{div_ceil, GpuContext};
use crate::recipe::Recipe;
use anyhow::Result;
use bytemuck::{Pod, Zeroable};

const FRAMING_REDUCE_WGSL: &str = r#"
struct ReduceParams {
    // x: tile_w, y: tile_h, z: frames, w: unused
    dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var<storage, read> src_hdr: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out_stats: array<atomic<u32>>;

var<workgroup> wg_min_x: atomic<u32>;
var<workgroup> wg_max_x: atomic<u32>;
var<workgroup> wg_min_y: atomic<u32>;
var<workgroup> wg_max_y: atomic<u32>;
var<workgroup> wg_found: atomic<u32>;
var<workgroup> wg_active: atomic<u32>;

@compute @workgroup_size(8, 8, 1)
fn cs_reduce(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let tw = params.dims.x;
    let th = params.dims.y;
    let frames = params.dims.z;

    if (lidx == 0u) {
        atomicStore(&wg_min_x, tw);
        atomicStore(&wg_max_x, 0u);
        atomicStore(&wg_min_y, th);
        atomicStore(&wg_max_y, 0u);
        atomicStore(&wg_found, 0u);
        atomicStore(&wg_active, 0u);
    }
    workgroupBarrier();

    let in_bounds = gid.x < tw && gid.y < th && gid.z < frames;
    if (in_bounds) {
        let idx = gid.z * tw * th + gid.y * tw + gid.x;
        let a = src_hdr[idx].a;
        if (a > 0.025) {
            atomicStore(&wg_active, 1u);
        }
        if (a > 0.03) {
            atomicMin(&wg_min_x, gid.x);
            atomicMax(&wg_max_x, gid.x);
            atomicMin(&wg_min_y, gid.y);
            atomicMax(&wg_max_y, gid.y);
            atomicStore(&wg_found, 1u);
        }
    }
    workgroupBarrier();

    if (lidx == 0u && gid.z < frames) {
        if (atomicLoad(&wg_active) != 0u) {
            atomicStore(&out_stats[5u + gid.z], 1u);
        }
        if (atomicLoad(&wg_found) != 0u) {
            atomicMin(&out_stats[0], atomicLoad(&wg_min_x));
            atomicMax(&out_stats[1], atomicLoad(&wg_max_x));
            atomicMin(&out_stats[2], atomicLoad(&wg_min_y));
            atomicMax(&out_stats[3], atomicLoad(&wg_max_y));
            atomicStore(&out_stats[4], 1u);
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReduceUniform {
    dims: [u32; 4],
}

/// Lightweight GPU framing & temporal-trim transform plan (fused into `post_bloom.wgsl`).
#[derive(Debug, Clone, Copy)]
pub struct FramingPlan {
    pub scale: f32,
    pub cx: f32,
    pub cy: f32,
    pub trim_start: f32,
    pub trim_end: f32,
    pub active_transform: bool,
    pub active_trim: bool,
}

impl FramingPlan {
    pub fn identity(frames: u32) -> Self {
        Self {
            scale: 1.0,
            cx: 0.5,
            cy: 0.5,
            trim_start: 0.0,
            trim_end: frames.saturating_sub(1) as f32,
            active_transform: false,
            active_trim: false,
        }
    }

    pub fn needs_resample(&self) -> bool {
        self.active_transform || self.active_trim
    }
}

/// Computes a GPU-accelerated global union bbox & active-frame trim plan with only ~280 bytes
/// of readback instead of reading back 64 MB of HDR float4s.
pub fn compute_framing_plan(
    gpu: &GpuContext,
    hdr_buf: &wgpu::Buffer,
    recipe: &Recipe,
) -> Result<FramingPlan> {
    let frames = recipe.effective_frame_count();
    if (!recipe.post.auto_frame && !recipe.post.trim_empty_frames)
        || recipe.output_kind.is_strip()
    {
        return Ok(FramingPlan::identity(frames));
    }

    let (_, _, tile_w, tile_h) = recipe.atlas_dimensions();
    let module = gpu.get_or_compile_shader("framing_reduce", "framing_reduce", FRAMING_REDUCE_WGSL)?;
    let bgl = gpu.get_or_create_bgl("framing_reduce_bgl", |dev| {
        dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("framing-reduce-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    });
    let pl = gpu.get_or_create_pipeline_layout("framing_reduce_pl", |dev| {
        dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("framing-reduce-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        })
    });
    let pipe = gpu.get_or_create_pipeline(
        "framing_reduce_cs",
        "framing_reduce",
        &module,
        "cs_reduce",
        Some(&pl),
    )?;

    let stats_len = (5 + frames as usize).max(8);
    let mut init_stats = vec![0u32; stats_len];
    init_stats[0] = tile_w; // min_x
    init_stats[2] = tile_h; // min_y

    let stats_buf =
        gpu.create_storage_buffer_bytes("framing_stats", bytemuck::cast_slice(&init_stats));
    let uni = ReduceUniform {
        dims: [tile_w, tile_h, frames, 0],
    };
    let uni_buf = gpu.create_uniform_buffer("framing_uni", &uni);

    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("framing-reduce-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uni_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: hdr_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: stats_buf.as_entire_binding(),
            },
        ],
    });

    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("framing-reduce-enc"),
        });
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("framing-reduce-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(div_ceil(tile_w, 8), div_ceil(tile_h, 8), frames);
    }
    gpu.queue.submit(std::iter::once(enc.finish()));

    let stats = gpu.read_buffer_u32(&stats_buf, stats_len)?;
    let mut plan = FramingPlan::identity(frames);

    // 1. Active frame trimming
    if recipe.post.trim_empty_frames && frames >= 6 {
        let active = &stats[5..5 + frames as usize];
        if let (Some(first), Some(last)) = (
            active.iter().position(|&v| v != 0),
            active.iter().rposition(|&v| v != 0),
        ) {
            let start = first.saturating_sub(1);
            let end = (last + 1).min(frames as usize - 1);
            if (start > 0 || end + 1 < frames as usize) && end > start + 2 {
                plan.trim_start = start as f32;
                plan.trim_end = end as f32;
                plan.active_trim = true;
            }
        }
    }

    // 2. Global union-bbox auto-framing (uniform scale & center shift across all frames)
    if recipe.post.auto_frame && stats[4] != 0 {
        let min_x = stats[0];
        let max_x = stats[1];
        let min_y = stats[2];
        let max_y = stats[3];
        if max_x > min_x && max_y > min_y {
            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            let extent = bw.max(bh);
            let ref_dim = (tile_w.min(tile_h)) as f32;
            let max_safe_fill = (1.0 - recipe.post.border_margin * 2.1).clamp(0.55, 0.90);
            let desired = recipe.post.target_fill.clamp(0.5, max_safe_fill);
            let target_px = ref_dim * desired;
            let scale = (target_px / extent).clamp(0.65, 2.2);
            let cx_norm = (0.5 * (min_x + max_x) as f32 + 0.5) / tile_w as f32;
            let cy_norm = (0.5 * (min_y + max_y) as f32 + 0.5) / tile_h as f32;

            let needs_transform = (scale - 1.0).abs() > 0.04
                || (cx_norm - 0.5).abs() > 0.03
                || (cy_norm - 0.5).abs() > 0.03;

            if needs_transform {
                plan.scale = scale;
                plan.cx = cx_norm;
                plan.cy = cy_norm;
                plan.active_transform = true;
            }
        }
    }

    Ok(plan)
}

