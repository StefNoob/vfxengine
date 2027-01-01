use crate::gpu::framing::FramingPlan;
use crate::gpu::{div_ceil, DynamicUniformRing, GpuContext};
use crate::recipe::{ColorMode, EngineConfig, Recipe, StyleMode};
use anyhow::{anyhow, Result};
use bytemuck::{Pod, Zeroable};
use image::RgbaImage;
use std::sync::Arc;

const POST_WGSL: &str = include_str!("../shaders/post_bloom.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostUniform {
    dims: [u32; 4],
    atlas_info: [u32; 4],
    modes: [u32; 4],
    vals0: [f32; 4],
    vals1: [f32; 4],
    frame_xf: [f32; 4],
    pass_dims: [f32; 4],
    shadow_tint: [f32; 4],
}

struct PostPipelines {
    bgl: Arc<wgpu::BindGroupLayout>,
    p_frame: Arc<wgpu::ComputePipeline>,
    p_prefilter: Arc<wgpu::ComputePipeline>,
    p_down: Arc<wgpu::ComputePipeline>,
    p_up: Arc<wgpu::ComputePipeline>,
    p_peak: Arc<wgpu::ComputePipeline>,
    p_comp: Arc<wgpu::ComputePipeline>,
    p_normal: Arc<wgpu::ComputePipeline>,
    p_flow: Arc<wgpu::ComputePipeline>,
}

fn get_post_pipelines(gpu: &GpuContext) -> Result<PostPipelines> {
    const _: () = assert!(std::mem::size_of::<PostUniform>().is_multiple_of(16));
    let module = gpu.get_or_compile_shader("post_bloom_v4", "post_bloom", POST_WGSL)?;

    let bgl = gpu.get_or_create_bgl("post_v4_bgl", |dev| {
        dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post-v4-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<PostUniform>() as u64,
                        ),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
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

    let pl = gpu.get_or_create_pipeline_layout("post_v4_pl", |dev| {
        dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post-v4-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        })
    });

    Ok(PostPipelines {
        bgl,
        p_frame: gpu.get_or_create_pipeline(
            "post_v4_frame",
            "post",
            &module,
            "cs_framing_resample",
            Some(&pl),
        )?,
        p_prefilter: gpu.get_or_create_pipeline(
            "post_v4_pre",
            "post",
            &module,
            "cs_bloom_prefilter",
            Some(&pl),
        )?,
        p_down: gpu.get_or_create_pipeline(
            "post_v4_down",
            "post",
            &module,
            "cs_kawase_down",
            Some(&pl),
        )?,
        p_up: gpu.get_or_create_pipeline(
            "post_v4_up",
            "post",
            &module,
            "cs_kawase_up",
            Some(&pl),
        )?,
        p_peak: gpu.get_or_create_pipeline(
            "post_v4_peak",
            "post",
            &module,
            "cs_tintable_peak",
            Some(&pl),
        )?,
        p_comp: gpu.get_or_create_pipeline(
            "post_v4_comp",
            "post",
            &module,
            "cs_composite_pack",
            Some(&pl),
        )?,
        p_normal: gpu.get_or_create_pipeline(
            "post_v4_norm",
            "post",
            &module,
            "cs_pack_normal_atlas",
            Some(&pl),
        )?,
        p_flow: gpu.get_or_create_pipeline(
            "post_v4_flow",
            "post",
            &module,
            "cs_pack_flow_atlas",
            Some(&pl),
        )?,
    })
}

/// Derives a harmonious dark ink rim color from the recipe's shadow config or darkest palette stop.
fn derive_shadow_ink_tint(recipe: &Recipe) -> [f32; 3] {
    if let EngineConfig::CoupledVfx(ref c) = recipe.engine {
        return [
            (c.hue_shift_shadow[0] * 0.72).clamp(0.02, 0.22),
            (c.hue_shift_shadow[1] * 0.72).clamp(0.02, 0.22),
            (c.hue_shift_shadow[2] * 0.72).clamp(0.02, 0.26),
        ];
    }
    if let Some(first) = recipe.palette.first() {
        let c = first.color;
        let lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let target_lum = if matches!(recipe.style, StyleMode::PainterlyInk) {
            0.045
        } else {
            0.065
        };
        let scale = if lum > 0.01 {
            (target_lum / lum).min(0.35)
        } else {
            0.25
        };
        return [
            (c[0] * scale).clamp(0.02, 0.16),
            (c[1] * scale).clamp(0.02, 0.16),
            (c[2] * scale).clamp(0.02, 0.18),
        ];
    }
    if matches!(recipe.style, StyleMode::PainterlyInk) {
        [0.03, 0.03, 0.05]
    } else {
        [0.04, 0.05, 0.11]
    }
}

fn build_base_uniform(recipe: &Recipe, plan: &FramingPlan, use_bloom: bool) -> PostUniform {
    let (cols, rows) = recipe.effective_dims();
    let frames = cols * rows;
    let (atlas_w, atlas_h, tile_w, tile_h) = recipe.atlas_dimensions();
    let mut flags = 0u32;
    if recipe.output_kind.is_strip() {
        flags |= 1;
    }
    if matches!(recipe.color_mode, ColorMode::Tintable) {
        flags |= 2;
    }
    if use_bloom {
        flags |= 4;
    }
    let radius = recipe.post.bloom_radius.clamp(1, 16);
    let kawase_offset = 0.75 + (radius as f32) * 0.14;
    let ink_tint = derive_shadow_ink_tint(recipe);

    PostUniform {
        dims: [tile_w, tile_h, cols, rows],
        atlas_info: [atlas_w, atlas_h, frames, flags],
        modes: [
            radius,
            recipe.post.tonemap.as_u32(),
            recipe.blend.as_u32(),
            recipe.style.as_u32(),
        ],
        vals0: [
            recipe.post.bloom_threshold,
            recipe.post.bloom_strength,
            recipe.post.exposure,
            recipe.post.border_margin,
        ],
        vals1: [
            recipe.post.alpha_gamma,
            recipe.post.effective_ink_rim(recipe.style),
            recipe.post.effective_cel_bands(recipe.style),
            kawase_offset,
        ],
        frame_xf: [
            1.0 / plan.scale.max(0.05),
            plan.cx,
            plan.cy,
            plan.trim_start,
        ],
        pass_dims: [plan.trim_end, tile_w as f32, tile_h as f32, tile_w as f32],
        shadow_tint: [ink_tint[0], ink_tint[1], ink_tint[2], tile_h as f32],
    }
}

fn rgba_image_from_packed_u32_bytes(
    gpu: &GpuContext,
    buf: &wgpu::Buffer,
    atlas_w: u32,
    atlas_h: u32,
) -> Result<RgbaImage> {
    let byte_len = (atlas_w as u64) * (atlas_h as u64) * 4;
    let bytes = gpu.read_buffer_bytes(buf, byte_len)?;
    RgbaImage::from_raw(atlas_w, atlas_h, bytes).ok_or_else(|| {
        anyhow!("Failed to construct {atlas_w}x{atlas_h} RgbaImage from GPU u32 pack")
    })
}

/// V4 Post-Processing & Packing:
/// Fuses GPU framing resample, 4-level Kawase bloom pyramid (allocated only when enabled),
/// Tintable peak normalization, true unpremultiply, 8-tap Sobel ink rim, IGN dithering,
/// `pack4x8unorm` u32 atlas readback (4x smaller), and optional flowmap + tangent normal atlases.
pub fn process_and_pack_v4(
    gpu: &GpuContext,
    hdr_frames: &wgpu::Buffer,
    flow_frames: Option<&wgpu::Buffer>,
    plan: &FramingPlan,
    recipe: &Recipe,
) -> Result<(RgbaImage, Option<RgbaImage>, Option<RgbaImage>)> {
    let pipes = get_post_pipelines(gpu)?;
    let frames = recipe.effective_frame_count();
    let (atlas_w, atlas_h, tile_w, tile_h) = recipe.atlas_dimensions();

    let use_bloom = recipe.post.bloom_strength > 0.001;
    let is_tintable = matches!(recipe.color_mode, ColorMode::Tintable);
    let need_flow = recipe.post.export_flowmap;
    let need_normal = recipe.post.export_normal_map;

    let frames_bytes = (frames as u64) * (tile_w as u64) * (tile_h as u64) * 16;
    let atlas_u32_bytes = (atlas_w as u64) * (atlas_h as u64) * 4;

    let dummy_ro = gpu.create_storage_buffer_zeroed("post_dummy_ro", 16);
    let dummy_rw = gpu.create_storage_buffer_zeroed("post_dummy_rw", 16);
    let out_atlas = gpu.create_storage_buffer_zeroed("out_atlas_u32", atlas_u32_bytes);
    let peak_buf = gpu.create_storage_buffer_zeroed("post_peak_u32", 16);

    let framed_hdr_opt = if plan.needs_resample() {
        Some(gpu.create_storage_buffer_zeroed("post_framed_hdr", frames_bytes))
    } else {
        None
    };
    let framed_flow_opt = if need_flow && plan.needs_resample() && flow_frames.is_some() {
        Some(gpu.create_storage_buffer_zeroed("post_framed_flow", frames_bytes))
    } else {
        None
    };

    // Allocate 4-level Kawase pyramid ONLY when bloom is active (saves 100% VRAM when disabled!)
    let m0_w = (tile_w / 2).max(1);
    let m0_h = (tile_h / 2).max(1);
    let m1_w = (m0_w / 2).max(1);
    let m1_h = (m0_h / 2).max(1);
    let m2_w = (m1_w / 2).max(1);
    let m2_h = (m1_h / 2).max(1);
    let m3_w = (m2_w / 2).max(1);
    let m3_h = (m2_h / 2).max(1);

    let bloom_bufs = if use_bloom {
        let f64 = frames as u64;
        Some((
            gpu.create_storage_buffer_zeroed("bloom_m0", f64 * (m0_w as u64) * (m0_h as u64) * 16),
            gpu.create_storage_buffer_zeroed("bloom_m1", f64 * (m1_w as u64) * (m1_h as u64) * 16),
            gpu.create_storage_buffer_zeroed("bloom_m2", f64 * (m2_w as u64) * (m2_h as u64) * 16),
            gpu.create_storage_buffer_zeroed("bloom_m3", f64 * (m3_w as u64) * (m3_h as u64) * 16),
            gpu.create_storage_buffer_zeroed("bloom_u2", f64 * (m2_w as u64) * (m2_h as u64) * 16),
            gpu.create_storage_buffer_zeroed("bloom_u1", f64 * (m1_w as u64) * (m1_h as u64) * 16),
            gpu.create_storage_buffer_zeroed("bloom_u0", f64 * (m0_w as u64) * (m0_h as u64) * 16),
        ))
    } else {
        None
    };

    let flow_atlas_opt = if need_flow {
        Some(gpu.create_storage_buffer_zeroed("out_flow_u32", atlas_u32_bytes))
    } else {
        None
    };
    let normal_atlas_opt = if need_normal {
        Some(gpu.create_storage_buffer_zeroed("out_normal_u32", atlas_u32_bytes))
    } else {
        None
    };

    let mut ring = DynamicUniformRing::new::<PostUniform>(gpu, "post_v4_ring", 16);
    let base_uni = build_base_uniform(recipe, plan, use_bloom);

    // Pre-populate all pass uniform offsets before encoding into ONE CommandEncoder!
    let off_frame_hdr = if framed_hdr_opt.is_some() {
        Some(ring.push(&base_uni))
    } else {
        None
    };
    let off_frame_flow = if framed_flow_opt.is_some() {
        Some(ring.push(&base_uni))
    } else {
        None
    };

    let bloom_offs = if use_bloom {
        let mut u_pre = base_uni;
        u_pre.pass_dims = [plan.trim_end, tile_w as f32, tile_h as f32, m0_w as f32];
        u_pre.shadow_tint[3] = m0_h as f32;

        let mut u_d1 = base_uni;
        u_d1.pass_dims = [plan.trim_end, m0_w as f32, m0_h as f32, m1_w as f32];
        u_d1.shadow_tint[3] = m1_h as f32;

        let mut u_d2 = base_uni;
        u_d2.pass_dims = [plan.trim_end, m1_w as f32, m1_h as f32, m2_w as f32];
        u_d2.shadow_tint[3] = m2_h as f32;

        let mut u_d3 = base_uni;
        u_d3.pass_dims = [plan.trim_end, m2_w as f32, m2_h as f32, m3_w as f32];
        u_d3.shadow_tint[3] = m3_h as f32;

        let mut u_u2 = base_uni;
        u_u2.pass_dims = [plan.trim_end, m3_w as f32, m3_h as f32, m2_w as f32];
        u_u2.shadow_tint[3] = m2_h as f32;

        let mut u_u1 = base_uni;
        u_u1.pass_dims = [plan.trim_end, m2_w as f32, m2_h as f32, m1_w as f32];
        u_u1.shadow_tint[3] = m1_h as f32;

        let mut u_u0 = base_uni;
        u_u0.pass_dims = [plan.trim_end, m1_w as f32, m1_h as f32, m0_w as f32];
        u_u0.shadow_tint[3] = m0_h as f32;

        Some((
            ring.push(&u_pre),
            ring.push(&u_d1),
            ring.push(&u_d2),
            ring.push(&u_d3),
            ring.push(&u_u2),
            ring.push(&u_u1),
            ring.push(&u_u0),
        ))
    } else {
        None
    };

    let mut u_comp = base_uni;
    if use_bloom {
        u_comp.pass_dims[1] = m0_w as f32;
        u_comp.pass_dims[2] = m0_h as f32;
    }
    let off_peak = if is_tintable {
        Some(ring.push(&u_comp))
    } else {
        None
    };
    let off_comp = ring.push(&u_comp);

    let off_normal = if need_normal {
        Some(ring.push(&base_uni))
    } else {
        None
    };
    let off_flow = if need_flow {
        let mut u_fl = base_uni;
        if flow_frames.is_none() {
            u_fl.atlas_info[3] |= 8; // synthesize optical flow fallback
        }
        Some(ring.push(&u_fl))
    } else {
        None
    };

    ring.upload(&gpu.queue);

    let make_bg =
        |sa: &wgpu::Buffer, sb: &wgpu::Buffer, df4: &wgpu::Buffer, du32: &wgpu::Buffer| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("post-v4-bg"),
                layout: &pipes.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: ring.binding_resource(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: sa.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: df4.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: du32.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: peak_buf.as_entire_binding(),
                    },
                ],
            })
        };

    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("post-v4-enc"),
        });

    let dispatch_pass = |enc: &mut wgpu::CommandEncoder,
                         pipe: &wgpu::ComputePipeline,
                         bg: &wgpu::BindGroup,
                         off: u32,
                         w: u32,
                         h: u32| {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("post-v4-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[off]);
        pass.dispatch_workgroups(div_ceil(w, 8), div_ceil(h, 8), frames);
    };

    // 0. Optional GPU framing resample
    let active_hdr: &wgpu::Buffer =
        if let (Some(ref fhdr), Some(off)) = (&framed_hdr_opt, off_frame_hdr) {
            let bg = make_bg(hdr_frames, &dummy_ro, fhdr, &out_atlas);
            dispatch_pass(&mut enc, &pipes.p_frame, &bg, off, tile_w, tile_h);
            fhdr
        } else {
            hdr_frames
        };

    let active_flow: Option<&wgpu::Buffer> = if let (Some(src_fl), Some(ref ffl), Some(off)) =
        (flow_frames, &framed_flow_opt, off_frame_flow)
    {
        let bg = make_bg(src_fl, &dummy_ro, ffl, &out_atlas);
        dispatch_pass(&mut enc, &pipes.p_frame, &bg, off, tile_w, tile_h);
        Some(ffl)
    } else {
        flow_frames
    };

    // 1. Optional 4-level Kawase bloom pyramid
    let bloom_src: &wgpu::Buffer = if let (
        Some((ref m0, ref m1, ref m2, ref m3, ref u2, ref u1, ref u0)),
        Some((o_pre, o_d1, o_d2, o_d3, o_u2, o_u1, o_u0)),
    ) = (&bloom_bufs, bloom_offs)
    {
        let bg_pre = make_bg(active_hdr, &dummy_ro, m0, &out_atlas);
        dispatch_pass(&mut enc, &pipes.p_prefilter, &bg_pre, o_pre, m0_w, m0_h);

        let bg_d1 = make_bg(m0, &dummy_ro, m1, &out_atlas);
        dispatch_pass(&mut enc, &pipes.p_down, &bg_d1, o_d1, m1_w, m1_h);

        let bg_d2 = make_bg(m1, &dummy_ro, m2, &out_atlas);
        dispatch_pass(&mut enc, &pipes.p_down, &bg_d2, o_d2, m2_w, m2_h);

        let bg_d3 = make_bg(m2, &dummy_ro, m3, &out_atlas);
        dispatch_pass(&mut enc, &pipes.p_down, &bg_d3, o_d3, m3_w, m3_h);

        let bg_u2 = make_bg(m3, m2, u2, &out_atlas);
        dispatch_pass(&mut enc, &pipes.p_up, &bg_u2, o_u2, m2_w, m2_h);

        let bg_u1 = make_bg(u2, m1, u1, &out_atlas);
        dispatch_pass(&mut enc, &pipes.p_up, &bg_u1, o_u1, m1_w, m1_h);

        let bg_u0 = make_bg(u1, m0, u0, &out_atlas);
        dispatch_pass(&mut enc, &pipes.p_up, &bg_u0, o_u0, m0_w, m0_h);
        u0
    } else {
        &dummy_ro
    };

    // 2. Optional Tintable GPU peak luminance reduction
    if let Some(off) = off_peak {
        let bg_pk = make_bg(active_hdr, bloom_src, &dummy_rw, &out_atlas);
        dispatch_pass(&mut enc, &pipes.p_peak, &bg_pk, off, tile_w, tile_h);
    }

    // 3. Final composite & pack into u32 RGBA8 atlas
    let bg_comp = make_bg(active_hdr, bloom_src, &dummy_rw, &out_atlas);
    dispatch_pass(&mut enc, &pipes.p_comp, &bg_comp, off_comp, tile_w, tile_h);

    // 4. Optional companion tangent normal atlas
    if let (Some(ref nbuf), Some(off)) = (&normal_atlas_opt, off_normal) {
        let bg_n = make_bg(active_hdr, &dummy_ro, &dummy_rw, nbuf);
        dispatch_pass(&mut enc, &pipes.p_normal, &bg_n, off, tile_w, tile_h);
    }

    // 5. Optional companion flowmap atlas
    if let (Some(ref fbuf), Some(off)) = (&flow_atlas_opt, off_flow) {
        let fl_in = active_flow.unwrap_or(&dummy_ro);
        let bg_f = make_bg(active_hdr, fl_in, &dummy_rw, fbuf);
        dispatch_pass(&mut enc, &pipes.p_flow, &bg_f, off, tile_w, tile_h);
    }

    gpu.queue.submit(std::iter::once(enc.finish()));

    let atlas = rgba_image_from_packed_u32_bytes(gpu, &out_atlas, atlas_w, atlas_h)?;
    let flowmap = match flow_atlas_opt {
        Some(ref fb) => Some(rgba_image_from_packed_u32_bytes(gpu, fb, atlas_w, atlas_h)?),
        None => None,
    };
    let normal_map = match normal_atlas_opt {
        Some(ref nb) => Some(rgba_image_from_packed_u32_bytes(gpu, nb, atlas_w, atlas_h)?),
        None => None,
    };

    Ok((atlas, flowmap, normal_map))
}
