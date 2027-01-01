use crate::gpu::{div_ceil, EngineOutput, GpuContext, VFX_PRELUDE_WGSL};
use crate::recipe::{pack_palette, FieldVfxConfig, OutputKind, Recipe};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};

const FIELD_WGSL: &str = include_str!("../shaders/field_vfx.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FieldUniform {
    dims: [u32; 4],
    counts: [u32; 4],
    meta: [f32; 4],
    shape0: [f32; 4],
    shape1: [f32; 4],
    shape2: [f32; 4],
    palette: [[f32; 4]; 6],
}

pub fn run_v4(gpu: &GpuContext, recipe: &Recipe, cfg: &FieldVfxConfig) -> Result<EngineOutput> {
    const _: () = assert!(std::mem::size_of::<FieldUniform>() % 16 == 0);

    let module = gpu.get_or_compile_shader(
        "field_vfx_v4",
        "field_vfx",
        &format!("{VFX_PRELUDE_WGSL}\n{FIELD_WGSL}"),
    )?;
    let pipeline = gpu.get_or_create_pipeline(
        "field_vfx_v4_main",
        "field_vfx",
        &module,
        "cs_main",
        None,
    )?;

    let (_, _, tile_w, tile_h) = recipe.atlas_dimensions();
    let frame_count = recipe.effective_frame_count();
    let out_bytes = (frame_count as u64) * (tile_w as u64) * (tile_h as u64) * 16;
    let out_frames = gpu.create_storage_buffer_zeroed("field_out_frames", out_bytes);

    let mut strip_flags = 0u32;
    if recipe.output_kind.is_strip() {
        strip_flags |= 1;
    }
    if matches!(recipe.output_kind, OutputKind::TrailStrip) {
        strip_flags |= 2;
    }

    let (palette, pal_count) = pack_palette(&recipe.palette);
    let mut uni = FieldUniform {
        dims: [
            tile_w,
            frame_count,
            cfg.archetype.as_u32(),
            if recipe.playback.is_looping() { 1 } else { 0 },
        ],
        counts: [
            cfg.ssaa.clamp(1, 3),
            cfg.motion_blur_samples.clamp(1, 5),
            pal_count,
            strip_flags,
        ],
        meta: [
            recipe.seed as f32,
            recipe.post.border_margin,
            cfg.attack,
            cfg.decay,
        ],
        shape0: [
            cfg.warp_strength,
            cfg.warp_scale,
            cfg.turbulence,
            cfg.erosion_softness,
        ],
        shape1: [
            cfg.core_hotness,
            cfg.thickness,
            cfg.arc_span_deg,
            cfg.swirl,
        ],
        shape2: [cfg.lobe_count, tile_w as f32, tile_h as f32, 0.0],
        palette,
    };
    let uni_buf = gpu.create_uniform_buffer("field_uni", &uni);

    let bgl = pipeline.get_bind_group_layout(0);
    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("field-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uni_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out_frames.as_entire_binding(),
            },
        ],
    });

    // Chunk dispatches into 8 frames per submit to avoid Windows DX12 TDR timeouts
    let chunk_size = 8u32;
    let wg_x = div_ceil(tile_w, 8);
    let wg_y = div_ceil(tile_h, 8);
    let mut start = 0u32;
    while start < frame_count {
        let count = (frame_count - start).min(chunk_size);
        uni.shape2[3] = start as f32;
        gpu.queue.write_buffer(&uni_buf, 0, bytemuck::bytes_of(&uni));

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("field-chunk-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("field-chunk-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, count);
        }
        gpu.queue.submit(std::iter::once(enc.finish()));
        start += count;
    }

    gpu.device.poll(wgpu::Maintain::Wait);
    Ok(EngineOutput {
        hdr_frames: out_frames,
        flow_frames: None,
    })
}
