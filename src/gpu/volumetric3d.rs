use crate::gpu::{div_ceil, EngineOutput, GpuContext, VFX_PRELUDE_WGSL};
use crate::recipe::{pack_palette, Recipe, Volumetric3dConfig};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};

const VOL3D_WGSL: &str = include_str!("../shaders/volumetric3d.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VolUniform {
    dims: [u32; 4],
    counts: [u32; 4],
    flags: [f32; 4],
    phys0: [f32; 4],
    phys1: [f32; 4],
    light: [f32; 4],
    palette: [[f32; 4]; 6],
}

pub fn run_v4(gpu: &GpuContext, recipe: &Recipe, cfg: &Volumetric3dConfig) -> Result<EngineOutput> {
    const _: () = assert!(std::mem::size_of::<VolUniform>().is_multiple_of(16));

    let module = gpu.get_or_compile_shader(
        "volumetric3d_v4",
        "volumetric3d",
        &format!("{VFX_PRELUDE_WGSL}\n{VOL3D_WGSL}"),
    )?;
    let pipeline = gpu.get_or_create_pipeline(
        "volumetric3d_v4_main",
        "volumetric3d",
        &module,
        "cs_main",
        None,
    )?;

    let (_, _, tile_w, tile_h) = recipe.atlas_dimensions();
    let cell = tile_w.max(tile_h);
    let frame_count = recipe.effective_frame_count();
    let out_bytes = (frame_count as u64) * (tile_w as u64) * (tile_h as u64) * 16;
    let out_frames = gpu.create_storage_buffer_zeroed("vol3d_out_frames", out_bytes);

    let (palette, pal_count) = pack_palette(&recipe.palette);
    let mut uni = VolUniform {
        dims: [
            cell,
            frame_count,
            cfg.archetype.as_u32(),
            if recipe.playback.is_looping() { 1 } else { 0 },
        ],
        counts: [
            cfg.ray_steps.clamp(16, 128),
            cfg.shadow_steps.clamp(2, 16),
            cfg.ssaa.clamp(1, 3),
            pal_count,
        ],
        flags: [
            if cfg.use_blackbody { 1.0 } else { 0.0 },
            recipe.seed as f32,
            recipe.post.border_margin,
            0.0,
        ],
        phys0: [
            cfg.density_scale,
            cfg.emission_strength,
            cfg.heat_decay,
            cfg.expansion,
        ],
        phys1: [
            cfg.rise_speed,
            cfg.turbulence_amp,
            cfg.turbulence_freq,
            cfg.warp_strength,
        ],
        light: [
            cfg.erosion_softness,
            cfg.light_dir[0],
            cfg.light_dir[1],
            cfg.light_dir[2],
        ],
        palette,
    };
    let uni_buf = gpu.create_uniform_buffer("vol3d_uni", &uni);

    let bgl = pipeline.get_bind_group_layout(0);
    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("vol3d-bg"),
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

    // Chunk dispatches into 4 frames per submit to prevent Windows DX12 2s TDR timeouts!
    let chunk_size = 4u32;
    let wg_x = div_ceil(tile_w, 8);
    let wg_y = div_ceil(tile_h, 8);
    let mut start = 0u32;
    while start < frame_count {
        let count = (frame_count - start).min(chunk_size);
        uni.flags[3] = start as f32;
        gpu.queue
            .write_buffer(&uni_buf, 0, bytemuck::bytes_of(&uni));

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vol3d-chunk-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vol3d-chunk-pass"),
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
