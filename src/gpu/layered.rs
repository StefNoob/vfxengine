use crate::gpu::{
    coupled_vfx, custom_wgsl, div_ceil, field_vfx, fluid2d, sim3d, volumetric3d, EngineOutput,
    GpuContext,
};
use crate::recipe::{EngineConfig, LayeredConfig, Recipe};
use anyhow::{anyhow, Result};
use bytemuck::{Pod, Zeroable};

const COMPOSE_WGSL: &str = include_str!("../shaders/layer_compose.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ComposeUniform {
    dims: [u32; 4],
    xform0: [f32; 4],
    xform1: [f32; 4],
}

pub fn run_engine_v4(
    gpu: &GpuContext,
    recipe: &Recipe,
    engine: &EngineConfig,
) -> Result<EngineOutput> {
    match engine {
        EngineConfig::Fluid2d(cfg) => fluid2d::run_v4(gpu, recipe, cfg),
        EngineConfig::Sim3d(cfg) => sim3d::run_v4(gpu, recipe, cfg),
        EngineConfig::Volumetric3d(cfg) => volumetric3d::run_v4(gpu, recipe, cfg),
        EngineConfig::FieldVfx(cfg) => field_vfx::run_v4(gpu, recipe, cfg),
        EngineConfig::CustomWgsl(cfg) => custom_wgsl::run_v4(gpu, recipe, cfg),
        EngineConfig::Layered(cfg) => run_v4(gpu, recipe, cfg),
        EngineConfig::CoupledVfx(cfg) => coupled_vfx::run_v4(gpu, recipe, cfg),
    }
}

pub fn run_v4(gpu: &GpuContext, recipe: &Recipe, cfg: &LayeredConfig) -> Result<EngineOutput> {
    const _: () = assert!(std::mem::size_of::<ComposeUniform>().is_multiple_of(16));

    if cfg.layers.is_empty() {
        return Err(anyhow!("Layered engine requires at least one layer"));
    }

    let module = gpu.get_or_compile_shader("layer_compose_v4", "layer_compose", COMPOSE_WGSL)?;
    let pipeline = gpu.get_or_create_pipeline(
        "layer_compose_v4_cs",
        "layer_compose",
        &module,
        "cs_compose",
        None,
    )?;
    let bgl = pipeline.get_bind_group_layout(0);

    let (_, _, tile_w, tile_h) = recipe.atlas_dimensions();
    let frame_count = recipe.effective_frame_count();
    let bytes = (frame_count as u64) * (tile_w as u64) * (tile_h as u64) * 16;

    let mut acc_a = gpu.create_storage_buffer_zeroed("layer_acc_a", bytes);
    let mut acc_b = gpu.create_storage_buffer_zeroed("layer_acc_b", bytes);
    let mut captured_flow: Option<wgpu::Buffer> = None;
    let wg_x = div_ceil(tile_w, 8);
    let wg_y = div_ceil(tile_h, 8);

    for layer in &cfg.layers {
        let sub_recipe =
            recipe.with_engine_and_palette(*layer.engine.clone(), layer.palette.as_ref());
        let sub_out = run_engine_v4(gpu, &sub_recipe, &sub_recipe.engine)?;
        if captured_flow.is_none() && sub_out.flow_frames.is_some() {
            captured_flow = sub_out.flow_frames;
        }
        let layer_buf = sub_out.hdr_frames;

        let rad = layer.rotation_deg.to_radians();
        let inv_scale = 1.0 / layer.scale.max(0.05);
        let uni = ComposeUniform {
            dims: [tile_w, frame_count, layer.blend.as_u32(), tile_h],
            xform0: [
                layer.opacity,
                layer.time_offset,
                layer.time_scale,
                inv_scale,
            ],
            xform1: [rad.cos(), rad.sin(), 0.0, 0.0],
        };
        let uni_buf = gpu.create_uniform_buffer("layer_uni", &uni);

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("layer-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uni_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: acc_a.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: layer_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: acc_b.as_entire_binding(),
                },
            ],
        });

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("layer-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("layer-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, frame_count);
        }
        gpu.queue.submit(std::iter::once(enc.finish()));
        std::mem::swap(&mut acc_a, &mut acc_b);
    }

    gpu.device.poll(wgpu::Maintain::Wait);
    Ok(EngineOutput {
        hdr_frames: acc_a,
        flow_frames: captured_flow,
    })
}
