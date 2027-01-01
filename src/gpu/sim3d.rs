use crate::gpu::{div_ceil, DynamicUniformRing, EngineOutput, GpuContext, VFX_PRELUDE_WGSL};
use crate::recipe::{pack_palette, Recipe, Sim3dConfig};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

const SIM3D_WGSL: &str = include_str!("../shaders/sim3d.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Sim3dUniform {
    dims: [u32; 4],
    tile_meta: [u32; 4],
    time: [f32; 4],
    cam_loop: [f32; 4],
    phys0: [f32; 4],
    phys1: [f32; 4],
    shade0: [f32; 4],
    counts: [u32; 4],
    flags: [u32; 4],
    light: [f32; 4],
    palette: [[f32; 4]; 6],
}

struct Sim3dPipelines {
    bgl: Arc<wgpu::BindGroupLayout>,
    p_splat: Arc<wgpu::ComputePipeline>,
    p_forces: Arc<wgpu::ComputePipeline>,
    p_curl: Arc<wgpu::ComputePipeline>,
    p_vort: Arc<wgpu::ComputePipeline>,
    p_div: Arc<wgpu::ComputePipeline>,
    p_jacobi: Arc<wgpu::ComputePipeline>,
    p_proj: Arc<wgpu::ComputePipeline>,
    p_advect: Arc<wgpu::ComputePipeline>,
    p_light: Arc<wgpu::ComputePipeline>,
    p_march: Arc<wgpu::ComputePipeline>,
}

fn get_sim3d_pipelines(gpu: &GpuContext) -> Result<Sim3dPipelines> {
    const _: () = assert!(std::mem::size_of::<Sim3dUniform>().is_multiple_of(16));

    let module = gpu.get_or_compile_shader(
        "sim3d_v4",
        "sim3d",
        &format!("{VFX_PRELUDE_WGSL}\n{SIM3D_WGSL}"),
    )?;

    let bgl = gpu.get_or_create_bgl("sim3d_v4_bgl", |dev| {
        dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sim3d-v4-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<Sim3dUniform>() as u64,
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
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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
            ],
        })
    });

    let pl = gpu.get_or_create_pipeline_layout("sim3d_v4_pl", |dev| {
        dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sim3d-v4-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        })
    });

    Ok(Sim3dPipelines {
        bgl,
        p_splat: gpu.get_or_create_pipeline(
            "sim3d_v4_splat",
            "sim3d",
            &module,
            "cs_splat3d",
            Some(&pl),
        )?,
        p_forces: gpu.get_or_create_pipeline(
            "sim3d_v4_forces",
            "sim3d",
            &module,
            "cs_forces3d",
            Some(&pl),
        )?,
        p_curl: gpu.get_or_create_pipeline(
            "sim3d_v4_curl",
            "sim3d",
            &module,
            "cs_curl3d",
            Some(&pl),
        )?,
        p_vort: gpu.get_or_create_pipeline(
            "sim3d_v4_vort",
            "sim3d",
            &module,
            "cs_vorticity3d",
            Some(&pl),
        )?,
        p_div: gpu.get_or_create_pipeline(
            "sim3d_v4_div",
            "sim3d",
            &module,
            "cs_divergence3d",
            Some(&pl),
        )?,
        p_jacobi: gpu.get_or_create_pipeline(
            "sim3d_v4_jacobi",
            "sim3d",
            &module,
            "cs_jacobi3d",
            Some(&pl),
        )?,
        p_proj: gpu.get_or_create_pipeline(
            "sim3d_v4_proj",
            "sim3d",
            &module,
            "cs_project3d",
            Some(&pl),
        )?,
        p_advect: gpu.get_or_create_pipeline(
            "sim3d_v4_advect",
            "sim3d",
            &module,
            "cs_advect3d",
            Some(&pl),
        )?,
        p_light: gpu.get_or_create_pipeline(
            "sim3d_v4_light",
            "sim3d",
            &module,
            "cs_light_grid3d",
            Some(&pl),
        )?,
        p_march: gpu.get_or_create_pipeline(
            "sim3d_v4_march",
            "sim3d",
            &module,
            "cs_raymarch3d",
            Some(&pl),
        )?,
    })
}

pub fn run_v4(gpu: &GpuContext, recipe: &Recipe, cfg: &Sim3dConfig) -> Result<EngineOutput> {
    let pipes = get_sim3d_pipelines(gpu)?;

    let sim_n = cfg.sim_size.clamp(32, 80);
    let voxels = (sim_n as u64) * (sim_n as u64) * (sim_n as u64);
    let sim_bytes = voxels * 16;
    let (_, _, tile_w, tile_h) = recipe.atlas_dimensions();
    let frame_count = recipe.effective_frame_count();
    let out_bytes = (frame_count as u64) * (tile_w as u64) * (tile_h as u64) * 16;

    let vel = [
        gpu.create_storage_buffer_zeroed("sim3d_vel_0", sim_bytes),
        gpu.create_storage_buffer_zeroed("sim3d_vel_1", sim_bytes),
    ];
    let fld = [
        gpu.create_storage_buffer_zeroed("sim3d_fld_0", sim_bytes),
        gpu.create_storage_buffer_zeroed("sim3d_fld_1", sim_bytes),
    ];
    let prs = [
        gpu.create_storage_buffer_zeroed("sim3d_prs_0", sim_bytes),
        gpu.create_storage_buffer_zeroed("sim3d_prs_1", sim_bytes),
    ];
    // Reused as both curl buffer (during substeps) AND pre-integrated 3D light/scatter grid (before raymarch)!
    let scratch_3d = gpu.create_storage_buffer_zeroed("sim3d_curl_light", sim_bytes);
    let dummy_ro = gpu.create_storage_buffer_zeroed("sim3d_dummy_ro", 16);
    let dummy_rw = gpu.create_storage_buffer_zeroed("sim3d_dummy_rw", 16);
    let out_frames = gpu.create_storage_buffer_zeroed("sim3d_out_frames", out_bytes);

    let substeps = cfg.substeps_per_frame.clamp(1, 6);
    let pressure_iters = cfg.pressure_iters.clamp(4, 24);
    let is_loop = recipe.playback.is_looping() && frame_count > 1;
    let is_strip = recipe.output_kind.is_strip();

    let mut ring = DynamicUniformRing::new::<Sim3dUniform>(gpu, "sim3d_uni_ring", substeps * 2 + 4);

    let make_bg = |src: &wgpu::Buffer, dst: &wgpu::Buffer, aux: &wgpu::Buffer| {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sim3d-v4-bg"),
            layout: &pipes.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ring.binding_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: src.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: dst.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: aux.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: out_frames.as_entire_binding(),
                },
            ],
        })
    };

    // Pre-build ALL ping-pong BindGroups ONCE
    let bg_vel_splat = [
        make_bg(&vel[0], &vel[1], &dummy_ro),
        make_bg(&vel[1], &vel[0], &dummy_ro),
    ];
    let bg_fld_splat = [
        make_bg(&fld[0], &fld[1], &dummy_ro),
        make_bg(&fld[1], &fld[0], &dummy_ro),
    ];
    let bg_vel_fld = [
        [
            make_bg(&vel[0], &vel[1], &fld[0]),
            make_bg(&vel[0], &vel[1], &fld[1]),
        ],
        [
            make_bg(&vel[1], &vel[0], &fld[0]),
            make_bg(&vel[1], &vel[0], &fld[1]),
        ],
    ];
    let bg_curl = [
        make_bg(&vel[0], &scratch_3d, &dummy_ro),
        make_bg(&vel[1], &scratch_3d, &dummy_ro),
    ];
    let bg_vort = [
        make_bg(&vel[0], &vel[1], &scratch_3d),
        make_bg(&vel[1], &vel[0], &scratch_3d),
    ];
    let bg_jacobi = [
        [
            make_bg(&prs[0], &prs[1], &vel[0]),
            make_bg(&prs[0], &prs[1], &vel[1]),
        ],
        [
            make_bg(&prs[1], &prs[0], &vel[0]),
            make_bg(&prs[1], &prs[0], &vel[1]),
        ],
    ];
    let bg_proj = [
        [
            make_bg(&vel[0], &vel[1], &prs[0]),
            make_bg(&vel[0], &vel[1], &prs[1]),
        ],
        [
            make_bg(&vel[1], &vel[0], &prs[0]),
            make_bg(&vel[1], &vel[0], &prs[1]),
        ],
    ];
    let bg_vel_advect = [
        make_bg(&vel[0], &vel[1], &vel[0]),
        make_bg(&vel[1], &vel[0], &vel[1]),
    ];
    let bg_fld_advect = [
        [
            make_bg(&fld[0], &fld[1], &vel[0]),
            make_bg(&fld[0], &fld[1], &vel[1]),
        ],
        [
            make_bg(&fld[1], &fld[0], &vel[0]),
            make_bg(&fld[1], &fld[0], &vel[1]),
        ],
    ];
    let bg_light = [
        make_bg(&fld[0], &scratch_3d, &dummy_ro),
        make_bg(&fld[1], &scratch_3d, &dummy_ro),
    ];
    let bg_march = [
        make_bg(&fld[0], &dummy_rw, &scratch_3d),
        make_bg(&fld[1], &dummy_rw, &scratch_3d),
    ];

    let (palette, pal_count) = pack_palette(&recipe.palette);
    let dt = 0.022f32;
    let cel_flag = if cfg.cel_shading { 1u32 } else { 0u32 };
    let mut uni = Sim3dUniform {
        dims: [sim_n, tile_w, 0, frame_count],
        tile_meta: [
            tile_h,
            if is_loop { 1 } else { 0 },
            if is_strip { 1 } else { 0 },
            cel_flag,
        ],
        time: [dt, 0.0, 0.0, recipe.seed as f32],
        cam_loop: [
            -1.0,
            cfg.camera_yaw.to_radians(),
            cfg.camera_pitch.to_radians(),
            0.0,
        ],
        phys0: [
            cfg.dissipation_density,
            cfg.dissipation_velocity,
            cfg.dissipation_temp,
            cfg.vorticity,
        ],
        phys1: [
            cfg.buoyancy,
            cfg.curl_strength,
            cfg.expansion_force,
            cfg.fire_scatter,
        ],
        shade0: [
            cfg.density_scale,
            cfg.emission_strength,
            cfg.fade_out_start,
            recipe.post.border_margin,
        ],
        counts: [
            cfg.ray_steps.clamp(24, 96),
            cfg.shadow_steps.clamp(2, 12),
            cfg.ssaa.clamp(1, 2),
            0,
        ],
        flags: [
            cfg.preset.as_u32(),
            if cfg.use_blackbody { 1 } else { 0 },
            pal_count,
            0,
        ],
        light: [cfg.light_dir[0], cfg.light_dir[1], cfg.light_dir[2], 0.0],
        palette,
    };

    let wg_sim = div_ceil(sim_n, 4);
    let wg_w = div_ceil(tile_w, 8);
    let wg_h = div_ceil(tile_h, 8);

    let warmup = if frame_count <= 1 {
        cfg.warmup_steps.max(8)
    } else if is_loop {
        cfg.warmup_steps.max(4)
    } else {
        cfg.warmup_steps.max(1)
    };
    let capture_iters = if is_loop {
        frame_count * 2
    } else {
        frame_count
    };
    let total_iters = warmup + capture_iters;
    let prog_denom = if is_loop {
        frame_count as f32
    } else {
        (frame_count.saturating_sub(1)).max(1) as f32
    };

    let mut vi = 0usize;
    let mut fi = 0usize;
    let mut pi = 0usize;
    let mut sim_time = 0.0f32;
    let mut last_prog = 0.0f32;

    for step_idx in 0..total_iters {
        let is_capture = step_idx >= warmup;
        let cap_idx = step_idx.saturating_sub(warmup);
        let out_slot = if is_loop {
            cap_idx % frame_count
        } else {
            cap_idx
        };
        let loop_blend_w = if is_loop && cap_idx >= frame_count {
            (out_slot as f32) / (frame_count as f32)
        } else {
            -1.0
        };

        ring.reset();
        let mut sub_offs = Vec::with_capacity(substeps as usize);

        for sub in 0..substeps {
            let frac = (sub as f32 + 1.0) / (substeps as f32);
            let cur_prog = if frame_count <= 1 {
                ((step_idx as f32 + frac) / (total_iters as f32)) * 0.32
            } else if is_capture {
                (cap_idx as f32 + frac) / prog_denom
            } else {
                ((step_idx as f32 + frac) / (warmup as f32)) * (0.45 / prog_denom)
            };

            uni.dims[2] = out_slot;
            uni.time[1] = sim_time;
            uni.time[2] = cur_prog;
            uni.cam_loop[0] = loop_blend_w;

            uni.counts[3] = 1; // vel
            let off_v = ring.push(&uni);
            uni.counts[3] = 0; // field
            let off_f = ring.push(&uni);

            sub_offs.push((off_v, off_f));
            last_prog = cur_prog;
            sim_time += dt;
        }

        let shade_off = if is_capture {
            uni.dims[2] = out_slot;
            uni.time[1] = sim_time;
            uni.time[2] = last_prog;
            uni.cam_loop[0] = loop_blend_w;
            uni.counts[3] = 0;
            Some(ring.push(&uni))
        } else {
            None
        };

        ring.upload(&gpu.queue);

        // Batch ALL substeps + Jacobi + 3D light grid + raymarch into ONE CommandEncoder per frame!
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("sim3d-frame-enc"),
            });

        let dispatch_bg = |enc: &mut wgpu::CommandEncoder,
                           pipe: &wgpu::ComputePipeline,
                           bg: &wgpu::BindGroup,
                           off: u32,
                           gx: u32,
                           gy: u32,
                           gz: u32| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sim3d-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[off]);
            pass.dispatch_workgroups(gx, gy, gz);
        };

        for (off_v, off_f) in sub_offs {
            dispatch_bg(
                &mut enc,
                &pipes.p_splat,
                &bg_vel_splat[vi],
                off_v,
                wg_sim,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;
            dispatch_bg(
                &mut enc,
                &pipes.p_splat,
                &bg_fld_splat[fi],
                off_f,
                wg_sim,
                wg_sim,
                wg_sim,
            );
            fi = 1 - fi;

            dispatch_bg(
                &mut enc,
                &pipes.p_forces,
                &bg_vel_fld[vi][fi],
                off_v,
                wg_sim,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            dispatch_bg(
                &mut enc,
                &pipes.p_curl,
                &bg_curl[vi],
                off_v,
                wg_sim,
                wg_sim,
                wg_sim,
            );
            dispatch_bg(
                &mut enc,
                &pipes.p_vort,
                &bg_vort[vi],
                off_v,
                wg_sim,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            dispatch_bg(
                &mut enc,
                &pipes.p_div,
                &bg_vel_fld[vi][fi],
                off_v,
                wg_sim,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            for _ in 0..pressure_iters {
                dispatch_bg(
                    &mut enc,
                    &pipes.p_jacobi,
                    &bg_jacobi[pi][vi],
                    off_v,
                    wg_sim,
                    wg_sim,
                    wg_sim,
                );
                pi = 1 - pi;
            }

            dispatch_bg(
                &mut enc,
                &pipes.p_proj,
                &bg_proj[vi][pi],
                off_v,
                wg_sim,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            dispatch_bg(
                &mut enc,
                &pipes.p_advect,
                &bg_vel_advect[vi],
                off_v,
                wg_sim,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;
            dispatch_bg(
                &mut enc,
                &pipes.p_advect,
                &bg_fld_advect[fi][vi],
                off_f,
                wg_sim,
                wg_sim,
                wg_sim,
            );
            fi = 1 - fi;
        }

        if let Some(s_off) = shade_off {
            // Pre-integrate 3D self-shadow & fire-scatter voxel grid once before raymarching!
            dispatch_bg(
                &mut enc,
                &pipes.p_light,
                &bg_light[fi],
                s_off,
                wg_sim,
                wg_sim,
                wg_sim,
            );
            dispatch_bg(
                &mut enc,
                &pipes.p_march,
                &bg_march[fi],
                s_off,
                wg_w,
                wg_h,
                1,
            );
        }

        gpu.queue.submit(std::iter::once(enc.finish()));
    }

    gpu.device.poll(wgpu::Maintain::Wait);
    Ok(EngineOutput {
        hdr_frames: out_frames,
        flow_frames: None,
    })
}
