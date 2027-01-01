use crate::gpu::{div_ceil, DynamicUniformRing, EngineOutput, GpuContext, VFX_PRELUDE_WGSL};
use crate::recipe::{pack_palette, Fluid2dConfig, Recipe};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

const FLUID2D_WGSL: &str = include_str!("../shaders/fluid2d.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FluidUniform {
    dims: [u32; 4],
    tile_meta: [u32; 4],
    time: [f32; 4],
    time_ext: [f32; 4],
    phys0: [f32; 4],
    phys1: [f32; 4],
    shade0: [f32; 4],
    flags: [u32; 4],
    splat_meta: [u32; 4],
    palette: [[f32; 4]; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSplat {
    pos_dir: [f32; 4],
    props: [f32; 4],
    timing: [f32; 4],
}

struct FluidPipelines {
    bgl: Arc<wgpu::BindGroupLayout>,
    p_splat: Arc<wgpu::ComputePipeline>,
    p_forces: Arc<wgpu::ComputePipeline>,
    p_curl: Arc<wgpu::ComputePipeline>,
    p_vort: Arc<wgpu::ComputePipeline>,
    p_div: Arc<wgpu::ComputePipeline>,
    p_jacobi: Arc<wgpu::ComputePipeline>,
    p_proj: Arc<wgpu::ComputePipeline>,
    p_advect: Arc<wgpu::ComputePipeline>,
    p_shade: Arc<wgpu::ComputePipeline>,
    p_flow_out: Arc<wgpu::ComputePipeline>,
}

fn get_fluid_pipelines(gpu: &GpuContext) -> Result<FluidPipelines> {
    const _: () = assert!(std::mem::size_of::<FluidUniform>().is_multiple_of(16));
    const _: () = assert!(std::mem::size_of::<GpuSplat>().is_multiple_of(16));

    let module = gpu.get_or_compile_shader(
        "fluid2d_v4",
        "fluid2d",
        &format!("{VFX_PRELUDE_WGSL}\n{FLUID2D_WGSL}"),
    )?;

    let bgl = gpu.get_or_create_bgl("fluid2d_v4_bgl", |dev| {
        dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fluid2d-v4-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(
                            std::mem::size_of::<FluidUniform>() as u64,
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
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

    let pl = gpu.get_or_create_pipeline_layout("fluid2d_v4_pl", |dev| {
        dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fluid2d-v4-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        })
    });

    Ok(FluidPipelines {
        bgl,
        p_splat: gpu.get_or_create_pipeline(
            "fluid2d_v4_splat",
            "fluid2d",
            &module,
            "cs_splat",
            Some(&pl),
        )?,
        p_forces: gpu.get_or_create_pipeline(
            "fluid2d_v4_forces",
            "fluid2d",
            &module,
            "cs_forces",
            Some(&pl),
        )?,
        p_curl: gpu.get_or_create_pipeline(
            "fluid2d_v4_curl",
            "fluid2d",
            &module,
            "cs_curl",
            Some(&pl),
        )?,
        p_vort: gpu.get_or_create_pipeline(
            "fluid2d_v4_vort",
            "fluid2d",
            &module,
            "cs_vorticity",
            Some(&pl),
        )?,
        p_div: gpu.get_or_create_pipeline(
            "fluid2d_v4_div",
            "fluid2d",
            &module,
            "cs_divergence",
            Some(&pl),
        )?,
        p_jacobi: gpu.get_or_create_pipeline(
            "fluid2d_v4_jacobi",
            "fluid2d",
            &module,
            "cs_jacobi",
            Some(&pl),
        )?,
        p_proj: gpu.get_or_create_pipeline(
            "fluid2d_v4_proj",
            "fluid2d",
            &module,
            "cs_project",
            Some(&pl),
        )?,
        p_advect: gpu.get_or_create_pipeline(
            "fluid2d_v4_advect",
            "fluid2d",
            &module,
            "cs_advect",
            Some(&pl),
        )?,
        p_shade: gpu.get_or_create_pipeline(
            "fluid2d_v4_shade",
            "fluid2d",
            &module,
            "cs_shade_frame",
            Some(&pl),
        )?,
        p_flow_out: gpu.get_or_create_pipeline(
            "fluid2d_v4_flowout",
            "fluid2d",
            &module,
            "cs_export_flow",
            Some(&pl),
        )?,
    })
}

pub fn run_v4(gpu: &GpuContext, recipe: &Recipe, cfg: &Fluid2dConfig) -> Result<EngineOutput> {
    let pipes = get_fluid_pipelines(gpu)?;

    let sim_n = cfg.sim_size.clamp(64, 512);
    let sim_bytes = (sim_n * sim_n * 16) as u64;
    let (_, _, tile_w, tile_h) = recipe.atlas_dimensions();
    let frame_count = recipe.effective_frame_count();
    let out_bytes = (frame_count as u64) * (tile_w as u64) * (tile_h as u64) * 16;

    let vel = [
        gpu.create_storage_buffer_zeroed("f_vel_0", sim_bytes),
        gpu.create_storage_buffer_zeroed("f_vel_1", sim_bytes),
    ];
    let fld = [
        gpu.create_storage_buffer_zeroed("f_fld_0", sim_bytes),
        gpu.create_storage_buffer_zeroed("f_fld_1", sim_bytes),
    ];
    let prs = [
        gpu.create_storage_buffer_zeroed("f_prs_0", sim_bytes),
        gpu.create_storage_buffer_zeroed("f_prs_1", sim_bytes),
    ];
    let dummy_ro = gpu.create_storage_buffer_zeroed("fluid_dummy_ro", 16);
    let dummy_rw = gpu.create_storage_buffer_zeroed("fluid_dummy_rw", 16);
    let out_frames = gpu.create_storage_buffer_zeroed("fluid_out_frames", out_bytes);
    let flow_out_opt = if recipe.post.export_flowmap {
        Some(gpu.create_storage_buffer_zeroed("fluid_flow_out", out_bytes))
    } else {
        None
    };

    let gpu_splats: Vec<GpuSplat> = if cfg.splats.is_empty() {
        vec![GpuSplat {
            pos_dir: [0.0; 4],
            props: [0.0; 4],
            timing: [0.0; 4],
        }]
    } else {
        cfg.splats
            .iter()
            .map(|s| GpuSplat {
                pos_dir: [s.pos[0], s.pos[1], s.dir[0], s.dir[1]],
                props: [s.radius, s.density, s.temperature, s.velocity_scale],
                timing: [s.start_t, s.end_t, 0.0, 0.0],
            })
            .collect()
    };
    let splat_buf =
        gpu.create_storage_buffer_bytes("fluid_splats", bytemuck::cast_slice(&gpu_splats));
    let has_custom_splats = if cfg.splats.is_empty() { 0u32 } else { 1u32 };
    let custom_splat_count = cfg.splats.len() as u32;

    let substeps = cfg.substeps_per_frame.clamp(1, 16);
    let pressure_iters = cfg.pressure_iters.clamp(8, 60);
    let is_loop = recipe.playback.is_looping() && frame_count > 1;
    let is_strip = recipe.output_kind.is_strip();

    let mut ring =
        DynamicUniformRing::new::<FluidUniform>(gpu, "fluid2d_uni_ring", substeps * 2 + 4);

    let make_bg =
        |src: &wgpu::Buffer, dst: &wgpu::Buffer, aux: &wgpu::Buffer, out_b: &wgpu::Buffer| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fluid2d-v4-bg"),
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
                        resource: splat_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: out_b.as_entire_binding(),
                    },
                ],
            })
        };

    // Pre-build all ping-pong BindGroups ONCE
    let bg_vel_only = [
        make_bg(&vel[0], &vel[1], &dummy_ro, &out_frames),
        make_bg(&vel[1], &vel[0], &dummy_ro, &out_frames),
    ];
    let bg_vel_forces = [
        [
            make_bg(&vel[0], &vel[1], &fld[0], &out_frames),
            make_bg(&vel[0], &vel[1], &fld[1], &out_frames),
        ],
        [
            make_bg(&vel[1], &vel[0], &fld[0], &out_frames),
            make_bg(&vel[1], &vel[0], &fld[1], &out_frames),
        ],
    ];
    let bg_vel_proj = [
        [
            make_bg(&vel[0], &vel[1], &prs[0], &out_frames),
            make_bg(&vel[0], &vel[1], &prs[1], &out_frames),
        ],
        [
            make_bg(&vel[1], &vel[0], &prs[0], &out_frames),
            make_bg(&vel[1], &vel[0], &prs[1], &out_frames),
        ],
    ];
    let bg_vel_advect = [
        make_bg(&vel[0], &vel[1], &vel[0], &out_frames),
        make_bg(&vel[1], &vel[0], &vel[1], &out_frames),
    ];
    let bg_fld_splat = [
        make_bg(&fld[0], &fld[1], &dummy_ro, &out_frames),
        make_bg(&fld[1], &fld[0], &dummy_ro, &out_frames),
    ];
    let bg_fld_advect = [
        [
            make_bg(&fld[0], &fld[1], &vel[0], &out_frames),
            make_bg(&fld[0], &fld[1], &vel[1], &out_frames),
        ],
        [
            make_bg(&fld[1], &fld[0], &vel[0], &out_frames),
            make_bg(&fld[1], &fld[0], &vel[1], &out_frames),
        ],
    ];
    let bg_jacobi = [
        [
            make_bg(&prs[0], &prs[1], &vel[0], &out_frames),
            make_bg(&prs[0], &prs[1], &vel[1], &out_frames),
        ],
        [
            make_bg(&prs[1], &prs[0], &vel[0], &out_frames),
            make_bg(&prs[1], &prs[0], &vel[1], &out_frames),
        ],
    ];
    let bg_shade = [
        [
            make_bg(&fld[0], &dummy_rw, &vel[0], &out_frames),
            make_bg(&fld[0], &dummy_rw, &vel[1], &out_frames),
        ],
        [
            make_bg(&fld[1], &dummy_rw, &vel[0], &out_frames),
            make_bg(&fld[1], &dummy_rw, &vel[1], &out_frames),
        ],
    ];
    let bg_flow_out = flow_out_opt.as_ref().map(|fout| {
        [
            [
                make_bg(&fld[0], &dummy_rw, &vel[0], fout),
                make_bg(&fld[0], &dummy_rw, &vel[1], fout),
            ],
            [
                make_bg(&fld[1], &dummy_rw, &vel[0], fout),
                make_bg(&fld[1], &dummy_rw, &vel[1], fout),
            ],
        ]
    });

    let (palette, pal_count) = pack_palette(&recipe.palette);
    let dt = 0.018f32;
    let mut uni = FluidUniform {
        dims: [sim_n, tile_w, 0, frame_count],
        tile_meta: [
            tile_h,
            if is_loop { 1 } else { 0 },
            if is_strip { 1 } else { 0 },
            0,
        ],
        time: [dt, 0.0, 0.0, recipe.seed as f32],
        time_ext: [0.0, -1.0, 0.0, 0.0],
        phys0: [
            cfg.dissipation_density,
            cfg.dissipation_velocity,
            cfg.dissipation_temp,
            cfg.vorticity,
        ],
        phys1: [
            cfg.buoyancy,
            cfg.curl_strength,
            cfg.curl_scale,
            cfg.viscosity,
        ],
        shade0: [
            cfg.optical_density,
            cfg.emission_strength,
            cfg.fade_out_start,
            recipe.post.border_margin,
        ],
        flags: [
            cfg.emitter_preset.as_u32(),
            if cfg.use_blackbody { 1 } else { 0 },
            if cfg.smoke_shading { 1 } else { 0 },
            pal_count,
        ],
        splat_meta: [has_custom_splats, custom_splat_count, 0, 0],
        palette,
    };

    let wg_sim = div_ceil(sim_n, 8);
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
                ((step_idx as f32 + frac) / (total_iters as f32)) * 0.35
            } else if is_capture {
                (cap_idx as f32 + frac) / prog_denom
            } else {
                ((step_idx as f32 + frac) / (warmup as f32)) * (0.35 / prog_denom)
            };

            uni.dims[2] = out_slot;
            uni.time[1] = sim_time;
            uni.time[2] = cur_prog;
            uni.time_ext[0] = last_prog;
            uni.time_ext[1] = loop_blend_w;

            uni.splat_meta[2] = 1; // vel mode
            let off_vel = ring.push(&uni);
            uni.splat_meta[2] = 0; // field mode
            let off_fld = ring.push(&uni);

            sub_offs.push((off_vel, off_fld));
            last_prog = cur_prog;
            sim_time += dt;
        }

        let shade_off = if is_capture {
            uni.dims[2] = out_slot;
            uni.time[1] = sim_time;
            uni.time[2] = last_prog;
            uni.time_ext[1] = loop_blend_w;
            uni.splat_meta[2] = 0;
            Some(ring.push(&uni))
        } else {
            None
        };

        ring.upload(&gpu.queue);

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fluid2d-frame-enc"),
            });

        let dispatch_bg = |enc: &mut wgpu::CommandEncoder,
                           pipe: &wgpu::ComputePipeline,
                           bg: &wgpu::BindGroup,
                           off: u32,
                           gx: u32,
                           gy: u32| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fluid2d-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[off]);
            pass.dispatch_workgroups(gx, gy, 1);
        };

        for (off_vel, off_fld) in sub_offs {
            // Splat vel + fields
            dispatch_bg(
                &mut enc,
                &pipes.p_splat,
                &bg_vel_only[vi],
                off_vel,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;
            dispatch_bg(
                &mut enc,
                &pipes.p_splat,
                &bg_fld_splat[fi],
                off_fld,
                wg_sim,
                wg_sim,
            );
            fi = 1 - fi;

            // Forces
            dispatch_bg(
                &mut enc,
                &pipes.p_forces,
                &bg_vel_forces[vi][fi],
                off_vel,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            // Curl & vorticity
            dispatch_bg(
                &mut enc,
                &pipes.p_curl,
                &bg_vel_only[vi],
                off_vel,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;
            dispatch_bg(
                &mut enc,
                &pipes.p_vort,
                &bg_vel_only[vi],
                off_vel,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            // Divergence
            dispatch_bg(
                &mut enc,
                &pipes.p_div,
                &bg_vel_only[vi],
                off_vel,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            // Jacobi pressure solve
            for _ in 0..pressure_iters {
                dispatch_bg(
                    &mut enc,
                    &pipes.p_jacobi,
                    &bg_jacobi[pi][vi],
                    off_vel,
                    wg_sim,
                    wg_sim,
                );
                pi = 1 - pi;
            }

            // Projection
            dispatch_bg(
                &mut enc,
                &pipes.p_proj,
                &bg_vel_proj[vi][pi],
                off_vel,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            // Advect velocity (with viscosity!) & fields
            dispatch_bg(
                &mut enc,
                &pipes.p_advect,
                &bg_vel_advect[vi],
                off_vel,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;
            dispatch_bg(
                &mut enc,
                &pipes.p_advect,
                &bg_fld_advect[fi][vi],
                off_fld,
                wg_sim,
                wg_sim,
            );
            fi = 1 - fi;
        }

        if let Some(s_off) = shade_off {
            dispatch_bg(
                &mut enc,
                &pipes.p_shade,
                &bg_shade[fi][vi],
                s_off,
                wg_w,
                wg_h,
            );
            if let Some(ref fl_bgs) = bg_flow_out {
                dispatch_bg(
                    &mut enc,
                    &pipes.p_flow_out,
                    &fl_bgs[fi][vi],
                    s_off,
                    wg_w,
                    wg_h,
                );
            }
        }

        gpu.queue.submit(std::iter::once(enc.finish()));
    }

    gpu.device.poll(wgpu::Maintain::Wait);
    Ok(EngineOutput {
        hdr_frames: out_frames,
        flow_frames: flow_out_opt,
    })
}
