use crate::gpu::{div_ceil, DynamicUniformRing, EngineOutput, GpuContext, VFX_PRELUDE_WGSL};
use crate::recipe::{pack_palette, CoupledVfxConfig, Recipe};
use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

const COUPLED_WGSL: &str = include_str!("../shaders/coupled_vfx.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CoupledUniform {
    dims: [u32; 4],
    tile_meta: [u32; 4],
    time: [f32; 4],
    time_ext: [f32; 4],
    phys0: [f32; 4],
    phys1: [f32; 4],
    cavity: [f32; 4],
    fx: [f32; 4],
    shadow: [f32; 4],
    flags: [u32; 4],
    palette: [[f32; 4]; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParticle {
    pos_vel: [f32; 4],
    life_props: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuBrushKeyframe {
    pos_vel: [f32; 4],
    props: [f32; 4],
    extra: [f32; 4],
}

struct CoupledPipelines {
    bgl: Arc<wgpu::BindGroupLayout>,
    p_init_uv: Arc<wgpu::ComputePipeline>,
    p_splat: Arc<wgpu::ComputePipeline>,
    p_forces: Arc<wgpu::ComputePipeline>,
    p_curl: Arc<wgpu::ComputePipeline>,
    p_vort: Arc<wgpu::ComputePipeline>,
    p_div: Arc<wgpu::ComputePipeline>,
    p_jacobi: Arc<wgpu::ComputePipeline>,
    p_proj: Arc<wgpu::ComputePipeline>,
    p_advect: Arc<wgpu::ComputePipeline>,
    p_part: Arc<wgpu::ComputePipeline>,
    p_shade: Arc<wgpu::ComputePipeline>,
    p_flow_out: Arc<wgpu::ComputePipeline>,
}

fn get_coupled_pipelines(gpu: &GpuContext) -> Result<CoupledPipelines> {
    const _: () = assert!(std::mem::size_of::<CoupledUniform>().is_multiple_of(16));
    const _: () = assert!(std::mem::size_of::<GpuParticle>() == 32);
    const _: () = assert!(std::mem::size_of::<GpuBrushKeyframe>() == 48);

    let module = gpu.get_or_compile_shader(
        "coupled_vfx_v4",
        "coupled_vfx",
        &format!("{VFX_PRELUDE_WGSL}\n{COUPLED_WGSL}"),
    )?;

    let bgl = gpu.get_or_create_bgl("coupled_v4_bgl", |dev| {
        dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("coupled-v4-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                            CoupledUniform,
                        >()
                            as u64),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        })
    });

    let pl = gpu.get_or_create_pipeline_layout("coupled_v4_pl", |dev| {
        dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("coupled-v4-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        })
    });

    Ok(CoupledPipelines {
        bgl,
        p_init_uv: gpu.get_or_create_pipeline(
            "coupled_v4_init",
            "coupled",
            &module,
            "cs_init_flow_uv",
            Some(&pl),
        )?,
        p_splat: gpu.get_or_create_pipeline(
            "coupled_v4_splat",
            "coupled",
            &module,
            "cs_splat_coupled",
            Some(&pl),
        )?,
        p_forces: gpu.get_or_create_pipeline(
            "coupled_v4_forces",
            "coupled",
            &module,
            "cs_forces_coupled",
            Some(&pl),
        )?,
        p_curl: gpu.get_or_create_pipeline(
            "coupled_v4_curl",
            "coupled",
            &module,
            "cs_curl_coupled",
            Some(&pl),
        )?,
        p_vort: gpu.get_or_create_pipeline(
            "coupled_v4_vort",
            "coupled",
            &module,
            "cs_vorticity_coupled",
            Some(&pl),
        )?,
        p_div: gpu.get_or_create_pipeline(
            "coupled_v4_div",
            "coupled",
            &module,
            "cs_divergence_coupled",
            Some(&pl),
        )?,
        p_jacobi: gpu.get_or_create_pipeline(
            "coupled_v4_jacobi",
            "coupled",
            &module,
            "cs_jacobi_coupled",
            Some(&pl),
        )?,
        p_proj: gpu.get_or_create_pipeline(
            "coupled_v4_proj",
            "coupled",
            &module,
            "cs_project_coupled",
            Some(&pl),
        )?,
        p_advect: gpu.get_or_create_pipeline(
            "coupled_v4_advect",
            "coupled",
            &module,
            "cs_advect_coupled",
            Some(&pl),
        )?,
        p_part: gpu.get_or_create_pipeline(
            "coupled_v4_part",
            "coupled",
            &module,
            "cs_step_particles",
            Some(&pl),
        )?,
        p_shade: gpu.get_or_create_pipeline(
            "coupled_v4_shade",
            "coupled",
            &module,
            "cs_shade_coupled",
            Some(&pl),
        )?,
        p_flow_out: gpu.get_or_create_pipeline(
            "coupled_v4_flowout",
            "coupled",
            &module,
            "cs_export_flow_coupled",
            Some(&pl),
        )?,
    })
}

pub fn run_v4(gpu: &GpuContext, recipe: &Recipe, cfg: &CoupledVfxConfig) -> Result<EngineOutput> {
    let pipes = get_coupled_pipelines(gpu)?;

    let sim_n = cfg.sim_size.clamp(64, 384);
    let sim_bytes = (sim_n * sim_n * 16) as u64;
    let (_, _, tile_w, tile_h) = recipe.atlas_dimensions();
    let frame_count = recipe.effective_frame_count();
    let out_bytes = (frame_count as u64) * (tile_w as u64) * (tile_h as u64) * 16;
    let p_count = cfg.particle_count.clamp(1, 192);
    let p_bytes = (p_count as u64) * (std::mem::size_of::<GpuParticle>() as u64);

    let vel = [
        gpu.create_storage_buffer_zeroed("c_vel_0", sim_bytes),
        gpu.create_storage_buffer_zeroed("c_vel_1", sim_bytes),
    ];
    let mat = [
        gpu.create_storage_buffer_zeroed("c_mat_0", sim_bytes),
        gpu.create_storage_buffer_zeroed("c_mat_1", sim_bytes),
    ];
    let flow = [
        gpu.create_storage_buffer_zeroed("c_flow_0", sim_bytes),
        gpu.create_storage_buffer_zeroed("c_flow_1", sim_bytes),
    ];
    let prs = [
        gpu.create_storage_buffer_zeroed("c_prs_0", sim_bytes),
        gpu.create_storage_buffer_zeroed("c_prs_1", sim_bytes),
    ];
    let particles_buf = gpu.create_storage_buffer_zeroed("c_particles", p_bytes);
    let dummy_ro = gpu.create_storage_buffer_zeroed("c_dummy_ro", 16);
    let dummy_rw = gpu.create_storage_buffer_zeroed("c_dummy_rw", 16);
    let out_frames = gpu.create_storage_buffer_zeroed("c_out_frames", out_bytes);
    let flow_out_opt = if recipe.post.export_flowmap {
        Some(gpu.create_storage_buffer_zeroed("c_flow_out_frames", out_bytes))
    } else {
        None
    };

    // Pack optional data-driven custom brush keyframes (sorted by time)
    let mut sorted_gestures = cfg.gestures.clone();
    sorted_gestures.sort_by(|a, b| a.time.total_cmp(&b.time));
    let gpu_gestures: Vec<GpuBrushKeyframe> = if sorted_gestures.is_empty() {
        vec![GpuBrushKeyframe {
            pos_vel: [0.0; 4],
            props: [0.0; 4],
            extra: [0.0; 4],
        }]
    } else {
        sorted_gestures
            .iter()
            .map(|k| GpuBrushKeyframe {
                pos_vel: [k.pos[0], k.pos[1], k.vel[0], k.vel[1]],
                props: [k.time, k.radius, k.ink_amount, k.plasma_amount],
                extra: [k.force, 0.0, 0.0, 0.0],
            })
            .collect()
    };
    let gesture_count = sorted_gestures.len() as u32;
    let gesture_buf =
        gpu.create_storage_buffer_bytes("c_gestures", bytemuck::cast_slice(&gpu_gestures));

    let substeps = cfg.substeps_per_frame.clamp(1, 12);
    let pressure_iters = cfg.pressure_iters.clamp(8, 40);
    let is_loop = recipe.playback.is_looping() && frame_count > 1;
    let is_strip = recipe.output_kind.is_strip();

    // Dynamic uniform ring holds all mode/substep snapshots for 1 full frame (3 modes * substeps + 2)
    let mut ring =
        DynamicUniformRing::new::<CoupledUniform>(gpu, "coupled_uni_ring", substeps * 3 + 4);

    let make_bg = |src: &wgpu::Buffer,
                   dst: &wgpu::Buffer,
                   av: &wgpu::Buffer,
                   af: &wgpu::Buffer,
                   out_b: &wgpu::Buffer| {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("coupled-v4-bg"),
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
                    resource: av.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: af.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: particles_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: gesture_buf.as_entire_binding(),
                },
            ],
        })
    };

    // Pre-build ALL ping-pong BindGroups ONCE (zero allocations inside frame/substep loops!)
    let bg_vel_only = [
        make_bg(&vel[0], &vel[1], &dummy_ro, &dummy_ro, &out_frames),
        make_bg(&vel[1], &vel[0], &dummy_ro, &dummy_ro, &out_frames),
    ];
    let bg_vel_forces = [
        [
            make_bg(&vel[0], &vel[1], &dummy_ro, &mat[0], &out_frames),
            make_bg(&vel[0], &vel[1], &dummy_ro, &mat[1], &out_frames),
        ],
        [
            make_bg(&vel[1], &vel[0], &dummy_ro, &mat[0], &out_frames),
            make_bg(&vel[1], &vel[0], &dummy_ro, &mat[1], &out_frames),
        ],
    ];
    let bg_vel_proj = [
        [
            make_bg(&vel[0], &vel[1], &prs[0], &dummy_ro, &out_frames),
            make_bg(&vel[0], &vel[1], &prs[1], &dummy_ro, &out_frames),
        ],
        [
            make_bg(&vel[1], &vel[0], &prs[0], &dummy_ro, &out_frames),
            make_bg(&vel[1], &vel[0], &prs[1], &dummy_ro, &out_frames),
        ],
    ];
    let bg_vel_advect = [
        make_bg(&vel[0], &vel[1], &vel[0], &dummy_ro, &out_frames),
        make_bg(&vel[1], &vel[0], &vel[1], &dummy_ro, &out_frames),
    ];
    let bg_mat_splat = [
        make_bg(&mat[0], &mat[1], &dummy_ro, &dummy_ro, &out_frames),
        make_bg(&mat[1], &mat[0], &dummy_ro, &dummy_ro, &out_frames),
    ];
    let bg_mat_advect = [
        [
            make_bg(&mat[0], &mat[1], &vel[0], &dummy_ro, &out_frames),
            make_bg(&mat[0], &mat[1], &vel[1], &dummy_ro, &out_frames),
        ],
        [
            make_bg(&mat[1], &mat[0], &vel[0], &dummy_ro, &out_frames),
            make_bg(&mat[1], &mat[0], &vel[1], &dummy_ro, &out_frames),
        ],
    ];
    let bg_flow_init = make_bg(&flow[0], &flow[1], &dummy_ro, &dummy_ro, &out_frames);
    let bg_flow_advect = [
        [
            make_bg(&flow[0], &flow[1], &vel[0], &dummy_ro, &out_frames),
            make_bg(&flow[0], &flow[1], &vel[1], &dummy_ro, &out_frames),
        ],
        [
            make_bg(&flow[1], &flow[0], &vel[0], &dummy_ro, &out_frames),
            make_bg(&flow[1], &flow[0], &vel[1], &dummy_ro, &out_frames),
        ],
    ];
    let bg_jacobi = [
        [
            make_bg(&prs[0], &prs[1], &vel[0], &dummy_ro, &out_frames),
            make_bg(&prs[0], &prs[1], &vel[1], &dummy_ro, &out_frames),
        ],
        [
            make_bg(&prs[1], &prs[0], &vel[0], &dummy_ro, &out_frames),
            make_bg(&prs[1], &prs[0], &vel[1], &dummy_ro, &out_frames),
        ],
    ];
    let bg_part = [
        make_bg(&dummy_ro, &dummy_rw, &vel[0], &dummy_ro, &out_frames),
        make_bg(&dummy_ro, &dummy_rw, &vel[1], &dummy_ro, &out_frames),
    ];
    let bg_shade = [
        [
            [
                make_bg(&mat[0], &dummy_rw, &vel[0], &flow[0], &out_frames),
                make_bg(&mat[0], &dummy_rw, &vel[0], &flow[1], &out_frames),
            ],
            [
                make_bg(&mat[0], &dummy_rw, &vel[1], &flow[0], &out_frames),
                make_bg(&mat[0], &dummy_rw, &vel[1], &flow[1], &out_frames),
            ],
        ],
        [
            [
                make_bg(&mat[1], &dummy_rw, &vel[0], &flow[0], &out_frames),
                make_bg(&mat[1], &dummy_rw, &vel[0], &flow[1], &out_frames),
            ],
            [
                make_bg(&mat[1], &dummy_rw, &vel[1], &flow[0], &out_frames),
                make_bg(&mat[1], &dummy_rw, &vel[1], &flow[1], &out_frames),
            ],
        ],
    ];
    let bg_flow_out = flow_out_opt.as_ref().map(|fout| {
        [
            [
                make_bg(&mat[0], &dummy_rw, &vel[0], &dummy_ro, fout),
                make_bg(&mat[0], &dummy_rw, &vel[1], &dummy_ro, fout),
            ],
            [
                make_bg(&mat[1], &dummy_rw, &vel[0], &dummy_ro, fout),
                make_bg(&mat[1], &dummy_rw, &vel[1], &dummy_ro, fout),
            ],
        ]
    });

    let (palette, pal_count) = pack_palette(&recipe.palette);
    let dt = 0.018f32;
    let phase_rate = 1.65f32;
    let mut uni = CoupledUniform {
        dims: [sim_n, tile_w, 0, frame_count],
        tile_meta: [
            tile_h,
            gesture_count,
            if is_loop { 1 } else { 0 },
            if is_strip { 1 } else { 0 },
        ],
        time: [dt, 0.0, 0.0, recipe.seed as f32],
        time_ext: [0.0, phase_rate, -1.0, 0.0],
        phys0: [
            cfg.dissipation_mass,
            cfg.dissipation_vel,
            cfg.dissipation_energy,
            cfg.vorticity,
        ],
        phys1: [
            cfg.buoyancy,
            cfg.curl_strength,
            cfg.optical_density,
            cfg.fade_out_start,
        ],
        cavity: [
            cfg.cavity_strength,
            cfg.cavity_scale,
            cfg.cavity_softness,
            cfg.flow_uv_strength,
        ],
        fx: [
            cfg.particle_coupling,
            cfg.particle_glow,
            cfg.impact_punch,
            recipe.post.border_margin,
        ],
        shadow: [
            cfg.hue_shift_shadow[0],
            cfg.hue_shift_shadow[1],
            cfg.hue_shift_shadow[2],
            0.0,
        ],
        flags: [cfg.gesture.as_u32(), 0, p_count, pal_count],
        palette,
    };

    let wg_sim = div_ceil(sim_n, 8);
    let wg_w = div_ceil(tile_w, 8);
    let wg_h = div_ceil(tile_h, 8);
    let wg_part = div_ceil(p_count, 64);

    let mut vi = 0usize;
    let mut mi = 0usize;
    let mut fi = 0usize;
    let mut pi = 0usize;

    // Initialize Flowmap UVs (flow[0] -> flow[1])
    {
        ring.reset();
        let off = ring.push(&uni);
        ring.upload(&gpu.queue);
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("coupled-init-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("coupled-init-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipes.p_init_uv);
            pass.set_bind_group(0, &bg_flow_init, &[off]);
            pass.dispatch_workgroups(wg_sim, wg_sim, 1);
        }
        gpu.queue.submit(std::iter::once(enc.finish()));
        fi = 1 - fi;
    }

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
                // Single-frame Decal / Strip builds cleanly through peak progress
                ((step_idx as f32 + frac) / (total_iters as f32)) * 0.42
            } else if is_capture {
                (cap_idx as f32 + frac) / prog_denom
            } else {
                // Warmup smoothly seeds early ignition so frame 0 is alive (not dead black!)
                ((step_idx as f32 + frac) / (warmup as f32)) * (0.35 / prog_denom)
            };

            uni.dims[2] = out_slot;
            uni.time[1] = sim_time;
            uni.time[2] = cur_prog;
            uni.time_ext[0] = last_prog;
            uni.time_ext[2] = loop_blend_w;

            uni.flags[1] = 0; // vel mode
            let off0 = ring.push(&uni);
            uni.flags[1] = 1; // matter mode
            let off1 = ring.push(&uni);
            uni.flags[1] = 2; // flow UV mode
            let off2 = ring.push(&uni);

            sub_offs.push((off0, off1, off2));
            last_prog = cur_prog;
            sim_time += dt;
        }

        let shade_off = if is_capture {
            uni.dims[2] = out_slot;
            uni.time[1] = sim_time;
            uni.time[2] = last_prog;
            uni.time_ext[2] = loop_blend_w;
            uni.flags[1] = 0;
            Some(ring.push(&uni))
        } else {
            None
        };

        // Upload ALL uniform slots for this frame in ONE write_buffer!
        ring.upload(&gpu.queue);

        // Encode ALL substeps + Jacobi + shade + optional flow export into ONE CommandEncoder!
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("coupled-frame-enc"),
            });

        let dispatch_bg = |enc: &mut wgpu::CommandEncoder,
                           pipe: &wgpu::ComputePipeline,
                           bg: &wgpu::BindGroup,
                           off: u32,
                           gx: u32,
                           gy: u32| {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("coupled-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[off]);
            pass.dispatch_workgroups(gx, gy, 1);
        };

        for (off0, off1, off2) in sub_offs {
            // Splat velocity
            dispatch_bg(
                &mut enc,
                &pipes.p_splat,
                &bg_vel_only[vi],
                off0,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            // Splat interwoven mass + energy
            dispatch_bg(
                &mut enc,
                &pipes.p_splat,
                &bg_mat_splat[mi],
                off1,
                wg_sim,
                wg_sim,
            );
            mi = 1 - mi;

            // Buoyancy + curl forces
            dispatch_bg(
                &mut enc,
                &pipes.p_forces,
                &bg_vel_forces[vi][mi],
                off0,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            // Curl + vorticity confinement
            dispatch_bg(
                &mut enc,
                &pipes.p_curl,
                &bg_vel_only[vi],
                off0,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;
            dispatch_bg(
                &mut enc,
                &pipes.p_vort,
                &bg_vel_only[vi],
                off0,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            // Divergence
            dispatch_bg(
                &mut enc,
                &pipes.p_div,
                &bg_vel_only[vi],
                off0,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            // Batched Jacobi pressure solve
            for _ in 0..pressure_iters {
                dispatch_bg(
                    &mut enc,
                    &pipes.p_jacobi,
                    &bg_jacobi[pi][vi],
                    off0,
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
                off0,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            // Advect velocity
            dispatch_bg(
                &mut enc,
                &pipes.p_advect,
                &bg_vel_advect[vi],
                off0,
                wg_sim,
                wg_sim,
            );
            vi = 1 - vi;

            // Advect interwoven matter
            dispatch_bg(
                &mut enc,
                &pipes.p_advect,
                &bg_mat_advect[mi][vi],
                off1,
                wg_sim,
                wg_sim,
            );
            mi = 1 - mi;

            // Advect dual-phase flowmap UVs
            dispatch_bg(
                &mut enc,
                &pipes.p_advect,
                &bg_flow_advect[fi][vi],
                off2,
                wg_sim,
                wg_sim,
            );
            fi = 1 - fi;

            // Step Lagrangian particles
            dispatch_bg(&mut enc, &pipes.p_part, &bg_part[vi], off0, wg_part, 1);
        }

        if let Some(s_off) = shade_off {
            dispatch_bg(
                &mut enc,
                &pipes.p_shade,
                &bg_shade[mi][vi][fi],
                s_off,
                wg_w,
                wg_h,
            );
            if let Some(ref fl_bgs) = bg_flow_out {
                dispatch_bg(
                    &mut enc,
                    &pipes.p_flow_out,
                    &fl_bgs[mi][vi],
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
