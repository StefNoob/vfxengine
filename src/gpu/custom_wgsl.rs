use crate::gpu::{div_ceil, hash_wgsl, EngineOutput, GpuContext, VFX_PRELUDE_WGSL};
use crate::recipe::{CustomWgslConfig, Recipe};
use anyhow::{anyhow, Context, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CustomUniform {
    dims: [u32; 4],
    cfg: [f32; 4],
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    p3: [f32; 4],
}

const HARNESS_HEADER: &str = r#"
struct CustomParams {
    // x: tile_w, y: frame_count, z: ssaa | (is_strip << 8), w: motion_blur | (tile_h << 8)
    dims: vec4<u32>,
    // x: seed, y: border_margin, z: is_loop (0/1), w: frame_offset
    cfg: vec4<f32>,
    p0: vec4<f32>,
    p1: vec4<f32>,
    p2: vec4<f32>,
    p3: vec4<f32>,
};

@group(0) @binding(0) var<uniform> custom_uniform: CustomParams;
@group(0) @binding(1) var<storage, read_write> out_frames: array<vec4<f32>>;
"#;

const HARNESS_FOOTER: &str = r#"
@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = custom_uniform.dims.x;
    let total_frames = custom_uniform.dims.y;
    let th_packed = custom_uniform.dims.w >> 8u;
    let th = select(tw, th_packed, th_packed > 0u);
    let frame_idx = gid.z + u32(max(custom_uniform.cfg.w, 0.0));
    if (gid.x >= tw || gid.y >= th || frame_idx >= total_frames) {
        return;
    }
    let ssaa = clamp(custom_uniform.dims.z & 255u, 1u, 3u);
    let is_strip = (custom_uniform.dims.z >> 8u) != 0u;
    let mb_raw = clamp(custom_uniform.dims.w & 255u, 1u, 5u);
    let mb = select(mb_raw, 1u, total_frames <= 1u);
    let is_loop = custom_uniform.cfg.z > 0.5;
    let margin = custom_uniform.cfg.y;

    let inv_s = 1.0 / f32(ssaa);
    let dt_frame = select(
        1.0 / max(f32(total_frames - 1u), 1.0),
        1.0 / max(f32(total_frames), 1.0),
        is_loop
    );
    let single_t = select(0.35, 0.0, is_loop || is_strip);

    var sum = vec4<f32>(0.0);
    var w = 0.0;
    let m_denom = max(f32(mb) - 1.0, 1.0);
    for (var mi = 0u; mi < mb; mi = mi + 1u) {
        // Safe NaN-free divisor even when mb == 1u
        let m_off = select((f32(mi) / m_denom - 0.5) * dt_frame * 0.65, 0.0, mb == 1u);
        let t_raw = select(f32(frame_idx) * dt_frame + m_off, single_t, total_frames <= 1u);
        let t = select(clamp(t_raw, 0.0, 1.0), fract(t_raw + 1.0), is_loop);
        for (var sy = 0u; sy < ssaa; sy = sy + 1u) {
            for (var sx = 0u; sx < ssaa; sx = sx + 1u) {
                let off = vec2<f32>((f32(sx) + 0.5) * inv_s, (f32(sy) + 0.5) * inv_s);
                let uv = vec2<f32>((f32(gid.x) + off.x) / f32(tw), (f32(gid.y) + off.y) / f32(th));
                let s = vfx_sample(uv, t, frame_idx, custom_uniform);
                let fade = select(border_fade(uv, margin), border_fade_strip(uv, margin), is_strip);
                sum += vec4<f32>(max(s.rgb, vec3<f32>(0.0)) * fade, clamp(s.a, 0.0, 1.0) * fade);
                w += 1.0;
            }
        }
    }
    let idx = frame_idx * tw * th + gid.y * tw + gid.x;
    out_frames[idx] = sum / max(w, 1.0);
}
"#;

pub fn build_full_source(user_source: &str) -> (String, usize) {
    let prefix = format!("{VFX_PRELUDE_WGSL}\n{HARNESS_HEADER}\n");
    let user_line_offset = prefix.lines().count();
    let full = format!("{prefix}{user_source}\n{HARNESS_FOOTER}");
    (full, user_line_offset)
}

pub fn run_v4(gpu: &GpuContext, recipe: &Recipe, cfg: &CustomWgslConfig) -> Result<EngineOutput> {
    const _: () = assert!(std::mem::size_of::<CustomUniform>().is_multiple_of(16));

    let user_source = if let Some(ref src) = cfg.source {
        src.clone()
    } else if let Some(ref path) = cfg.file {
        std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read custom WGSL file '{path}'"))?
    } else {
        return Err(anyhow!(
            "custom_wgsl config requires either 'source' or 'file'"
        ));
    };

    let (full_src, user_line_offset) = build_full_source(&user_source);
    let src_hash = hash_wgsl(&full_src);
    let mod_key = format!("custom_wgsl_mod_{src_hash:016x}");
    let pipe_key = format!("custom_wgsl_pipe_{src_hash:016x}");

    let module = gpu
        .get_or_compile_shader(&mod_key, "custom_wgsl", &full_src)
        .map_err(|e| {
            anyhow!(
                "{e}\n(Note: user WGSL snippet starts at combined line {}; define `fn vfx_sample(uv: vec2<f32>, t: f32, frame_idx: u32, p: CustomParams) -> vec4<f32>`)",
                user_line_offset + 1
            )
        })?;
    let pipeline =
        gpu.get_or_create_pipeline(&pipe_key, "custom_wgsl", &module, "cs_main", None)?;

    let (_, _, tile_w, tile_h) = recipe.atlas_dimensions();
    let frame_count = recipe.effective_frame_count();
    let out_bytes = (frame_count as u64) * (tile_w as u64) * (tile_h as u64) * 16;
    let out_frames = gpu.create_storage_buffer_zeroed("custom_out_frames", out_bytes);

    let strip_bit = if recipe.output_kind.is_strip() {
        1u32
    } else {
        0u32
    };
    let ssaa_packed = cfg.ssaa.clamp(1, 3) | (strip_bit << 8);
    let mb_packed = cfg.motion_blur_samples.clamp(1, 5) | (tile_h << 8);

    let mut uni = CustomUniform {
        dims: [tile_w, frame_count, ssaa_packed, mb_packed],
        cfg: [
            recipe.seed as f32,
            cfg.border_margin.max(recipe.post.border_margin),
            if recipe.playback.is_looping() {
                1.0
            } else {
                0.0
            },
            0.0,
        ],
        p0: [cfg.params[0], cfg.params[1], cfg.params[2], cfg.params[3]],
        p1: [cfg.params[4], cfg.params[5], cfg.params[6], cfg.params[7]],
        p2: [cfg.params[8], cfg.params[9], cfg.params[10], cfg.params[11]],
        p3: [
            cfg.params[12],
            cfg.params[13],
            cfg.params[14],
            cfg.params[15],
        ],
    };
    let uni_buf = gpu.create_uniform_buffer("custom_uni", &uni);

    let bgl = pipeline.get_bind_group_layout(0);
    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("custom-bg"),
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

    // TDR-safe chunked dispatch (8 frames per submit)
    let chunk_size = 8u32;
    let wg_x = div_ceil(tile_w, 8);
    let wg_y = div_ceil(tile_h, 8);
    let mut start = 0u32;
    while start < frame_count {
        let count = (frame_count - start).min(chunk_size);
        uni.cfg[3] = start as f32;
        gpu.queue
            .write_buffer(&uni_buf, 0, bytemuck::bytes_of(&uni));

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("custom-chunk-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("custom-chunk-pass"),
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
