// 2D Navier-Stokes GPU Fluid Solver (V4: Substep-Interpolated Splats, Viscosity, Seamless Loop & Flow Export).
// Prepended with vfx_prelude.wgsl at compile time.

struct FluidParams {
    // x: sim_size, y: tile_w, z: frame_idx, w: frame_count
    dims: vec4<u32>,
    // x: tile_h, y: is_loop (0/1), z: is_strip (0/1), w: unused
    tile_meta: vec4<u32>,
    // x: dt, y: sim_time, z: progress_cur, w: seed
    time: vec4<f32>,
    // x: progress_prev, y: loop_blend_w (<0 = overwrite, 0..1 = mix(cur, prev, w)), zw: unused
    time_ext: vec4<f32>,
    // x: diss_density, y: diss_velocity, z: diss_temp, w: vorticity
    phys0: vec4<f32>,
    // x: buoyancy, y: curl_strength, z: curl_scale, w: viscosity
    phys1: vec4<f32>,
    // x: optical_density, y: emission_strength, z: fade_out_start, w: border_margin
    shade0: vec4<f32>,
    // x: emitter_preset, y: use_blackbody (0/1), z: smoke_shading (0/1), w: palette_count
    flags: vec4<u32>,
    // x: is_splat_custom (0/1), y: custom_splat_count, z: advect_is_vel (0/1), w: unused
    splat_meta: vec4<u32>,
    // palette stops: xyz = sRGB color, w = pos
    palette: array<vec4<f32>, 6>,
};

struct SplatItem {
    // xy: pos, zw: dir
    pos_dir: vec4<f32>,
    // x: radius, y: density, z: temperature, w: velocity_scale
    props: vec4<f32>,
    // x: start_t, y: end_t, zw: unused
    timing: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: FluidParams;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_a: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aux_vel: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> splats: array<SplatItem>;
@group(0) @binding(5) var<storage, read_write> out_frames: array<vec4<f32>>;

fn sim_idx(x: i32, y: i32, n: i32) -> u32 {
    let cx = clamp(x, 0, n - 1);
    let cy = clamp(y, 0, n - 1);
    return u32(cy * n + cx);
}

fn bilerp_buf_a(uv: vec2<f32>, n: i32) -> vec4<f32> {
    let p = clamp(uv * f32(n) - 0.5, vec2<f32>(0.0), vec2<f32>(f32(n - 1) - 1e-4));
    let i0 = vec2<i32>(floor(p));
    let f = p - vec2<f32>(i0);
    let c00 = src_a[sim_idx(i0.x, i0.y, n)];
    let c10 = src_a[sim_idx(i0.x + 1, i0.y, n)];
    let c01 = src_a[sim_idx(i0.x, i0.y + 1, n)];
    let c11 = src_a[sim_idx(i0.x + 1, i0.y + 1, n)];
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn bilerp_vel(uv: vec2<f32>, n: i32) -> vec2<f32> {
    let p = clamp(uv * f32(n) - 0.5, vec2<f32>(0.0), vec2<f32>(f32(n - 1) - 1e-4));
    let i0 = vec2<i32>(floor(p));
    let f = p - vec2<f32>(i0);
    let c00 = aux_vel[sim_idx(i0.x, i0.y, n)].xy;
    let c10 = aux_vel[sim_idx(i0.x + 1, i0.y, n)].xy;
    let c01 = aux_vel[sim_idx(i0.x, i0.y + 1, n)].xy;
    let c11 = aux_vel[sim_idx(i0.x + 1, i0.y + 1, n)].xy;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn gaussian(uv: vec2<f32>, center: vec2<f32>, radius: f32) -> f32 {
    let d = uv - center;
    let r2 = max(radius * radius, 1e-5);
    return exp(-dot(d, d) / r2);
}

fn capsule_gauss(uv: vec2<f32>, a: vec2<f32>, b: vec2<f32>, radius: f32) -> f32 {
    let d = sd_capsule(uv, a, b, 0.0);
    return exp(-(d * d) / max(radius * radius, 1e-5));
}

// ---------------------------------------------------------------------------
// 1. Splat injection (substep-interpolated, organic breakup, Loop-capable)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_splat(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if (gid.x >= n || gid.y >= n) {
        return;
    }
    let idx = gid.y * n + gid.x;
    let uv = (vec2<f32>(gid.xy) + 0.5) / f32(n);
    let is_loop = params.tile_meta.y == 1u;
    let p_t = select(params.time.z, fract(params.time.z), is_loop);
    let p_prev = select(params.time_ext.x, fract(params.time_ext.x), is_loop);
    let sim_t = params.time.y;
    let dt = params.time.x;
    let seed = params.time.w;

    var val = src_a[idx];
    let is_vel = params.splat_meta.z == 1u;
    let n_mod = 0.65 + 0.70 * fbm3(vec3<f32>(uv * 6.5, sim_t * 1.4), 3, seed + 5.1);

    if (params.splat_meta.x == 1u) {
        let count = params.splat_meta.y;
        for (var i = 0u; i < count; i = i + 1u) {
            let s = splats[i];
            if (p_t >= s.timing.x && p_t <= s.timing.y) {
                let env = sin(clamp((p_t - s.timing.x) / max(s.timing.y - s.timing.x, 1e-3), 0.0, 1.0) * VFX_PI);
                let g = gaussian(uv, s.pos_dir.xy, s.props.x) * n_mod * env;
                if (is_vel) {
                    val = vec4<f32>(val.xy + s.pos_dir.zw * s.props.w * g * dt * 16.0, val.z, val.w);
                } else {
                    val.x += s.props.y * g * dt * 14.0;
                    val.y += s.props.z * g * dt * 14.0;
                    val.z += s.props.z * g * dt * 9.0;
                    val.w = max(val.w, g);
                }
            }
        }
        dst_a[idx] = val;
        return;
    }

    let preset = params.flags.x;
    let center = vec2<f32>(0.5, 0.5);

    if (preset == 0u) {
        // Burst: central radial expansion with subtle multi-lobe wobble
        let win = select(0.24, 0.999, is_loop);
        if (p_t < win) {
            let env = select(1.0 - smoothstep(0.0, 0.24, p_t), 0.55 + 0.45 * sin(p_t * VFX_TAU), is_loop);
            let dir = uv - center;
            let dist = max(length(dir), 1e-4);
            let unit = dir / dist;
            let lobes = 0.72 + 0.35 * sin(atan2(dir.y, dir.x) * 5.0 + seed);
            let g = gaussian(uv, center, 0.115) * env * n_mod;
            if (is_vel) {
                let tang = vec2<f32>(-unit.y, unit.x);
                val = vec4<f32>(val.xy + (unit * 2.2 * lobes + tang * 0.45) * g * dt * 16.0, val.z, val.w);
            } else {
                val.x += g * 1.45 * dt * 14.0;
                val.y += g * 1.65 * dt * 14.0;
                val.z += g * 0.8 * dt * 10.0;
                val.w = max(val.w, g);
            }
        }
    } else if (preset == 1u) {
        // Vortex: lush triple swirling jets colliding around center
        let win = select(0.52, 0.999, is_loop);
        if (p_t < win) {
            let env = select(
                smoothstep(0.0, 0.06, p_t + 0.02) * (1.0 - smoothstep(0.28, 0.52, p_t)),
                0.78 + 0.22 * sin(p_t * VFX_TAU),
                is_loop
            );
            let base_ang = select(p_t * 5.2, p_t * VFX_TAU, is_loop) + seed * 0.37;
            for (var k = 0; k < 3; k = k + 1) {
                let ang = base_ang + f32(k) * (VFX_TAU / 3.0);
                let jet_pos = center + vec2<f32>(cos(ang), sin(ang)) * 0.135;
                let tang = vec2<f32>(-sin(ang), cos(ang));
                let out_v = vec2<f32>(cos(ang), sin(ang));
                let g = gaussian(uv, jet_pos, 0.068) * env * n_mod;
                if (is_vel) {
                    val = vec4<f32>(val.xy + (tang * 2.7 + out_v * 0.75) * g * dt * 18.0, val.z, val.w);
                } else {
                    val.x += g * 1.5 * dt * 14.0;
                    val.y += g * 1.8 * dt * 14.0;
                    val.z += g * 0.8 * dt * 8.0;
                    val.w = max(val.w, g);
                }
            }
        }
    } else if (preset == 2u) {
        // FlameJet: rising billowing plume from lower center (continuous in Loop mode!)
        let win = select(0.56, 0.999, is_loop);
        if (p_t < win) {
            let env = select(
                smoothstep(0.0, 0.05, p_t + 0.02) * (1.0 - smoothstep(0.32, 0.56, p_t)),
                0.85 + 0.15 * sin(p_t * VFX_TAU * 2.0),
                is_loop
            );
            let sway = sin(select(sim_t * 8.0, p_t * VFX_TAU * 2.0, is_loop) + seed) * 0.032;
            let jet_pos = vec2<f32>(0.5 + sway, 0.76);
            let g = gaussian(uv, jet_pos, 0.085) * env * n_mod;
            if (is_vel) {
                let v = vec2<f32>(sin(sim_t * 11.0) * 0.55, -2.8);
                val = vec4<f32>(val.xy + v * g * dt * 16.0, val.z, val.w);
            } else {
                val.x += g * 1.3 * dt * 13.0;
                val.y += g * 1.9 * dt * 15.0;
                val.z += g * 1.0 * dt * 10.0;
                val.w = max(val.w, g);
            }
        }
    } else if (preset == 3u) {
        // RingExpand: smooth shockwave ring injected outward
        let win = select(0.22, 0.999, is_loop);
        if (p_t < win) {
            let env = select(1.0 - smoothstep(0.0, 0.22, p_t), 0.5 + 0.5 * sin(p_t * VFX_TAU), is_loop);
            let d = uv - center;
            let dist = max(length(d), 1e-4);
            let unit = d / dist;
            let ring_g = exp(-pow((dist - 0.14) / 0.045, 2.0)) * env * n_mod;
            if (is_vel) {
                val = vec4<f32>(val.xy + unit * 2.5 * ring_g * dt * 16.0, val.z, val.w);
            } else {
                val.x += ring_g * 1.35 * dt * 14.0;
                val.y += ring_g * 1.45 * dt * 14.0;
                val.w = max(val.w, ring_g);
            }
        }
    } else if (preset == 4u) {
        // SlashWake: swept curved fluid wake (capsule splat eliminates substep stepping!)
        let win = select(0.36, 0.999, is_loop);
        if (p_t < win) {
            let u_cur = clamp(p_t / win, 0.0, 1.0);
            let u_prev_raw = clamp(p_prev / win, 0.0, 1.0);
            let u_prev = select(u_prev_raw, u_cur, abs(u_cur - u_prev_raw) > 0.25);
            let ang = select(mix(-1.8, 1.4, u_cur), u_cur * VFX_TAU, is_loop);
            let ang_p = select(mix(-1.8, 1.4, u_prev), u_prev * VFX_TAU, is_loop);
            let pos = center + vec2<f32>(cos(ang), sin(ang)) * 0.24;
            let pos_p = center + vec2<f32>(cos(ang_p), sin(ang_p)) * 0.24;
            let p0 = select(pos, pos_p, distance(pos_p, pos) < 0.25);
            let tang = vec2<f32>(-sin(ang), cos(ang));
            let env = select(sin(u_cur * VFX_PI), 0.8 + 0.2 * sin(u_cur * VFX_TAU), is_loop);
            let g = capsule_gauss(uv, p0, pos, 0.075) * env * n_mod;
            if (is_vel) {
                val = vec4<f32>(val.xy + (tang * 3.0 + vec2<f32>(cos(ang), sin(ang)) * 0.8) * g * dt * 18.0, val.z, val.w);
            } else {
                val.x += g * 1.6 * dt * 15.0;
                val.y += g * 1.75 * dt * 15.0;
                val.w = max(val.w, g);
            }
        }
    } else {
        // MultiSplat: expressive colliding organic plumes
        let win = select(0.28, 0.999, is_loop);
        if (p_t < win) {
            let env = select(
                smoothstep(0.0, 0.06, p_t + 0.02) * (1.0 - smoothstep(0.14, 0.28, p_t)),
                0.55 + 0.45 * sin(p_t * VFX_TAU),
                is_loop
            );
            for (var k = 0; k < 5; k = k + 1) {
                let fk = f32(k);
                let ang = fk * (VFX_TAU / 5.0) + seed * 0.43 + sin(fk * 2.1 + seed) * 0.32;
                let r = 0.09 + 0.035 * hash21(vec2<f32>(fk, seed));
                let pos = center + vec2<f32>(cos(ang), sin(ang)) * r;
                let out_d = vec2<f32>(cos(ang), sin(ang));
                let tang = vec2<f32>(-sin(ang), cos(ang)) * select(-1.0, 1.0, (k % 2) == 0);
                let g = gaussian(uv, pos, 0.062) * env * n_mod;
                if (is_vel) {
                    val = vec4<f32>(val.xy + (out_d * 1.95 + tang * 2.15) * g * dt * 18.0, val.z, val.w);
                } else {
                    let temp_bias = 0.45 + 0.65 * fract(fk * 0.37 + 0.15);
                    val.x += g * 0.92 * dt * 10.5;
                    val.y += g * 0.68 * temp_bias * dt * 9.5;
                    val.z += g * 0.28 * dt * 5.0;
                    val.w = max(val.w, g);
                }
            }
        }
    }

    dst_a[idx] = val;
}

// ---------------------------------------------------------------------------
// 2. External forces: buoyancy + divergence-free curl turbulence + soft edge brake
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if (gid.x >= n || gid.y >= n) {
        return;
    }
    let idx = gid.y * n + gid.x;
    let uv = (vec2<f32>(gid.xy) + 0.5) / f32(n);
    let dt = params.time.x;
    let sim_t = params.time.y;
    let seed = params.time.w;
    let buoyancy = params.phys1.x;
    let curl_strength = params.phys1.y;
    let curl_scale = params.phys1.z;

    var v = src_a[idx];
    let fld = aux_vel[idx];

    let lift = (fld.y * buoyancy - fld.x * buoyancy * 0.14) * dt;
    v.y -= lift;

    let c = curl2(uv * curl_scale, sim_t * 0.65, seed + 31.7);
    let activity = smoothstep(0.01, 0.25, fld.x + fld.y);
    v.x += c.x * curl_strength * (0.25 + 0.75 * activity) * dt;
    v.y += c.y * curl_strength * (0.25 + 0.75 * activity) * dt;

    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let damp = smoothstep(0.0, 0.12, edge);
    v.x *= mix(0.62, 1.0, damp);
    v.y *= mix(0.62, 1.0, damp);

    let speed = length(v.xy);
    if (speed > 4.5) {
        v.x *= 4.5 / speed;
        v.y *= 4.5 / speed;
    }

    dst_a[idx] = v;
}

// ---------------------------------------------------------------------------
// 3. Vorticity computation & confinement
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_curl(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    if (i32(gid.x) >= n || i32(gid.y) >= n) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let v = src_a[sim_idx(x, y, n)];
    let l = src_a[sim_idx(x - 1, y, n)].y;
    let r = src_a[sim_idx(x + 1, y, n)].y;
    let d = src_a[sim_idx(x, y - 1, n)].x;
    let u = src_a[sim_idx(x, y + 1, n)].x;
    let curl = 0.5 * ((r - l) - (u - d));
    dst_a[sim_idx(x, y, n)] = vec4<f32>(v.x, v.y, curl, v.w);
}

@compute @workgroup_size(8, 8, 1)
fn cs_vorticity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    if (i32(gid.x) >= n || i32(gid.y) >= n) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let v = src_a[sim_idx(x, y, n)];
    let l = abs(src_a[sim_idx(x - 1, y, n)].z);
    let r = abs(src_a[sim_idx(x + 1, y, n)].z);
    let d = abs(src_a[sim_idx(x, y - 1, n)].z);
    let u = abs(src_a[sim_idx(x, y + 1, n)].z);
    let c = v.z;

    var force = vec2<f32>(0.5 * (u - d), -0.5 * (r - l));
    let mag = max(length(force), 1e-5);
    force = (force / mag) * (params.phys0.w * c);

    let dt = params.time.x;
    var nv = v.xy + force * dt;
    let speed = length(nv);
    if (speed > 4.5) {
        nv *= 4.5 / speed;
    }
    dst_a[sim_idx(x, y, n)] = vec4<f32>(nv.x, nv.y, c, v.w);
}

// ---------------------------------------------------------------------------
// 4. Divergence + Jacobi Pressure Solver + Projection
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    if (i32(gid.x) >= n || i32(gid.y) >= n) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let v = src_a[sim_idx(x, y, n)];
    let l = src_a[sim_idx(x - 1, y, n)].x;
    let r = src_a[sim_idx(x + 1, y, n)].x;
    let d = src_a[sim_idx(x, y - 1, n)].y;
    let u = src_a[sim_idx(x, y + 1, n)].y;
    let div = 0.5 * ((r - l) + (u - d));
    dst_a[sim_idx(x, y, n)] = vec4<f32>(v.x, v.y, v.z, div);
}

@compute @workgroup_size(8, 8, 1)
fn cs_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    if (i32(gid.x) >= n || i32(gid.y) >= n) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let div = aux_vel[sim_idx(x, y, n)].w;
    let l = src_a[sim_idx(x - 1, y, n)].x;
    let r = src_a[sim_idx(x + 1, y, n)].x;
    let d = src_a[sim_idx(x, y - 1, n)].x;
    let u = src_a[sim_idx(x, y + 1, n)].x;
    let p = (l + r + d + u - div) * 0.25;
    dst_a[sim_idx(x, y, n)] = vec4<f32>(p, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    if (i32(gid.x) >= n || i32(gid.y) >= n) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let v = src_a[sim_idx(x, y, n)];
    let l = aux_vel[sim_idx(x - 1, y, n)].x;
    let r = aux_vel[sim_idx(x + 1, y, n)].x;
    let d = aux_vel[sim_idx(x, y - 1, n)].x;
    let u = aux_vel[sim_idx(x, y + 1, n)].x;
    let grad_p = 0.5 * vec2<f32>(r - l, u - d);
    let nv = v.xy - grad_p;
    dst_a[sim_idx(x, y, n)] = vec4<f32>(nv.x, nv.y, v.z, v.w);
}

// ---------------------------------------------------------------------------
// 5. MacCormack Advection + Viscous Diffusion + Combustion & Dissipation
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    if (i32(gid.x) >= n || i32(gid.y) >= n) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = sim_idx(x, y, n);
    let uv = (vec2<f32>(gid.xy) + 0.5) / f32(n);
    let dt = params.time.x;
    let is_vel = params.splat_meta.z == 1u;

    let vel_here = aux_vel[idx].xy;
    let uv_back = clamp(uv - vel_here * dt * 0.42, vec2<f32>(0.0), vec2<f32>(1.0));
    let phi_hat = bilerp_buf_a(uv_back, n);

    let vel_back = bilerp_vel(uv_back, n);
    let uv_fwd = clamp(uv_back + vel_back * dt * 0.42, vec2<f32>(0.0), vec2<f32>(1.0));
    let phi_rev = bilerp_buf_a(uv_fwd, n);
    let phi_orig = src_a[idx];
    var adv = phi_hat + 0.5 * (phi_orig - phi_rev);

    let bp = clamp(uv_back * f32(n) - 0.5, vec2<f32>(0.0), vec2<f32>(f32(n - 1) - 1e-4));
    let bi = vec2<i32>(floor(bp));
    let q00 = src_a[sim_idx(bi.x, bi.y, n)];
    let q10 = src_a[sim_idx(bi.x + 1, bi.y, n)];
    let q01 = src_a[sim_idx(bi.x, bi.y + 1, n)];
    let q11 = src_a[sim_idx(bi.x + 1, bi.y + 1, n)];
    let qmin = min(min(q00, q10), min(q01, q11));
    let qmax = max(max(q00, q10), max(q01, q11));
    adv = clamp(adv, qmin, qmax);

    if (is_vel) {
        // Wire cfg.viscosity (`params.phys1.w`) via unconditionally stable Laplacian diffusion blend!
        var v_out = adv.xy;
        let visc = max(params.phys1.w, 0.0);
        if (visc > 1e-5) {
            let avg_n = 0.25 * (
                src_a[sim_idx(x - 1, y, n)].xy
                + src_a[sim_idx(x + 1, y, n)].xy
                + src_a[sim_idx(x, y - 1, n)].xy
                + src_a[sim_idx(x, y + 1, n)].xy
            );
            let alpha_v = clamp(visc * dt * 24.0, 0.0, 0.85);
            v_out = mix(v_out, avg_n, alpha_v);
        }
        let diss_v = params.phys0.y;
        dst_a[idx] = vec4<f32>(v_out * diss_v, adv.z * 0.98, adv.w);
    } else {
        let is_loop = params.tile_meta.y == 1u;
        let fade_start = params.shade0.z;
        let p_t = params.time.z;
        let tail = select(smoothstep(fade_start, 0.98, p_t), 0.0, is_loop);
        let diss_d = mix(params.phys0.x, 0.84, tail);
        let diss_t = mix(params.phys0.z, 0.80, tail);

        var smoke = max(adv.x, 0.0);
        var temp = max(adv.y, 0.0);
        var fuel = max(adv.z, 0.0);
        let age = adv.w;

        let burn = min(fuel, fuel * 0.14 + 0.01 * dt);
        fuel = max(fuel - burn, 0.0);
        temp += burn * 1.45;
        smoke += burn * 0.55;

        smoke *= diss_d;
        temp *= diss_t;

        dst_a[idx] = vec4<f32>(smoke, temp, fuel, age * diss_d);
    }
}

// ---------------------------------------------------------------------------
// 6. Shade fluid fields into HDR frame buffer (no forced dead frame 0, organic fade, Loop blend)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_shade_frame(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = params.dims.y;
    let th = params.tile_meta.x;
    if (gid.x >= tw || gid.y >= th) {
        return;
    }
    let sim_n = i32(params.dims.x);
    let frame_idx = params.dims.z;
    let is_loop = params.tile_meta.y == 1u;
    let is_strip = params.tile_meta.z == 1u;
    let seed = params.time.w;
    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(tw), (f32(gid.y) + 0.5) / f32(th));

    let fld = bilerp_buf_a(uv, sim_n);
    let smoke = max(fld.x, 0.0);
    let temp = max(fld.y, 0.0);

    let optical_k = params.shade0.x;
    let emission_k = params.shade0.y;
    let fade_start = params.shade0.z;
    let margin = params.shade0.w;
    let p_t = params.time.z;

    let use_bb = params.flags.y == 1u;
    let smoke_sh = params.flags.z == 1u;
    let pal_cnt = params.flags.w;

    let eps = 2.0 / f32(sim_n);
    let dx = bilerp_buf_a(uv + vec2<f32>(eps, 0.0), sim_n).x - bilerp_buf_a(uv - vec2<f32>(eps, 0.0), sim_n).x;
    let dy = bilerp_buf_a(uv + vec2<f32>(0.0, eps), sim_n).x - bilerp_buf_a(uv - vec2<f32>(0.0, eps), sim_n).x;
    let light_shade = select(1.0, clamp(0.68 + 0.52 * (-dx * 0.6 - dy * 0.8), 0.32, 1.35), smoke_sh);

    let raw_density = smoke + temp * 0.48;
    var alpha = optical_alpha(raw_density, optical_k);

    let env_out = select(1.0 - smoothstep(max(fade_start, 0.72), 0.99, p_t), 1.0, is_loop);
    let edge_fade = select(border_fade_fluid(uv, margin, seed), border_fade_strip(uv, margin), is_strip);
    alpha *= env_out * edge_fade;

    let smoke_col = sample_palette_stops(clamp(smoke * 0.45, 0.0, 0.42), params.palette, pal_cnt) * light_shade;
    let heat_norm = clamp(temp * 0.82, 0.0, 1.35);
    var fire_col: vec3<f32>;
    if (use_bb) {
        fire_col = ramp_blackbody(heat_norm);
    } else {
        fire_col = sample_palette_stops(clamp(0.28 + heat_norm * 0.65, 0.0, 1.0), params.palette, pal_cnt);
    }

    let heat_mix = smoothstep(0.14, 1.05, temp);
    let col = mix(smoke_col, fire_col * (0.55 + heat_norm * emission_k * 0.35), heat_mix);
    let hdr = col * max(alpha, 0.0);
    let cur_out = vec4<f32>(hdr, clamp(alpha, 0.0, 1.0));

    let out_idx = frame_idx * tw * th + gid.y * tw + gid.x;
    let loop_w = params.time_ext.y;
    if (loop_w >= 0.0) {
        let prev = out_frames[out_idx];
        out_frames[out_idx] = mix(cur_out, prev, clamp(loop_w, 0.0, 1.0));
    } else {
        out_frames[out_idx] = cur_out;
    }
}

// Companion velocity/flowmap export pass
@compute @workgroup_size(8, 8, 1)
fn cs_export_flow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = params.dims.y;
    let th = params.tile_meta.x;
    if (gid.x >= tw || gid.y >= th) {
        return;
    }
    let sim_n = i32(params.dims.x);
    let frame_idx = params.dims.z;
    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(tw), (f32(gid.y) + 0.5) / f32(th));

    let vel = bilerp_vel(uv, sim_n);
    let fld = bilerp_buf_a(uv, sim_n);
    let alpha = optical_alpha(max(fld.x, 0.0) + max(fld.y, 0.0) * 0.48, params.shade0.x);
    let rg = clamp(vel * 0.32, vec2<f32>(-1.0), vec2<f32>(1.0)) * 0.5 + 0.5;
    let spd = clamp(length(vel) * 0.32, 0.0, 1.0);
    let cur = vec4<f32>(rg, spd, clamp(alpha, 0.0, 1.0));

    let out_idx = frame_idx * tw * th + gid.y * tw + gid.x;
    let loop_w = params.time_ext.y;
    if (loop_w >= 0.0) {
        let prev = out_frames[out_idx];
        out_frames[out_idx] = mix(cur, prev, clamp(loop_w, 0.0, 1.0));
    } else {
        out_frames[out_idx] = cur;
    }
}
