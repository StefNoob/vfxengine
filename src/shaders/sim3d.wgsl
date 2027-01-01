// True 3D Navier-Stokes GPU Gas/Fire Solver (V4):
// - 3D thermal buoyancy, curl turbulence, vorticity confinement, combustion expansion
// - Per-frame precomputed 3D light/scatter voxel grid (cuts raymarch reads by ~10x!)
// - Procedural Worley/fBM micro-detail erosion + temperature-cooled soot albedo
// - 3D Stylized Anime Cel-Shading + Camera Yaw/Pitch Rig
// - Seamless PlaybackMode::Loop via dual-cycle temporal crossfade, organic margin fade
// Prepended with vfx_prelude.wgsl at compile time.

struct Sim3dParams {
    // x: sim_size, y: tile_w, z: frame_idx, w: frame_count
    dims: vec4<u32>,
    // x: tile_h, y: is_loop (0/1), z: is_strip (0/1), w: cel_shading (0/1)
    tile_meta: vec4<u32>,
    // x: dt, y: sim_time, z: progress, w: seed
    time: vec4<f32>,
    // x: loop_blend_w (<0 = overwrite, 0..1 = mix(cur, prev, w)), y: cam_yaw_rad, z: cam_pitch_rad, w: unused
    cam_loop: vec4<f32>,
    // x: diss_density, y: diss_velocity, z: diss_temp, w: vorticity
    phys0: vec4<f32>,
    // x: buoyancy, y: curl_strength, z: expansion_force, w: fire_scatter
    phys1: vec4<f32>,
    // x: density_scale, y: emission_strength, z: fade_out_start, w: border_margin
    shade0: vec4<f32>,
    // x: ray_steps, y: shadow_steps, z: ssaa, w: advect_is_vel
    counts: vec4<u32>,
    // x: preset, y: use_blackbody, z: palette_count, w: unused
    flags: vec4<u32>,
    // xyz: light_dir, w: unused
    light: vec4<f32>,
    palette: array<vec4<f32>, 6>,
};

@group(0) @binding(0) var<uniform> params: Sim3dParams;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_a: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aux_a: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_frames: array<vec4<f32>>;

fn idx3(x: i32, y: i32, z: i32, n: i32) -> u32 {
    let cx = clamp(x, 0, n - 1);
    let cy = clamp(y, 0, n - 1);
    let cz = clamp(z, 0, n - 1);
    return u32((cz * n + cy) * n + cx);
}

fn trilerp_src(uvw: vec3<f32>, n: i32) -> vec4<f32> {
    let p = clamp(uvw * f32(n) - 0.5, vec3<f32>(0.0), vec3<f32>(f32(n - 1) - 1e-4));
    let i0 = vec3<i32>(floor(p));
    let f = p - vec3<f32>(i0);

    let c000 = src_a[idx3(i0.x, i0.y, i0.z, n)];
    let c100 = src_a[idx3(i0.x + 1, i0.y, i0.z, n)];
    let c010 = src_a[idx3(i0.x, i0.y + 1, i0.z, n)];
    let c110 = src_a[idx3(i0.x + 1, i0.y + 1, i0.z, n)];
    let c001 = src_a[idx3(i0.x, i0.y, i0.z + 1, n)];
    let c101 = src_a[idx3(i0.x + 1, i0.y, i0.z + 1, n)];
    let c011 = src_a[idx3(i0.x, i0.y + 1, i0.z + 1, n)];
    let c111 = src_a[idx3(i0.x + 1, i0.y + 1, i0.z + 1, n)];

    let x00 = mix(c000, c100, f.x);
    let x10 = mix(c010, c110, f.x);
    let x01 = mix(c001, c101, f.x);
    let x11 = mix(c011, c111, f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

fn trilerp_aux(uvw: vec3<f32>, n: i32) -> vec4<f32> {
    let p = clamp(uvw * f32(n) - 0.5, vec3<f32>(0.0), vec3<f32>(f32(n - 1) - 1e-4));
    let i0 = vec3<i32>(floor(p));
    let f = p - vec3<f32>(i0);

    let c000 = aux_a[idx3(i0.x, i0.y, i0.z, n)];
    let c100 = aux_a[idx3(i0.x + 1, i0.y, i0.z, n)];
    let c010 = aux_a[idx3(i0.x, i0.y + 1, i0.z, n)];
    let c110 = aux_a[idx3(i0.x + 1, i0.y + 1, i0.z, n)];
    let c001 = aux_a[idx3(i0.x, i0.y, i0.z + 1, n)];
    let c101 = aux_a[idx3(i0.x + 1, i0.y, i0.z + 1, n)];
    let c011 = aux_a[idx3(i0.x, i0.y + 1, i0.z + 1, n)];
    let c111 = aux_a[idx3(i0.x + 1, i0.y + 1, i0.z + 1, n)];

    let x00 = mix(c000, c100, f.x);
    let x10 = mix(c010, c110, f.x);
    let x01 = mix(c001, c101, f.x);
    let x11 = mix(c011, c111, f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

fn curl3_simple(p: vec3<f32>, seed: f32) -> vec3<f32> {
    let e = 0.08;
    let px = vec3<f32>(e, 0.0, 0.0);
    let py = vec3<f32>(0.0, e, 0.0);
    let pz = vec3<f32>(0.0, 0.0, e);

    let a_y = noise3(p + py, seed) - noise3(p - py, seed);
    let a_z = noise3(p + pz, seed) - noise3(p - pz, seed);
    let b_x = noise3(p + px, seed + 17.3) - noise3(p - px, seed + 17.3);
    let b_z = noise3(p + pz, seed + 17.3) - noise3(p - pz, seed + 17.3);
    let c_x = noise3(p + px, seed + 39.1) - noise3(p - px, seed + 39.1);
    let c_y = noise3(p + py, seed + 39.1) - noise3(p - py, seed + 39.1);

    return vec3<f32>(c_y - b_z, a_z - c_x, b_x - a_y) / (2.0 * e);
}

fn gauss3(p: vec3<f32>, center: vec3<f32>, rad: f32) -> f32 {
    let d = p - center;
    let r2 = max(rad * rad, 1e-4);
    return exp(-dot(d, d) / r2);
}

// ---------------------------------------------------------------------------
// 1. 3D Splat Injection (substep-interpolated, Loop-capable)
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn cs_splat3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if (gid.x >= n || gid.y >= n || gid.z >= n) {
        return;
    }
    let idx = (gid.z * n + gid.y) * n + gid.x;
    let uvw = (vec3<f32>(gid) + 0.5) / f32(n);
    let is_loop = params.tile_meta.y == 1u;
    let p_t = select(params.time.z, fract(params.time.z), is_loop);
    let sim_t = params.time.y;
    let dt = params.time.x;
    let seed = params.time.w;
    let is_vel = params.counts.w == 1u;
    let preset = params.flags.x;

    var val = src_a[idx];
    let raw_fbm = fbm3(uvw * 5.8 + vec3<f32>(0.0, -sim_t * 1.3, sim_t * 0.5), 3, seed + 3.1);
    let n_mod = 0.22 + 1.55 * pow(clamp(raw_fbm, 0.0, 1.0), 1.35);

    if (preset == 0u || preset == 4u) {
        let win = select(0.28, 0.999, is_loop);
        if (p_t < win) {
            let env = select(
                smoothstep(0.0, 0.06, p_t + 0.025) * (1.0 - smoothstep(0.12, 0.28, p_t)),
                0.62 + 0.38 * sin(p_t * VFX_TAU),
                is_loop
            );
            let center = vec3<f32>(0.5, 0.42, 0.5);
            let d = uvw - center;
            let dist = max(length(d), 1e-4);
            let dir = d / dist;
            let g = gauss3(uvw, center, 0.14) * env * n_mod;
            if (is_vel) {
                let swirl = vec3<f32>(-dir.z, 0.42, dir.x);
                val = vec4<f32>(val.xyz + (dir * 2.55 + swirl * 0.78) * g * dt * 15.0, val.w);
            } else {
                let heat_pocket = smoothstep(0.32, 0.78, raw_fbm);
                val.x += g * 1.18 * dt * 9.5;
                val.y += g * (0.45 + 0.85 * heat_pocket) * dt * 7.8;
                val.z += g * 0.72 * heat_pocket * dt * 7.2;
                val.w = max(val.w, g);
            }
        }
    } else if (preset == 1u) {
        // RisingFlame: buoyant dragon-breath/campfire column (continuous in Loop mode!)
        let win = select(0.55, 0.999, is_loop);
        if (p_t < win) {
            let env = select(
                smoothstep(0.0, 0.05, p_t + 0.02) * (1.0 - smoothstep(0.32, 0.55, p_t)),
                0.85 + 0.15 * sin(p_t * VFX_TAU * 2.0),
                is_loop
            );
            let phase_sway = select(sim_t * 7.5, p_t * VFX_TAU * 2.0, is_loop);
            let sway = vec3<f32>(sin(phase_sway + seed) * 0.04, 0.0, cos(phase_sway * 0.85 + seed) * 0.04);
            let c = vec3<f32>(0.5, 0.22, 0.5) + sway;
            let g = gauss3(uvw, c, 0.115) * env * n_mod;
            if (is_vel) {
                let v = vec3<f32>(sin(sim_t * 9.0) * 0.45, 2.7, cos(sim_t * 8.0) * 0.45);
                val = vec4<f32>(val.xyz + v * g * dt * 14.0, val.w);
            } else {
                val.x += g * 0.95 * dt * 9.0;
                val.y += g * 1.85 * dt * 12.0;
                val.z += g * 1.45 * dt * 10.0;
                val.w = max(val.w, g);
            }
        }
    } else if (preset == 2u || preset == 5u) {
        let win = select(0.34, 0.999, is_loop);
        if (p_t < win) {
            let env = select(
                smoothstep(0.0, 0.05, p_t + 0.02) * (1.0 - smoothstep(0.14, 0.34, p_t)),
                0.78 + 0.22 * sin(p_t * VFX_TAU),
                is_loop
            );
            let c = vec3<f32>(0.5, select(0.45, 0.32, preset == 2u), 0.5);
            let d = uvw - c;
            let dist = max(length(d), 1e-4);
            let dir = d / dist;
            let g = gauss3(uvw, c, 0.15) * env * n_mod;
            if (is_vel) {
                let push = select(dir * 2.1, vec3<f32>(dir.x * 1.2, 1.8, dir.z * 1.2), preset == 2u);
                val = vec4<f32>(val.xyz + push * g * dt * 12.0, val.w);
            } else {
                val.x += g * 1.45 * dt * 11.0;
                val.y += g * 0.25 * dt * 6.0;
                val.w = max(val.w, g);
            }
        }
    } else {
        let win = select(0.32, 0.999, is_loop);
        if (p_t < win) {
            let env = select(
                smoothstep(0.0, 0.05, p_t + 0.02) * (1.0 - smoothstep(0.15, 0.32, p_t)),
                0.76 + 0.24 * sin(p_t * VFX_TAU),
                is_loop
            );
            for (var k = 0; k < 4; k = k + 1) {
                let a = f32(k) * (VFX_TAU * 0.25) + select(p_t * 3.2, p_t * VFX_TAU, is_loop) + seed * 0.2;
                let c = vec3<f32>(0.5 + cos(a) * 0.12, 0.5 + sin(f32(k) * 1.7) * 0.06, 0.5 + sin(a) * 0.12);
                let out_d = normalize(c - vec3<f32>(0.5));
                let g = gauss3(uvw, c, 0.10) * env * n_mod;
                if (is_vel) {
                    val = vec4<f32>(val.xyz + out_d * 2.2 * g * dt * 14.0, val.w);
                } else {
                    val.x += g * 0.9 * dt * 9.0;
                    val.y += g * 1.6 * dt * 11.0;
                    val.z += g * 0.9 * dt * 8.0;
                }
            }
        }
    }

    dst_a[idx] = val;
}

// ---------------------------------------------------------------------------
// 2. Forces: 3D thermal buoyancy + 3D curl turbulence + soft spherical brake
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn cs_forces3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if (gid.x >= n || gid.y >= n || gid.z >= n) {
        return;
    }
    let idx = (gid.z * n + gid.y) * n + gid.x;
    let uvw = (vec3<f32>(gid) + 0.5) / f32(n);
    let dt = params.time.x;
    let sim_t = params.time.y;
    let seed = params.time.w;
    let buoyancy = params.phys1.x;
    let curl_str = params.phys1.y;

    var v = src_a[idx];
    let fld = aux_a[idx];

    v.y += (fld.y * buoyancy - fld.x * buoyancy * 0.10) * dt;

    let act = smoothstep(0.01, 0.25, fld.x + fld.y);
    let c = curl3_simple(uvw * 3.8 + vec3<f32>(0.0, -sim_t * 0.4, sim_t * 0.25), seed + 23.1);
    v = vec4<f32>(v.xyz + c * curl_str * (0.20 + 0.80 * act) * dt, v.w);

    let r = length(uvw - vec3<f32>(0.5)) * 2.0;
    let damp = 1.0 - smoothstep(0.72, 0.98, r);
    v = vec4<f32>(v.xyz * mix(0.60, 1.0, damp), v.w);

    let spd = length(v.xyz);
    if (spd > 4.0) {
        v = vec4<f32>(v.xyz * (4.0 / spd), v.w);
    }
    dst_a[idx] = v;
}

// ---------------------------------------------------------------------------
// 3. 3D Curl & Vorticity Confinement
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn cs_curl3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let p = vec3<i32>(gid);
    if (p.x >= n || p.y >= n || p.z >= n) {
        return;
    }
    let rx = src_a[idx3(p.x + 1, p.y, p.z, n)].xyz;
    let lx = src_a[idx3(p.x - 1, p.y, p.z, n)].xyz;
    let ry = src_a[idx3(p.x, p.y + 1, p.z, n)].xyz;
    let ly = src_a[idx3(p.x, p.y - 1, p.z, n)].xyz;
    let rz = src_a[idx3(p.x, p.y, p.z + 1, n)].xyz;
    let lz = src_a[idx3(p.x, p.y, p.z - 1, n)].xyz;

    let w = 0.5 * vec3<f32>(
        (ry.z - ly.z) - (rz.y - lz.y),
        (rz.x - lz.x) - (rx.z - lx.z),
        (rx.y - lx.y) - (ry.x - ly.x)
    );
    dst_a[idx3(p.x, p.y, p.z, n)] = vec4<f32>(w, length(w));
}

@compute @workgroup_size(4, 4, 4)
fn cs_vorticity3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let p = vec3<i32>(gid);
    if (p.x >= n || p.y >= n || p.z >= n) {
        return;
    }
    let idx = idx3(p.x, p.y, p.z, n);
    let v = src_a[idx];
    let w_here = aux_a[idx].xyz;
    let dx = aux_a[idx3(p.x + 1, p.y, p.z, n)].w - aux_a[idx3(p.x - 1, p.y, p.z, n)].w;
    let dy = aux_a[idx3(p.x, p.y + 1, p.z, n)].w - aux_a[idx3(p.x, p.y - 1, p.z, n)].w;
    let dz = aux_a[idx3(p.x, p.y, p.z + 1, n)].w - aux_a[idx3(p.x, p.y, p.z - 1, n)].w;

    let grad = vec3<f32>(dx, dy, dz);
    let n_dir = grad / max(length(grad), 1e-5);
    let force = cross(n_dir, w_here) * params.phys0.w;

    var nv = v.xyz + force * params.time.x;
    let spd = length(nv);
    if (spd > 4.0) {
        nv *= 4.0 / spd;
    }
    dst_a[idx] = vec4<f32>(nv, v.w);
}

// ---------------------------------------------------------------------------
// 4. Divergence (combustion expansion), 6-neighbor Jacobi, Projection
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn cs_divergence3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let p = vec3<i32>(gid);
    if (p.x >= n || p.y >= n || p.z >= n) {
        return;
    }
    let idx = idx3(p.x, p.y, p.z, n);
    let v = src_a[idx];
    let rx = src_a[idx3(p.x + 1, p.y, p.z, n)].x;
    let lx = src_a[idx3(p.x - 1, p.y, p.z, n)].x;
    let ry = src_a[idx3(p.x, p.y + 1, p.z, n)].y;
    let ly = src_a[idx3(p.x, p.y - 1, p.z, n)].y;
    let rz = src_a[idx3(p.x, p.y, p.z + 1, n)].z;
    let lz = src_a[idx3(p.x, p.y, p.z - 1, n)].z;

    let fuel = aux_a[idx].z;
    let expansion = fuel * params.phys1.z * 0.22;
    let div = 0.5 * ((rx - lx) + (ry - ly) + (rz - lz)) - expansion;
    dst_a[idx] = vec4<f32>(v.xyz, div);
}

@compute @workgroup_size(4, 4, 4)
fn cs_jacobi3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let p = vec3<i32>(gid);
    if (p.x >= n || p.y >= n || p.z >= n) {
        return;
    }
    let idx = idx3(p.x, p.y, p.z, n);
    let div = aux_a[idx].w;
    let s = src_a[idx3(p.x - 1, p.y, p.z, n)].x
          + src_a[idx3(p.x + 1, p.y, p.z, n)].x
          + src_a[idx3(p.x, p.y - 1, p.z, n)].x
          + src_a[idx3(p.x, p.y + 1, p.z, n)].x
          + src_a[idx3(p.x, p.y, p.z - 1, n)].x
          + src_a[idx3(p.x, p.y, p.z + 1, n)].x;
    dst_a[idx] = vec4<f32>((s - div) / 6.0, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(4, 4, 4)
fn cs_project3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let p = vec3<i32>(gid);
    if (p.x >= n || p.y >= n || p.z >= n) {
        return;
    }
    let idx = idx3(p.x, p.y, p.z, n);
    let v = src_a[idx];
    let gx = aux_a[idx3(p.x + 1, p.y, p.z, n)].x - aux_a[idx3(p.x - 1, p.y, p.z, n)].x;
    let gy = aux_a[idx3(p.x, p.y + 1, p.z, n)].x - aux_a[idx3(p.x, p.y - 1, p.z, n)].x;
    let gz = aux_a[idx3(p.x, p.y, p.z + 1, n)].x - aux_a[idx3(p.x, p.y, p.z - 1, n)].x;
    let nv = v.xyz - 0.5 * vec3<f32>(gx, gy, gz);
    dst_a[idx] = vec4<f32>(nv, v.w);
}

// ---------------------------------------------------------------------------
// 5. Clamped MacCormack 3D Advection + Combustion + Tail Fade
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn cs_advect3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let p = vec3<i32>(gid);
    if (p.x >= n || p.y >= n || p.z >= n) {
        return;
    }
    let idx = idx3(p.x, p.y, p.z, n);
    let uvw = (vec3<f32>(gid) + 0.5) / f32(n);
    let dt = params.time.x;
    let is_vel = params.counts.w == 1u;

    let vel_here = aux_a[idx].xyz;
    let uvw_back = clamp(uvw - vel_here * dt * 0.48, vec3<f32>(0.0), vec3<f32>(1.0));
    let phi_hat = trilerp_src(uvw_back, n);

    let vel_back = trilerp_aux(uvw_back, n).xyz;
    let uvw_fwd = clamp(uvw_back + vel_back * dt * 0.48, vec3<f32>(0.0), vec3<f32>(1.0));
    let phi_rev = trilerp_src(uvw_fwd, n);
    var adv = phi_hat + 0.5 * (src_a[idx] - phi_rev);

    let bp = clamp(uvw_back * f32(n) - 0.5, vec3<f32>(0.0), vec3<f32>(f32(n - 1) - 1e-4));
    let bi = vec3<i32>(floor(bp));
    let c0 = src_a[idx3(bi.x, bi.y, bi.z, n)];
    let c1 = src_a[idx3(bi.x + 1, bi.y, bi.z, n)];
    let c2 = src_a[idx3(bi.x, bi.y + 1, bi.z, n)];
    let c3 = src_a[idx3(bi.x + 1, bi.y + 1, bi.z, n)];
    let c4 = src_a[idx3(bi.x, bi.y, bi.z + 1, n)];
    let c5 = src_a[idx3(bi.x + 1, bi.y, bi.z + 1, n)];
    let c6 = src_a[idx3(bi.x, bi.y + 1, bi.z + 1, n)];
    let c7 = src_a[idx3(bi.x + 1, bi.y + 1, bi.z + 1, n)];
    let qmin = min(min(min(c0, c1), min(c2, c3)), min(min(c4, c5), min(c6, c7)));
    let qmax = max(max(max(c0, c1), max(c2, c3)), max(max(c4, c5), max(c6, c7)));
    adv = clamp(adv, qmin, qmax);

    if (is_vel) {
        dst_a[idx] = vec4<f32>(adv.xyz * params.phys0.y, adv.w);
    } else {
        let is_loop = params.tile_meta.y == 1u;
        let tail = select(smoothstep(params.shade0.z, 0.99, params.time.z), 0.0, is_loop);
        let diss_d = mix(params.phys0.x, 0.85, tail);
        let diss_t = mix(params.phys0.z, 0.78, tail);

        var smoke = max(adv.x, 0.0);
        var temp = max(adv.y, 0.0);
        var fuel = max(adv.z, 0.0);

        let burn = min(fuel, fuel * 0.22 + 0.008 * dt);
        fuel = max(fuel - burn, 0.0);
        temp += burn * 1.55;
        smoke += burn * 0.72;

        dst_a[idx] = vec4<f32>(smoke * diss_d, temp * diss_t, fuel * 0.96, adv.w * diss_d);
    }
}

// ---------------------------------------------------------------------------
// 6. Per-Frame 3D Light / Self-Shadow / Fire-Scatter Pre-Integration Grid!
//    Runs once per captured frame on sim_n^3 voxels -> ~10x fewer reads in cs_raymarch3d!
// ---------------------------------------------------------------------------
@compute @workgroup_size(4, 4, 4)
fn cs_light_grid3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let p = vec3<i32>(gid);
    if (p.x >= n || p.y >= n || p.z >= n) {
        return;
    }
    let idx = idx3(p.x, p.y, p.z, n);
    let uvw = (vec3<f32>(gid) + 0.5) / f32(n);
    let fld = src_a[idx];
    let density_k = params.shade0.x;

    if (fld.x * density_k < 0.005 && fld.y < 0.005) {
        dst_a[idx] = vec4<f32>(1.0, 0.0, 0.0, 0.5);
        return;
    }

    let ldir = normalize(params.light.xyz);
    let shadow_steps = params.counts.y;
    let s_len = 0.78 / f32(max(shadow_steps, 1u));
    var shadow_od = 0.0;
    for (var j = 1u; j <= shadow_steps; j = j + 1u) {
        let suvw = uvw + ldir * (f32(j) * s_len * 0.54);
        if (all(suvw >= vec3<f32>(0.0)) && all(suvw <= vec3<f32>(1.0))) {
            shadow_od += max(trilerp_src(suvw, n).x, 0.0) * density_k * s_len;
        }
    }
    let light_tr = exp(-shadow_od * 1.55);

    // 6-neighbor inside-out fire scatter pre-integrated into .y
    let o = 3.5 / f32(n);
    var h = 0.0;
    h += trilerp_src(uvw + vec3<f32>(o, 0.0, 0.0), n).y;
    h += trilerp_src(uvw - vec3<f32>(o, 0.0, 0.0), n).y;
    h += trilerp_src(uvw + vec3<f32>(0.0, o, 0.0), n).y;
    h += trilerp_src(uvw - vec3<f32>(0.0, o, 0.0), n).y;
    h += trilerp_src(uvw + vec3<f32>(0.0, 0.0, o), n).y;
    h += trilerp_src(uvw - vec3<f32>(0.0, 0.0, o), n).y;
    let nearby_h = h / 6.0;

    // 3D density gradient magnitude for Fresnel rim / 3D anime cel outline
    let gx = src_a[idx3(p.x + 1, p.y, p.z, n)].x - src_a[idx3(p.x - 1, p.y, p.z, n)].x;
    let gy = src_a[idx3(p.x, p.y + 1, p.z, n)].x - src_a[idx3(p.x, p.y - 1, p.z, n)].x;
    let gz = src_a[idx3(p.x, p.y, p.z + 1, n)].x - src_a[idx3(p.x, p.y, p.z - 1, n)].x;
    let grad_mag = clamp(length(vec3<f32>(gx, gy, gz)) * 2.5, 0.0, 1.0);

    // Upward ambient skylight hint
    let sky_ao = clamp(0.42 + 0.58 * uvw.y, 0.0, 1.0);

    dst_a[idx] = vec4<f32>(light_tr, nearby_h, grad_mag, sky_ao);
}

// ---------------------------------------------------------------------------
// 7. Volumetric Raymarcher (Precomputed Light Grid + Procedural Detail + Cel + Camera Rig)
// ---------------------------------------------------------------------------
fn rotate_camera(v: vec3<f32>, yaw: f32, pitch: f32) -> vec3<f32> {
    let cp = cos(pitch);
    let sp = sin(pitch);
    let vp = vec3<f32>(v.x, v.y * cp - v.z * sp, v.y * sp + v.z * cp);
    let cy = cos(yaw);
    let sy = sin(yaw);
    return vec3<f32>(vp.x * cy + vp.z * sy, vp.y, -vp.x * sy + vp.z * cy);
}

fn raymarch_3d(uv: vec2<f32>, jitter: f32) -> vec4<f32> {
    let n = i32(params.dims.x);
    let yaw = params.cam_loop.y;
    let pitch = params.cam_loop.z;

    let base_ro = vec3<f32>(0.0, 0.0, 2.05);
    let scr = (uv * 2.0 - 1.0) * vec2<f32>(1.0, -1.0);
    let base_rd = normalize(vec3<f32>(scr * 0.94, -1.92));

    let ro = rotate_camera(base_ro, yaw, pitch);
    let rd = rotate_camera(base_rd, yaw, pitch);

    let bmin = vec3<f32>(-0.92);
    let bmax = vec3<f32>(0.92);
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-5), abs(rd) < vec3<f32>(1e-5));
    let t0 = (bmin - ro) * inv_rd;
    let t1 = (bmax - ro) * inv_rd;
    let tmin3 = min(t0, t1);
    let tmax3 = max(t0, t1);
    let t_near = max(max(max(tmin3.x, tmin3.y), tmin3.z), 0.0);
    let t_far = min(min(tmax3.x, tmax3.y), tmax3.z);
    if (t_far <= t_near) {
        return vec4<f32>(0.0);
    }

    let steps = params.counts.x;
    let step_len = (t_far - t_near) / f32(steps);
    let ldir = normalize(params.light.xyz);
    let density_k = params.shade0.x;
    let emit_k = params.shade0.y;
    let scatter_k = params.phys1.w;
    let use_bb = params.flags.y == 1u;
    let pal_cnt = params.flags.z;
    let is_loop = params.tile_meta.y == 1u;
    let is_strip = params.tile_meta.z == 1u;
    let cel_on = params.tile_meta.w == 1u;
    let p_t = params.time.z;
    let sim_t = params.time.y;
    let seed = params.time.w;

    let cos_t = dot(rd, ldir);
    let hg = mix(0.65, 1.45, clamp((cos_t * 0.5 + 0.5), 0.0, 1.0));
    let back_rim = pow(clamp(dot(-rd, ldir) * 0.5 + 0.5, 0.0, 1.0), 2.5);

    var transmittance = 1.0;
    var accum = vec3<f32>(0.0);

    for (var i = 0u; i < steps; i = i + 1u) {
        if (transmittance < 0.015) {
            break;
        }
        let dist = t_near + (f32(i) + jitter) * step_len;
        let p = ro + rd * dist;
        let uvw = p * 0.54 + 0.5;
        let fld = trilerp_src(uvw, n);
        var dens = max(fld.x, 0.0) * density_k;

        if (dens > 0.012) {
            // Procedural high-frequency Worley/fBM micro-detail erosion breaks up 64^3 cotton softness!
            let dp = uvw * 5.4 + vec3<f32>(0.0, -sim_t * 0.32, sim_t * 0.14);
            let micro_n = fbm3(dp, 2, seed + 17.3);
            let micro_w = 1.0 - clamp(worley3(dp * 0.72, seed + 41.1), 0.0, 1.0);
            let billow = mix(micro_n, micro_w, 0.45);
            let edge_erosion = smoothstep(0.05, 0.72, dens * 0.35);
            dens *= mix(smoothstep(0.24, 0.74, billow) * 1.45, 0.78 + 0.44 * billow, edge_erosion);
        }

        if (dens > 0.012) {
            // Single trilinear fetch from pre-integrated 3D light/scatter grid (10x faster!)
            let lg = trilerp_aux(uvw, n);
            var light_tr = lg.x;
            let nearby_h = clamp(lg.y * 0.72, 0.0, 1.15);
            let grad_rim = lg.z;
            let sky_ao = lg.w;

            // Stylized 3D Anime Cel-Shading option: crisp 3-band shadow ramp + backlit silver-lining!
            if (cel_on) {
                let band_lo = smoothstep(0.16, 0.24, light_tr);
                let band_hi = smoothstep(0.56, 0.66, light_tr);
                light_tr = 0.16 + 0.42 * band_lo + 0.52 * band_hi;
            }

            // Temperature-cooled soot albedo: cooled fire smoke shifts naturally to dark charcoal + sunlit rim
            // instead of staying brick-red!
            let coolness = 1.0 - smoothstep(0.06, 0.45, fld.y);
            let pal_smoke = sample_palette_stops(clamp(0.04 + light_tr * 0.24, 0.0, 0.32), params.palette, pal_cnt);
            let soot_dark = srgb_to_linear(vec3<f32>(0.08, 0.08, 0.10));
            let soot_lit = srgb_to_linear(vec3<f32>(0.42, 0.40, 0.42));
            let cooled_soot = mix(soot_dark, soot_lit, clamp(light_tr * 0.85 + sky_ao * 0.20, 0.0, 1.0));
            let smoke_alb = select(pal_smoke, mix(pal_smoke, cooled_soot, coolness * 0.72), use_bb);

            let rim_boost = select(0.15, 0.62, cel_on) * grad_rim * (0.35 + 0.65 * back_rim) * light_tr;
            let lit_smoke = smoke_alb * (0.24 + 1.85 * light_tr * hg + rim_boost);

            // Direct internal fire emission
            var heat = clamp(fld.y * 0.72, 0.0, 1.30);
            if (cel_on) {
                let h_b1 = smoothstep(0.22, 0.30, heat);
                let h_b2 = smoothstep(0.62, 0.72, heat);
                heat = heat * 0.35 + (0.35 * h_b1 + 0.55 * h_b2);
            }
            var fire_col: vec3<f32>;
            if (use_bb) {
                fire_col = ramp_blackbody(heat);
            } else {
                fire_col = sample_palette_stops(clamp(0.24 + heat * 0.62, 0.0, 1.0), params.palette, pal_cnt);
            }
            let direct_emit = fire_col * pow(max(heat, 0.0), 1.55) * emit_k * 0.85;

            var scatter_col: vec3<f32>;
            if (use_bb) {
                scatter_col = ramp_blackbody(min(nearby_h, 0.76));
            } else {
                scatter_col = sample_palette_stops(clamp(0.28 + nearby_h * 0.45, 0.0, 0.88), params.palette, pal_cnt);
            }
            let inner_scatter = scatter_col * nearby_h * scatter_k * smoothstep(0.05, 0.85, dens * 0.32) * 0.62;

            let step_a = 1.0 - exp(-dens * step_len * 1.35);
            accum += transmittance * (lit_smoke + inner_scatter + direct_emit) * step_a;
            transmittance *= (1.0 - step_a);
        }
    }

    let env_out = select(1.0 - smoothstep(max(params.shade0.z, 0.72), 0.99, p_t), 1.0, is_loop);
    let edge_fade = select(border_fade_organic(uv, params.shade0.w, seed), border_fade_strip(uv, params.shade0.w), is_strip);
    let fade = edge_fade * env_out;
    let alpha = clamp((1.0 - transmittance) * fade, 0.0, 1.0);
    return vec4<f32>(accum * fade, alpha);
}

@compute @workgroup_size(8, 8, 1)
fn cs_raymarch3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = params.dims.y;
    let th = params.tile_meta.x;
    if (gid.x >= tw || gid.y >= th) {
        return;
    }
    let frame_idx = params.dims.z;
    let ssaa = clamp(params.counts.z, 1u, 2u);
    let inv_s = 1.0 / f32(ssaa);
    var sum = vec4<f32>(0.0);
    for (var sy = 0u; sy < ssaa; sy = sy + 1u) {
        for (var sx = 0u; sx < ssaa; sx = sx + 1u) {
            let off = vec2<f32>((f32(sx) + 0.5) * inv_s, (f32(sy) + 0.5) * inv_s);
            let uv = vec2<f32>((f32(gid.x) + off.x) / f32(tw), (f32(gid.y) + off.y) / f32(th));
            let jit = ign(vec2<f32>(gid.xy) * f32(ssaa) + vec2<f32>(f32(sx) * 7.0, f32(sy) * 13.0) + f32(frame_idx) * 2.13);
            sum += raymarch_3d(uv, jit);
        }
    }
    let cur_out = sum / f32(ssaa * ssaa);
    let out_idx = frame_idx * tw * th + gid.y * tw + gid.x;
    let loop_w = params.cam_loop.x;
    if (loop_w >= 0.0) {
        let prev = out_frames[out_idx];
        out_frames[out_idx] = mix(cur_out, prev, clamp(loop_w, 0.0, 1.0));
    } else {
        out_frames[out_idx] = cur_out;
    }
}
