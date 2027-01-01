// Coupled Interwoven VFX Engine (V4):
// ONE shared 2D Navier-Stokes velocity field drives:
//   1. Dense pigment/ink mass (sculptural volume & dark daylight contrast)
//   2. Hot energy/plasma core (literally braided inside the ink curls!)
//   3. Fixed dual-phase advected Flowmap UVs (continuous sim_time wrap + proper triangle blend)
//   4. Coupled GPU Lagrangian droplet/spark particles (staggered spawns, velocity-stretched)
//   5. Data-driven custom brush keyframe timelines (`gestures` storage buffer)
//   6. Seamless PlaybackMode::Loop via dual-cycle temporal crossfade & optional flowmap export
// Prepended with vfx_prelude.wgsl at compile time.

struct CoupledParams {
    // x: sim_size, y: tile_w, z: frame_idx, w: frame_count
    dims: vec4<u32>,
    // x: tile_h, y: gesture_count, z: is_loop (0/1), w: is_strip (0/1)
    tile_meta: vec4<u32>,
    // x: dt, y: sim_time, z: progress_cur, w: seed
    time: vec4<f32>,
    // x: progress_prev, y: phase_rate, z: loop_blend_w (<0 = overwrite, 0..1 = mix(cur, prev, w)), w: unused
    time_ext: vec4<f32>,
    // x: diss_mass, y: diss_vel, z: diss_energy, w: vorticity
    phys0: vec4<f32>,
    // x: buoyancy, y: curl_strength, z: optical_density, w: fade_out_start
    phys1: vec4<f32>,
    // x: cavity_strength, y: cavity_scale, z: cavity_softness, w: flow_uv_strength
    cavity: vec4<f32>,
    // x: particle_coupling, y: particle_glow, z: impact_punch, w: border_margin
    fx: vec4<f32>,
    // xyz: hue_shift_shadow (sRGB), w: unused
    shadow: vec4<f32>,
    // x: gesture_preset, y: advect_mode (0=vel,1=matter,2=flow_uv), z: particle_count, w: palette_count
    flags: vec4<u32>,
    palette: array<vec4<f32>, 6>,
};

struct Particle {
    // xy: pos [0,1], zw: vel
    pos_vel: vec4<f32>,
    // x: life, y: max_life, z: radius, w: kind (0 = spark, 1 = ink bead)
    life_props: vec4<f32>,
};

struct BrushKeyframe {
    // xy: pos [0,1], zw: vel
    pos_vel: vec4<f32>,
    // x: time [0,1], y: radius, z: ink_amount, w: plasma_amount
    props: vec4<f32>,
    // x: force, yzw: unused
    extra: vec4<f32>,
};

struct BrushSample {
    pos: vec2<f32>,
    vel: vec2<f32>,
    radius: f32,
    ink: f32,
    plasma: f32,
    force: f32,
    weight: f32,
};

@group(0) @binding(0) var<uniform> params: CoupledParams;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst_a: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aux_vel: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> aux_flow: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(6) var<storage, read_write> out_frames: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> gestures: array<BrushKeyframe>;

fn c_idx(x: i32, y: i32, n: i32) -> u32 {
    let cx = clamp(x, 0, n - 1);
    let cy = clamp(y, 0, n - 1);
    return u32(cy * n + cx);
}

fn c_bilerp_src(uv: vec2<f32>, n: i32) -> vec4<f32> {
    let p = clamp(uv * f32(n) - 0.5, vec2<f32>(0.0), vec2<f32>(f32(n - 1) - 1e-4));
    let i0 = vec2<i32>(floor(p));
    let f = p - vec2<f32>(i0);
    let c00 = src_a[c_idx(i0.x, i0.y, n)];
    let c10 = src_a[c_idx(i0.x + 1, i0.y, n)];
    let c01 = src_a[c_idx(i0.x, i0.y + 1, n)];
    let c11 = src_a[c_idx(i0.x + 1, i0.y + 1, n)];
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn c_bilerp_vel(uv: vec2<f32>, n: i32) -> vec2<f32> {
    let p = clamp(uv * f32(n) - 0.5, vec2<f32>(0.0), vec2<f32>(f32(n - 1) - 1e-4));
    let i0 = vec2<i32>(floor(p));
    let f = p - vec2<f32>(i0);
    let c00 = aux_vel[c_idx(i0.x, i0.y, n)].xy;
    let c10 = aux_vel[c_idx(i0.x + 1, i0.y, n)].xy;
    let c01 = aux_vel[c_idx(i0.x, i0.y + 1, n)].xy;
    let c11 = aux_vel[c_idx(i0.x + 1, i0.y + 1, n)].xy;
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn c_bilerp_flow(uv: vec2<f32>, n: i32) -> vec4<f32> {
    let p = clamp(uv * f32(n) - 0.5, vec2<f32>(0.0), vec2<f32>(f32(n - 1) - 1e-4));
    let i0 = vec2<i32>(floor(p));
    let f = p - vec2<f32>(i0);
    let c00 = aux_flow[c_idx(i0.x, i0.y, n)];
    let c10 = aux_flow[c_idx(i0.x + 1, i0.y, n)];
    let c01 = aux_flow[c_idx(i0.x, i0.y + 1, n)];
    let c11 = aux_flow[c_idx(i0.x + 1, i0.y + 1, n)];
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

// Swept capsule Gaussian eliminates beaded puff stamping along fast calligraphic arcs!
fn c_capsule_gauss(uv: vec2<f32>, a: vec2<f32>, b: vec2<f32>, rad: f32) -> f32 {
    let d = sd_capsule(uv, a, b, 0.0);
    return exp(-(d * d) / max(rad * rad, 1e-5));
}

// Evaluate user-provided sorted keyframe brush timeline (`gestures[]`)
fn sample_custom_gesture(t_in: f32, count: u32) -> BrushSample {
    var out = BrushSample(vec2<f32>(0.5), vec2<f32>(0.0), 0.08, 0.0, 0.0, 0.0, 0.0);
    if (count == 0u) {
        return out;
    }
    let first = gestures[0u];
    let last = gestures[count - 1u];
    if (count == 1u) {
        let env = exp(-pow((t_in - first.props.x) / 0.12, 2.0));
        out.pos = first.pos_vel.xy;
        out.vel = first.pos_vel.zw;
        out.radius = max(first.props.y, 0.015);
        out.ink = first.props.z * env;
        out.plasma = first.props.w * env;
        out.force = first.extra.x;
        out.weight = env;
        return out;
    }
    if (t_in < first.props.x - 1e-3 || t_in > last.props.x + 1e-3) {
        return out;
    }
    var k0 = first;
    var k1 = last;
    for (var i = 0u; i < count - 1u; i = i + 1u) {
        let a = gestures[i];
        let b = gestures[i + 1u];
        if (t_in >= a.props.x && t_in <= b.props.x + 1e-4) {
            k0 = a;
            k1 = b;
            break;
        }
    }
    let span = max(k1.props.x - k0.props.x, 1e-4);
    let f = clamp((t_in - k0.props.x) / span, 0.0, 1.0);
    let fs = f * f * (3.0 - 2.0 * f);
    out.pos = mix(k0.pos_vel.xy, k1.pos_vel.xy, fs);
    let explicit_vel = mix(k0.pos_vel.zw, k1.pos_vel.zw, f);
    let tangent_vel = (k1.pos_vel.xy - k0.pos_vel.xy) / span;
    out.vel = select(explicit_vel, tangent_vel, length(explicit_vel) < 1e-3);
    out.radius = max(mix(k0.props.y, k1.props.y, f), 0.015);
    out.ink = mix(k0.props.z, k1.props.z, f);
    out.plasma = mix(k0.props.w, k1.props.w, f);
    out.force = mix(k0.extra.x, k1.extra.x, f);
    out.weight = 1.0;
    return out;
}

// Shared Force Brush trajectory (used by BOTH Eulerian splats AND Lagrangian particle spawner!)
fn gesture_head_pos(gesture: u32, u: f32, seed: f32, slot: u32) -> vec4<f32> {
    let center = vec2<f32>(0.5, 0.5);
    if (gesture == 0u) {
        // SlashBraided: wide calligraphic crescent arc sweeping around center
        let ang = mix(-2.15, 1.35, u);
        let r = mix(0.24, 0.29, sin(u * VFX_PI));
        let pos = center + vec2<f32>(cos(ang), sin(ang)) * r;
        let tang = vec2<f32>(-sin(ang), cos(ang));
        let out_d = vec2<f32>(cos(ang), sin(ang));
        return vec4<f32>(pos, normalize(tang * 2.6 + out_d * 0.72));
    } else if (gesture == 1u) {
        // TwinHelixImpact: dual opposing braided spirals colliding at center
        let sign = select(-1.0, 1.0, (slot % 2u) == 0u);
        let ang = mix(0.0, 4.3, u) * sign + f32(slot) * VFX_PI + seed * 0.3;
        let r = mix(0.09, 0.26, u);
        let pos = center + vec2<f32>(cos(ang), sin(ang)) * r;
        let tang = vec2<f32>(-sin(ang), cos(ang)) * sign;
        let out_d = vec2<f32>(cos(ang), sin(ang));
        return vec4<f32>(pos, normalize(tang * 2.2 + out_d * 1.15));
    } else if (gesture == 2u) {
        // SakugaBurst: multi-petal kinetic impact jets
        let fk = f32(slot % 5u);
        let a = fk * (VFX_TAU / 5.0) + seed * 0.37 + sin(fk * 2.1 + seed) * 0.28;
        let r = mix(0.06, 0.20, u);
        let pos = center + vec2<f32>(cos(a), sin(a)) * r;
        let out_d = vec2<f32>(cos(a), sin(a));
        let tang = vec2<f32>(-sin(a), cos(a)) * select(-1.0, 1.0, (slot % 2u) == 0u);
        return vec4<f32>(pos, normalize(out_d * 2.3 + tang * 1.25));
    } else if (gesture == 3u) {
        // CalligraphicFlame: rising S-curve plume
        let sx = 0.5 + sin(u * VFX_TAU * 1.1 + seed) * 0.085;
        let sy = mix(0.76, 0.44, u);
        let dir = normalize(vec2<f32>(cos(u * VFX_TAU * 1.1 + seed) * 0.9, -2.5));
        return vec4<f32>(vec2<f32>(sx, sy), dir);
    } else if (gesture == 4u) {
        // VortexMaelstrom: 3-arm braided whirlpool
        let fk = f32(slot % 3u);
        let a = fk * (VFX_TAU / 3.0) + u * 5.2 + seed * 0.3;
        let r = mix(0.11, 0.22, sin(u * VFX_PI));
        let pos = center + vec2<f32>(cos(a), sin(a)) * r;
        let tang = vec2<f32>(-sin(a), cos(a));
        let out_d = vec2<f32>(cos(a), sin(a));
        return vec4<f32>(pos, normalize(tang * 2.5 + out_d * 0.85));
    } else {
        // LightningPlasmaWake: jagged sweeping ionized ribbon (kept comfortably within vertical margin!)
        let y = mix(0.76, 0.28, u);
        let x = 0.5 + (fbm3(vec3<f32>(y * 4.5, u * 3.0, seed * 0.1), 3, seed) - 0.5) * 0.36;
        let side = select(-1.0, 1.0, (slot % 2u) == 0u);
        let dir = normalize(vec2<f32>(side * 1.4, -1.85));
        return vec4<f32>(vec2<f32>(x, y), dir);
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_init_flow_uv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if (gid.x >= n || gid.y >= n) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / f32(n);
    dst_a[gid.y * n + gid.x] = vec4<f32>(uv, uv);
}

@compute @workgroup_size(8, 8, 1)
fn cs_splat_coupled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if (gid.x >= n || gid.y >= n) {
        return;
    }
    let idx = gid.y * n + gid.x;
    let uv = (vec2<f32>(gid.xy) + 0.5) / f32(n);
    let is_loop = params.tile_meta.z == 1u;
    let p_cur = select(params.time.z, fract(params.time.z), is_loop);
    let p_prev = select(params.time_ext.x, fract(params.time_ext.x), is_loop);
    let dt = params.time.x;
    let sim_t = params.time.y;
    let seed = params.time.w;
    let gesture = params.flags.x;
    let gcount = params.tile_meta.y;
    let is_vel = params.flags.y == 0u;

    var val = src_a[idx];
    let n_mod = 0.55 + 0.85 * fbm3(vec3<f32>(uv * 6.0, sim_t * 1.6), 3, seed + 2.3);

    // Data-driven custom brush timeline takes priority when keyframes are supplied
    if (gcount > 0u) {
        let s_cur = sample_custom_gesture(p_cur, gcount);
        if (s_cur.weight > 0.01) {
            let s_prev = sample_custom_gesture(p_prev, gcount);
            let p0 = select(s_cur.pos, s_prev.pos, s_prev.weight > 0.01 && distance(s_prev.pos, s_cur.pos) < 0.35);
            let p1 = s_cur.pos;
            let rad_m = s_cur.radius;
            let rad_e = rad_m * 0.62;
            let gm = c_capsule_gauss(uv, p0, p1, rad_m) * s_cur.weight * n_mod;
            let ge = c_capsule_gauss(uv, p0, p1, rad_e) * s_cur.weight * n_mod;
            if (is_vel) {
                let vdir = select(vec2<f32>(0.0), normalize(s_cur.vel), length(s_cur.vel) > 1e-4);
                let spd = clamp(length(s_cur.vel), 0.4, 3.2) * max(s_cur.force, 0.1);
                val = vec4<f32>(val.xy + vdir * spd * gm * dt * 15.0, val.z, val.w);
            } else {
                val.x += gm * 0.82 * s_cur.ink * dt * 9.5;
                val.y += ge * 1.18 * s_cur.plasma * dt * 10.5;
                val.z = max(val.z, gm * 0.02);
                val.w = max(val.w, length(s_cur.vel) * ge * 0.8);
            }
        }
        dst_a[idx] = val;
        return;
    }

    // Built-in Force Brush presets with smooth swept-capsule splats across substeps!
    let emit_end = select(select(0.44, 0.54, gesture == 3u || gesture == 1u), 0.999, is_loop);
    if (p_cur <= emit_end) {
        let u_cur = clamp(p_cur / emit_end, 0.0, 1.0);
        let u_prev_raw = clamp(p_prev / emit_end, 0.0, 1.0);
        let u_prev = select(u_prev_raw, u_cur, abs(u_cur - u_prev_raw) > 0.25);

        let env = select(
            smoothstep(0.0, 0.08, u_cur + 0.03) * (1.0 - smoothstep(0.72, 1.0, u_cur)),
            0.78 + 0.22 * sin(u_cur * VFX_TAU),
            is_loop
        );
        let brush_count = select(select(1u, 2u, gesture == 1u || gesture == 5u), 5u, gesture == 2u);
        let b_cnt = select(brush_count, 3u, gesture == 4u);

        for (var k = 0u; k < 5u; k = k + 1u) {
            if (k >= b_cnt) {
                break;
            }
            let h_cur = gesture_head_pos(gesture, u_cur, seed, k);
            let h_prev = gesture_head_pos(gesture, u_prev, seed, k);
            let p0 = select(h_cur.xy, h_prev.xy, distance(h_prev.xy, h_cur.xy) < 0.25);
            let p1 = h_cur.xy;
            let dir = h_cur.zw;

            let taper = select(mix(0.85, 1.2, sin(u_cur * VFX_PI)), 0.95 + 0.12 * sin(u_cur * VFX_TAU), is_loop);
            let rad_mass = select(0.084, 0.064, b_cnt >= 3u) * taper;
            let rad_energy = rad_mass * 0.60;
            let gm = c_capsule_gauss(uv, p0, p1, rad_mass) * env * n_mod;
            let ge = c_capsule_gauss(uv, p0, p1, rad_energy) * env * n_mod;

            if (is_vel) {
                let speed = select(2.75, 2.25, b_cnt >= 3u);
                val = vec4<f32>(val.xy + dir * speed * gm * dt * 15.0, val.z, val.w);
            } else {
                let energy_bias = select(1.0, 0.55 + 0.75 * f32(k % 2u), gesture == 1u);
                val.x += gm * 0.76 * dt * 9.5;
                val.y += ge * 1.15 * energy_bias * dt * 10.5;
                val.z = max(val.z, gm * 0.02);
                val.w = max(val.w, length(dir) * ge * 0.8);
            }
        }
    }

    dst_a[idx] = val;
}

@compute @workgroup_size(8, 8, 1)
fn cs_forces_coupled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params.dims.x;
    if (gid.x >= n || gid.y >= n) {
        return;
    }
    let idx = gid.y * n + gid.x;
    let uv = (vec2<f32>(gid.xy) + 0.5) / f32(n);
    let dt = params.time.x;
    let sim_t = params.time.y;
    let seed = params.time.w;
    let buoy = params.phys1.x;
    let curl_str = params.phys1.y;

    var v = src_a[idx];
    let mat = aux_flow[idx]; // matter buffer passed via binding 4 here

    v.y -= (mat.y * buoy - mat.x * buoy * 0.12) * dt;
    let c = curl2(uv * 3.9, sim_t * 0.72, seed + 19.7);
    let act = smoothstep(0.01, 0.22, mat.x + mat.y);
    v.x += c.x * curl_str * (0.25 + 0.75 * act) * dt;
    v.y += c.y * curl_str * (0.25 + 0.75 * act) * dt;

    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let damp = smoothstep(0.0, 0.12, edge);
    v.x *= mix(0.58, 1.0, damp);
    v.y *= mix(0.58, 1.0, damp);

    let spd = length(v.xy);
    if (spd > 4.5) {
        v.x *= 4.5 / spd;
        v.y *= 4.5 / spd;
    }
    dst_a[idx] = v;
}

@compute @workgroup_size(8, 8, 1)
fn cs_curl_coupled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let x = i32(gid.x);
    let y = i32(gid.y);
    if (x >= n || y >= n) {
        return;
    }
    let v = src_a[c_idx(x, y, n)];
    let l = src_a[c_idx(x - 1, y, n)].y;
    let r = src_a[c_idx(x + 1, y, n)].y;
    let d = src_a[c_idx(x, y - 1, n)].x;
    let u = src_a[c_idx(x, y + 1, n)].x;
    dst_a[c_idx(x, y, n)] = vec4<f32>(v.xy, 0.5 * ((r - l) - (u - d)), v.w);
}

@compute @workgroup_size(8, 8, 1)
fn cs_vorticity_coupled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let x = i32(gid.x);
    let y = i32(gid.y);
    if (x >= n || y >= n) {
        return;
    }
    let v = src_a[c_idx(x, y, n)];
    let l = abs(src_a[c_idx(x - 1, y, n)].z);
    let r = abs(src_a[c_idx(x + 1, y, n)].z);
    let d = abs(src_a[c_idx(x, y - 1, n)].z);
    let u = abs(src_a[c_idx(x, y + 1, n)].z);
    var force = vec2<f32>(0.5 * (u - d), -0.5 * (r - l));
    force = (force / max(length(force), 1e-5)) * (params.phys0.w * v.z);
    var nv = v.xy + force * params.time.x;
    let spd = length(nv);
    if (spd > 4.5) {
        nv *= 4.5 / spd;
    }
    dst_a[c_idx(x, y, n)] = vec4<f32>(nv, v.z, v.w);
}

@compute @workgroup_size(8, 8, 1)
fn cs_divergence_coupled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let x = i32(gid.x);
    let y = i32(gid.y);
    if (x >= n || y >= n) {
        return;
    }
    let v = src_a[c_idx(x, y, n)];
    let l = src_a[c_idx(x - 1, y, n)].x;
    let r = src_a[c_idx(x + 1, y, n)].x;
    let d = src_a[c_idx(x, y - 1, n)].y;
    let u = src_a[c_idx(x, y + 1, n)].y;
    dst_a[c_idx(x, y, n)] = vec4<f32>(v.xyz, 0.5 * ((r - l) + (u - d)));
}

@compute @workgroup_size(8, 8, 1)
fn cs_jacobi_coupled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let x = i32(gid.x);
    let y = i32(gid.y);
    if (x >= n || y >= n) {
        return;
    }
    let div = aux_vel[c_idx(x, y, n)].w;
    let l = src_a[c_idx(x - 1, y, n)].x;
    let r = src_a[c_idx(x + 1, y, n)].x;
    let d = src_a[c_idx(x, y - 1, n)].x;
    let u = src_a[c_idx(x, y + 1, n)].x;
    dst_a[c_idx(x, y, n)] = vec4<f32>((l + r + d + u - div) * 0.25, 0.0, 0.0, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_project_coupled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let x = i32(gid.x);
    let y = i32(gid.y);
    if (x >= n || y >= n) {
        return;
    }
    let v = src_a[c_idx(x, y, n)];
    let l = aux_vel[c_idx(x - 1, y, n)].x;
    let r = aux_vel[c_idx(x + 1, y, n)].x;
    let d = aux_vel[c_idx(x, y - 1, n)].x;
    let u = aux_vel[c_idx(x, y + 1, n)].x;
    dst_a[c_idx(x, y, n)] = vec4<f32>(v.xy - 0.5 * vec2<f32>(r - l, u - d), v.z, v.w);
}

@compute @workgroup_size(8, 8, 1)
fn cs_advect_coupled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = i32(params.dims.x);
    let x = i32(gid.x);
    let y = i32(gid.y);
    if (x >= n || y >= n) {
        return;
    }
    let idx = c_idx(x, y, n);
    let uv = (vec2<f32>(gid.xy) + 0.5) / f32(n);
    let dt = params.time.x;
    let sim_t = params.time.y;
    let mode = params.flags.y; // 0=vel, 1=matter, 2=flow_uv

    let vel_here = aux_vel[idx].xy;
    let uv_back = clamp(uv - vel_here * dt * 0.44, vec2<f32>(0.0), vec2<f32>(1.0));
    let phi_hat = c_bilerp_src(uv_back, n);

    if (mode == 2u) {
        // Fixed dual-phase Flowmap UV reset using continuous sim_time wrap detection (grid-independent!)
        let rate = max(params.time_ext.y, 0.5);
        let prev_t = max(sim_t - dt, 0.0);
        let wrap_a = (sim_t <= dt * 0.5) || (floor(sim_t * rate) != floor(prev_t * rate));
        let wrap_b = (sim_t <= dt * 0.5) || (floor(sim_t * rate + 0.5) != floor(prev_t * rate + 0.5));
        let uv_a = select(phi_hat.xy, uv, wrap_a);
        let uv_b = select(phi_hat.zw, uv, wrap_b);
        dst_a[idx] = vec4<f32>(uv_a, uv_b);
        return;
    }

    let vel_back = c_bilerp_vel(uv_back, n);
    let uv_fwd = clamp(uv_back + vel_back * dt * 0.44, vec2<f32>(0.0), vec2<f32>(1.0));
    let phi_rev = c_bilerp_src(uv_fwd, n);
    var adv = phi_hat + 0.5 * (src_a[idx] - phi_rev);

    let bp = clamp(uv_back * f32(n) - 0.5, vec2<f32>(0.0), vec2<f32>(f32(n - 1) - 1e-4));
    let bi = vec2<i32>(floor(bp));
    let q00 = src_a[c_idx(bi.x, bi.y, n)];
    let q10 = src_a[c_idx(bi.x + 1, bi.y, n)];
    let q01 = src_a[c_idx(bi.x, bi.y + 1, n)];
    let q11 = src_a[c_idx(bi.x + 1, bi.y + 1, n)];
    adv = clamp(adv, min(min(q00, q10), min(q01, q11)), max(max(q00, q10), max(q01, q11)));

    if (mode == 0u) {
        dst_a[idx] = vec4<f32>(adv.xy * params.phys0.y, adv.z * 0.98, adv.w);
    } else {
        let is_loop = params.tile_meta.z == 1u;
        let tail = select(smoothstep(params.phys1.w, 0.98, params.time.z), 0.0, is_loop);
        let diss_m = mix(params.phys0.x, 0.84, tail);
        let diss_e = mix(params.phys0.z, 0.78, tail);
        let mass = max(adv.x, 0.0) * diss_m;
        let energy = max(adv.y, 0.0) * diss_e;
        let age = clamp(adv.z + dt * smoothstep(0.02, 0.25, mass + energy), 0.0, 2.0);
        let strain = clamp(adv.w * 0.985 + length(vel_here) * dt * 0.4, 0.0, 2.0);
        dst_a[idx] = vec4<f32>(mass, energy, age, strain);
    }
}

// Coupled GPU Lagrangian particles with staggered spawns riding the Navier-Stokes velocity field!
@compute @workgroup_size(64, 1, 1)
fn cs_step_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pcount = params.flags.z;
    if (gid.x >= pcount) {
        return;
    }
    let sim_n = i32(params.dims.x);
    let dt = params.time.x;
    let is_loop = params.tile_meta.z == 1u;
    let p_t = select(params.time.z, fract(params.time.z), is_loop);
    let seed = params.time.w;
    let gesture = params.flags.x;
    let gcount = params.tile_meta.y;
    let coupling = params.fx.x;

    var pt = particles[gid.x];
    var pos = pt.pos_vel.xy;
    var vel = pt.pos_vel.zw;
    var life = pt.life_props.x;
    var max_life = pt.life_props.y;
    var rad = pt.life_props.z;
    var kind = pt.life_props.w;

    let fid = f32(gid.x);
    let h1 = hash21(vec2<f32>(fid * 1.13, seed + params.time.y * 1.7));
    let h2 = hash21(vec2<f32>(seed + 7.9, fid * 0.73 + params.time.y * 2.3));

    let emit_end = select(select(0.46, 0.56, gesture == 3u || gesture == 1u), 0.999, is_loop);
    let stagger_t = ((fid + 0.5) / f32(max(pcount, 1u))) * emit_end;
    let ready_to_spawn = select(
        (p_t >= stagger_t && p_t < emit_end),
        (fract(params.time.z + fid / f32(max(pcount, 1u))) < 0.12),
        is_loop
    );

    if (life <= 0.0 && ready_to_spawn) {
        var spawn_pos = vec2<f32>(0.5);
        var spawn_dir = vec2<f32>(1.0, 0.0);
        if (gcount > 0u) {
            let gs = sample_custom_gesture(p_t, gcount);
            if (gs.weight > 0.01) {
                spawn_pos = gs.pos;
                spawn_dir = select(vec2<f32>(1.0, 0.0), normalize(gs.vel), length(gs.vel) > 1e-4);
            }
        } else {
            let u = clamp(p_t / emit_end + (h1 - 0.5) * 0.06, 0.0, 1.0);
            let slot = gid.x % 5u;
            let gh = gesture_head_pos(gesture, u, seed, slot);
            spawn_pos = gh.xy;
            spawn_dir = gh.zw;
        }
        let spread = vec2<f32>(cos(h2 * VFX_TAU), sin(h2 * VFX_TAU)) * (0.015 + 0.044 * h1);
        pos = clamp(spawn_pos + spread, vec2<f32>(0.08), vec2<f32>(0.92));
        let tang_jit = vec2<f32>(-spawn_dir.y, spawn_dir.x) * (h2 - 0.5) * 0.85;
        vel = spawn_dir * (1.15 + 1.35 * h1) + tang_jit;
        max_life = 0.28 + 0.36 * h2;
        life = max_life;
        rad = 0.008 + 0.015 * h1;
        kind = select(0.0, 1.0, (gid.x % 3u) == 0u);
    } else if (life > 0.0) {
        let fluid_v = c_bilerp_vel(pos, sim_n);
        vel = mix(vel, fluid_v * 1.08, clamp(coupling * 0.36, 0.0, 0.85));
        vel.y -= params.phys1.x * dt * 0.35;
        vel *= 0.985;
        pos += vel * dt * 0.42;
        life -= dt * 1.15;
        if (pos.x < 0.05 || pos.x > 0.95 || pos.y < 0.05 || pos.y > 0.95) {
            life = 0.0;
        }
    }

    particles[gid.x] = Particle(vec4<f32>(pos, vel), vec4<f32>(max(life, 0.0), max_life, rad, kind));
}

// Shade interwoven mass + energy + fixed dual-phase cavities + Lagrangian droplets!
@compute @workgroup_size(8, 8, 1)
fn cs_shade_coupled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = params.dims.y;
    let th = params.tile_meta.x;
    if (gid.x >= tw || gid.y >= th) {
        return;
    }
    let sim_n = i32(params.dims.x);
    let frame_idx = params.dims.z;
    let is_loop = params.tile_meta.z == 1u;
    let is_strip = params.tile_meta.w == 1u;
    let p_t = select(params.time.z, fract(params.time.z), is_loop);
    let sim_t = params.time.y;
    let seed = params.time.w;
    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(tw), (f32(gid.y) + 0.5) / f32(th));

    let mat = c_bilerp_src(uv, sim_n);
    let fuv = c_bilerp_flow(uv, sim_n);
    let mass = max(mat.x, 0.0);
    let energy = max(mat.y, 0.0);
    let age = mat.z;
    let strain = mat.w;

    // Fixed dual-phase triangle blend: wa = 0.0 at reset (phase_a = 0), peaks at 1.0 mid-cycle (phase_a = 0.5)!
    let rate = max(params.time_ext.y, 0.5);
    let phase_a = fract(sim_t * rate);
    let wa = 1.0 - abs(phase_a * 2.0 - 1.0);
    let wb = 1.0 - wa;
    let flow_k = params.cavity.w;
    let cav_sc = params.cavity.y;
    let uv_a = mix(uv, fuv.xy, flow_k) * cav_sc;
    let uv_b = mix(uv, fuv.zw, flow_k) * cav_sc;

    let n_a = mix(fbm2(uv_a, 3, seed + 5.1), worley2(uv_a * 0.9, seed + 13.7), 0.42);
    let n_b = mix(fbm2(uv_b, 3, seed + 5.1), worley2(uv_b * 0.9, seed + 13.7), 0.42);
    let flow_tex = n_a * wa + n_b * wb;

    // Carve transparent negative-space cavities inside trailing ribbons
    let cav_base = select(smoothstep(0.10, 0.88, p_t) * 0.82, 0.45, is_loop);
    let cav_prog = clamp(cav_base + age * 0.28, 0.0, 0.96) * params.cavity.x;
    let cav_soft = max(params.cavity.z, 0.08);
    let core_protect = smoothstep(0.55, 1.25, energy);
    let cavity_mask = mix(smoothstep(cav_prog - cav_soft, cav_prog + cav_soft, flow_tex + 0.12), 1.0, core_protect * 0.78);

    let optical_k = params.phys1.z;
    let raw_dens = (mass + energy * 0.58) * mix(0.0, 1.22, cavity_mask);
    var alpha = optical_alpha(raw_dens, optical_k);

    let pal_cnt = params.flags.w;
    let shadow_lin = srgb_to_linear(params.shadow.xyz);
    let body_col = sample_palette_stops(clamp(0.28 + (flow_tex - 0.35) * 0.42 + strain * 0.18, 0.16, 0.78), params.palette, pal_cnt);
    let hot_col = sample_palette_stops(clamp(0.72 + energy * 0.28, 0.65, 1.0), params.palette, pal_cnt);

    let eps = 2.0 / f32(sim_n);
    let dx = c_bilerp_src(uv + vec2<f32>(eps, 0.0), sim_n).x - c_bilerp_src(uv - vec2<f32>(eps, 0.0), sim_n).x;
    let dy = c_bilerp_src(uv + vec2<f32>(0.0, eps), sim_n).x - c_bilerp_src(uv - vec2<f32>(0.0, eps), sim_n).x;
    let shade = clamp(0.72 + 0.48 * (-dx * 0.6 - dy * 0.8), 0.35, 1.30);

    let e_ratio = clamp(energy / max(mass + energy + 0.05, 0.1), 0.0, 1.0);
    let impact_boost = 1.0 + (params.fx.z - 1.0) * exp(-pow((p_t - 0.24) / 0.16, 2.0));
    var col = mix_oklab(shadow_lin, body_col * shade, smoothstep(0.08, 0.68, e_ratio * 0.85 + flow_tex * 0.35));
    let hot_mix = smoothstep(0.42, 1.05, energy);
    col = mix_oklab(col, hot_col, hot_mix);
    var rgb = col * (alpha * (0.78 + hot_mix * 0.52 * impact_boost));

    let pcount = min(params.flags.z, 192u);
    let pglow = params.fx.y;
    let env_tail = select(1.0 - smoothstep(max(params.phys1.w, 0.72), 0.99, p_t), 1.0, is_loop);
    for (var i = 0u; i < pcount; i = i + 1u) {
        let pt = particles[i];
        let life = pt.life_props.x;
        if (life <= 0.0) {
            continue;
        }
        let ppos = pt.pos_vel.xy;
        let pvel = pt.pos_vel.zw;
        let max_l = max(pt.life_props.y, 0.1);
        let lf = clamp(life / max_l, 0.0, 1.0);
        let prad = pt.life_props.z * mix(0.45, 1.15, sin(lf * VFX_PI));

        let delta = uv - ppos;
        let stretch = clamp(length(pvel) * 0.022, 0.0, 0.055);
        if (dot(delta, delta) > pow(prad + stretch + 0.015, 2.0)) {
            continue;
        }
        let vdir = select(vec2<f32>(1.0, 0.0), normalize(pvel), length(pvel) > 0.05);
        let d_cap = sd_capsule(uv, ppos - vdir * stretch, ppos + vdir * stretch * 0.4, prad);
        let bead = (1.0 - smoothstep(-prad * 0.35, prad * 0.85, d_cap)) * env_tail;
        if (bead > 0.005) {
            let is_ink = pt.life_props.w > 0.5;
            if (is_ink) {
                rgb = mix(rgb, shadow_lin * 0.85, bead * 0.78);
                alpha = max(alpha, bead * 0.90);
            } else {
                let s_col = sample_palette_stops(clamp(0.75 + 0.25 * lf, 0.0, 1.0), params.palette, pal_cnt);
                rgb += s_col * bead * pglow * 0.85;
                alpha = max(alpha, bead * 0.92);
            }
        }
    }

    // Organic margin fade (zero circular cookie-cutter!) + no forced dead frame 0!
    let edge_fade = select(border_fade_fluid(uv, params.fx.w, seed), border_fade_strip(uv, params.fx.w), is_strip);
    let fade = edge_fade * env_tail;
    let cur_out = vec4<f32>(rgb * fade, clamp(alpha * fade, 0.0, 1.0));

    let out_idx = frame_idx * tw * th + gid.y * tw + gid.x;
    let loop_w = params.time_ext.z;
    if (loop_w >= 0.0) {
        let prev_out = out_frames[out_idx];
        out_frames[out_idx] = mix(cur_out, prev_out, clamp(loop_w, 0.0, 1.0));
    } else {
        out_frames[out_idx] = cur_out;
    }
}

// Companion velocity/flowmap frame export (bound to out_frames slot when export_flowmap is enabled)
@compute @workgroup_size(8, 8, 1)
fn cs_export_flow_coupled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = params.dims.y;
    let th = params.tile_meta.x;
    if (gid.x >= tw || gid.y >= th) {
        return;
    }
    let sim_n = i32(params.dims.x);
    let frame_idx = params.dims.z;
    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(tw), (f32(gid.y) + 0.5) / f32(th));

    let vel = c_bilerp_vel(uv, sim_n);
    let mat = c_bilerp_src(uv, sim_n);
    let alpha = optical_alpha(max(mat.x, 0.0) + max(mat.y, 0.0) * 0.58, params.phys1.z);
    let rg = clamp(vel * 0.32, vec2<f32>(-1.0), vec2<f32>(1.0)) * 0.5 + 0.5;
    let spd = clamp(length(vel) * 0.32, 0.0, 1.0);
    let cur = vec4<f32>(rg, spd, clamp(alpha, 0.0, 1.0));

    let out_idx = frame_idx * tw * th + gid.y * tw + gid.x;
    let loop_w = params.time_ext.z;
    if (loop_w >= 0.0) {
        let prev = out_frames[out_idx];
        out_frames[out_idx] = mix(cur, prev, clamp(loop_w, 0.0, 1.0));
    } else {
        out_frames[out_idx] = cur;
    }
}
