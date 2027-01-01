// 3D Volumetric Gas / Fire-to-Smoke Raymarcher (V4: Seamless Loop for all 6 archetypes + Fast Shadow Ray).
// Prepended with vfx_prelude.wgsl at compile time.
// Eliminates all discrete lines via continuous 3D pyroclastic density fields,
// Beer-Lambert optical transmittance, fast macro directional self-shadowing, and SSAA.

struct VolParams {
    // x: cell_size, y: frame_count, z: archetype, w: is_loop (0/1)
    dims: vec4<u32>,
    // x: ray_steps, y: shadow_steps, z: ssaa, w: palette_count
    counts: vec4<u32>,
    // x: use_blackbody (0/1), y: seed, z: border_margin, w: frame_offset (for chunked TDR-safe dispatch)
    flags: vec4<f32>,
    // x: density_scale, y: emission_strength, z: heat_decay, w: expansion
    phys0: vec4<f32>,
    // x: rise_speed, y: turb_amp, z: turb_freq, w: warp_strength
    phys1: vec4<f32>,
    // x: erosion_softness, yzw: light_dir
    light: vec4<f32>,
    palette: array<vec4<f32>, 6>,
};

@group(0) @binding(0) var<uniform> params: VolParams;
@group(0) @binding(1) var<storage, read_write> out_frames: array<vec4<f32>>;

struct VolSample {
    density: f32,
    heat: f32,
};

fn eval_volume(pos_in: vec3<f32>, t: f32) -> VolSample {
    let arch = params.dims.z;
    let is_loop = params.dims.w == 1u;
    let seed = params.flags.y;
    let density_scale = params.phys0.x;
    let heat_decay = params.phys0.z;
    let expansion = params.phys0.w;
    let rise_speed = params.phys1.x;
    let turb_amp = params.phys1.y;
    let turb_freq = params.phys1.z;
    let warp_strength = params.phys1.w;
    let erosion_soft = max(params.light.x, 0.08);

    // Buoyant vertical shift inside bounding sphere (periodic subtle hover when looping)
    var p = pos_in;
    let ang_t = t * VFX_TAU;
    if (!is_loop) {
        p.y -= (t - 0.35) * rise_speed * 0.65;
    } else {
        p.y -= sin(ang_t) * rise_speed * 0.08;
    }

    let r = length(p);
    var res = VolSample(0.0, 0.0);

    // Continuous time coordinate (loops seamlessly around circle when is_loop)
    let time_vec = select(
        vec3<f32>(0.0, -t * 1.9, t * 0.9),
        vec3<f32>(cos(ang_t) * 0.85, sin(ang_t) * 0.85, cos(ang_t + 1.1) * 0.45),
        is_loop
    );

    if (arch == 0u || arch == 4u) {
        // FireToSmoke (0) & VoidPlume (4)
        let radius = select(
            mix(0.28, 0.72 * (0.78 + 0.22 * expansion), smoothstep(0.0, 0.72, t)),
            0.62 * (0.78 + 0.22 * expansion) * (0.94 + 0.06 * sin(ang_t)),
            is_loop
        );
        let warp = vec3<f32>(
            fbm3(p * 1.8 + time_vec, 3, seed),
            fbm3(p * 1.8 + time_vec + vec3<f32>(4.2, 1.9, 6.1), 3, seed + 13.7),
            fbm3(p * 1.8 + time_vec + vec3<f32>(8.3, 5.4, 2.7), 3, seed + 29.3)
        ) - 0.5;
        let pw = p + warp * warp_strength * 0.85;
        let rw = length(pw);

        let n = fbm3(pw * turb_freq + time_vec * 1.15, 4, seed + 3.1);
        let w = 1.0 - clamp(worley3(pw * (turb_freq * 0.82) + time_vec * 0.55, seed + 17.5), 0.0, 1.0);
        let billow = mix(n, w, 0.48);

        let shell = 1.0 - smoothstep(radius * 0.28, radius * 1.05, rw);
        let raw_d = (shell * 1.45 + (billow - 0.42) * turb_amp * 1.35) * (1.0 - smoothstep(0.60, 1.02, r));
        let dissolve = select(smoothstep(0.46, 0.99, t), 0.16 + 0.05 * cos(ang_t), is_loop);
        let d = max(raw_d, 0.0) * smoothstep(dissolve - erosion_soft, dissolve + erosion_soft, billow + 0.18 * (1.0 - rw / max(radius, 0.1)));

        let env = select(smoothstep(0.0, 0.12, t) * (1.0 - smoothstep(0.76, 0.99, t)), 1.0, is_loop);
        let core = 1.0 - smoothstep(0.0, radius * 0.86, rw);
        let crack = smoothstep(0.40, 0.78, billow);
        let heat_fade = select(
            exp(-t * heat_decay * 1.45),
            exp(-0.28 * heat_decay) * (0.88 + 0.12 * sin(ang_t + 0.7)),
            is_loop
        );
        let heat = clamp((core * 0.95 + crack * 0.65) * heat_fade * (1.0 - dissolve * 0.85) * 1.65, 0.0, 1.5);

        res.density = d * density_scale * env;
        res.heat = heat * env;
    } else if (arch == 1u) {
        // PyroclasticExplosion: bold billowing Worley lobes + fierce glowing inner cracks
        let radius = select(
            mix(0.22, 0.74 * (0.80 + 0.20 * expansion), pow(smoothstep(0.0, 0.85, t), 0.72)),
            0.64 * (0.80 + 0.20 * expansion) * (0.93 + 0.07 * sin(ang_t)),
            is_loop
        );
        let warp = vec3<f32>(
            fbm3(p * 1.5 + time_vec * 0.8, 3, seed),
            fbm3(p * 1.5 + time_vec * 0.8 + vec3<f32>(3.1, 7.2, 1.5), 3, seed + 11.3),
            fbm3(p * 1.5 + time_vec * 0.8 + vec3<f32>(6.4, 2.3, 8.1), 3, seed + 23.9)
        ) - 0.5;
        let pw = p + warp * warp_strength * 0.58;
        let cell_lobe = 1.0 - smoothstep(0.0, 0.95, worley3(pw * (turb_freq * 0.85) + time_vec * 0.45, seed + 5.7));
        let detail = fbm3(pw * turb_freq * 1.4 + time_vec, 4, seed + 19.3);
        let disp = (cell_lobe * 0.65 + detail * 0.35 - 0.38) * turb_amp * 0.52;
        let sdf = length(pw) - (radius + disp);
        let base_d = (1.0 - smoothstep(-0.18, 0.14, sdf)) * (1.0 - smoothstep(0.72, 1.0, r));
        let dissolve = select(smoothstep(0.54, 0.99, t), 0.14 + 0.05 * cos(ang_t), is_loop);
        let d = base_d * smoothstep(dissolve - erosion_soft, dissolve + erosion_soft, cell_lobe * 0.6 + detail * 0.55);

        let env = select(smoothstep(0.0, 0.06, t) * (1.0 - smoothstep(0.78, 0.99, t)), 1.0, is_loop);
        // Glow hottest inside fissures between billowing dark smoke lobes
        let crack = 1.0 - smoothstep(0.14, 0.52, cell_lobe);
        let core_h = 1.0 - smoothstep(0.0, radius * 0.92, length(pw));
        let heat_fade = select(
            exp(-t * heat_decay * 1.6),
            exp(-0.25 * heat_decay) * (0.88 + 0.12 * sin(ang_t)),
            is_loop
        );
        let heat = clamp((crack * 0.85 + core_h * 0.65) * heat_fade * 1.7, 0.0, 1.5);

        res.density = d * density_scale * env;
        res.heat = heat * env;
    } else if (arch == 2u || arch == 5u) {
        // RollingSmoke (2) & FrostMist (5)
        let radius = select(
            mix(0.28, 0.72 * (0.78 + 0.22 * expansion), smoothstep(0.0, 0.78, t)),
            0.64 * (0.78 + 0.22 * expansion) * (0.95 + 0.05 * sin(ang_t)),
            is_loop
        );
        let warp = vec3<f32>(
            fbm3(p * 1.4 + time_vec * 0.9, 3, seed),
            fbm3(p * 1.4 + time_vec * 0.9 + vec3<f32>(5.3, 1.1, 4.7), 3, seed + 17.1),
            fbm3(p * 1.4 + time_vec * 0.9 + vec3<f32>(2.4, 8.2, 1.9), 3, seed + 31.7)
        ) - 0.5;
        let pw = p + warp * warp_strength * 0.85;
        let billow = fbm3(pw * turb_freq + time_vec, 4, seed + 2.3);
        let soft_shell = 1.0 - smoothstep(radius * 0.2, radius * 1.05, length(pw));
        let dissolve = select(smoothstep(0.42, 0.98, t), 0.15 + 0.05 * sin(ang_t), is_loop);
        let d = soft_shell * smoothstep(dissolve - erosion_soft, dissolve + erosion_soft, billow * 1.05) * (1.0 - smoothstep(0.62, 0.98, r));
        let env = select(smoothstep(0.0, 0.12, t) * (1.0 - smoothstep(0.72, 0.99, t)), 1.0, is_loop);
        res.density = max(d, 0.0) * density_scale * env;
        res.heat = select(0.0, clamp(billow * soft_shell * 0.85, 0.0, 1.0), arch == 5u);
    } else {
        // MagicOrb (3): seamless swirling arcane plasma sphere
        let spin = mat3x3<f32>(
            vec3<f32>(cos(ang_t), 0.0, sin(ang_t)),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(-sin(ang_t), 0.0, cos(ang_t))
        );
        let ps = spin * p;
        let warp = vec3<f32>(
            fbm3(ps * 2.1 + time_vec, 3, seed),
            fbm3(ps * 2.1 + time_vec + vec3<f32>(3.9, 6.2, 1.4), 3, seed + 13.1),
            fbm3(ps * 2.1 + time_vec + vec3<f32>(7.1, 2.5, 5.8), 3, seed + 29.7)
        ) - 0.5;
        let pw = ps + warp * warp_strength * 0.55;
        let n = fbm3(pw * turb_freq + time_vec * 0.9, 4, seed);
        let sphere_falloff = 1.0 - smoothstep(0.28, 0.72, r);
        let shell_ring = exp(-pow((r - 0.44) / 0.16, 2.0)) * (0.45 + 0.85 * n);
        let core = exp(-r * r * 7.5);
        let d = (sphere_falloff * n * 0.95 + shell_ring * 0.65 + core * 0.9) * (1.0 - smoothstep(0.62, 0.92, r));
        let env = select(smoothstep(0.0, 0.10, t) * (1.0 - smoothstep(0.76, 0.99, t)), 1.0, is_loop);
        res.density = max(d, 0.0) * density_scale * env;
        res.heat = clamp((core * 1.15 + shell_ring * 0.85 + n * sphere_falloff * 0.45) * env, 0.0, 1.4);
    }

    return res;
}

// Fast 2-octave macro density estimator for directional self-shadow rays (~10x cheaper than full eval_volume!)
// Omits 3-channel domain warp & 27-tap Worley3 while preserving macro silhouette occlusion & transmittance.
fn eval_volume_shadow(pos_in: vec3<f32>, t: f32) -> f32 {
    let arch = params.dims.z;
    let is_loop = params.dims.w == 1u;
    let seed = params.flags.y;
    let density_scale = params.phys0.x;
    let expansion = params.phys0.w;
    let rise_speed = params.phys1.x;
    let turb_amp = params.phys1.y;
    let turb_freq = params.phys1.z;
    let erosion_soft = max(params.light.x, 0.08);

    var p = pos_in;
    let ang_t = t * VFX_TAU;
    if (!is_loop) {
        p.y -= (t - 0.35) * rise_speed * 0.65;
    } else {
        p.y -= sin(ang_t) * rise_speed * 0.08;
    }

    let r = length(p);
    if (r >= 1.02) {
        return 0.0;
    }

    let time_vec = select(
        vec3<f32>(0.0, -t * 1.9, t * 0.9),
        vec3<f32>(cos(ang_t) * 0.85, sin(ang_t) * 0.85, cos(ang_t + 1.1) * 0.45),
        is_loop
    );

    if (arch == 3u) {
        // MagicOrb macro density
        let n = fbm3(p * turb_freq + time_vec * 0.9, 2, seed);
        let sphere_falloff = 1.0 - smoothstep(0.28, 0.72, r);
        let shell_ring = exp(-pow((r - 0.44) / 0.16, 2.0)) * (0.45 + 0.85 * n);
        let core = exp(-r * r * 7.5);
        let env = select(smoothstep(0.0, 0.10, t) * (1.0 - smoothstep(0.76, 0.99, t)), 1.0, is_loop);
        return max((sphere_falloff * n * 0.95 + shell_ring * 0.65 + core * 0.9) * (1.0 - smoothstep(0.62, 0.92, r)), 0.0) * density_scale * env;
    }

    // Macro density approximation for FireToSmoke (0), Pyroclastic (1), RollingSmoke (2), VoidPlume (4), FrostMist (5)
    let is_pyro = arch == 1u;
    let is_smoke = arch == 2u || arch == 5u;
    let radius = select(
        select(
            mix(0.28, 0.72 * (0.78 + 0.22 * expansion), smoothstep(0.0, 0.75, t)),
            mix(0.22, 0.74 * (0.80 + 0.20 * expansion), pow(smoothstep(0.0, 0.85, t), 0.72)),
            is_pyro
        ),
        0.63 * (0.78 + 0.22 * expansion) * (0.94 + 0.06 * sin(ang_t)),
        is_loop
    );

    let billow = fbm3(p * turb_freq + time_vec, 2, seed + 3.1);
    let shell = 1.0 - smoothstep(radius * 0.22, radius * 1.08, r);
    let raw_d = (shell * 1.40 + (billow - 0.44) * turb_amp * 1.10) * (1.0 - smoothstep(0.62, 1.0, r));
    let dissolve = select(
        select(smoothstep(0.46, 0.99, t), smoothstep(0.42, 0.98, t), is_smoke),
        0.15 + 0.05 * cos(ang_t),
        is_loop
    );
    let env = select(smoothstep(0.0, 0.10, t) * (1.0 - smoothstep(0.75, 0.99, t)), 1.0, is_loop);
    let d = max(raw_d, 0.0) * smoothstep(dissolve - erosion_soft, dissolve + erosion_soft, billow + 0.16 * (1.0 - r / max(radius, 0.1)));
    return d * density_scale * env;
}

fn raymarch_pixel(uv: vec2<f32>, t: f32, jitter: f32) -> vec4<f32> {
    let ro = vec3<f32>(0.0, 0.0, 2.25);
    let screen = (uv * 2.0 - 1.0) * vec2<f32>(1.0, -1.0);
    let rd = normalize(vec3<f32>(screen * 0.92, -1.95));

    // Ray-sphere intersection against bounding radius 1.0
    let b = dot(ro, rd);
    let c = dot(ro, ro) - 1.0;
    let h = b * b - c;
    if (h < 0.0) {
        return vec4<f32>(0.0);
    }
    let sh = sqrt(h);
    let t_near = max(-b - sh, 0.0);
    let t_far = -b + sh;

    let steps = params.counts.x;
    let shadow_steps = params.counts.y;
    let pal_cnt = params.counts.w;
    let use_bb = params.flags.x > 0.5;
    let emission_k = params.phys0.y;
    let ldir = normalize(params.light.yzw);

    let step_len = (t_far - t_near) / f32(steps);
    let s_len = 0.85 / f32(max(shadow_steps, 1u));
    var transmittance = 1.0;
    var accum = vec3<f32>(0.0);

    // Subtle Henyey-Greenstein forward scattering phase
    let cos_theta = dot(rd, ldir);
    let g = 0.25;
    let hg = (1.0 - g * g) / (4.0 * VFX_PI * pow(max(1.0 + g * g - 2.0 * g * cos_theta, 0.05), 1.5));
    let phase = mix(0.65, 1.45, clamp(hg * 3.2, 0.0, 1.0));

    for (var i = 0u; i < steps; i = i + 1u) {
        if (transmittance < 0.015) {
            break;
        }
        let dist = t_near + (f32(i) + jitter) * step_len;
        let p = ro + rd * dist;
        let s = eval_volume(p, t);

        if (s.density > 0.002) {
            // Fast macro directional self-shadow march (2-octave estimator)
            var shadow_od = 0.0;
            for (var j = 1u; j <= shadow_steps; j = j + 1u) {
                let sp = p + ldir * ((f32(j) - 0.35 + jitter * 0.35) * s_len);
                if (dot(sp, sp) < 1.0) {
                    shadow_od += eval_volume_shadow(sp, t) * s_len;
                }
            }
            let light_tr = exp(-shadow_od * 1.9);

            // Base smoke albedo with directional lighting + rich soot-to-warm-smoke contrast
            let smoke_albedo = sample_palette_stops(clamp(0.06 + light_tr * 0.28, 0.0, 0.36), params.palette, pal_cnt);
            let lit_smoke = smoke_albedo * (0.34 + 1.85 * light_tr * phase);

            // Internal fire / plasma emission (rich blackbody glow!)
            var emit_col: vec3<f32>;
            if (use_bb) {
                emit_col = ramp_blackbody(s.heat);
            } else {
                emit_col = sample_palette_stops(clamp(0.28 + s.heat * 0.60, 0.0, 1.0), params.palette, pal_cnt);
            }
            let emission = emit_col * pow(max(s.heat, 0.0), 1.35) * emission_k * 1.25;

            let step_alpha = 1.0 - exp(-s.density * step_len * 1.65);
            accum += transmittance * (lit_smoke * step_alpha + emission * step_alpha * 1.0);
            transmittance *= (1.0 - step_alpha);
        }
    }

    let alpha = clamp(1.0 - transmittance, 0.0, 1.0);
    let fade = border_fade(uv, params.flags.z);
    return vec4<f32>(accum * fade, alpha * fade);
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cell = params.dims.x;
    let total_frames = params.dims.y;
    let frame_idx = gid.z + u32(max(params.flags.w, 0.0));
    if (gid.x >= cell || gid.y >= cell || frame_idx >= total_frames) {
        return;
    }
    let is_loop = params.dims.w == 1u;
    let t = select(
        select(f32(frame_idx) / max(f32(total_frames - 1u), 1.0), 0.35, total_frames <= 1u),
        f32(frame_idx) / max(f32(total_frames), 1.0),
        is_loop
    );

    let ssaa = clamp(params.counts.z, 1u, 3u);
    var sum = vec4<f32>(0.0);
    let inv_s = 1.0 / f32(ssaa);
    for (var sy = 0u; sy < ssaa; sy = sy + 1u) {
        for (var sx = 0u; sx < ssaa; sx = sx + 1u) {
            let off = vec2<f32>((f32(sx) + 0.5) * inv_s, (f32(sy) + 0.5) * inv_s);
            let uv = (vec2<f32>(gid.xy) + off) / f32(cell);
            let jit = ign(vec2<f32>(gid.xy) * f32(ssaa) + vec2<f32>(f32(sx) * 7.0, f32(sy) * 13.0) + f32(frame_idx) * 3.17);
            sum += raymarch_pixel(uv, t, jit);
        }
    }
    let avg = sum / f32(ssaa * ssaa);
    let out_idx = frame_idx * cell * cell + gid.y * cell + gid.x;
    out_frames[out_idx] = avg;
}
