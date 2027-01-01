// Continuous Anti-Line Stylized VFX Field Renderer (V4: Seamless Loop, Strip Tiling & Decay).
// Prepended with vfx_prelude.wgsl at compile time.

struct FieldParams {
    // x: cell_size, y: frame_count, z: archetype, w: is_loop (0/1)
    dims: vec4<u32>,
    // x: ssaa, y: motion_blur_samples, z: palette_count, w: flags (bit 0 = seamless_strip_x, bit 1 = trail_taper)
    counts: vec4<u32>,
    // x: seed, y: border_margin, z: attack, w: decay
    cfg: vec4<f32>,
    // x: warp_strength, y: warp_scale, z: turbulence, w: erosion_softness
    shape0: vec4<f32>,
    // x: core_hotness, y: thickness, z: arc_span_deg, w: swirl
    shape1: vec4<f32>,
    // x: lobe_count, y: cell_w_override (0 = square cell_size), z: cell_h_override (0 = square cell_size), w: frame_offset (TDR-safe chunking)
    shape2: vec4<f32>,
    palette: array<vec4<f32>, 6>,
};

@group(0) @binding(0) var<uniform> params: FieldParams;
@group(0) @binding(1) var<storage, read_write> out_frames: array<vec4<f32>>;

// Fast 2-octave curl-inspired domain warp with optional seamless temporal looping
fn fast_warp2(p: vec2<f32>, t: f32, strength: f32, seed: f32) -> vec2<f32> {
    let q = vec2<f32>(
        fbm3(vec3<f32>(p, t), 2, seed),
        fbm3(vec3<f32>(p + vec2<f32>(5.2, 1.3), t), 2, seed + 7.3)
    ) - 0.5;
    let r = vec2<f32>(
        noise3(vec3<f32>(p + q * 2.1 + vec2<f32>(1.7, 9.2), t * 1.2), seed + 23.7),
        noise3(vec3<f32>(p + q * 2.1 + vec2<f32>(8.3, 2.8), t * 1.2), seed + 41.9)
    ) - 0.5;
    return p + r * 2.0 * strength;
}

fn fast_warp2_mode(p: vec2<f32>, t: f32, t_scale: f32, strength: f32, is_loop: bool, seed: f32) -> vec2<f32> {
    if (!is_loop) {
        return fast_warp2(p, t * t_scale, strength, seed);
    }
    let q = vec2<f32>(
        fbm_loop2(p, t, 2, seed),
        fbm_loop2(p + vec2<f32>(5.2, 1.3), t, 2, seed + 7.3)
    ) - 0.5;
    let r = vec2<f32>(
        noise_loop2(p + q * 2.1 + vec2<f32>(1.7, 9.2), t, 1.05, seed + 23.7),
        noise_loop2(p + q * 2.1 + vec2<f32>(8.3, 2.8), t, 1.05, seed + 41.9)
    ) - 0.5;
    return p + r * 2.0 * strength;
}

fn field_noise(p: vec2<f32>, t: f32, is_loop: bool, seed: f32) -> f32 {
    if (is_loop) {
        return fbm_loop2(p, t, 3, seed);
    }
    return fbm3(vec3<f32>(p, t * 2.1), 3, seed);
}

// Soft detached spark / droplet beads orbiting outward (periodic when is_loop is true)
fn soft_beads_arc(p: vec2<f32>, radius: f32, t: f32, is_loop: bool, seed: f32) -> f32 {
    var glow = 0.0;
    for (var i = 0; i < 6; i = i + 1) {
        let fi = f32(i);
        let h1 = hash21(vec2<f32>(fi, seed + 3.1));
        let h2 = hash21(vec2<f32>(seed + 9.7, fi));
        var ang: f32;
        var rad: f32;
        var size: f32;
        var env_b: f32;
        if (is_loop) {
            let phase = fract(t + h1);
            ang = mix(-VFX_PI, VFX_PI, h1) + t * VFX_TAU;
            rad = radius + (0.04 + h2 * 0.16) * phase;
            size = (0.020 + h2 * 0.018) * sin(phase * VFX_PI);
            env_b = sin(phase * VFX_PI);
        } else {
            ang = mix(-1.45, 1.45, h1) + t * 0.25;
            rad = radius + (0.06 + h2 * 0.22) * smoothstep(0.15, 0.85, t);
            size = (0.024 + h2 * 0.022) * (1.0 - smoothstep(0.42, 0.94, t));
            env_b = smoothstep(0.12, 0.34, t);
        }
        if (size > 0.002) {
            let bp = vec2<f32>(cos(ang), sin(ang)) * rad;
            let d = length(p - bp);
            glow = max(glow, (1.0 - smoothstep(size * 0.25, size * 1.8, d)) * env_b);
        }
    }
    return glow;
}

// Seamless horizontally-tiling BeamStrip / TrailStrip renderer (uv.x wraps mod 1.0, zero L/R fade)
fn eval_strip(uv: vec2<f32>, t: f32) -> vec4<f32> {
    let arch = params.dims.z;
    let is_loop = params.dims.w == 1u;
    let is_trail = (params.counts.w & 2u) != 0u;
    let pal_cnt = params.counts.z;
    let seed = params.cfg.x;
    let margin = params.cfg.y;
    let warp_s = params.shape0.x;
    let warp_sc = params.shape0.y;
    let turb = params.shape0.z;
    let core_hot = params.shape1.x;
    let thickness = clamp(params.shape1.y, 0.06, 0.48);
    let lobes = max(params.shape2.x, 1.0);

    // Integer horizontal repeat count guarantees bit-exact tiling at uv.x = 0 and uv.x = 1
    let period_x = max(floor(warp_sc * 2.0 + 0.5), 2.0);
    let ang_t = t * VFX_TAU;
    let py = (uv.y - 0.5) * 2.0; // [-1, 1] across strip height

    // Scroll seamlessly along X when animated, or evaluate static seamlessly-tiled strip on 1x1
    let x_scroll = uv.x * period_x - t * period_x;
    let z_time = select(t * 1.8, cos(ang_t) * 0.85, is_loop);
    let y_time = select(0.0, sin(ang_t) * 0.85, is_loop);

    let qx = fbm3_tile_x(vec3<f32>(x_scroll, py * 1.6 + y_time, z_time), period_x, 3, seed + 1.7) - 0.5;
    let qy = fbm3_tile_x(vec3<f32>(x_scroll + period_x * 0.37, py * 1.6 + 4.3 + y_time, z_time + 2.1), period_x, 3, seed + 11.3) - 0.5;

    let wp_x = x_scroll + qx * warp_s * 1.6;
    let wp_y = py + qy * warp_s * (0.55 + 0.35 * turb);

    let n1 = fbm3_tile_x(vec3<f32>(wp_x, wp_y * 2.1 + y_time, z_time + 5.3), period_x, 4, seed + 19.1);
    let n2 = fbm3_tile_x(vec3<f32>(wp_x * 2.0, wp_y * 3.4 - y_time, z_time + 9.7), period_x * 2.0, 3, seed + 37.9);

    let half_w = thickness * select(1.45, 1.15, is_trail);
    var alpha = 0.0;
    var color_t = 0.5;
    var energy = 0.0;

    if (arch == 0u || arch == 6u) {
        // SlashArc / VolumetricLightning -> crisp crackling energy/blade ribbon
        let wave_freq = max(floor(lobes + 0.5), 1.0);
        let bolt_off = (n1 - 0.5) * 0.52 * warp_s + sin(uv.x * VFX_TAU * wave_freq - ang_t) * 0.06;
        let d_core = abs(py - bolt_off);
        let core = exp(-pow(d_core / max(half_w * 0.34, 0.03), 2.0));
        let ribbon = (1.0 - smoothstep(half_w * 0.15, half_w * 1.65, abs(wp_y))) * (0.52 + 0.68 * n2);
        let wisp_filaments = exp(-abs(wp_y + (n2 - 0.5) * 0.42) * 6.5) * (0.45 + 0.55 * n1);
        let halo = exp(-d_core * 4.2) * 0.48 * (0.65 + 0.35 * n1);
        alpha = clamp(core * 0.95 + ribbon * 0.85 + wisp_filaments * 0.45 + halo * 0.40, 0.0, 1.0);
        color_t = clamp(0.20 + ribbon * 0.32 + wisp_filaments * 0.24 + core * 0.62, 0.0, 1.0);
        energy = ribbon * 0.78 + wisp_filaments * 0.52 + halo * 0.42 + core * core_hot * 1.15;
    } else if (arch == 3u || arch == 4u || arch == 7u) {
        // InkSplash / WispySmoke / GroundDust -> billowing painterly ink/smoke ribbon
        let body = 1.0 - smoothstep(half_w * 0.18, half_w * 1.95, abs(wp_y));
        let billow = mix(n1, n2, 0.42);
        let carved = body * smoothstep(0.18, 0.74, billow + (1.0 - abs(py)) * 0.25);
        let spine = exp(-pow(wp_y / max(half_w * 0.55, 0.05), 2.0)) * (0.45 + 0.55 * n1);
        alpha = clamp(carved * 1.15 + spine * 0.42, 0.0, 1.0);
        color_t = clamp(0.15 + billow * 0.50 + spine * 0.35, 0.0, 1.0);
        energy = alpha * (0.82 + spine * 0.38);
    } else {
        // EnergyBurst / PortalVortex / ShockwaveRing -> braided harmonic plasma beam
        let strand_freq = max(floor(lobes * 0.5 + 0.5), 1.0);
        let s1 = sin(uv.x * VFX_TAU * strand_freq - ang_t) * half_w * 0.58;
        let s2 = -s1;
        let d1 = abs(wp_y - s1);
        let d2 = abs(wp_y - s2);
        let braid = (exp(-pow(d1 / max(half_w * 0.38, 0.04), 2.0))
                   + exp(-pow(d2 / max(half_w * 0.38, 0.04), 2.0))) * (0.62 + 0.52 * n2);
        let core = exp(-pow(wp_y / max(half_w * 0.42, 0.04), 2.0)) * (0.72 + 0.38 * n1);
        let sheath = (1.0 - smoothstep(half_w * 0.25, half_w * 1.85, abs(wp_y))) * (0.40 + 0.60 * n1);
        alpha = clamp(max(braid * 0.85, sheath * 0.78) + core * 0.65, 0.0, 1.0);
        color_t = clamp(0.20 + sheath * 0.28 + braid * 0.38 + core * 0.52, 0.0, 1.0);
        energy = sheath * 0.65 + braid * 0.72 + core * core_hot * 0.95;
    }

    let fade = border_fade_strip(uv, margin);
    let final_a = clamp(alpha * fade, 0.0, 1.0);
    let rgb = sample_palette_stops(color_t, params.palette, pal_cnt) * max(energy * fade, 0.0);
    return vec4<f32>(rgb, final_a);
}

fn eval_field(uv: vec2<f32>, t: f32) -> vec4<f32> {
    if ((params.counts.w & 1u) != 0u) {
        return eval_strip(uv, t);
    }

    let arch = params.dims.z;
    let is_loop = params.dims.w == 1u;
    let pal_cnt = params.counts.z;
    let seed = params.cfg.x;
    let margin = params.cfg.y;
    let attack = clamp(params.cfg.z, 0.01, 0.45);
    // Wire cfg.decay (default 0.72) into both erosion onset and tail envelope fade!
    let decay_val = clamp(params.cfg.w, attack + 0.08, 0.95);
    let hold_t = clamp(decay_val * 0.52, attack + 0.04, 0.82);
    let decay_end = clamp(decay_val + 0.26, hold_t + 0.12, 0.98);
    let dissolve_start = clamp(decay_val * 0.50, 0.16, 0.78);

    let warp_s = params.shape0.x;
    let warp_sc = params.shape0.y;
    let turb = params.shape0.z;
    let er_soft = max(params.shape0.w, 0.06);

    let core_hot = params.shape1.x;
    let thickness = params.shape1.y;
    let arc_span = radians(clamp(params.shape1.z, 40.0, 355.0));
    let swirl = params.shape1.w;
    let lobes = max(params.shape2.x, 1.0);

    let p = (uv - 0.5) * 2.0;
    let r = length(p);
    let ang = atan2(p.y, p.x);
    let ang_t = t * VFX_TAU;

    var alpha = 0.0;
    var color_t = 0.5;
    var energy = 0.0;

    if (arch == 0u) {
        // SlashArc: sweeping crescent blade trail (or continuous orbiting blade aura in Loop mode)
        let sweep = smoothstep(0.0, 0.44, t);
        let rot_ang = select(mix(-1.42, 0.52, sweep), -ang_t, is_loop);
        let pr = rot2(rot_ang) * p;

        let pw = fast_warp2_mode(pr * 1.15, t, 2.2, warp_s * 0.60, is_loop, seed);
        let pw_norm = pw / 1.15;

        let radius = select(mix(0.55, 0.66, sweep), 0.59 + 0.035 * sin(ang_t), is_loop);
        let thick = select(
            thickness * mix(0.55, 1.12, smoothstep(0.0, 0.24, t)) * mix(1.0, 0.36, smoothstep(dissolve_start, decay_end, t)),
            thickness * (0.86 + 0.14 * sin(ang_t)),
            is_loop
        );
        let half_a = select(arc_span * 0.5 * smoothstep(0.0, 0.20, t), arc_span * 0.5, is_loop);
        let d_main = sd_arc_tapered(pw_norm, radius, half_a, thick);

        // Trailing secondary ribbon offset gently inside main blade
        let pr2 = rot2(-0.24) * pr;
        let d_trail = sd_arc_tapered(pr2 + (pw_norm - pr) * 0.9, radius - thick * 0.88, half_a * 0.88, thick * 0.55);

        let wisp_uv = select(pw * warp_sc * 0.68 + vec2<f32>(t * 1.5, -t * 0.7), pw * warp_sc * 0.68, is_loop);
        let wisp_n = field_noise(wisp_uv, t, is_loop, seed + 7.1);
        let body = smoothstep(0.095, -0.055, d_main) * (0.68 + 0.52 * wisp_n);
        let trail = smoothstep(0.11, -0.04, d_trail) * (0.36 + 0.64 * wisp_n) * 0.60;
        let halo = exp(-max(d_main + 0.015, 0.0) * 9.0) * 0.42;

        // Sharp-yet-soft leading edge core spine + detached soft spark droplets
        let core = smoothstep(0.025, -0.055, d_main) * (0.72 + 0.28 * wisp_n);
        let beads = soft_beads_arc(pr, radius + thick * 0.35, t, is_loop, seed) * 0.85;

        let dissolve = select(smoothstep(dissolve_start, decay_end, t), 0.10 + 0.05 * sin(ang_t), is_loop);
        let eroded = erode_soft(max(body, trail) + halo * 0.48, wisp_n * 1.08 + core * 0.4, dissolve, er_soft);
        let env = select(lifecycle_envelope(t, attack, hold_t, decay_end), 1.0, is_loop);

        alpha = clamp(max(eroded, beads * 0.9) * env * 1.15, 0.0, 1.0);
        color_t = clamp(0.24 + core * 0.54 + beads * 0.35 + halo * 0.14 + (wisp_n - 0.5) * 0.22, 0.0, 1.0);
        energy = (alpha * 0.74 + core * env * core_hot * 0.54 + halo * env * 0.38 + beads * env * 0.55);
    } else if (arch == 1u) {
        // ShockwaveRing: asymmetric billowing pressure ring (or dual-phase pulsing wave train in Loop mode)
        if (is_loop) {
            var acc_a = 0.0;
            var acc_c = 0.0;
            var acc_e = 0.0;
            for (var k = 0; k < 2; k = k + 1) {
                let ph = fract(t + f32(k) * 0.5);
                let expand = pow(ph, 0.72);
                let radius = mix(0.14, 0.74, expand);
                let pw = fast_warp2_mode(p, t, 1.6, warp_s * (0.32 + 0.58 * expand), true, seed + f32(k) * 5.3);
                let thick = thickness * mix(0.75, 1.15, expand) * (1.0 - 0.38 * expand);
                let d_ring = sd_ring(pw, radius, thick * 0.5);
                let n = field_noise(pw * warp_sc * 0.75, t, true, seed + 13.3);
                let band = (1.0 - smoothstep(-0.06, 0.13, d_ring)) * (0.58 + 0.62 * n);
                let halo = exp(-max(d_ring, 0.0) * 8.5) * 0.44;
                let crest = 1.0 - smoothstep(-0.04, 0.04, d_ring);
                let env_k = sin(ph * VFX_PI);
                let dissolve_k = smoothstep(0.45, 0.98, ph);
                let a_k = clamp(erode_soft(band + halo * 0.52, n * 1.12 + crest * 0.25, dissolve_k, er_soft) * env_k, 0.0, 1.0);
                acc_a = max(acc_a, a_k);
                acc_c = max(acc_c, (0.22 + crest * 0.50 + (n - 0.5) * 0.22) * env_k);
                acc_e += a_k * 0.72 + crest * env_k * core_hot * 0.42;
            }
            alpha = clamp(acc_a, 0.0, 1.0);
            color_t = clamp(acc_c, 0.0, 1.0);
            energy = acc_e;
        } else {
            let expand = pow(smoothstep(0.0, decay_end, t), 0.70);
            let radius = mix(0.14, 0.74, expand);
            let pw = fast_warp2(p, t * 1.6, warp_s * (0.32 + 0.68 * expand), seed);
            let thick = thickness * mix(0.75, 1.25, expand) * (1.0 - 0.42 * expand);
            let d_ring = sd_ring(pw, radius, thick * 0.5);

            let echo_r = radius * 0.66;
            let d_echo = sd_ring(pw, echo_r, thick * 0.26);
            let echo = smoothstep(0.09, -0.04, d_echo) * 0.42 * (1.0 - expand * 0.65);

            let n = field_noise(pw * warp_sc * 0.75, t, false, seed + 13.3);
            let inner_wash = smoothstep(radius + thick * 0.5, radius - thick * 1.7, length(pw)) * 0.26 * (1.0 - expand * 0.7);
            let band = smoothstep(0.13, -0.06, d_ring) * (0.58 + 0.62 * n);
            let halo = exp(-max(d_ring, 0.0) * 8.5) * 0.46;
            let crest = smoothstep(0.04, -0.04, d_ring);

            let dissolve = smoothstep(dissolve_start * 0.88, decay_end, t);
            let raw = band + echo + inner_wash + halo * 0.52;
            let env = lifecycle_envelope(t, attack, hold_t * 0.82, decay_end);
            alpha = clamp(erode_soft(raw, n * 1.12 + crest * 0.25, dissolve, er_soft) * env, 0.0, 1.0);
            color_t = clamp(0.22 + crest * 0.48 + echo * 0.20 + (n - 0.5) * 0.22, 0.0, 1.0);
            energy = alpha * 0.74 + crest * env * core_hot * 0.44 + echo * env * 0.22;
        }
    } else if (arch == 2u) {
        // EnergyBurst: organic domain-warped plasma bloom (or breathing rotating aura in Loop mode)
        let expand = select(pow(smoothstep(0.0, decay_end, t), 0.68), 0.62 + 0.14 * sin(ang_t), is_loop);
        let radius = mix(0.16, 0.68, expand);
        let pw = fast_warp2_mode(p * 1.1, t, 1.85, warp_s * 0.90, is_loop, seed);
        let rw = length(pw);

        let n1 = field_noise(pw * warp_sc * 0.65, t, is_loop, seed + 3.1);
        let n2_uv = select(pw * warp_sc * 1.15 - vec2<f32>(t * 1.2, t * 0.5), pw * warp_sc * 1.15, is_loop);
        let n2 = field_noise(n2_uv, t, is_loop, seed + 17.7);
        let lobe_phase = select(t * 2.4, ang_t, is_loop);
        let lobes_wave = 0.5 + 0.5 * cos(atan2(pw.y, pw.x) * lobes + swirl * rw + lobe_phase + (n1 - 0.5) * 2.6);
        let lobe_mask = mix(0.55, lobes_wave, 0.36 * smoothstep(0.05, 0.32, rw));

        let core_glow = exp(-rw * rw / max(0.06 + expand * 0.16, 0.04));
        let plume = smoothstep(radius * 1.05, radius * 0.12, rw) * (0.45 + 0.55 * mix(n1, lobe_mask, 0.65));
        let soft_cloud = plume * (0.65 + 0.35 * n2);
        let beads = soft_beads_arc(p, radius * 0.78, t, is_loop, seed + 11.2) * 0.72;

        let dissolve = select(smoothstep(dissolve_start, decay_end, t), 0.14 + 0.06 * cos(ang_t), is_loop);
        let eroded = erode_soft(soft_cloud + core_glow * 0.55, n1 * 0.72 + n2 * 0.45 + core_glow * 0.38, dissolve, er_soft);
        let env = select(lifecycle_envelope(t, attack, hold_t * 0.76, decay_end), 1.0, is_loop);

        alpha = clamp(max(eroded, beads * 0.85) * env * 1.18, 0.0, 1.0);
        color_t = clamp(0.18 + n2 * 0.34 + core_glow * 0.56 + beads * 0.28, 0.0, 1.0);
        energy = (alpha * 0.74 + core_glow * env * core_hot * 0.68 + beads * env * 0.5);
    } else if (arch == 3u) {
        // InkSplash: painterly sumi-e blossom with smooth metaball droplets (breathing aura in Loop mode)
        let expand = select(pow(smoothstep(0.0, 0.85, t), 0.60), 0.68 + 0.10 * sin(ang_t), is_loop);
        let pw = fast_warp2_mode(p, t, 1.15, warp_s * 0.85, is_loop, seed);
        let n = field_noise(pw * warp_sc * 0.72, t, is_loop, seed + 5.5);

        var d: f32;
        if (is_loop) {
            let bang = atan2(pw.y, pw.x);
            let organic = sin(bang * lobes + ang_t + seed) * 0.5
                        + cos(bang * (lobes + 2.0) - ang_t + seed * 1.7) * 0.3;
            let bn = noise_loop2(vec2<f32>(cos(bang) * 1.4, sin(bang) * 1.4), t, 0.85, seed) - 0.5;
            d = length(pw) - (mix(0.12, 0.42, expand) + (organic * 0.5 + bn) * 0.08 * turb);
        } else {
            d = sd_blob(pw, mix(0.12, 0.42, expand), t, lobes, 0.08 * turb, seed);
        }
        for (var k = 0; k < 6; k = k + 1) {
            let fk = f32(k);
            let a = fk * (VFX_TAU / 6.0) + seed * 0.41 + sin(fk * 1.9 + seed) * 0.28 + select(0.0, sin(ang_t + fk) * 0.18, is_loop);
            let dist = select(
                mix(0.06, 0.54 + 0.10 * hash21(vec2<f32>(fk, seed)), expand),
                0.42 + 0.11 * sin(ang_t + fk * 1.2) + 0.06 * hash21(vec2<f32>(fk, seed)),
                is_loop
            );
            let bpos = vec2<f32>(cos(a), sin(a)) * dist;
            let brad = mix(0.05, 0.13, hash21(vec2<f32>(seed, fk))) * select(1.0 - 0.35 * smoothstep(0.55, decay_end, t), 0.82 + 0.18 * cos(ang_t + fk), is_loop);
            d = smin(d, sd_circle(pw - bpos, brad), 0.14);
        }

        let mask = smoothstep(0.09, -0.04, d);
        let rim = smoothstep(0.06, -0.02, abs(d + 0.02)) * (0.45 + 0.55 * n);
        let dissolve_ink = min(clamp(dissolve_start * 1.2, 0.25, 0.82), decay_end - 0.08);
        let dissolve = select(smoothstep(dissolve_ink, decay_end, t), 0.12 + 0.05 * cos(ang_t), is_loop);
        let env = select(lifecycle_envelope(t, attack, clamp(hold_t * 1.1, attack + 0.05, 0.86), decay_end), 1.0, is_loop);
        alpha = clamp(erode_soft(mask, n * 1.15, dissolve, er_soft) * env, 0.0, 1.0);
        color_t = clamp(0.16 + rim * 0.36 + (1.0 - smoothstep(0.0, 0.55, length(pw))) * 0.45, 0.0, 1.0);
        energy = alpha * (0.9 + rim * 0.25);
    } else if (arch == 4u || arch == 7u) {
        // WispySmoke (4) & GroundDust (7) (seamless dual-phase rising/rolling clouds in Loop mode)
        let is_dust = arch == 7u;
        if (is_loop) {
            var acc_a = 0.0;
            var acc_c = 0.0;
            var acc_e = 0.0;
            for (var k = 0; k < 2; k = k + 1) {
                let ph = fract(t + f32(k) * 0.5);
                let w_ph = sin(ph * VFX_PI);
                let p_drift = select(
                    p + vec2<f32>(0.0, (ph - 0.5) * 0.26),
                    p * vec2<f32>(0.92, 1.25) + vec2<f32>(0.0, -0.06 + (ph - 0.5) * 0.16),
                    is_dust
                );
                let pw = fast_warp2_mode(p_drift, t, 1.1, warp_s * 0.92, true, seed + f32(k) * 7.1);
                let n1 = field_noise(pw * warp_sc * 0.62, t, true, seed + 2.9);
                let n2 = field_noise(pw * warp_sc * 1.25, t, true, seed + 19.7);
                let radius = mix(0.46, 0.72, ph);
                let body = 1.0 - smoothstep(radius * 0.16, radius, length(pw));
                let puff = body * (0.35 + 0.75 * mix(n1, n2, 0.38));
                let dissolve_k = smoothstep(0.48, 0.98, ph);
                let a_k = clamp(erode_soft(puff * 1.25, n1 * 0.75 + n2 * 0.38, dissolve_k, er_soft) * w_ph, 0.0, 1.0);
                let light_bias = clamp(0.55 - pw.y * 0.45 + (n1 - 0.5) * 0.42, 0.0, 1.0);
                acc_a = max(acc_a, a_k);
                acc_c += (0.20 + light_bias * 0.68) * w_ph;
                acc_e += a_k * (0.85 + light_bias * 0.35);
            }
            alpha = clamp(acc_a, 0.0, 1.0);
            color_t = clamp(acc_c / 1.25, 0.0, 1.0);
            energy = acc_e * 0.78;
        } else {
            let expand = pow(smoothstep(0.0, decay_end, t), 0.78);
            let p_drift = select(p + vec2<f32>(0.0, t * 0.22), p * vec2<f32>(0.92, 1.25) + vec2<f32>(0.0, -0.08 + t * 0.12), is_dust);
            let pw = fast_warp2(p_drift, t * 1.1, warp_s * 1.0, seed);
            let n1 = field_noise(pw * warp_sc * 0.62, t, false, seed + 2.9);
            let n2 = field_noise(pw * warp_sc * 1.25, t, false, seed + 19.7);

            let radius = mix(0.28, 0.76, expand);
            let body = smoothstep(radius, radius * 0.16, length(pw));
            let puff = body * (0.35 + 0.75 * mix(n1, n2, 0.38));

            let dissolve = smoothstep(dissolve_start, decay_end, t);
            let env = lifecycle_envelope(t, attack, hold_t * 0.85, decay_end);
            let light_bias = clamp(0.55 - pw.y * 0.45 + (n1 - 0.5) * 0.42, 0.0, 1.0);
            alpha = clamp(erode_soft(puff * 1.3, n1 * 0.75 + n2 * 0.38, dissolve, er_soft) * env, 0.0, 1.0);
            color_t = clamp(0.20 + light_bias * 0.68, 0.0, 1.0);
            energy = alpha * (0.85 + light_bias * 0.35);
        }
    } else if (arch == 5u) {
        // PortalVortex: seamless looping arcane spiral vortex (also supports OneShot decay when !is_loop)
        let phase = ang_t;
        let twist = swirl * (1.25 - clamp(r, 0.0, 1.0)) * 2.1;
        let sp = vec2<f32>(
            cos(ang + twist - phase) * r,
            sin(ang + twist - phase) * r
        );
        let pw = sp + (vec2<f32>(
            fbm_loop2(sp * warp_sc * 0.65, t, 2, seed),
            fbm_loop2(sp * warp_sc * 0.65 + vec2<f32>(4.7, 1.8), t, 2, seed + 11.3)
        ) - 0.5) * warp_s * 0.45;

        let pa = atan2(pw.y, pw.x);
        let pr = length(pw);
        let spiral_arms = 0.5 + 0.5 * sin(pa * lobes + pr * 6.5 - phase);
        let n = fbm_loop2(pw * warp_sc * 0.85, t, 3, seed + 23.1);

        let outer_ring = exp(-pow((pr - 0.56) / max(thickness * 0.65, 0.08), 2.0));
        let inner_swirl = smoothstep(0.68, 0.08, pr) * (0.35 + 0.65 * pow(spiral_arms, 1.35)) * (0.55 + 0.45 * n);
        let eye_core = exp(-pr * pr * 12.0) * 0.72;
        let env = select(lifecycle_envelope(t, attack, hold_t, decay_end), 1.0, is_loop);

        alpha = clamp((outer_ring * (0.62 + 0.48 * n) + inner_swirl * 0.92 + eye_core * 0.7) * env, 0.0, 1.0);
        color_t = clamp(0.18 + inner_swirl * 0.48 + outer_ring * 0.46 + eye_core * 0.65, 0.0, 1.0);
        energy = (alpha * 0.88 + outer_ring * 0.45 * env + eye_core * core_hot * 0.9 * env);
    } else {
        // VolumetricLightning (6): lush soft plasma ribbons with broad luminous glow (periodic crackling in Loop mode)
        let base_y = p.y;
        var bend: f32;
        var branch_bend: f32;
        if (is_loop) {
            bend = (fbm_loop2(vec2<f32>(base_y * 2.1, seed * 0.15), t, 3, seed) - 0.5) * 0.72;
            branch_bend = (fbm_loop2(vec2<f32>(base_y * 3.4, 4.3 + seed * 0.15), t, 2, seed + 19.3) - 0.5) * 0.95;
        } else {
            let drift = t * 3.0;
            bend = (fbm3(vec3<f32>(base_y * 2.1, drift, seed * 0.1), 3, seed) - 0.5) * 0.72;
            branch_bend = (fbm3(vec3<f32>(base_y * 3.4, drift * 1.1 + 4.3, seed * 0.1), 2, seed + 19.3) - 0.5) * 0.95;
        }

        let end_fade = smoothstep(-0.88, -0.45, base_y) * (1.0 - smoothstep(0.45, 0.88, base_y));
        let d_main = abs(p.x - bend * end_fade);
        let d_sec = abs(p.x - (bend * 0.55 + branch_bend * 0.5) * end_fade);

        let w_core = max(thickness * 0.24, 0.025);
        let crackle = select(1.0, 0.84 + 0.16 * sin(ang_t * 3.0 + base_y * 5.0), is_loop);
        let core = exp(-pow(d_main / w_core, 2.0)) * end_fade * crackle;
        let halo = exp(-d_main * 5.2) * end_fade * 0.78;
        let sec_glow = exp(-pow(d_sec / (w_core * 1.8), 2.0)) * end_fade * 0.42;

        let mist_uv = select(p * warp_sc * 0.75 + vec2<f32>(0.0, -t * 1.8), p * warp_sc * 0.75, is_loop);
        let mist = field_noise(mist_uv, t, is_loop, seed + 31.1);
        let plasma_cloud = (halo + sec_glow) * (0.65 + 0.55 * mist);

        let env = select(lifecycle_envelope(t, attack, hold_t, decay_end), 1.0, is_loop);
        alpha = clamp((core + plasma_cloud * 0.85) * env, 0.0, 1.0);
        color_t = clamp(0.25 + plasma_cloud * 0.35 + core * 0.78, 0.0, 1.0);
        energy = (plasma_cloud * 0.82 + core * core_hot * 1.45) * env;
    }

    let fade = border_fade(uv, margin);
    let final_a = clamp(alpha * fade, 0.0, 1.0);
    let rgb = sample_palette_stops(color_t, params.palette, pal_cnt) * max(energy * fade, 0.0);
    return vec4<f32>(rgb, final_a);
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cell_w = select(params.dims.x, u32(params.shape2.y), params.shape2.y > 0.5);
    let cell_h = select(params.dims.x, u32(params.shape2.z), params.shape2.z > 0.5);
    let total_frames = params.dims.y;
    let frame_idx = gid.z + u32(max(params.shape2.w, 0.0));
    if (gid.x >= cell_w || gid.y >= cell_h || frame_idx >= total_frames) {
        return;
    }
    let is_loop = params.dims.w == 1u;
    let is_strip = (params.counts.w & 1u) != 0u;
    let ssaa = clamp(params.counts.x, 1u, 3u);
    let mb = select(clamp(params.counts.y, 1u, 5u), 1u, total_frames <= 1u);

    let inv_s = 1.0 / f32(ssaa);
    let dt_frame = select(
        1.0 / max(f32(total_frames - 1u), 1.0),
        1.0 / max(f32(total_frames), 1.0),
        is_loop
    );
    let single_t = select(0.35, 0.0, is_loop || is_strip);

    var sum = vec4<f32>(0.0);
    var weight_total = 0.0;

    for (var mi = 0u; mi < mb; mi = mi + 1u) {
        let m_denom = max(f32(mb) - 1.0, 1.0);
        let m_off = select((f32(mi) / m_denom - 0.5) * dt_frame * 0.60, 0.0, mb == 1u);
        let t_raw = select(f32(frame_idx) * dt_frame + m_off, single_t, total_frames <= 1u);
        let t = select(clamp(t_raw, 0.0, 1.0), fract(t_raw + 1.0), is_loop);

        for (var sy = 0u; sy < ssaa; sy = sy + 1u) {
            for (var sx = 0u; sx < ssaa; sx = sx + 1u) {
                let off = vec2<f32>((f32(sx) + 0.5) * inv_s, (f32(sy) + 0.5) * inv_s);
                let uv = vec2<f32>((f32(gid.x) + off.x) / f32(cell_w), (f32(gid.y) + off.y) / f32(cell_h));
                sum += eval_field(uv, t);
                weight_total += 1.0;
            }
        }
    }

    let out_idx = frame_idx * cell_w * cell_h + gid.y * cell_w + gid.x;
    out_frames[out_idx] = sum / max(weight_total, 1.0);
}
