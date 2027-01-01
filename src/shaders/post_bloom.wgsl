// GPU Post-Processing Pipeline (V4):
// - GPU Fused Framing / Temporal-Trim Resampling
// - 4-Level Dual-Kawase Bloom Pyramid (post-exposure threshold, skips work when disabled)
// - True Unpremultiply (Alpha/Additive/PremultipliedFire) + Chromaticity-Preserving ACES
// - Cell-Relative 8-Tap Sobel Ink Rim tinted by recipe shadow hue + Soft Cel Banding
// - Peak-Normalized Tintable Grayscale Mode (GPU atomic peak, zero CPU stall)
// - +/-0.5/255 Interleaved Gradient Noise (IGN) Dithering + GPU pack4x8unorm (4x smaller readback)
// - Optional Companion Flowmap & Tangent-Space Normal Map Atlas Export

struct PostParams {
    // x: tile_w, y: tile_h, z: cols, w: rows
    dims: vec4<u32>,
    // x: atlas_w, y: atlas_h, z: frames, w: flags (bit 0=is_strip, bit 1=is_tintable, bit 2=use_bloom, bit 3=use_synth_flow)
    atlas_info: vec4<u32>,
    // x: bloom_radius, y: tonemap (0=ACES,1=Reinhard,2=None), z: blend (0=Alpha,1=Additive,2=PremulFire), w: style (0=Real,1=Anime,2=Ink)
    modes: vec4<u32>,
    // x: bloom_threshold, y: bloom_strength, z: exposure, w: border_margin
    vals0: vec4<f32>,
    // x: alpha_gamma, y: ink_rim_strength, z: cel_bands, w: kawase_offset
    vals1: vec4<f32>,
    // x: inv_scale, y: cx, z: cy, w: trim_start
    frame_xf: vec4<f32>,
    // x: trim_end, y: in_w (pass src width), z: in_h (pass src height), w: out_w (pass dst width)
    pass_dims: vec4<f32>,
    // xyz: shadow_tint (sRGB), w: out_h (pass dst height)
    shadow_tint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: PostParams;
@group(0) @binding(1) var<storage, read> src_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> src_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst_f4: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst_u32: array<u32>;
@group(0) @binding(5) var<storage, read_write> peak_buf: array<atomic<u32>>;

var<workgroup> wg_peak: atomic<u32>;

fn ign_post(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

fn linear_to_srgb_ch_p(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if (v <= 0.0031308) {
        return v * 12.92;
    }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb_p(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch_p(c.x),
        linear_to_srgb_ch_p(c.y),
        linear_to_srgb_ch_p(c.z)
    );
}

fn aces_scalar(x: f32) -> f32 {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

fn aces_filmic_vivid(x: vec3<f32>) -> vec3<f32> {
    let mx = max(x.x, max(x.y, x.z));
    if (mx < 1e-5) {
        return vec3<f32>(0.0);
    }
    let mapped_mx = aces_scalar(mx);
    let hue_preserved = x * (mapped_mx / mx);
    let white_roll = smoothstep(2.1, 5.8, mx) * 0.52;
    return clamp(mix(hue_preserved, vec3<f32>(mapped_mx), white_roll), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn soft_reinhard(x: vec3<f32>) -> vec3<f32> {
    let mx = max(x.x, max(x.y, x.z));
    if (mx < 1e-5) {
        return vec3<f32>(0.0);
    }
    let mapped = mx / (mx + 1.0);
    return clamp(x * (mapped / mx), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_tonemap(c: vec3<f32>, mode: u32) -> vec3<f32> {
    if (mode == 0u) {
        return aces_filmic_vivid(c);
    } else if (mode == 1u) {
        return soft_reinhard(c);
    }
    return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn post_border_safety(uv: vec2<f32>, margin: f32, is_strip: bool) -> f32 {
    let m = max(margin, 0.015);
    let dy = min(uv.y, 1.0 - uv.y);
    let fy = smoothstep(0.008, m, dy);
    if (is_strip) {
        return fy;
    }
    let dx = min(uv.x, 1.0 - uv.x);
    let fx = smoothstep(0.008, m, dx);
    return fx * fy;
}

fn sample_bilerp_a(fidx: u32, uv: vec2<f32>, w: u32, h: u32) -> vec4<f32> {
    let wf = f32(w);
    let hf = f32(h);
    let p = clamp(uv * vec2<f32>(wf, hf) - 0.5, vec2<f32>(0.0), vec2<f32>(max(wf - 1.0001, 0.0), max(hf - 1.0001, 0.0)));
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u), vec2<u32>(w - 1u, h - 1u));
    let f = p - vec2<f32>(i0);
    let base = fidx * w * h;
    let c00 = src_a[base + i0.y * w + i0.x];
    let c10 = src_a[base + i0.y * w + i1.x];
    let c01 = src_a[base + i1.y * w + i0.x];
    let c11 = src_a[base + i1.y * w + i1.x];
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn sample_bilerp_b(fidx: u32, uv: vec2<f32>, w: u32, h: u32) -> vec4<f32> {
    let wf = f32(w);
    let hf = f32(h);
    let p = clamp(uv * vec2<f32>(wf, hf) - 0.5, vec2<f32>(0.0), vec2<f32>(max(wf - 1.0001, 0.0), max(hf - 1.0001, 0.0)));
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u), vec2<u32>(w - 1u, h - 1u));
    let f = p - vec2<f32>(i0);
    let base = fidx * w * h;
    let c00 = src_b[base + i0.y * w + i0.x];
    let c10 = src_b[base + i0.y * w + i1.x];
    let c01 = src_b[base + i1.y * w + i0.x];
    let c11 = src_b[base + i1.y * w + i1.x];
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

fn sample_alpha_a(fidx: u32, x: i32, y: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(x, 0, w - 1);
    let cy = clamp(y, 0, h - 1);
    return src_a[fidx * u32(w * h) + u32(cy * w + cx)].a;
}

fn sample_height_a(fidx: u32, x: i32, y: i32, w: i32, h: i32) -> f32 {
    let cx = clamp(x, 0, w - 1);
    let cy = clamp(y, 0, h - 1);
    let px = src_a[fidx * u32(w * h) + u32(cy * w + cx)];
    let lum = dot(max(px.rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    return px.a * (0.55 + 0.45 * (lum / (lum + 0.5)));
}

// ---------------------------------------------------------------------------
// 0. GPU Framing + Temporal Trim Resample (eliminates 64 MB CPU roundtrip!)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_framing_resample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = params.dims.x;
    let th = params.dims.y;
    let frames = params.atlas_info.z;
    if (gid.x >= tw || gid.y >= th || gid.z >= frames) {
        return;
    }

    let inv_s = params.frame_xf.x;
    let cx = params.frame_xf.y;
    let cy = params.frame_xf.z;
    let t_start = params.frame_xf.w;
    let t_end = params.pass_dims.x;

    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(tw), (f32(gid.y) + 0.5) / f32(th));
    let suv = vec2<f32>(cx, cy) + (uv - vec2<f32>(0.5)) * inv_s;

    let out_idx = gid.z * tw * th + gid.y * tw + gid.x;
    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
        dst_f4[out_idx] = vec4<f32>(0.0);
        return;
    }

    let t = select(f32(gid.z) / max(f32(frames - 1u), 1.0), 0.0, frames <= 1u);
    let sf = mix(t_start, t_end, t);
    let f0 = u32(clamp(floor(sf), 0.0, f32(frames - 1u)));
    let f1 = min(f0 + 1u, frames - 1u);
    let ff = clamp(sf - f32(f0), 0.0, 1.0);

    let c0 = sample_bilerp_a(f0, suv, tw, th);
    let c1 = sample_bilerp_a(f1, suv, tw, th);
    dst_f4[out_idx] = mix(c0, c1, ff);
}

// ---------------------------------------------------------------------------
// 1. 4-Level Dual-Kawase Bloom Pyramid (post-exposure threshold!)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_bloom_prefilter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let in_w = u32(params.pass_dims.y);
    let in_h = u32(params.pass_dims.z);
    let out_w = u32(params.pass_dims.w);
    let out_h = u32(params.shadow_tint.w);
    let frames = params.atlas_info.z;
    if (gid.x >= out_w || gid.y >= out_h || gid.z >= frames) {
        return;
    }

    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(out_w), (f32(gid.y) + 0.5) / f32(out_h));
    let texel = vec2<f32>(1.0 / f32(in_w), 1.0 / f32(in_h));

    // 4-tap box prefilter at half-res
    var c = sample_bilerp_a(gid.z, uv + vec2<f32>(-texel.x, -texel.y) * 0.5, in_w, in_h).rgb
          + sample_bilerp_a(gid.z, uv + vec2<f32>( texel.x, -texel.y) * 0.5, in_w, in_h).rgb
          + sample_bilerp_a(gid.z, uv + vec2<f32>(-texel.x,  texel.y) * 0.5, in_w, in_h).rgb
          + sample_bilerp_a(gid.z, uv + vec2<f32>( texel.x,  texel.y) * 0.5, in_w, in_h).rgb;
    c = max(c * 0.25, vec3<f32>(0.0));

    // Apply exposure BEFORE bloom threshold so threshold tracks visual brightness consistently!
    let exposed = c * params.vals0.z;
    let luma = dot(exposed, vec3<f32>(0.2126, 0.7152, 0.0722));
    let thresh = params.vals0.x;
    let knee = max(thresh * 0.45, 0.12);
    let contrib = smoothstep(max(thresh - knee, 0.0), thresh + knee, luma);

    let out_idx = gid.z * out_w * out_h + gid.y * out_w + gid.x;
    dst_f4[out_idx] = vec4<f32>(c * contrib, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_kawase_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let in_w = u32(params.pass_dims.y);
    let in_h = u32(params.pass_dims.z);
    let out_w = u32(params.pass_dims.w);
    let out_h = u32(params.shadow_tint.w);
    let frames = params.atlas_info.z;
    if (gid.x >= out_w || gid.y >= out_h || gid.z >= frames) {
        return;
    }

    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(out_w), (f32(gid.y) + 0.5) / f32(out_h));
    let hp = vec2<f32>(1.0 / f32(in_w), 1.0 / f32(in_h)) * params.vals1.w;

    var sum = sample_bilerp_a(gid.z, uv, in_w, in_h).rgb * 4.0;
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>(-hp.x, -hp.y), in_w, in_h).rgb;
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>( hp.x, -hp.y), in_w, in_h).rgb;
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>(-hp.x,  hp.y), in_w, in_h).rgb;
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>( hp.x,  hp.y), in_w, in_h).rgb;

    let out_idx = gid.z * out_w * out_h + gid.y * out_w + gid.x;
    dst_f4[out_idx] = vec4<f32>(sum * 0.125, 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_kawase_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let in_w = u32(params.pass_dims.y);
    let in_h = u32(params.pass_dims.z);
    let out_w = u32(params.pass_dims.w);
    let out_h = u32(params.shadow_tint.w);
    let frames = params.atlas_info.z;
    if (gid.x >= out_w || gid.y >= out_h || gid.z >= frames) {
        return;
    }

    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(out_w), (f32(gid.y) + 0.5) / f32(out_h));
    let hp = vec2<f32>(1.0 / f32(in_w), 1.0 / f32(in_h)) * params.vals1.w;

    // 8-tap Dual-Kawase tent upsample
    var sum = vec3<f32>(0.0);
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>(-hp.x * 2.0, 0.0), in_w, in_h).rgb;
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>( hp.x * 2.0, 0.0), in_w, in_h).rgb;
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>(0.0, -hp.y * 2.0), in_w, in_h).rgb;
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>(0.0,  hp.y * 2.0), in_w, in_h).rgb;
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>(-hp.x, -hp.y), in_w, in_h).rgb * 2.0;
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>( hp.x, -hp.y), in_w, in_h).rgb * 2.0;
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>(-hp.x,  hp.y), in_w, in_h).rgb * 2.0;
    sum += sample_bilerp_a(gid.z, uv + vec2<f32>( hp.x,  hp.y), in_w, in_h).rgb * 2.0;
    let upsampled = sum / 12.0;

    // Combine with matching downsampled mip stored in src_b
    let out_idx = gid.z * out_w * out_h + gid.y * out_w + gid.x;
    let base_mip = src_b[out_idx].rgb;
    dst_f4[out_idx] = vec4<f32>(base_mip * 0.55 + upsampled * 0.85, 0.0);
}

// ---------------------------------------------------------------------------
// 2. GPU Tintable Peak Luminance Reduction (normalizes Tintable sprites to 1.0 peak!)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_tintable_peak(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let tw = params.dims.x;
    let th = params.dims.y;
    let frames = params.atlas_info.z;

    if (lidx == 0u) {
        atomicStore(&wg_peak, 0u);
    }
    workgroupBarrier();

    let in_bounds = gid.x < tw && gid.y < th && gid.z < frames;
    if (in_bounds) {
        let src_idx = gid.z * tw * th + gid.y * tw + gid.x;
        let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(tw), (f32(gid.y) + 0.5) / f32(th));
        let is_strip = (params.atlas_info.w & 1u) != 0u;
        let use_bloom = (params.atlas_info.w & 4u) != 0u;
        let edge = post_border_safety(uv, params.vals0.w, is_strip);
        let orig = src_a[src_idx];
        var bloom = vec3<f32>(0.0);
        if (use_bloom) {
            let bw = u32(params.pass_dims.y);
            let bh = u32(params.pass_dims.z);
            bloom = sample_bilerp_b(gid.z, uv, bw, bh).rgb;
        }
        let hdr = max(orig.rgb + bloom * params.vals0.y, vec3<f32>(0.0)) * params.vals0.z * edge;
        let alpha = orig.a * edge;
        if (alpha > 0.08) {
            let straight = hdr / max(alpha, 0.02);
            let tm = apply_tonemap(straight, params.modes.y);
            let srgb = linear_to_srgb_p(tm);
            let lum = dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let q = u32(clamp(lum, 0.0, 2.0) * 65535.0);
            atomicMax(&wg_peak, q);
        }
    }
    workgroupBarrier();

    if (lidx == 0u) {
        let v = atomicLoad(&wg_peak);
        if (v > 0u) {
            atomicMax(&peak_buf[0], v);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Composite & Pack into RGBA8 u32 Atlas (pack4x8unorm = 4x smaller readback!)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_composite_pack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = params.dims.x;
    let th = params.dims.y;
    let cols = params.dims.z;
    let atlas_w = params.atlas_info.x;
    let atlas_h = params.atlas_info.y;
    let frames = params.atlas_info.z;
    if (gid.x >= tw || gid.y >= th || gid.z >= frames) {
        return;
    }

    let fidx = gid.z;
    let col = fidx % cols;
    let row = fidx / cols;
    let ax = col * tw + gid.x;
    let ay = row * th + gid.y;
    if (ax >= atlas_w || ay >= atlas_h) {
        return;
    }

    let src_idx = fidx * tw * th + gid.y * tw + gid.x;
    let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(tw), (f32(gid.y) + 0.5) / f32(th));

    let is_strip = (params.atlas_info.w & 1u) != 0u;
    let is_tintable = (params.atlas_info.w & 2u) != 0u;
    let use_bloom = (params.atlas_info.w & 4u) != 0u;

    let orig = src_a[src_idx];
    var bloom = vec3<f32>(0.0);
    if (use_bloom) {
        let bw = u32(params.pass_dims.y);
        let bh = u32(params.pass_dims.z);
        bloom = sample_bilerp_b(fidx, uv, bw, bh).rgb;
    }

    let bloom_strength = params.vals0.y;
    let exposure = params.vals0.z;
    let margin = params.vals0.w;
    let alpha_gamma = max(params.vals1.x, 0.25);
    let ink_rim_k = params.vals1.y;
    let cel_bands = params.vals1.z;
    let style = params.modes.w;

    let edge = post_border_safety(uv, margin, is_strip);
    let hdr_premul = max(orig.rgb + bloom * bloom_strength, vec3<f32>(0.0)) * exposure * edge;
    let bloom_luma = max(bloom.x, max(bloom.y, bloom.z)) * bloom_strength * exposure;
    var alpha = orig.a * edge;

    let blend = params.modes.z;
    if (blend == 1u) {
        alpha = max(alpha, clamp(bloom_luma * 0.65 * edge, 0.0, 1.0));
    } else if (blend == 2u) {
        alpha = clamp(alpha + bloom_luma * 0.28 * edge, 0.0, 1.0);
    }

    // True unpremultiply (eliminates dark muddy gray halos on semi-transparent Roblox edges!)
    var straight_hdr = vec3<f32>(0.0);
    if (alpha > 1e-4) {
        if (blend == 0u) {
            // Alpha blend: true unpremultiply with noise-floor guard only at alpha < 0.008
            straight_hdr = hdr_premul / max(alpha, 0.008);
        } else if (blend == 1u) {
            // Additive blend: keep soft glow vivid without over-amplifying sparse fringes
            straight_hdr = hdr_premul / max(alpha, 0.14);
        } else {
            // PremultipliedFire: crisp unpremultiply preserves rich orange/cyan rims
            straight_hdr = hdr_premul / max(alpha, 0.025);
        }
    }

    let tm = apply_tonemap(straight_hdr, params.modes.y);
    var srgb = linear_to_srgb_p(tm);

    // Stylized Anime & Painterly Ink: smooth anti-aliased cel-banding + cell-relative 8-tap Sobel ink rim
    if (style != 0u && alpha > 0.01) {
        if (cel_bands >= 1.5) {
            let luma = max(dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
            let scaled = luma * cel_bands;
            let band_idx = floor(scaled);
            let frac = fract(scaled);
            let stepped = (band_idx + smoothstep(0.18, 0.82, frac)) / cel_bands;
            srgb = clamp(srgb * (stepped / luma), vec3<f32>(0.0), vec3<f32>(1.0));
        }

        if (ink_rim_k > 0.01) {
            let wi = i32(tw);
            let hi = i32(th);
            let px = i32(gid.x);
            let py = i32(gid.y);
            // Resolution-independent stencil radius (1px at 128, 2px at 256, 4px at 512)
            let step_px = max(i32(round(f32(min(tw, th)) / 128.0)), 1);

            let tl = sample_alpha_a(fidx, px - step_px, py - step_px, wi, hi);
            let tc = sample_alpha_a(fidx, px,           py - step_px, wi, hi);
            let tr = sample_alpha_a(fidx, px + step_px, py - step_px, wi, hi);
            let ml = sample_alpha_a(fidx, px - step_px, py,           wi, hi);
            let mr = sample_alpha_a(fidx, px + step_px, py,           wi, hi);
            let bl = sample_alpha_a(fidx, px - step_px, py + step_px, wi, hi);
            let bc = sample_alpha_a(fidx, px,           py + step_px, wi, hi);
            let br = sample_alpha_a(fidx, px + step_px, py + step_px, wi, hi);

            let gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
            let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            let sobel = length(vec2<f32>(gx, gy)) * 0.25;
            let a_min = min(min(min(tl, tr), min(bl, br)), min(min(tc, bc), min(ml, mr)));

            // Smooth outer silhouette rim combining isotropic Sobel + min-neighbor outer test
            let outer_edge = smoothstep(0.08, 0.45, max(orig.a - a_min, sobel * 0.65))
                           * smoothstep(0.06, 0.28, orig.a)
                           * (1.0 - smoothstep(0.55, 0.92, a_min));
            let ink_col = params.shadow_tint.xyz;
            srgb = mix(srgb, ink_col, clamp(outer_edge * ink_rim_k, 0.0, 0.88));
        }
    }

    // Peak-normalized Tintable Grayscale Mode for Roblox ParticleEmitter.Color reuse!
    if (is_tintable) {
        let peak = max(f32(atomicLoad(&peak_buf[0])) / 65535.0, 0.25);
        let g_luma = dot(srgb, vec3<f32>(0.2126, 0.7152, 0.0722)) / peak;
        let shaped = clamp(pow(max(g_luma, 0.0), 0.90), 0.0, 1.0);
        srgb = vec3<f32>(shaped);
    }

    let out_a = pow(clamp(alpha, 0.0, 1.0), alpha_gamma);
    let clean_a = select(0.0, out_a, out_a > 0.004 && edge > 0.001);

    // +/-0.5/255 IGN dithering eliminates 8-bit banding on smooth bloom & smoke gradients!
    let dither = (ign_post(vec2<f32>(f32(ax), f32(ay))) - 0.5) / 255.0;
    let dithered_rgb = clamp(srgb + vec3<f32>(dither), vec3<f32>(0.0), vec3<f32>(1.0));
    let dithered_a = clamp(clean_a + dither * 0.5, 0.0, 1.0);

    let final_rgb = select(vec3<f32>(0.0), dithered_rgb, clean_a > 0.0);
    let final_a = select(0.0, dithered_a, clean_a > 0.0);
    dst_u32[ay * atlas_w + ax] = pack4x8unorm(vec4<f32>(final_rgb, final_a));
}

// ---------------------------------------------------------------------------
// 4. Companion Tangent-Space Normal Map Atlas Export
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_pack_normal_atlas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = params.dims.x;
    let th = params.dims.y;
    let cols = params.dims.z;
    let atlas_w = params.atlas_info.x;
    let atlas_h = params.atlas_info.y;
    let frames = params.atlas_info.z;
    if (gid.x >= tw || gid.y >= th || gid.z >= frames) {
        return;
    }
    let fidx = gid.z;
    let ax = (fidx % cols) * tw + gid.x;
    let ay = (fidx / cols) * th + gid.y;
    if (ax >= atlas_w || ay >= atlas_h) {
        return;
    }

    let wi = i32(tw);
    let hi = i32(th);
    let px = i32(gid.x);
    let py = i32(gid.y);
    let step_px = max(i32(round(f32(min(tw, th)) / 128.0)), 1);

    let tl = sample_height_a(fidx, px - step_px, py - step_px, wi, hi);
    let tc = sample_height_a(fidx, px,           py - step_px, wi, hi);
    let tr = sample_height_a(fidx, px + step_px, py - step_px, wi, hi);
    let ml = sample_height_a(fidx, px - step_px, py,           wi, hi);
    let mr = sample_height_a(fidx, px + step_px, py,           wi, hi);
    let bl = sample_height_a(fidx, px - step_px, py + step_px, wi, hi);
    let bc = sample_height_a(fidx, px,           py + step_px, wi, hi);
    let br = sample_height_a(fidx, px + step_px, py + step_px, wi, hi);

    let dx = (-tl - 2.0 * ml - bl + tr + 2.0 * mr + br) * 0.5;
    let dy = (-tl - 2.0 * tc - tr + bl + 2.0 * bc + br) * 0.5;
    let n = normalize(vec3<f32>(-dx * 2.2, dy * 2.2, 1.0));

    let a = src_a[fidx * tw * th + gid.y * tw + gid.x].a;
    let encoded = select(vec4<f32>(0.5, 0.5, 1.0, 0.0), vec4<f32>(n * 0.5 + 0.5, clamp(a, 0.0, 1.0)), a > 0.004);
    dst_u32[ay * atlas_w + ax] = pack4x8unorm(encoded);
}

// ---------------------------------------------------------------------------
// 5. Companion Flowmap / Motion-Vector Atlas Export
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 8, 1)
fn cs_pack_flow_atlas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = params.dims.x;
    let th = params.dims.y;
    let cols = params.dims.z;
    let atlas_w = params.atlas_info.x;
    let atlas_h = params.atlas_info.y;
    let frames = params.atlas_info.z;
    if (gid.x >= tw || gid.y >= th || gid.z >= frames) {
        return;
    }
    let fidx = gid.z;
    let ax = (fidx % cols) * tw + gid.x;
    let ay = (fidx / cols) * th + gid.y;
    if (ax >= atlas_w || ay >= atlas_h) {
        return;
    }

    let use_synth = (params.atlas_info.w & 8u) != 0u;
    let src_idx = fidx * tw * th + gid.y * tw + gid.x;
    let alpha = src_a[src_idx].a;

    var enc = vec4<f32>(0.5, 0.5, 0.0, 1.0);
    if (!use_synth) {
        // Engine-supplied velocity/flow buffer in src_b (xy = normalized flow [0,1], z = speed, w = alpha)
        let fpx = src_b[src_idx];
        let mask = smoothstep(0.004, 0.05, max(alpha, fpx.w));
        let rg = mix(vec2<f32>(0.5), clamp(fpx.xy, vec2<f32>(0.0), vec2<f32>(1.0)), mask);
        enc = vec4<f32>(rg, clamp(fpx.z * mask, 0.0, 1.0), 1.0);
    } else if (frames > 1u && alpha > 0.004) {
        // Horn-Schunck-style gradient optical flow fallback for non-fluid engines
        let f_prev = select(fidx - 1u, frames - 1u, fidx == 0u);
        let f_next = select(fidx + 1u, 0u, fidx + 1u >= frames);
        let wi = i32(tw);
        let hi = i32(th);
        let px = i32(gid.x);
        let py = i32(gid.y);
        let gx = sample_height_a(fidx, px + 1, py, wi, hi) - sample_height_a(fidx, px - 1, py, wi, hi);
        let gy = sample_height_a(fidx, px, py + 1, wi, hi) - sample_height_a(fidx, px, py - 1, wi, hi);
        let gt = sample_height_a(f_next, px, py, wi, hi) - sample_height_a(f_prev, px, py, wi, hi);
        let denom = gx * gx + gy * gy + 0.04;
        let vel = clamp(vec2<f32>(-gt * gx / denom, -gt * gy / denom) * 0.65, vec2<f32>(-1.0), vec2<f32>(1.0));
        enc = vec4<f32>(vel * 0.5 + 0.5, clamp(length(vel), 0.0, 1.0), 1.0);
    }

    dst_u32[ay * atlas_w + ax] = pack4x8unorm(enc);
}
