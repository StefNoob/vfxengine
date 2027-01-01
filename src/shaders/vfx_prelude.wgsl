// Shared smooth VFX library for vfxengine WGSL shaders.
// All functions avoid hard discrete lines and favor continuous, domain-warped,
// perceptually shaded fields with clean tile boundaries.

const VFX_PI: f32 = 3.14159265359;
const VFX_TAU: f32 = 6.28318530718;

// ---------------------------------------------------------------------------
// Deterministic Hashes & Interleaved Gradient Noise
// ---------------------------------------------------------------------------

fn hash21(p_in: vec2<f32>) -> f32 {
    var p = fract(p_in * vec2<f32>(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    let n = vec3<f32>(
        dot(p, vec2<f32>(127.1, 311.7)),
        dot(p, vec2<f32>(269.5, 183.3)),
        dot(p, vec2<f32>(419.2, 371.9))
    );
    return fract(sin(n.xy) * 43758.5453123);
}

fn hash31(p_in: vec3<f32>) -> f32 {
    var p = fract(p_in * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}

fn hash33(p_in: vec3<f32>) -> vec3<f32> {
    var p = fract(p_in * vec3<f32>(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

// ---------------------------------------------------------------------------
// Smooth Gradient Noise (2D / 3D / Seamless Loop)
// ---------------------------------------------------------------------------

fn grad2(ip: vec2<f32>, seed: f32) -> vec2<f32> {
    let a = hash21(ip + vec2<f32>(seed * 0.173, seed * 0.319)) * VFX_TAU;
    return vec2<f32>(cos(a), sin(a));
}

fn noise2(p: vec2<f32>, seed: f32) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let a = dot(grad2(i + vec2<f32>(0.0, 0.0), seed), f - vec2<f32>(0.0, 0.0));
    let b = dot(grad2(i + vec2<f32>(1.0, 0.0), seed), f - vec2<f32>(1.0, 0.0));
    let c = dot(grad2(i + vec2<f32>(0.0, 1.0), seed), f - vec2<f32>(0.0, 1.0));
    let d = dot(grad2(i + vec2<f32>(1.0, 1.0), seed), f - vec2<f32>(1.0, 1.0));

    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y) * 0.72 + 0.5;
}

fn grad3(ip: vec3<f32>, seed: f32) -> vec3<f32> {
    let r = hash33(ip + vec3<f32>(seed * 0.131, seed * 0.271, seed * 0.419));
    return normalize(r * 2.0 - 1.0 + vec3<f32>(1e-4, -1e-4, 1e-4));
}

fn noise3(p: vec3<f32>, seed: f32) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let n000 = dot(grad3(i + vec3<f32>(0.0, 0.0, 0.0), seed), f - vec3<f32>(0.0, 0.0, 0.0));
    let n100 = dot(grad3(i + vec3<f32>(1.0, 0.0, 0.0), seed), f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = dot(grad3(i + vec3<f32>(0.0, 1.0, 0.0), seed), f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = dot(grad3(i + vec3<f32>(1.0, 1.0, 0.0), seed), f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = dot(grad3(i + vec3<f32>(0.0, 0.0, 1.0), seed), f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = dot(grad3(i + vec3<f32>(1.0, 0.0, 1.0), seed), f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = dot(grad3(i + vec3<f32>(0.0, 1.0, 1.0), seed), f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = dot(grad3(i + vec3<f32>(1.0, 1.0, 1.0), seed), f - vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);

    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);

    return clamp(mix(nxy0, nxy1, u.z) * 0.85 + 0.5, 0.0, 1.0);
}

// Signed noise3 in [-1, 1]
fn snoise3(p: vec3<f32>, seed: f32) -> f32 {
    return noise3(p, seed) * 2.0 - 1.0;
}

// Simplex-style alias used by custom shaders
fn simplex2(p: vec2<f32>, seed: f32) -> f32 {
    return noise2(p, seed) * 2.0 - 1.0;
}

fn simplex3(p: vec3<f32>, seed: f32) -> f32 {
    return noise3(p, seed) * 2.0 - 1.0;
}

// Seamless time-looping 2D noise (t in [0, 1] maps smoothly around a circle)
fn noise_loop2(p: vec2<f32>, t: f32, radius: f32, seed: f32) -> f32 {
    let a = t * VFX_TAU;
    let cx = cos(a) * radius;
    let sy = sin(a) * radius;
    let n1 = noise3(vec3<f32>(p.x + cx * 0.45, p.y + sy * 0.45, cx), seed);
    let n2 = noise3(vec3<f32>(p.x - sy * 0.45, p.y + cx * 0.45, sy + 17.3), seed + 11.7);
    return 0.5 * (n1 + n2);
}

// Seamless time-looping 3D noise
fn noise_loop3(p: vec3<f32>, t: f32, radius: f32, seed: f32) -> f32 {
    let a = t * VFX_TAU;
    let offset = vec3<f32>(cos(a) * radius, sin(a) * radius, cos(a + 1.5707963) * radius * 0.6);
    return noise3(p + offset, seed);
}

fn wrap_mod(x: f32, period: f32) -> f32 {
    return x - period * floor(x / period);
}

// 3D gradient noise that tiles seamlessly along X with integer period `period_x`
fn noise3_tile_x(p: vec3<f32>, period_x: f32, seed: f32) -> f32 {
    let px = max(floor(period_x + 0.5), 1.0);
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);

    let x0 = wrap_mod(i.x, px);
    let x1 = wrap_mod(i.x + 1.0, px);

    let n000 = dot(grad3(vec3<f32>(x0, i.y,       i.z      ), seed), f - vec3<f32>(0.0, 0.0, 0.0));
    let n100 = dot(grad3(vec3<f32>(x1, i.y,       i.z      ), seed), f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = dot(grad3(vec3<f32>(x0, i.y + 1.0, i.z      ), seed), f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = dot(grad3(vec3<f32>(x1, i.y + 1.0, i.z      ), seed), f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = dot(grad3(vec3<f32>(x0, i.y,       i.z + 1.0), seed), f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = dot(grad3(vec3<f32>(x1, i.y,       i.z + 1.0), seed), f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = dot(grad3(vec3<f32>(x0, i.y + 1.0, i.z + 1.0), seed), f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = dot(grad3(vec3<f32>(x1, i.y + 1.0, i.z + 1.0), seed), f - vec3<f32>(1.0, 1.0, 1.0));

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);

    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);

    return clamp(mix(nxy0, nxy1, u.z) * 0.85 + 0.5, 0.0, 1.0);
}

fn fbm3_tile_x(p_in: vec3<f32>, period_x: f32, octaves: i32, seed: f32) -> f32 {
    var p = p_in;
    var px = max(floor(period_x + 0.5), 1.0);
    var val = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        val += amp * noise3_tile_x(p, px, seed + f32(i) * 13.37);
        norm += amp;
        p = vec3<f32>(p.x * 2.0, p.y * 2.03 + 7.1, p.z * 2.01 + 5.9);
        px *= 2.0;
        amp *= 0.5;
    }
    return val / max(norm, 1e-4);
}

fn fbm2(p_in: vec2<f32>, octaves: i32, seed: f32) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    let rot = mat2x2<f32>(0.80, 0.60, -0.60, 0.80);
    for (var i = 0; i < octaves; i = i + 1) {
        val += amp * noise2(p, seed + f32(i) * 7.13);
        norm += amp;
        p = rot * p * 2.03 + vec2<f32>(11.7, 5.3);
        amp *= 0.5;
    }
    return val / max(norm, 1e-4);
}

fn fbm3(p_in: vec3<f32>, octaves: i32, seed: f32) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        val += amp * noise3(p, seed + f32(i) * 13.37);
        norm += amp;
        // Mild rotation to break axis alignment
        p = vec3<f32>(
            0.80 * p.x + 0.60 * p.z,
            p.y * 1.02 + 3.1,
            -0.60 * p.x + 0.80 * p.z
        ) * 2.02 + vec3<f32>(7.1, 13.7, 5.9);
        amp *= 0.5;
    }
    return val / max(norm, 1e-4);
}

fn fbm_loop2(p_in: vec2<f32>, t: f32, octaves: i32, seed: f32) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    var rad = 0.9;
    let rot = mat2x2<f32>(0.80, 0.60, -0.60, 0.80);
    for (var i = 0; i < octaves; i = i + 1) {
        val += amp * noise_loop2(p, t, rad, seed + f32(i) * 9.71);
        norm += amp;
        p = rot * p * 2.04 + vec2<f32>(9.1, 3.7);
        rad *= 1.15;
        amp *= 0.5;
    }
    return val / max(norm, 1e-4);
}

fn ridged_fbm3(p_in: vec3<f32>, octaves: i32, seed: f32) -> f32 {
    var p = p_in;
    var val = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        let n = 1.0 - abs(noise3(p, seed + f32(i) * 19.1) * 2.0 - 1.0);
        val += amp * (n * n);
        norm += amp;
        p = vec3<f32>(
            0.80 * p.x - 0.60 * p.y,
            0.60 * p.x + 0.80 * p.y,
            p.z + 4.2
        ) * 2.05;
        amp *= 0.5;
    }
    return val / max(norm, 1e-4);
}

// Smooth Worley cellular distance (f1) for billowing pyroclastic lobes
fn worley2(p: vec2<f32>, seed: f32) -> f32 {
    let i = floor(p);
    let f = fract(p);
    var md = 8.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let g = vec2<f32>(f32(x), f32(y));
            let o = hash22(i + g + vec2<f32>(seed * 0.37, seed * 0.71));
            let d = length(g + o * 0.85 - f);
            md = min(md, d);
        }
    }
    return md;
}

fn worley3(p: vec3<f32>, seed: f32) -> f32 {
    let i = floor(p);
    let f = fract(p);
    var md = 8.0;
    for (var z = -1; z <= 1; z = z + 1) {
        for (var y = -1; y <= 1; y = y + 1) {
            for (var x = -1; x <= 1; x = x + 1) {
                let g = vec3<f32>(f32(x), f32(y), f32(z));
                let o = hash33(i + g + vec3<f32>(seed * 0.19, seed * 0.43, seed * 0.67));
                let d = length(g + o * 0.85 - f);
                md = min(md, d);
            }
        }
    }
    return md;
}

// ---------------------------------------------------------------------------
// Divergence-Free Curl Noise & Domain Warping
// ---------------------------------------------------------------------------

fn curl2(p: vec2<f32>, z: f32, seed: f32) -> vec2<f32> {
    let e = 0.04;
    let dx = noise3(vec3<f32>(p.x + e, p.y, z), seed) - noise3(vec3<f32>(p.x - e, p.y, z), seed);
    let dy = noise3(vec3<f32>(p.x, p.y + e, z), seed) - noise3(vec3<f32>(p.x, p.y - e, z), seed);
    return vec2<f32>(dy, -dx) / (2.0 * e);
}

fn domain_warp2(p: vec2<f32>, t: f32, strength: f32, seed: f32) -> vec2<f32> {
    let q = vec2<f32>(
        fbm3(vec3<f32>(p + vec2<f32>(0.0, 0.0), t), 4, seed),
        fbm3(vec3<f32>(p + vec2<f32>(5.2, 1.3), t), 4, seed + 19.1)
    );
    return p + (q - 0.5) * 2.0 * strength;
}

fn double_warp2(p: vec2<f32>, t: f32, strength: f32, seed: f32) -> vec2<f32> {
    let q = vec2<f32>(
        fbm3(vec3<f32>(p, t), 3, seed),
        fbm3(vec3<f32>(p + vec2<f32>(5.2, 1.3), t), 3, seed + 7.3)
    ) - 0.5;
    let r = vec2<f32>(
        fbm3(vec3<f32>(p + q * 2.2 + vec2<f32>(1.7, 9.2), t * 1.25), 3, seed + 23.7),
        fbm3(vec3<f32>(p + q * 2.2 + vec2<f32>(8.3, 2.8), t * 1.25), 3, seed + 41.9)
    ) - 0.5;
    return p + r * 2.0 * strength;
}

// ---------------------------------------------------------------------------
// Smooth SDF Primitives & Blending
// ---------------------------------------------------------------------------

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / max(k, 1e-4);
    return min(a, b) - h * h * k * 0.25;
}

fn smax(a: f32, b: f32, k: f32) -> f32 {
    return -smin(-a, -b, k);
}

fn sd_circle(p: vec2<f32>, r: f32) -> f32 {
    return length(p) - r;
}

fn sd_ring(p: vec2<f32>, r: f32, half_width: f32) -> f32 {
    return abs(length(p) - r) - half_width;
}

fn sd_capsule(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

// Smooth tapered crescent arc centered around +X axis spanning [-half_angle, +half_angle]
fn sd_arc_tapered(p: vec2<f32>, radius: f32, half_angle: f32, max_thickness: f32) -> f32 {
    let r = length(p);
    let ang = atan2(p.y, p.x);
    let clamped_ang = clamp(ang, -half_angle, half_angle);
    let u = abs(clamped_ang) / max(half_angle, 1e-4);
    // Smooth cosine taper from center to tips (never abrupt flat caps!)
    let taper = pow(max(cos(u * VFX_PI * 0.5), 0.0), 0.85);
    let closest = vec2<f32>(cos(clamped_ang), sin(clamped_ang)) * radius;
    return length(p - closest) - max_thickness * taper;
}

fn sd_crescent(p: vec2<f32>, outer_r: f32, inner_r: f32, offset_x: f32) -> f32 {
    let d_out = length(p) - outer_r;
    let d_in = length(p - vec2<f32>(offset_x, 0.0)) - inner_r;
    return smax(d_out, -d_in, 0.06);
}

fn sd_blob(p: vec2<f32>, r: f32, t: f32, lobes: f32, wobble: f32, seed: f32) -> f32 {
    let ang = atan2(p.y, p.x);
    let organic = sin(ang * lobes + t * 2.1 + seed) * 0.5
        + cos(ang * (lobes + 2.0) - t * 1.4 + seed * 1.7) * 0.3;
    let n = fbm3(vec3<f32>(cos(ang) * 1.4, sin(ang) * 1.4, t * 1.3), 3, seed) - 0.5;
    return length(p) - (r + (organic * 0.5 + n) * wobble);
}

fn rot2(a: f32) -> mat2x2<f32> {
    let c = cos(a);
    let s = sin(a);
    return mat2x2<f32>(c, -s, s, c);
}

// ---------------------------------------------------------------------------
// VFX Shaping, Optical Depth & Boundary Safety
// ---------------------------------------------------------------------------

fn erode_soft(density: f32, noise_val: f32, progress: f32, softness: f32) -> f32 {
    let edge = progress * 1.05;
    let s = max(softness, 0.05);
    return density * smoothstep(edge - s, edge + s, noise_val);
}

fn optical_alpha(density: f32, k: f32) -> f32 {
    return 1.0 - exp(-max(density, 0.0) * k);
}

fn border_fade(uv: vec2<f32>, margin: f32) -> f32 {
    let m = max(margin, 0.01);
    let dx = min(uv.x, 1.0 - uv.x);
    let dy = min(uv.y, 1.0 - uv.y);
    let edge_rect = smoothstep(0.0, m, dx) * smoothstep(0.0, m, dy);
    // Gentle L^8 superellipse softens extreme tile corners without imposing a circular disc mask
    let p = abs(uv - vec2<f32>(0.5)) * 2.0;
    let p2 = p * p;
    let p4 = p2 * p2;
    let p8 = p4 * p4;
    let squircle_r = pow(max(p8.x + p8.y, 1e-12), 0.125);
    let squircle_fade = 1.0 - smoothstep(1.0 - m * 1.8, 1.0, squircle_r);
    return edge_rect * squircle_fade;
}

// Organic noise-eroded margin fade so large plumes dissolve naturally before tile edges
// without looking cut by either a circular disc or a hard rectangle.
fn border_fade_organic(uv: vec2<f32>, margin: f32, seed: f32) -> f32 {
    let m = max(margin, 0.01);
    let dx = min(uv.x, 1.0 - uv.x);
    let dy = min(uv.y, 1.0 - uv.y);
    let d_edge = min(dx, dy);
    let n = fbm2(uv * 5.5 + vec2<f32>(seed * 0.31, seed * 0.17), 3, seed);
    let edge_noise = (n - 0.5) * m * 0.85;
    let organic_rect = smoothstep(0.0, m * 1.45, dx + edge_noise)
                     * smoothstep(0.0, m * 1.45, dy + edge_noise);
    // Strict zero safety band at outermost perimeter for Roblox mipmap isolation
    let hard_safe = smoothstep(0.0, m * 0.35, d_edge);
    return organic_rect * hard_safe;
}

// Fluid solvers fill their whole square domain, so a thin edge fade leaves a visible rectangle.
// This envelope is wide and strongly noise-warped: neither a box nor a disc.
fn border_fade_fluid(uv: vec2<f32>, margin: f32, seed: f32) -> f32 {
    let p = abs(uv - vec2<f32>(0.5)) * 2.0;
    let p2 = p * p;
    let r = sqrt(sqrt(p2.x * p2.x + p2.y * p2.y));
    let n = fbm2(uv * 3.4 + vec2<f32>(seed * 0.29, seed * 0.13), 4, seed + 41.0);
    let warped = r + (n - 0.5) * 0.75;
    let envelope = 1.0 - smoothstep(0.58, 0.97, warped);
    return envelope * border_fade_organic(uv, margin, seed);
}

// Horizontal seamless strip fade for Roblox Beam/Trail textures (zero left-right fade, soft top-bottom fade)
fn border_fade_strip(uv: vec2<f32>, margin: f32) -> f32 {
    let m = max(margin, 0.01);
    let dy = min(uv.y, 1.0 - uv.y);
    return smoothstep(0.0, m, dy);
}

fn lifecycle_envelope(t: f32, attack: f32, hold: f32, decay_end: f32) -> f32 {
    let fade_in = smoothstep(0.0, max(attack, 0.01), t);
    let fade_out = 1.0 - smoothstep(max(hold, attack + 0.01), max(decay_end, hold + 0.05), t);
    return fade_in * fade_out;
}

// ---------------------------------------------------------------------------
// Color Science: sRGB <-> Linear <-> OKLab + Blackbody Fire Ramp
// ---------------------------------------------------------------------------

fn srgb_to_linear_ch(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_ch(max(c.x, 0.0)),
        srgb_to_linear_ch(max(c.y, 0.0)),
        srgb_to_linear_ch(max(c.z, 0.0))
    );
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let v = clamp(c, 0.0, 1.0);
    if (v <= 0.0031308) {
        return v * 12.92;
    }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(c.x),
        linear_to_srgb_ch(c.y),
        linear_to_srgb_ch(c.z)
    );
}

fn linear_to_oklab(c: vec3<f32>) -> vec3<f32> {
    let l = 0.4122214708 * c.x + 0.5363325363 * c.y + 0.0514459929 * c.z;
    let m = 0.2119034982 * c.x + 0.6806995451 * c.y + 0.1073969566 * c.z;
    let s = 0.0883024619 * c.x + 0.2817188376 * c.y + 0.6299787005 * c.z;

    let l_ = pow(max(l, 0.0), 1.0 / 3.0);
    let m_ = pow(max(m, 0.0), 1.0 / 3.0);
    let s_ = pow(max(s, 0.0), 1.0 / 3.0);

    return vec3<f32>(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    );
}

fn oklab_to_linear(c: vec3<f32>) -> vec3<f32> {
    let l_ = c.x + 0.3963377774 * c.y + 0.2158037573 * c.z;
    let m_ = c.x - 0.1055613458 * c.y - 0.0638541728 * c.z;
    let s_ = c.x - 0.0894841775 * c.y - 1.2914855480 * c.z;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    return max(vec3<f32>(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    ), vec3<f32>(0.0));
}

fn mix_oklab(lin_a: vec3<f32>, lin_b: vec3<f32>, t: f32) -> vec3<f32> {
    let lab_a = linear_to_oklab(lin_a);
    let lab_b = linear_to_oklab(lin_b);
    return oklab_to_linear(mix(lab_a, lab_b, clamp(t, 0.0, 1.0)));
}

// Physically inspired blackbody combustion ramp (normalized temp in [0, 1.5])
fn ramp_blackbody(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.5);
    let soot = srgb_to_linear(vec3<f32>(0.06, 0.04, 0.05));
    let crimson = srgb_to_linear(vec3<f32>(0.58, 0.07, 0.02));
    let orange = srgb_to_linear(vec3<f32>(1.0, 0.34, 0.03));
    let amber = srgb_to_linear(vec3<f32>(1.0, 0.74, 0.16));
    let white = srgb_to_linear(vec3<f32>(1.0, 0.98, 0.88));

    if (t < 0.28) {
        return mix_oklab(soot, crimson, t / 0.28);
    } else if (t < 0.58) {
        return mix_oklab(crimson, orange, (t - 0.28) / 0.30);
    } else if (t < 0.88) {
        return mix_oklab(orange, amber, (t - 0.58) / 0.30);
    }
    return mix_oklab(amber, white, clamp((t - 0.88) / 0.42, 0.0, 1.0));
}

fn sample_palette_stops(
    t_in: f32,
    stops: array<vec4<f32>, 6>,
    count: u32
) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c = max(count, 2u);
    var prev = stops[0];
    if (t <= prev.w) {
        return srgb_to_linear(prev.xyz);
    }
    for (var i = 1u; i < 6u; i = i + 1u) {
        if (i >= c) {
            break;
        }
        let cur = stops[i];
        if (t <= cur.w) {
            let f = (t - prev.w) / max(cur.w - prev.w, 1e-4);
            return mix_oklab(srgb_to_linear(prev.xyz), srgb_to_linear(cur.xyz), f);
        }
        prev = cur;
    }
    return srgb_to_linear(prev.xyz);
}
