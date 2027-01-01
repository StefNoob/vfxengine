// GPU Multi-Layer HDR Compositor for combining multiple VFX engines into one flipbook/strip.

struct ComposeParams {
    // x: cell_w, y: frame_count, z: blend_mode (0=Add,1=AlphaOver,2=Screen,3=Mask), w: cell_h (0 = square cell_w)
    dims: vec4<u32>,
    // x: opacity, y: time_offset, z: time_scale, w: inv_scale
    xform0: vec4<f32>,
    // x: cos_rot, y: sin_rot, zw: unused
    xform1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: ComposeParams;
@group(0) @binding(1) var<storage, read> base_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> layer_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<vec4<f32>>;

fn sample_layer_bilerp(fidx: u32, uv: vec2<f32>, cw: u32, ch: u32) -> vec4<f32> {
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return vec4<f32>(0.0);
    }
    let nf = vec2<f32>(f32(cw), f32(ch));
    let p = clamp(uv * nf - 0.5, vec2<f32>(0.0), nf - vec2<f32>(1.0001));
    let i0 = vec2<u32>(floor(p));
    let i1 = min(i0 + vec2<u32>(1u), vec2<u32>(cw - 1u, ch - 1u));
    let f = p - vec2<f32>(i0);
    let fb = fidx * cw * ch;
    let c00 = layer_buf[fb + i0.y * cw + i0.x];
    let c10 = layer_buf[fb + i0.y * cw + i1.x];
    let c01 = layer_buf[fb + i1.y * cw + i0.x];
    let c11 = layer_buf[fb + i1.y * cw + i1.x];
    return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

@compute @workgroup_size(8, 8, 1)
fn cs_compose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cw = params.dims.x;
    let ch = select(params.dims.x, params.dims.w, params.dims.w > 0u);
    let frames = params.dims.y;
    if (gid.x >= cw || gid.y >= ch || gid.z >= frames) {
        return;
    }

    let idx = gid.z * cw * ch + gid.y * cw + gid.x;
    let dst = base_buf[idx];

    // Time remapping across frames: return transparent when outside [time_offset, time_offset + 1/time_scale]
    let t_norm = f32(gid.z) / max(f32(frames - 1u), 1.0);
    let t_raw = (t_norm - params.xform0.y) * max(params.xform0.z, 0.01);

    var src = vec4<f32>(0.0);
    if (t_raw >= -1e-4 && t_raw <= 1.0 + 1e-4) {
        let t_src = clamp(t_raw, 0.0, 1.0);
        let src_f_f = t_src * f32(frames - 1u);
        let f0 = u32(floor(src_f_f));
        let f1 = min(f0 + 1u, frames - 1u);
        let ff = src_f_f - f32(f0);

        // Spatial scale + rotation around tile center
        let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(cw), (f32(gid.y) + 0.5) / f32(ch));
        let rel = (uv - 0.5) * params.xform0.w;
        let c = params.xform1.x;
        let s = params.xform1.y;
        let ruv = vec2<f32>(rel.x * c - rel.y * s, rel.x * s + rel.y * c) + 0.5;

        let s0 = sample_layer_bilerp(f0, ruv, cw, ch);
        let s1 = sample_layer_bilerp(f1, ruv, cw, ch);
        let sampled = mix(s0, s1, ff);
        let op = clamp(params.xform0.x, 0.0, 2.0);
        src = vec4<f32>(sampled.rgb * op, clamp(sampled.a * op, 0.0, 1.0));
    }

    let mode = params.dims.z;
    var res = dst;
    if (mode == 0u) {
        // Add (linear HDR additive)
        res = vec4<f32>(dst.rgb + src.rgb, clamp(max(dst.a, src.a + dst.a * 0.45), 0.0, 1.0));
    } else if (mode == 1u) {
        // AlphaOver (premultiplied)
        let rgb = src.rgb + dst.rgb * (1.0 - src.a);
        let a = src.a + dst.a * (1.0 - src.a);
        res = vec4<f32>(rgb, clamp(a, 0.0, 1.0));
    } else if (mode == 2u) {
        // HDR-preserving soft Screen blend (preserves >1.0 highlights for downstream bloom)
        let a = max(dst.rgb, vec3<f32>(0.0));
        let b = max(src.rgb, vec3<f32>(0.0));
        let rgb = a + b - (a * b) / (vec3<f32>(1.0) + max(a, b));
        res = vec4<f32>(rgb, clamp(dst.a + src.a * (1.0 - dst.a), 0.0, 1.0));
    } else {
        // Mask
        res = vec4<f32>(dst.rgb * src.a, dst.a * src.a);
    }

    out_buf[idx] = res;
}
