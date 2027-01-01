// Custom WGSL showcase: Nebula Burst with curl-warped cosmic dust & OKLab plasma core.
// Demonstrates how AI agents write short, smooth, anti-line VFX shaders using vfx_prelude.wgsl.

fn vfx_sample(uv: vec2<f32>, t: f32, frame_idx: u32, p: CustomParams) -> vec4<f32> {
    let seed = p.cfg.x + 17.3;
    let c = (uv - 0.5) * 2.0;
    let expand = pow(smoothstep(0.0, 0.92, t), 0.68);
    let r = length(c);

    // Double domain warp + gentle radial twist -> silky painterly nebula wisps
    let twisted = rot2(r * 1.45 - t * 2.1) * c;
    let pw = double_warp2(twisted * 1.25, t * 1.75, 0.55, seed);

    let cloud_a = fbm3(vec3<f32>(pw * 2.2, t * 1.4), 4, seed + 3.7);
    let cloud_b = fbm3(vec3<f32>(pw * 3.4 - vec2<f32>(t * 1.1, -t * 0.6), t * 1.8), 4, seed + 21.9);

    let shell_r = mix(0.20, 0.72, expand);
    let nebula = smoothstep(shell_r * 1.05, shell_r * 0.14, length(pw * 0.85))
        * (0.42 + 0.68 * mix(cloud_a, cloud_b, 0.45));
    let core = exp(-r * r / max(0.05 + expand * 0.18, 0.03));

    let dissolve = smoothstep(0.42, 0.98, t);
    let env = lifecycle_envelope(t, 0.12, 0.34, 0.98);
    let alpha = clamp(erode_soft(nebula + core * 0.55, cloud_a * 0.7 + cloud_b * 0.42 + core * 0.35, dissolve, 0.34) * env, 0.0, 1.0);

    // Perceptual OKLab cosmic ramp: deep indigo -> magenta -> cyan -> starlight white
    let deep = srgb_to_linear(vec3<f32>(0.09, 0.04, 0.26));
    let mag = srgb_to_linear(vec3<f32>(0.90, 0.18, 0.62));
    let cyan = srgb_to_linear(vec3<f32>(0.18, 0.88, 1.0));
    let white = srgb_to_linear(vec3<f32>(1.0, 0.98, 0.96));

    var col = mix_oklab(deep, mag, smoothstep(0.18, 0.60, cloud_a));
    col = mix_oklab(col, cyan, smoothstep(0.40, 0.78, cloud_b) * 0.90);
    col = mix_oklab(col, white, clamp(pow(core, 1.8) * 0.85, 0.0, 1.0));

    let energy = (alpha * 0.88 + core * env * 0.68);
    return vec4<f32>(col * energy, alpha);
}
