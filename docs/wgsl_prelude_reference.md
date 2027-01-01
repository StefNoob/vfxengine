# `vfx_prelude.wgsl` Reference (`vfxengine` V4 — v0.4.0)

Every custom WGSL shader passed to `vfxengine shader <file.wgsl>` or the MCP tool `vfx_render_wgsl` is automatically wrapped with `vfx_prelude.wgsl`, a `2x2` SSAA + temporal motion-blur harness, border safety feathering, 4-level Kawase HDR bloom, ACES tonemapping, IGN dithering, and per-tile BFS RGB alpha-bleed dilation.

## Required Entry Point & `CustomParams` Layout

```wgsl
struct CustomParams {
    dims: vec4<u32>, // x = cell_size, y = total_frames, z = ssaa (1..3), w = motion_blur_samples (1..5)
    cfg: vec4<f32>,  // x = seed, y = border_margin, z = is_loop (0.0 | 1.0), w = reserved/strip flags
    p0: vec4<f32>,   // params[0..3]
    p1: vec4<f32>,   // params[4..7]
    p2: vec4<f32>,   // params[8..11]
    p3: vec4<f32>,   // params[12..15]
};

fn vfx_sample(uv: vec2<f32>, t: f32, frame_idx: u32, p: CustomParams) -> vec4<f32>
```

- `uv`: normalized pixel coordinates inside the tile (`[0, 1]²`).
- `t`: normalized animation progress (`[0, 1]`).
- `frame_idx`: zero-based tile index (`0 .. p.dims.y - 1`).
- `p.dims`: `x = cell_size`, `y = total_frames`, `z = ssaa`, `w = motion_blur_samples`.
- `p.cfg`: `x = seed`, `y = border_margin`, `z = is_loop (0.0 | 1.0)`.
- `p.p0..p3`: 16 user floats mapped linearly from `--params` / recipe `params`:
  - `params[0..3]` → `p.p0.x, p.p0.y, p.p0.z, p.p0.w`
  - `params[4..7]` → `p.p1.x, p.p1.y, p.p1.z, p.p1.w`
  - `params[8..11]` → `p.p2.x, p.p2.y, p.p2.z, p.p2.w`
  - `params[12..15]` → `p.p3.x, p.p3.y, p.p3.z, p.p3.w`
- **Return**: linear HDR **premultiplied** `vec4<f32>(rgb * alpha, alpha)`.

> **Note on Border Feathering:** The `custom_wgsl` harness automatically multiplies each sample by `border_fade(uv, margin)` (soft rectangular + `L^8` squircle edge feathering — no circular cookie-cutter clip!). For `OutputKind::BeamStrip` / `TrailStrip`, horizontal seamless strip mode uses `border_fade_strip(uv, margin)` (zero left-right fade, soft top-bottom fade).

### Minimal Copy-Paste Example

```wgsl
fn vfx_sample(uv: vec2<f32>, t: f32, frame_idx: u32, p: CustomParams) -> vec4<f32> {
    let seed = p.cfg.x;
    let swirl = select(p.p0.x, 2.2, p.p0.x == 0.0);
    let c = (uv - 0.5) * 2.0;
    let pw = double_warp2(rot2(length(c) * swirl - t * 3.0) * c, t * 1.5, 0.45, seed);
    let n = fbm3(vec3<f32>(pw * 2.4, t * 1.6), 4, seed);
    let env = lifecycle_envelope(t, 0.12, 0.40, 0.96);
    let d = smoothstep(0.75, 0.12, length(pw)) * n * env;
    let alpha = clamp(optical_alpha(d, 2.6), 0.0, 1.0);
    let col = mix_oklab(
        srgb_to_linear(vec3<f32>(0.08, 0.14, 0.45)),
        srgb_to_linear(vec3<f32>(0.55, 0.95, 1.0)),
        smoothstep(0.2, 0.85, n)
    );
    return vec4<f32>(col * (alpha * 1.4), alpha);
}
```

## Constants & Deterministic Hashes

- `VFX_PI` (`3.14159265359`), `VFX_TAU` (`6.28318530718`).
- `hash21(p: vec2<f32>) -> f32`, `hash22(p: vec2<f32>) -> vec2<f32>` — fast deterministic `[0, 1]` hashes.
- `hash31(p: vec3<f32>) -> f32`, `hash33(p: vec3<f32>) -> vec3<f32>` — 3D deterministic `[0, 1]` hashes.
- `ign(pixel: vec2<f32>) -> f32` — Interleaved Gradient Noise `[0, 1]` for smooth dithering / jitter.

## Noise, Seamless Loops & Horizontally Tiling Strip Noise

- `noise2(p: vec2<f32>, seed: f32) -> f32` — smooth quintic gradient noise in `[0, 1]`.
- `noise3(p: vec3<f32>, seed: f32) -> f32` — smooth 3D gradient noise in `[0, 1]`.
- `snoise3(p: vec3<f32>, seed: f32) -> f32` — signed 3D gradient noise in `[-1, 1]`.
- `simplex2(p, seed)` / `simplex3(p, seed)` — signed `[-1, 1]` aliases.
- `noise_loop2(p: vec2<f32>, t: f32, radius: f32, seed: f32) -> f32` — **seamless** looping 2D noise (`t=0` matches `t=1`).
- `noise_loop3(p: vec3<f32>, t: f32, radius: f32, seed: f32) -> f32` — **seamless** looping 3D noise.
- `wrap_mod(x: f32, period: f32) -> f32` — positive modulo wrap for seamless tiling coordinates.
- `noise3_tile_x(p: vec3<f32>, period_x: f32, seed: f32) -> f32` — 3D gradient noise tiling seamlessly along `X` with integer `period_x`.
- `fbm3_tile_x(p: vec3<f32>, period_x: f32, octaves: i32, seed: f32) -> f32` — horizontally seamless tiling FBM for `BeamStrip` / `TrailStrip` textures.
- `fbm2(p, octaves, seed)` / `fbm3(p, octaves, seed)` — rotated-octave FBM (breaks axis alignment).
- `fbm_loop2(p, t, octaves, seed)` — seamless looping FBM.
- `ridged_fbm3(p, octaves, seed)` — smooth volumetric ridges.
- `worley2(p, seed)` / `worley3(p, seed)` — cellular distance (`f1`) for pyroclastic billows.

## Curl Noise & Domain Warping

- `curl2(p: vec2<f32>, z: f32, seed: f32) -> vec2<f32>` — divergence-free curl flow vector.
- `domain_warp2(p, t, strength, seed) -> vec2<f32>` — single FBM domain warp.
- `double_warp2(p, t, strength, seed) -> vec2<f32>` — nested double warp (silky painterly clouds & ink).

## Smooth SDFs

- `smin(a, b, k)` / `smax(a, b, k)` — polynomial smooth min/max (metaball blending).
- `sd_circle(p, r)` / `sd_ring(p, r, half_width)` / `sd_capsule(p, a, b, r)`.
- `sd_arc_tapered(p, radius, half_angle, max_thickness)` — smooth cosine-tapered sword slash crescent (no flat caps).
- `sd_crescent(p, outer_r, inner_r, offset_x)` — classic moon crescent.
- `sd_blob(p, r, t, lobes, wobble, seed)` — organic animated blob.
- `rot2(angle) -> mat2x2<f32>` — 2D rotation matrix.

## VFX Shaping, Optical Depth & Boundary Safety

- `erode_soft(density, noise_val, progress, softness) -> f32` — smooth alpha dissolve.
- `optical_alpha(density, k) -> f32` — Beer-Lambert opacity `1 - exp(-d * k)`.
- `border_fade(uv, margin) -> f32` — soft rectangular + `L^8` squircle edge mask (never imposes a circular disc clip).
- `border_fade_organic(uv, margin, seed) -> f32` — organic noise-eroded margin fade with strict outer zero band for Roblox mipmap isolation.
- `border_fade_strip(uv, margin) -> f32` — horizontal seamless strip mask (zero left-right fade, soft top-bottom fade for `Beam`/`Trail` strips).
- `lifecycle_envelope(t, attack, hold, decay_end) -> f32` — smooth OneShot fade-in/out.

## Perceptual Color (OKLab) & Blackbody Fire

- `srgb_to_linear(rgb)` / `linear_to_srgb(rgb)`.
- `linear_to_oklab(rgb)` / `oklab_to_linear(lab)`.
- `mix_oklab(lin_a, lin_b, t)` — perceptually smooth color ramp (avoids muddy gray midpoints).
- `ramp_blackbody(temp)` — soot → crimson → orange → amber → white-hot core.
- `sample_palette_stops(t, stops, count)` — OKLab multi-stop palette sampling.
