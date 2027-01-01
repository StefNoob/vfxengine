# `vfxengine` V4 (v0.4.0) — Interwoven GPU Roblox VFX Engine

Fast, single-binary **Rust + `wgpu` (WGSL Compute)** engine built 100% for **Roblox Studio VFX (`ParticleEmitter` flipbooks, seamless `Beam`/`Trail` strips, `Decal` runes, `.rbxmx` models)** and AI coding agents.

## What's New in V4 (v0.4.0)
- **Full Roblox VFX Output Suite:** `OutputKind::{Flipbook, BeamStrip, TrailStrip, Decal}`, rectangular non-square `GridSpec::Custom` atlases, drag-and-drop **`.rbxmx` Roblox XML model export**, optional **Flowmap & Normal Map** companion textures, and complete `ParticleEmitter` properties (`Transparency`, `Squash`, `Color` cooling curve for `Tintable`, `ZOffset`, `FlipbookStartRandom`, `Rotation`, `RotSpeed`, `Acceleration`, `EmissionDirection`, `Shape`, safe `VelocityPerpendicular` min-speed `0.01`, clamped `FlipbookFramerate <= 30`).
- **Multiplayer-Ready Ability Modules:** `roblox_ability.luau` exports client-side `AbilityVFX.playAt(cframeOrPartOrAttachment, options)` with distance culling, opt-in `CoreFlash`/`PointLight`, and graceful `Loop` shutdown.
- **256×256 Zstd `EditableImage` Studio Previews:** Zero-upload single & A/B previews preserve alpha-bleed at 4× higher resolution, compress via Zstd+Base64, decode natively via Roblox `EncodingService`, guard `CreateEditableImage` with `pcall`, and continuously replay `OneShot` slashes for effortless Studio inspection.
- **GPU Performance & Visual Leap:** Cached `wgpu` shader/pipeline registry, batched 1-submit/frame Navier-Stokes passes, chunked TDR-safe dispatches, dual-cycle seamless `Loop` across `coupled_vfx` / `fluid2d` / `sim3d` / `volumetric3d` / `field_vfx`, data-driven `coupled_vfx.gestures` brush timelines, `sim3d` 3D anime cel-shading + light-grid precomputation, 4-level Kawase HDR bloom, IGN dithering, and BFS frontier alpha-bleeding (with horizontal wrap-around for strips).
- **Hardened Anti-Line & Daylight Audit + Multi-Candidate Auto-Refine:** Scale-normalized multi-scale ridge detection, true medial-axis thickness + flat-disc penalty, overcast/snow + `LightEmission` daylight check, and multi-candidate `auto_refine` with strict rollback-to-best across all 7 engines.
- **Upgraded Live Roblox Web Sandbox (`vfxengine preview --open`):** Continuous Roblox `LightEmission` blending, `OneShot`/`Loop`/`PingPong`, Overcast/Snow & 3D R15 5.5-stud floor backdrops, Audit Issues panel, Live Tweak + GPU Re-Render / Auto-Refine API, and hardened localhost routing.
- **52 Curated Presets & Upgraded MCP Server:** Full coverage of every engine variant, `Tintable`, `Loop`, `PingPong`, `BeamStrip`, `TrailStrip`, `Decal`, plus multimodal `vfx_inspect_take`, `vfx_get_preset_recipe`, and `VFXENGINE_TAKES_DIR` external-workspace support.

## Quick Start

```powershell
cargo build --release

# Render interwoven sakuga slash, seamless beam strip, or looping campfire
.\target\release\vfxengine.exe quick coupled_sakuga_slash
.\target\release\vfxengine.exe quick energy_beam_strip
.\target\release\vfxengine.exe quick campfire_loop

# Auto-refine a recipe or preset (multi-candidate search with rollback)
.\target\release\vfxengine.exe refine recipes\coupled_sakuga_slash.json --rounds 3 --target 92

# Launch interactive Live Roblox ParticleEmitter Sandbox
.\target\release\vfxengine.exe preview --dir takes --port 7860 --open

# Generate 256x256 Zstd side-by-side 3D A/B preview for Roblox Studio
.\target\release\vfxengine.exe ab-luau takes\take_a takes\take_b --out compare_ab.luau
```

- AI Agent Skill: [skills/roblox-vfx-flipbook/SKILL.md](skills/roblox-vfx-flipbook/SKILL.md)
- WGSL Prelude Reference: [docs/wgsl_prelude_reference.md](docs/wgsl_prelude_reference.md)
- MCP Config Examples: [configs/mcp_antigravity_example.json](configs/mcp_antigravity_example.json), [configs/mcp_claude_code.json](configs/mcp_claude_code.json)
