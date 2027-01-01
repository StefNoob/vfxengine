---
name: roblox-vfx-flipbook
description: Generate physically interwoven, sculptural, daylight-readable Roblox Studio ParticleEmitter flipbooks, seamless Beam/Trail strips, and Decals using vfxengine V4 (0.4.0) with coupled_vfx Navier-Stokes + Flowmap UV cavities + Lagrangian droplets, sim3d 64^3 fire/smoke, multi-scale anti-line & daylight audit, multi-candidate auto-refine, AI Vision Board, Zstd 256x256 EditableImage Studio previews, .rbxmx drag-and-drop models, and Live Roblox Web Sandbox.
---

# Roblox VFX Flipbook & Strip Skill (`vfxengine` V4 — v0.4.0)

## Getting `vfxengine` on Any Machine
If `vfxengine` is not on `PATH` yet (or the MCP server is not configured), bootstrap it in one step:
- **Windows (PowerShell):** `irm https://raw.githubusercontent.com/StefNoob/vfxengine/main/install.ps1 | iex`
- **macOS / Linux:** `curl -fsSL https://raw.githubusercontent.com/StefNoob/vfxengine/main/install.sh | sh`
- **Via npm (zero global install):** `npx -y vfxengine <args>` (e.g. `npx -y vfxengine quick campfire_loop`), and for MCP config use `{"command":"npx","args":["-y","vfxengine","mcp"]}` (or run `vfxengine mcp-config` / `vfxengine mcp-config --npx` to print it).
- Verify with `vfxengine doctor` and get the embedded skill anytime via `vfxengine skill` (or `vfxengine skill --install`).

## Golden Rule
**NEVER** draw flipbooks as disconnected discrete lines or PIL/Canvas loops. Always use **`vfxengine` V4** — prefer **`coupled_vfx`** when you want lush, interwoven sakuga/anime VFX where pigment mass, glowing plasma, negative-space cavities, and flying droplets all ride the **same** Navier-Stokes velocity field.

## Choosing the Right Engine & Output Kind (V4 — 52 Curated Presets)
| Effect Goal | Engine / OutputKind | Recommended Presets |
| --- | --- | --- |
| Interwoven anime slashes, braids, impacts, calligraphic flames, maelstroms | `coupled_vfx` | `coupled_sakuga_slash`, `coupled_crimson_slash`, `coupled_twin_helix`, `coupled_sakuga_impact`, `coupled_calligraphic_flame`, `coupled_plasma_tempest`, `vortex_maelstrom`, `hit_spark_parry`, `water_splash`, `holy_heal_pillar` |
| True 3D fireballs, explosions, smoke plumes, arcane/void eruptions | `sim3d` (`64³` + optional `cel_shading`) | `sim3d_fire_explosion`, `sim3d_blue_inferno`, `sim3d_dragon_flame`, `sim3d_smoke_plume`, `sim3d_arcane_nova`, `sim3d_void_eruption`, `sim3d_shock_puff` |
| Seamless looping flames, portals, auras, poison clouds, ping-pong shields | `PlaybackMode::Loop` / `PingPong` | `campfire_loop`, `anime_aura_loop`, `magic_orb`, `magic_portal`, `poison_miasma`, `energy_pulse_pingpong` |
| Multi-engine hero attacks | `layered` | `anime_slash_combo`, `boss_impact_nova` |
| Reusable grayscale + lifetime `ColorSequence` tinting (1 upload -> many elements) | ANY + `color_mode: "tintable"` | `tintable_smoke_puff`, `tintable_ember_burst` |
| Seamless scrolling energy beams & weapon swing trails | `BeamStrip` / `TrailStrip` (`1024×256`) | `energy_beam_strip`, `sword_trail_strip` |
| High-res single-frame ground runes, shockwaves & rings | `Decal` (`1024×1024`) | `arcane_rune_decal` |
| Custom procedural math / shader VFX | `custom_wgsl` via `vfx_render_wgsl` | Read `vfxengine://wgsl-prelude` first! |

## Mandatory V4 Closed Loop (Render / Auto-Refine → Inspect → Live Preview → Studio)
1. **Start from a Preset or Inspect its JSON:**
   - Call `vfx_list_presets` or `vfx_get_preset_recipe(preset)` to grab an exact starter recipe, tweak fields (palette, `coupled_vfx.gestures` brush timeline, `roblox` curves, `output_kind`), and pass it to `vfx_render_recipe` or **`vfx_auto_refine`** (evaluates multiple targeted candidates per round with strict rollback-to-best!).
   - For custom procedural shaders, read `vfxengine://wgsl-prelude` and call `vfx_render_wgsl`.
2. **Read `audit.json`:** Check:
   - `lineiness_score < 28` (multi-scale anti-line & coherence detector)
   - `thickness.mass_hierarchy_score >= 70` (`thin_line_silhouette` and `flat_disc_silhouette` MUST NOT appear!)
   - `negative_space_score` (rewards organic curls & inner cavities vs flat discs)
   - `daylight_visibility_score >= 45` target (values `< 38` flag `low_daylight_contrast` against Roblox daytime sky + overcast/snow!)
   - no `rectangular_clip` issue (silhouette cut into a box inside the tile: widen `border_margin` or lower forces)
   - `border.clipped_frames` empty and no wasted dead leading/trailing frames
3. **Inspect `preview_board.png` (AI Vision Diagnostic Board):**
   - Call **`vfx_inspect_take(take_dir, view="vision_board")`** (returns an inline PNG image block directly in MCP!) or read `preview_board.png` on disk.
   - One `1152×744` board shows: 6 Dark keyframes, 6 Roblox Daylight keyframes, **Onion-Skin Motion Trajectory**, **Pure Alpha Silhouette / Negative Space**, and **Medial-Axis Thickness Heatmap + Coverage Curve**.
4. **Live Interactive Preview & Zero-Upload Roblox Studio Preview:**
   - Call `vfx_start_preview_app` to open the **Live Roblox `ParticleEmitter` Web Sandbox** (exact continuous `LightEmission`, `OneShot`/`Loop`/`PingPong`, `Size`/`Transparency`/`Squash` curves, Overcast/Snow & R15 5.5-stud floor backdrops, A/B split, Live Tweak & GPU Re-Render).
   - Call **`vfx_get_editable_preview_luau(take_dir)`** (or **`vfx_ab_editable_preview_luau(take_a, take_b)`**) and pass it to `Roblox_Studio/execute_luau` — uses **256×256 full 8-bit Zstd+Base64** decoded natively via Roblox `EncodingService` with preserved alpha-bleed and continuous OneShot replay!
5. **Ship to Roblox Studio:**
   - **Drag-and-drop (zero scripting):** Import the generated **`roblox_model.rbxmx`** directly into Studio (`Part` + `Attachment` + configured `ParticleEmitter` / `Beam` / `Trail` / `Decal`), then replace its `Texture` after uploading `flipbook.png`.
   - **Automated upload:** Call `vfx_serve_file` on `flipbook.png` → upload via `Roblox_Studio/upload_image` (or Roblox Studio Asset Manager / Open Cloud Assets API) → call `vfx_export_roblox_luau(take_dir, asset_id, kind="ability")` for the multiplayer-ready client `AbilityVFX.playAt(target, options)` ModuleScript!

## Critical Roblox Studio Rules (Handled Automatically by `vfxengine` V4)
- **`VelocityPerpendicular` / `VelocityParallel` NEVER at `Speed = 0`:** Particles vanish when velocity normalizes `0/0`; V4 clamps speed to `>= 0.01` + sets explicit `EmissionDirection`.
- **`FlipbookFramerate <= 30.0`:** Roblox caps `FlipbookFramerate` at 30 FPS (and `OneShot` stretches frames across `Lifetime`, ignoring `FlipbookFramerate`).
- **`ColorSequence` & `NumberSequence` Safety:** Must start at exact `0.000`, end at exact `1.000`, have strictly increasing timestamps, and at most **20 keypoints**.
- **External Workspace CWD:** Set `VFXENGINE_TAKES_DIR` in your MCP server config (`configs/mcp_*.json`) so takes always land in a predictable folder even when launched from a separate Roblox Studio project repo.
