# vfxengine V4

Fast, **single-binary** GPU VFX engine written in **Rust + `wgpu` (WGSL Compute)**, built for **Roblox Studio VFX** (`ParticleEmitter` flipbooks, seamless `Beam`/`Trail` strips, `Decal` runes, `.rbxmx` models) and **AI coding agents** (native MCP server + vision boards + zero-upload Studio previews).

All shaders, 52 curated presets, the Web Sandbox UI, and the AI agent skill are **embedded inside the binary** — download one executable and run it anywhere. No Rust toolchain or asset folders required.

[![CI](https://github.com/StefNoob/vfxengine/actions/workflows/ci.yml/badge.svg)](https://github.com/StefNoob/vfxengine/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/StefNoob/vfxengine)](https://github.com/StefNoob/vfxengine/releases/latest)
[![npm](https://img.shields.io/npm/v/vfxengine)](https://www.npmjs.com/package/vfxengine)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Install (no build required)

### Windows (PowerShell) — one line
```powershell
irm https://raw.githubusercontent.com/StefNoob/vfxengine/main/install.ps1 | iex
```
- Installs `vfxengine.exe` to `%LOCALAPPDATA%\Programs\vfxengine` (no admin needed), adds it to your user `PATH`, and verifies the SHA-256 checksum.
- Binaries use **static CRT**: no Visual C++ Redistributable required.
- Pin a version or choose a custom folder via env vars:
  ```powershell
  $env:VFXENGINE_VERSION="0.4.0"; irm https://raw.githubusercontent.com/StefNoob/vfxengine/main/install.ps1 | iex
  ```
- Update to the latest version: re-run the same one-liner (open a new terminal afterwards).

Using **Git Bash** on Windows? Run:
```bash
powershell -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/StefNoob/vfxengine/main/install.ps1 | iex"
```

Prefer plain `curl` download without running an installer script? Download `vfxengine-x86_64-pc-windows-msvc.zip` from [GitHub Releases](https://github.com/StefNoob/vfxengine/releases/latest), extract it anywhere, and double-click **`Apri VFX Engine.bat`** to open the Live Sandbox.

### macOS & Linux — one line
```bash
curl -fsSL https://raw.githubusercontent.com/StefNoob/vfxengine/main/install.sh | sh
```
- Installs to `~/.local/bin/vfxengine` (no `sudo`) and adds it to your `PATH` (`.zshrc` / `.bashrc`) if needed.
- Downloads are verified against `SHA256SUMS`. On macOS the installer also strips `com.apple.quarantine`.

### npm / npx / bunx / pnpm (any OS with Node.js 18+)
```bash
# Global install (downloads the right prebuilt binary automatically)
npm install -g vfxengine

# Or run instantly without installing
npx -y vfxengine preview --open

# Also works with bun and pnpm (even when postinstall scripts are blocked)
bunx vfxengine doctor
pnpm dlx vfxengine doctor
```
The `npm` package is a tiny open-source wrapper: it downloads the matching prebuilt binary from GitHub Releases (pinned to the exact package version), verifies `SHA256SUMS`, and caches it in `vendor/`. If `postinstall` is skipped (`--ignore-scripts`, pnpm policy), the binary is fetched automatically on first `vfxengine` run. Set `VFXENGINE_SKIP_INSTALL=1` to opt out completely.

### Run via npx straight from GitHub (works even without npm registry publish)
```bash
npx -y github:StefNoob/vfxengine preview --open
npx -y github:StefNoob/vfxengine quick campfire_loop
```
And as an MCP server before npm registry publication:
`{"command": "npx", "args": ["-y", "github:StefNoob/vfxengine", "mcp"]}`.

### Build from source (Rust 1.87+)
```bash
cargo install --git https://github.com/StefNoob/vfxengine --locked
# or inside a clone:
cargo build --release
```

---

## Platform Support

| OS | Prebuilt target | GPU backend | Notes |
|---|---|---|---|
| **Windows 10/11 x64** | `x86_64-pc-windows-msvc` | DX12 / Vulkan (`gl` also available) | Static CRT, zero redist needed. Software WARP fallback if no GPU driver is present. |
| **Windows 11 ARM64** | `aarch64-pc-windows-msvc` | DX12 / Vulkan | Native ARM64 binary (Surface / Snapdragon PCs). |
| **macOS 11+ Apple Silicon** | `aarch64-apple-darwin` | Metal | Builds are **unsigned** (no paid Apple Developer ID). `install.sh` / `curl` strips quarantine. If downloaded via a browser and macOS blocks it: `xattr -d com.apple.quarantine /path/to/vfxengine`. |
| **macOS 11+ Intel** | `x86_64-apple-darwin` | Metal | Same quarantine note as above. |
| **Linux x86_64** (glibc 2.35+, e.g. Ubuntu 22.04+, Debian 12+, Fedora, Arch) | `x86_64-unknown-linux-gnu` | Vulkan (or OpenGL) | Needs a Vulkan driver (`mesa-vulkan-drivers` for Intel/AMD or lavapipe CPU fallback; NVIDIA driver for NVIDIA). |

`ffmpeg` is **optional** on every platform: without it you still get PNG atlases, GIFs, contact sheets, vision boards, `.luau` scripts, and `.rbxmx` models — only `.mp4` is skipped (or pass `--no-mp4` to skip MP4 probing).

Environment overrides if auto-detection picks a weird adapter:
- `VFXENGINE_BACKEND=dx12|vulkan|metal|gl|primary` — force graphics backend.
- `VFXENGINE_ADAPTER=fallback` (or a substring of the adapter name) — force CPU/software adapter or pick a specific GPU.

---

## Quick Start

```bash
vfxengine doctor

# Render a sakuga slash, seamless beam strip, or looping campfire
vfxengine quick coupled_sakuga_slash
vfxengine quick energy_beam_strip
vfxengine quick campfire_loop

# Auto-refine a preset or recipe JSON (multi-candidate search with rollback-to-best)
vfxengine refine coupled_sakuga_slash --rounds 3 --target 92
vfxengine refine recipes/coupled_sakuga_slash.json --rounds 3 --target 92

# Launch the interactive Live Roblox ParticleEmitter Web Sandbox
vfxengine preview --open
# Custom port (auto-falls back to a free port if busy):
vfxengine preview --dir takes --port 7860 --open

# Custom WGSL shader, audit an existing flipbook, A/B comparator Luau
vfxengine shader my_effect.wgsl --grid 8x8 --size 1024
vfxengine audit path/to/flipbook.png --grid 8x8 --mode oneshot
vfxengine ab-luau takes/take_a takes/take_b --out compare_ab.luau
```

Renders are written to `./takes/<preset>_<timestamp>_<seq>/` by default (override root with `VFXENGINE_TAKES_DIR`), including:
- `flipbook.png` (with tile alpha-bleed), optional `flowmap.png` / `normal_map.png`
- `preview_board.png` (AI Vision Board), `preview_daylight.png`, `contact_sheet.png`, `preview.gif`
- `roblox_emitter.luau`, `roblox_ability.luau` (multiplayer-ready client module), `roblox_editable_preview.luau` (256×256 Zstd EditableImage), `roblox_model.rbxmx` (drag-and-drop into Studio)

---

## AI Agents & MCP Server

`vfxengine mcp` runs a native stdio JSON-RPC 2.0 MCP server (`vfx_render_preset`, `vfx_render_recipe`, `vfx_render_wgsl`, `vfx_auto_refine`, `vfx_audit_flipbook`, `vfx_inspect_take` inline PNG vision, `vfx_export_roblox_luau`, `vfx_get_editable_preview_luau`, `vfx_start_preview_app`, and more).

### 1) Auto-generate the config (recommended)
```bash
vfxengine mcp-config          # JSON using the exact path of this binary
vfxengine mcp-config --npx    # JSON using `npx -y vfxengine mcp` (no global install needed)
```

### 2) Or add manually

**Claude Code (one command):**
```bash
claude mcp add vfxengine -- vfxengine mcp
# or zero-install via npx:
claude mcp add vfxengine -- npx -y vfxengine mcp
```

**Generic `mcpServers` JSON (Claude Desktop, Cursor, Antigravity, etc.):**
```json
{
  "mcpServers": {
    "vfxengine": {
      "command": "vfxengine",
      "args": ["mcp"],
      "env": {
        "VFXENGINE_TAKES_DIR": "takes"
      }
    }
  }
}
```
Ready-made examples: [configs/mcp_claude_code.json](configs/mcp_claude_code.json), [configs/mcp_antigravity_example.json](configs/mcp_antigravity_example.json), [configs/mcp_npx.json](configs/mcp_npx.json).

### Install the AI Skill (`SKILL.md`)
- **Claude Code skills folder:** `vfxengine skill --install` → writes `~/.claude/skills/roblox-vfx-flipbook/SKILL.md`.
- **Any agent / custom rules file:** `vfxengine skill` prints `SKILL.md` to stdout (append into `AGENTS.md` or `.cursorrules`).
- **Via MCP:** also served as MCP resource `vfxengine://skill` (and `vfxengine://wgsl-prelude` for the WGSL helper functions).

---

## CLI Reference

| Command | What it does |
|---|---|
| `doctor [--json]` | GPU adapter, backend, fallback, `ffmpeg`, preset count (prints hints instead of crashing if no GPU found) |
| `presets [--json]` | List all 52 curated presets |
| `quick <preset> [flags]` | Render a preset with `--grid`, `--size`, `--seed`, `--color`, `--color2`, `--mode`, `--style`, `--color-mode`, `--auto-frame`, `--trim`, `--no-mp4`, `--out` |
| `render <recipe.json>` | Render a full JSON recipe file |
| `refine <preset\|recipe.json>` | Multi-candidate `auto_refine` (`--rounds`, `--target`, `--strict`) |
| `shader <file.wgsl>` | Render a custom WGSL `vfx_sample` snippet |
| `audit <image\|take_dir>` | Lineiness, thickness hierarchy, negative space, daylight visibility, border clip, mobile budget |
| `preview [--open]` | Live Roblox `ParticleEmitter` Web Sandbox (auto free-port fallback) |
| `ab-luau <take_a> <take_b>` | Side-by-side 3D EditableImage comparator script |
| `takes list\|show\|restore\|prune` | Manage versioned takes |
| `serve --file <path>` | Serve a local asset on `127.0.0.1` for Studio `upload_image` |
| `mcp` | Run stdio MCP server for AI agents |
| `mcp-config [--npx]` | Print ready-to-paste MCP server JSON |
| `skill [--install] [--dir <path>]` | Print or install the embedded AI skill |

On Windows you can also double-click **`Apri VFX Engine.bat`** (works next to `vfxengine.exe` in an install/release folder or from a dev repo root).

---

## References
- AI Agent Skill: [skills/roblox-vfx-flipbook/SKILL.md](skills/roblox-vfx-flipbook/SKILL.md)
- WGSL Prelude Reference: [docs/wgsl_prelude_reference.md](docs/wgsl_prelude_reference.md)
- Example recipes: [recipes/](recipes/)

## What's inside V4 (v0.4.0)
- `OutputKind::{Flipbook, BeamStrip, TrailStrip, Decal}`, rectangular custom grids, `.rbxmx` export, Flowmap & Normal Map companions, full `ParticleEmitter` property mapping.
- 256×256 Zstd `EditableImage` zero-upload Studio previews, multiplayer-ready `AbilityVFX.playAt` module.
- Cached `wgpu` pipeline registry, batched compute passes, dual-cycle seamless `Loop` across all engines, 3D cel-shading, Kawase HDR bloom, BFS alpha-bleed.
- Scale-normalized anti-line + thickness + daylight audit and multi-candidate `auto_refine` with rollback-to-best.

## Development & Releasing

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
node --test scripts/test-npm.cjs
```
Set `VFXENGINE_SKIP_GPU_TESTS=1` when running tests on a headless machine without any Vulkan/Metal/WARP adapter.

**Cutting a release:**
1. Bump `version` in **both** `Cargo.toml` and `package.json` (CI verifies they match the tag).
2. Commit, then `git tag v0.4.0 && git push origin v0.4.0` (or run the **Release** workflow manually with a tag).
3. GitHub Actions builds and smoke-tests binaries on `windows-latest` (x64), `windows-11-arm` (ARM64), `ubuntu-22.04` (x64), and `macos-15` / `macos-15-intel`, uploads archives + `SHA256SUMS` to GitHub Releases, and publishes to npm when the `NPM_TOKEN` secret is set (or `NPM_OIDC_ENABLED=true` repo variable with npm Trusted Publishing configured).

## License
[MIT](LICENSE) — free to use, modify, and distribute.