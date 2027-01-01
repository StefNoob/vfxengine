#!/usr/bin/env node
"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const { installBinary, resolveTarget, VENDOR_DIR } = require("../scripts/npm-install.cjs");

async function main() {
  if (process.env.VFXENGINE_USE_DEV_BINARY === "1") {
    const devBin = path.resolve(
      __dirname,
      "..",
      "target",
      "release",
      process.platform === "win32" ? "vfxengine.exe" : "vfxengine"
    );
    if (fs.existsSync(devBin)) return run(devBin);
  }

  const t = resolveTarget(process.platform, process.arch);
  let binPath = path.join(VENDOR_DIR, t.binName);

  if (!binPath || !fs.existsSync(binPath)) {
    binPath = await installBinary({ quiet: false, force: true });
  }
  return run(binPath);
}

function run(binPath) {
  const res = spawnSync(binPath, process.argv.slice(2), {
    stdio: "inherit",
    shell: false,
  });
  if (res.error) {
    console.error(`[vfxengine] Failed to start ${binPath}: ${res.error.message}`);
    process.exit(1);
  }
  if (res.signal) {
    try {
      process.kill(process.pid, res.signal);
    } catch {
      process.exit(1);
    }
    return;
  }
  process.exit(res.status === null ? 1 : res.status);
}

main().catch((err) => {
  console.error(`[vfxengine] ${err.message}`);
  console.error("Direct install (no npm needed):");
  console.error("  Windows:        irm https://raw.githubusercontent.com/StefNoob/vfxengine/main/install.ps1 | iex");
  console.error("  macOS / Linux:  curl -fsSL https://raw.githubusercontent.com/StefNoob/vfxengine/main/install.sh | sh");
  process.exit(1);
});