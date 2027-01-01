#!/usr/bin/env node
/**
 * Stages and packages a vfxengine release archive for a given target triple.
 * Shared by CI release.yml and scripts/test-installers.mjs so tested == shipped.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

export function createReleaseArchive({ root, binaryPath, triple, outDir }) {
  const isWinTarget = triple.includes("windows");
  const ext = isWinTarget ? "zip" : "tar.gz";
  const archiveName = `vfxengine-${triple}.${ext}`;
  fs.mkdirSync(outDir, { recursive: true });

  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "vfx-stage-"));
  const stageDir = path.join(workDir, "stage");
  fs.mkdirSync(stageDir, { recursive: true });
  try {
    const binDestName = isWinTarget ? "vfxengine.exe" : "vfxengine";
    fs.copyFileSync(binaryPath, path.join(stageDir, binDestName));
    if (!isWinTarget) fs.chmodSync(path.join(stageDir, binDestName), 0o755);

    for (const entry of ["README.md", "LICENSE", "skills", "configs", "recipes", "docs"]) {
      fs.cpSync(path.join(root, entry), path.join(stageDir, entry), { recursive: true });
    }
    if (isWinTarget) {
      fs.copyFileSync(path.join(root, "Apri VFX Engine.bat"), path.join(stageDir, "Apri VFX Engine.bat"));
    }

    const archivePath = path.resolve(outDir, archiveName);
    if (isWinTarget) {
      const sysRoot = process.env.SystemRoot || process.env.SYSTEMROOT || "C:\\Windows";
      const sysTar = path.join(sysRoot, "System32", "tar.exe");
      const tarCmd = fs.existsSync(sysTar) ? sysTar : "tar.exe";
      execFileSync(tarCmd, ["-a", "-cf", archivePath, "-C", stageDir, "."], { stdio: "inherit" });
    } else {
      execFileSync("tar", ["-czf", archivePath, "-C", stageDir, "."], { stdio: "inherit" });
    }
    const size = fs.statSync(archivePath).size;
    if (size < 100000) throw new Error(`Archive ${archivePath} is suspiciously small (${size} bytes)`);
    return archivePath;
  } finally {
    fs.rmSync(workDir, { recursive: true, force: true });
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url))) {
  const [triple, binaryPath, outDir] = process.argv.slice(2);
  if (!triple || !binaryPath) {
    console.error("Usage: node scripts/package-release.mjs <triple> <binary-path> [out-dir]");
    process.exit(1);
  }
  const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
  const archive = createReleaseArchive({
    root,
    binaryPath: path.resolve(binaryPath),
    triple,
    outDir: path.resolve(outDir || "."),
  });
  console.log(`Packaged: ${archive} (${fs.statSync(archive).size} bytes)`);
}