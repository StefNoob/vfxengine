#!/usr/bin/env node
"use strict";

/**
 * Downloads the prebuilt vfxengine binary for the current OS/arch from GitHub Releases,
 * verifies its SHA-256 against the release SHA256SUMS manifest, and places it in vendor/.
 *
 * Used by:
 *  - package.json "postinstall"
 *  - bin/vfxengine.js lazy fallback (when postinstall is skipped by --ignore-scripts / pnpm / bunx)
 */

const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const crypto = require("node:crypto");
const { spawnSync } = require("node:child_process");

const PKG_ROOT = path.resolve(__dirname, "..");
const VENDOR_DIR = path.join(PKG_ROOT, "vendor");
const MARKER_FILE = path.join(VENDOR_DIR, ".vfx-version");

function pkgJson() {
  return JSON.parse(fs.readFileSync(path.join(PKG_ROOT, "package.json"), "utf8"));
}

function resolveTarget(platform = process.platform, arch = process.arch) {
  const key = `${platform}-${arch}`;
  const map = {
    "win32-x64": { triple: "x86_64-pc-windows-msvc", ext: "zip", binName: "vfxengine.exe" },
    // Windows 11 ARM64 runs x64 binaries natively via built-in Prism emulation.
    "win32-arm64": { triple: "x86_64-pc-windows-msvc", ext: "zip", binName: "vfxengine.exe" },
    "darwin-arm64": { triple: "aarch64-apple-darwin", ext: "tar.gz", binName: "vfxengine" },
    "darwin-x64": { triple: "x86_64-apple-darwin", ext: "tar.gz", binName: "vfxengine" },
    "linux-x64": { triple: "x86_64-unknown-linux-gnu", ext: "tar.gz", binName: "vfxengine" },
  };
  const t = map[key];
  if (!t) {
    throw new Error(
      `No prebuilt vfxengine binary for ${platform}/${arch}. ` +
        `Options: build from source (cargo build --release) or see https://github.com/StefNoob/vfxengine/releases`
    );
  }
  return t;
}

function archiveName(t) {
  return `vfxengine-${t.triple}.${t.ext}`;
}

function expectedSha256(sumsText, filename) {
  for (const line of sumsText.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const m = trimmed.match(/^([0-9a-fA-F]{64})\s+\*?(.+)$/);
    if (m && m[2].trim() === filename) {
      return m[1].toLowerCase();
    }
  }
  return null;
}

function sha256File(filePath) {
  return crypto.createHash("sha256").update(fs.readFileSync(filePath)).digest("hex");
}

function findFileRecursive(dir, name) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      const found = findFileRecursive(full, name);
      if (found) return found;
    } else if (entry.name.toLowerCase() === name.toLowerCase()) {
      return full;
    }
  }
  return null;
}

function downloadFile(url, destPath) {
  // Prefer system curl: handles redirects, corporate proxies (lowercase env vars too), and retries.
  const curlWin = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "curl.exe");
  const curlBin = process.platform === "win32" ? curlWin : "curl";
  const binToRun = process.platform === "win32" && !fs.existsSync(curlWin) ? "curl.exe" : curlBin;
  const res = spawnSync(
    binToRun,
    ["-fsSL", "--retry", "3", "--connect-timeout", "20", "--max-time", "300", "-o", destPath, url],
    { stdio: ["ignore", "pipe", "pipe"], encoding: "utf8" }
  );
  if (res.status === 0 && fs.existsSync(destPath)) return Promise.resolve();

  if (typeof fetch === "function") {
    return fetch(url, { redirect: "follow" }).then(async (r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status} downloading ${url}`);
      const buf = Buffer.from(await r.arrayBuffer());
      fs.writeFileSync(destPath, buf);
    });
  }
  return Promise.reject(
    new Error(
      `Failed to download ${url}: ${(res.stderr || "").trim() || (res.error && res.error.message) || "curl failed"}`
    )
  );
}

function extractArchive(archivePath, destDir) {
  fs.mkdirSync(destDir, { recursive: true });
  const work = path.dirname(archivePath);
  const relArchive = path.basename(archivePath);
  const args = relArchive.endsWith(".zip")
    ? ["-xf", relArchive, "-C", destDir]
    : ["-xzf", relArchive, "-C", destDir];

  const winTar = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "tar.exe");
  const tarBin = process.platform === "win32" && fs.existsSync(winTar) ? winTar : "tar";
  const tarResult = spawnSync(tarBin, args, { cwd: work, encoding: "utf8" });
  if (tarResult.status === 0) return;

  if (process.platform === "win32") {
    const ps = spawnSync(
      "powershell",
      [
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        `Expand-Archive -LiteralPath '${archivePath.replace(/'/g, "''")}' -DestinationPath '${destDir.replace(/'/g, "''")}' -Force`,
      ],
      { encoding: "utf8" }
    );
    if (ps.status === 0) return;
    throw new Error(`Failed to extract ${relArchive}: ${ps.stderr || tarResult.stderr}`);
  }
  throw new Error(`Failed to extract ${relArchive}: ${tarResult.stderr}`);
}

function markerContent(version, t) {
  return `${version}:${t.triple}`;
}

function isInstalled(version, t) {
  const binPath = path.join(VENDOR_DIR, t.binName);
  if (!fs.existsSync(binPath)) return false;
  try {
    return fs.readFileSync(MARKER_FILE, "utf8").trim() === markerContent(version, t);
  } catch {
    return false;
  }
}

async function installBinary(opts = {}) {
  if (process.env.VFXENGINE_SKIP_INSTALL === "1" && !opts.force) {
    return null;
  }
  const t = resolveTarget(process.platform, process.arch);
  const version = String(process.env.VFXENGINE_VERSION || pkgJson().version).replace(/^v/, "");
  const destBin = path.join(VENDOR_DIR, t.binName);

  if (!opts.force && process.env.VFXENGINE_FORCE_INSTALL !== "1" && isInstalled(version, t)) {
    return destBin;
  }

  const repo = process.env.VFXENGINE_REPO || "StefNoob/vfxengine";
  const baseUrl = (
    process.env.VFXENGINE_BASE_URL ||
    `https://github.com/${repo}/releases/download/v${version}`
  ).replace(/\/+$/, "");

  const archive = archiveName(t);
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "vfxengine-dl-"));
  try {
    if (!opts.quiet) console.log(`[vfxengine] Downloading ${archive} (v${version})...`);
    const archivePath = path.join(tmpDir, archive);
    const sumsPath = path.join(tmpDir, "SHA256SUMS");

    await downloadFile(`${baseUrl}/${archive}`, archivePath);
    if (process.env.VFXENGINE_SKIP_CHECKSUM !== "1") {
      await downloadFile(`${baseUrl}/SHA256SUMS`, sumsPath);
      const expected = expectedSha256(fs.readFileSync(sumsPath, "utf8"), archive);
      if (!expected) {
        throw new Error(`SHA256SUMS does not contain an entry for ${archive}`);
      }
      const actual = sha256File(archivePath);
      if (actual !== expected) {
        throw new Error(`Checksum mismatch for ${archive}: expected ${expected}, got ${actual}`);
      }
    }

    const extractDir = path.join(tmpDir, "extracted");
    extractArchive(archivePath, extractDir);
    const foundBin = findFileRecursive(extractDir, t.binName);
    if (!foundBin) throw new Error(`Binary ${t.binName} not found inside ${archive}`);

    fs.mkdirSync(VENDOR_DIR, { recursive: true });
    fs.copyFileSync(foundBin, destBin);
    if (process.platform !== "win32") fs.chmodSync(destBin, 0o755);
    if (process.platform === "darwin") {
      spawnSync("xattr", ["-d", "com.apple.quarantine", destBin], { stdio: "ignore" });
    }
    fs.writeFileSync(MARKER_FILE, markerContent(version, t) + "\n", "utf8");
    if (!opts.quiet) console.log(`[vfxengine] Installed native binary to ${destBin}`);
    return destBin;
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

module.exports = {
  resolveTarget,
  archiveName,
  expectedSha256,
  sha256File,
  findFileRecursive,
  installBinary,
  VENDOR_DIR,
};

if (require.main === module) {
  installBinary({ quiet: false }).catch((err) => {
    // Never fail `npm install` of a parent project: bin/vfxengine.js retries on demand.
    console.warn(`[vfxengine] Prebuilt binary download did not complete now: ${err.message}`);
    console.warn("[vfxengine] It will be downloaded automatically on first `vfxengine` run.");
  });
}