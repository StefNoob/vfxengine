/**
 * End-to-end installer verification on a simulated clean machine.
 * Usage: node scripts/test-installers.mjs [path-to-prebuilt-binary]
 * Requires a release build (target/release/vfxengine[.exe]) or the binary path argument.
 */
import http from "node:http";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import crypto from "node:crypto";
import { spawn, execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const exeName = process.platform === "win32" ? "vfxengine.exe" : "vfxengine";
const defaultBin = path.join(ROOT, "target", "release", exeName);
const binSrc = process.argv[2] ? path.resolve(process.argv[2]) : defaultBin;
assert.ok(fs.existsSync(binSrc), `Binary not found: ${binSrc} (run cargo build --release first)`);

const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "vfx-e2e-"));
const distDir = path.join(tmpRoot, "dist");
fs.mkdirSync(distDir, { recursive: true });

const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, "package.json"), "utf8"));
const triple =
  process.platform === "win32"
    ? "x86_64-pc-windows-msvc"
    : process.platform === "darwin"
    ? process.arch === "arm64"
      ? "aarch64-apple-darwin"
      : "x86_64-apple-darwin"
    : "x86_64-unknown-linux-gnu";
const isWin = process.platform === "win32";
const assetName = `vfxengine-${triple}.${isWin ? "zip" : "tar.gz"}`;

const stageDir = path.join(tmpRoot, "stage");
fs.mkdirSync(stageDir, { recursive: true });
fs.copyFileSync(binSrc, path.join(stageDir, exeName));
if (!isWin) fs.chmodSync(path.join(stageDir, exeName), 0o755);
for (const f of ["README.md", "LICENSE", "skills", "configs", "recipes", "docs"]) {
  fs.cpSync(path.join(ROOT, f), path.join(stageDir, f), { recursive: true });
}
if (isWin) fs.copyFileSync(path.join(ROOT, "Apri VFX Engine.bat"), path.join(stageDir, "Apri VFX Engine.bat"));

const assetPath = path.join(distDir, assetName);
if (isWin) {
  const sysTar = path.join(process.env.SystemRoot || "C:\\Windows", "System32", "tar.exe");
  execFileSync(sysTar, ["-a", "-cf", assetPath, "-C", stageDir, "."], { stdio: "inherit" });
} else {
  execFileSync("tar", ["-czf", assetPath, "-C", stageDir, "."], { stdio: "inherit" });
}

const sha256 = (p) => crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
const sums = `${sha256(assetPath)}  ${assetName}\n`;
fs.writeFileSync(path.join(distDir, "SHA256SUMS"), sums);

const server = http.createServer((req, res) => {
  const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
  if (urlPath === "/badsums/SHA256SUMS") {
    res.writeHead(200, { "Content-Type": "text/plain" });
    res.end(`${"0".repeat(64)}  ${assetName}\n`);
    return;
  }
  let filePath;
  if (urlPath === "/install.ps1" || urlPath === "/install.sh") {
    filePath = path.join(ROOT, urlPath.slice(1));
  } else {
    filePath = path.join(distDir, path.basename(urlPath));
  }
  if (!fs.existsSync(filePath)) {
    res.writeHead(404);
    res.end("not found");
    return;
  }
  res.writeHead(200, { "Content-Type": "application/octet-stream", "Connection": "close" });
  fs.createReadStream(filePath).pipe(res);
});

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const port = server.address().port;
const baseUrl = `http://127.0.0.1:${port}`;
console.log(`Local release mirror: ${baseUrl}`);

/** Async spawn wrapper so this process's HTTP server stays responsive. */
function run(cmd, args, opts = {}) {
  const { allowFail = false, timeoutMs = 180000, cwd, env, shell = false } = opts;
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, {
      cwd,
      env,
      shell,
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    });
    let stdout = "";
    let stderr = "";
    const timer = setTimeout(() => {
      try {
        if (isWin && child.pid) {
          spawn("taskkill", ["/PID", String(child.pid), "/T", "/F"], { stdio: "ignore", windowsHide: true });
        } else {
          child.kill("SIGKILL");
        }
      } catch {}
      reject(new Error(`Command timed out after ${timeoutMs}ms: ${cmd}\nSTDOUT:\n${stdout}\nSTDERR:\n${stderr}`));
    }, timeoutMs);

    child.stdout.on("data", (d) => (stdout += d.toString("utf8")));
    child.stderr.on("data", (d) => (stderr += d.toString("utf8")));
    child.on("error", (err) => {
      clearTimeout(timer);
      reject(new Error(`Failed to spawn ${cmd}: ${err.message}`));
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      const res = { status: code, stdout, stderr };
      if (code !== 0 && !allowFail) {
        console.error("CMD FAILED:", cmd, args.join(" "));
        console.error("STDOUT:", stdout);
        console.error("STDERR:", stderr);
        reject(new Error(`Command failed (${code}): ${cmd}`));
        return;
      }
      resolve(res);
    });
  });
}

let exitCode = 0;
const envKey = "HKCU:\\Environment";
const psReadRaw = `(Get-Item '${envKey}').GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)`;
let origUserPath = null;
if (isWin) {
  origUserPath = (await run("powershell", ["-NoProfile", "-Command", psReadRaw])).stdout.trim();
}
try {
  if (isWin) {
    console.log("\n=== Test A: PowerShell irm | iex from URL ===");
    const installDirA = path.join(tmpRoot, "win-iex-install");
    const psCmd = `$env:VFXENGINE_VERSION='${pkg.version}'; $env:VFXENGINE_BASE_URL='${baseUrl}'; $env:VFXENGINE_INSTALL_DIR='${installDirA.replace(/'/g, "''")}'; irm ${baseUrl}/install.ps1 | iex`;
    const rA = await run("powershell", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", psCmd]);
    console.log(rA.stdout.trim());
    const exeA = path.join(installDirA, "vfxengine.exe");
    assert.ok(fs.existsSync(exeA), "vfxengine.exe installed via iex");
    assert.ok(fs.existsSync(path.join(installDirA, "Apri VFX Engine.bat")), ".bat copied alongside exe");
    const verOut = (await run(exeA, ["--version"])).stdout.trim();
    assert.equal(verOut, `vfxengine ${pkg.version}`);

    const cleanCwd = path.join(tmpRoot, "unrelated-cwd");
    fs.mkdirSync(cleanCwd, { recursive: true });
    await run(exeA, ["quick", "tintable_smoke_puff", "--grid", "2x2", "--size", "256", "--no-mp4"], { cwd: cleanCwd });
    assert.ok(fs.existsSync(path.join(cleanCwd, "takes")), "takes/ created next to CWD");
    console.log("Quick render on clean dir OK");

    const installDirP = path.join(tmpRoot, "win-path-install");
    for (let i = 0; i < 2; i++) {
      await run("powershell", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path.join(ROOT, "install.ps1"), "-Version", pkg.version, "-InstallDir", installDirP, "-BaseUrl", baseUrl]);
    }
    const afterUserPath = (await run("powershell", ["-NoProfile", "-Command", psReadRaw])).stdout.trim();
    const occurrences = afterUserPath.split(";").filter((x) => x.toLowerCase() === installDirP.toLowerCase()).length;
    assert.equal(occurrences, 1, "PATH entry added exactly once (idempotent)");
    console.log("User PATH update + idempotency OK");

    console.log("\n=== Test B: Tampered SHA256SUMS must fail ===");
    const installDirB = path.join(tmpRoot, "tampered-install");
    const rB = await run(
      "powershell",
      ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path.join(ROOT, "install.ps1"), "-Version", pkg.version, "-InstallDir", installDirB, "-BaseUrl", `${baseUrl}/badsums`],
      { allowFail: true }
    );
    assert.notEqual(rB.status, 0, "Installer must exit non-zero on checksum mismatch");
    assert.ok(!fs.existsSync(path.join(installDirB, "vfxengine.exe")), "Tampered binary must NOT be installed");
    console.log("Tamper check rejected correctly");
  }

  if (!isWin) {
    console.log("\n=== Test A-unix: sh install.sh (direct + curl|sh pipe) ===");
    const fakeHome = path.join(tmpRoot, "fake-home");
    fs.mkdirSync(fakeHome, { recursive: true });
    const installDirSh = path.join(tmpRoot, "unix-install");
    const baseEnv = {
      ...process.env,
      HOME: fakeHome,
      SHELL: "/bin/bash",
      VFXENGINE_VERSION: pkg.version,
      VFXENGINE_BASE_URL: baseUrl,
      VFXENGINE_INSTALL_DIR: installDirSh,
      VFXENGINE_NO_PATH_UPDATE: "0",
    };
    for (let i = 0; i < 2; i++) {
      await run("sh", [path.join(ROOT, "install.sh")], { env: baseEnv });
    }
    const pipeCmd = `curl -fsSL ${baseUrl}/install.sh | VFXENGINE_VERSION='${pkg.version}' VFXENGINE_BASE_URL='${baseUrl}' VFXENGINE_INSTALL_DIR='${installDirSh}' HOME='${fakeHome}' VFXENGINE_NO_PATH_UPDATE='1' sh`;
    await run("sh", ["-c", pipeCmd], { env: baseEnv });

    const shBin = path.join(installDirSh, "vfxengine");
    assert.ok(fs.existsSync(shBin), "install.sh installed vfxengine binary");
    assert.equal((await run(shBin, ["--version"])).stdout.trim(), `vfxengine ${pkg.version}`);

    const rcPath = path.join(fakeHome, ".bashrc");
    const rcText = fs.readFileSync(rcPath, "utf8");
    const rcCount = rcText.split(installDirSh).length - 1;
    assert.equal(rcCount, 1, `.bashrc contains install dir exactly once, got ${rcCount}: ${rcText}`);
    console.log("install.sh direct + pipe + .bashrc idempotency OK");

    const cleanCwdSh = path.join(tmpRoot, "unix-cwd");
    fs.mkdirSync(cleanCwdSh, { recursive: true });
    await run(shBin, ["quick", "tintable_smoke_puff", "--grid", "2x2", "--size", "256", "--no-mp4"], { cwd: cleanCwdSh });
    assert.ok(fs.existsSync(path.join(cleanCwdSh, "takes")));

    console.log("install.sh tampered checksum test");
    const badDir = path.join(tmpRoot, "unix-bad-install");
    const badRes = await run("sh", [path.join(ROOT, "install.sh")], {
      env: { ...baseEnv, VFXENGINE_BASE_URL: `${baseUrl}/badsums`, VFXENGINE_INSTALL_DIR: badDir },
      allowFail: true,
    });
    assert.notEqual(badRes.status, 0, "install.sh must fail on checksum mismatch");
    assert.ok(!fs.existsSync(path.join(badDir, "vfxengine")), "tampered binary must not be installed");
    console.log("install.sh tamper check rejected correctly");
  }

  console.log("\n=== Test C: npm package (--ignore-scripts) lazy download ===");
  const packDir = path.join(tmpRoot, "pack");
  fs.mkdirSync(packDir, { recursive: true });
  await run("npm", ["pack", "--pack-destination", packDir], { cwd: ROOT, shell: isWin });
  const tgz = path.join(packDir, `vfxengine-${pkg.version}.tgz`);
  assert.ok(fs.existsSync(tgz), "npm pack produced tarball");

  const consumer = path.join(tmpRoot, "npm-consumer");
  fs.mkdirSync(consumer, { recursive: true });
  fs.writeFileSync(path.join(consumer, "package.json"), '{"name":"consumer","version":"1.0.0","private":true}\n');
  await run("npm", ["install", "--ignore-scripts", tgz], { cwd: consumer, shell: isWin });
  const vendorBinBefore = path.join(consumer, "node_modules", "vfxengine", "vendor", exeName);
  assert.ok(!fs.existsSync(vendorBinBefore), "Binary not downloaded when postinstall skipped");

  const npxCmd = isWin ? "npx.cmd" : "npx";
  const npxRes = await run(npxCmd, ["--no-install", "vfxengine", "--version"], {
    cwd: consumer,
    env: { ...process.env, VFXENGINE_BASE_URL: baseUrl },
    shell: isWin,
  });
  assert.ok(npxRes.stdout.includes(`vfxengine ${pkg.version}`), `npx ran native binary: ${npxRes.stdout}`);
  console.log("Lazy download via npx OK");

  console.log("\n=== Test D: npm install with postinstall (prefix) ===");
  const prefixDir = path.join(tmpRoot, "npm-prefix");
  await run("npm", ["install", "-g", "--prefix", prefixDir, tgz], {
    cwd: consumer,
    shell: isWin,
    env: { ...process.env, VFXENGINE_BASE_URL: baseUrl },
  });
  const globalBin = isWin ? path.join(prefixDir, "vfxengine.cmd") : path.join(prefixDir, "bin", "vfxengine");
  const rD = await run(globalBin, ["mcp-config", "--npx"], { shell: isWin });
  assert.ok(rD.stdout.includes('"npx"') && rD.stdout.includes('"vfxengine"'), "global vfxengine wrapper works");
  const docD = await run(globalBin, ["doctor", "--json"], { shell: isWin });
  const docJson = JSON.parse(docD.stdout);
  assert.equal(docJson.healthy, true, `doctor healthy on clean install: ${docJson.gpu_error}`);
  console.log("npm postinstall install + doctor OK");

  console.log("\n=== Test E: MCP stdio protocol ===");
  const mcpResult = await new Promise((resolve, reject) => {
    const proc = spawn(binSrc, ["mcp"], { cwd: tmpRoot, stdio: ["pipe", "pipe", "pipe"] });
    let buf = "";
    const responses = new Map();
    const timer = setTimeout(() => {
      proc.kill();
      reject(new Error(`MCP timeout; got responses: ${[...responses.keys()].join(",")}`));
    }, 30000);
    proc.stdout.on("data", (d) => {
      buf += d.toString("utf8");
      let idx;
      while ((idx = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 1);
        if (!line) continue;
        const msg = JSON.parse(line);
        responses.set(msg.id, msg);
      }
      if (responses.has(1) && responses.has(2) && responses.has(3)) {
        clearTimeout(timer);
        proc.kill();
        resolve(responses);
      }
    });
    const send = (obj) => proc.stdin.write(JSON.stringify(obj) + "\n");
    send({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "e2e", version: "1" } } });
    send({ jsonrpc: "2.0", id: 2, method: "tools/list", params: {} });
    send({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "vfx_doctor", arguments: {} } });
  });
  assert.equal(mcpResult.get(1).result.serverInfo.name, "vfxengine");
  assert.ok(mcpResult.get(2).result.tools.length >= 10, "MCP tools listed");
  assert.equal(mcpResult.get(3).result.isError, false, "vfx_doctor succeeded over MCP");
  console.log(`MCP OK (${mcpResult.get(2).result.tools.length} tools)`);

  console.log("\n=== Test F: Preview port collision fallback ===");
  const occupiedSrv = http.createServer();
  await new Promise((r) => occupiedSrv.listen(0, "127.0.0.1", r));
  const busyPort = occupiedSrv.address().port;
  const previewUrl = await new Promise((resolve, reject) => {
    const proc = spawn(binSrc, ["preview", "--dir", path.join(tmpRoot, "preview-takes"), "--port", String(busyPort)], { cwd: tmpRoot });
    const exited = new Promise((r) => proc.once("exit", r));
    let out = "";
    const timer = setTimeout(() => { proc.kill(); reject(new Error(`preview timeout, output: ${out}`)); }, 15000);
    proc.stdout.on("data", (d) => {
      out += d.toString("utf8");
      const m = out.match(/Sandbox:\s+(http:\/\/127\.0\.0\.1:\d+\/)/);
      if (m) {
        clearTimeout(timer);
        occupiedSrv.close(() => {});
        resolve({
          url: m[1],
          stop: async () => {
            proc.kill();
            await Promise.race([exited, new Promise((r) => setTimeout(r, 3000))]);
          },
        });
      }
    });
    proc.on("exit", (code) => { clearTimeout(timer); occupiedSrv.close(() => {}); reject(new Error(`preview exited early (${code}): ${out}`)); });
  });
  try {
    assert.notEqual(new URL(previewUrl.url).port, String(busyPort), "Picked a different free port");
    const homeRes = await fetch(previewUrl.url);
    assert.equal(homeRes.status, 200);
    const html = await homeRes.text();
    assert.ok(html.length > 1000, "Sandbox HTML served");
    const apiRes = await fetch(new URL("/api/takes", previewUrl.url));
    assert.equal(apiRes.status, 200);
    console.log(`Preview auto-port fallback OK: ${previewUrl.url} (busy was ${busyPort})`);
  } finally {
    await previewUrl.stop();
  }

  console.log("\nALL E2E INSTALLER TESTS PASSED");
} catch (err) {
  console.error("E2E FAILED:", err);
  exitCode = 1;
} finally {
  if (origUserPath !== null) {
    try {
      const esc = origUserPath.replace(/'/g, "''");
      await run("powershell", ["-NoProfile", "-Command", `New-ItemProperty -Path '${envKey}' -Name Path -PropertyType ExpandString -Value '${esc}' -Force | Out-Null`]);
    } catch {}
  }
  if (server.closeAllConnections) server.closeAllConnections();
  await new Promise((r) => server.close(r));
  try { fs.rmSync(tmpRoot, { recursive: true, force: true }); } catch {}
  process.exitCode = exitCode;
}