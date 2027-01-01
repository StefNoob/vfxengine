const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {
  resolveTarget,
  archiveName,
  expectedSha256,
  findFileRecursive,
} = require("./npm-install.cjs");

test("resolveTarget covers all supported desktop targets", () => {
  assert.equal(resolveTarget("win32", "x64").triple, "x86_64-pc-windows-msvc");
  assert.equal(resolveTarget("win32", "arm64").triple, "aarch64-pc-windows-msvc");
  assert.equal(resolveTarget("darwin", "arm64").triple, "aarch64-apple-darwin");
  assert.equal(resolveTarget("darwin", "x64").triple, "x86_64-apple-darwin");
  assert.equal(resolveTarget("linux", "x64").triple, "x86_64-unknown-linux-gnu");
  assert.throws(() => resolveTarget("freebsd", "x64"), /No prebuilt vfxengine binary/);
});

test("archiveName formats release assets consistently", () => {
  assert.equal(archiveName(resolveTarget("win32", "x64")), "vfxengine-x86_64-pc-windows-msvc.zip");
  assert.equal(archiveName(resolveTarget("linux", "x64")), "vfxengine-x86_64-unknown-linux-gnu.tar.gz");
});

test("expectedSha256 parses standard sha256sum lines", () => {
  const hex = "a".repeat(64);
  const sums = `0000000000000000000000000000000000000000000000000000000000000000  other.zip\n${hex} *vfxengine-x86_64-pc-windows-msvc.zip\n${"b".repeat(64)}  vfxengine-aarch64-apple-darwin.tar.gz\n`;
  assert.equal(expectedSha256(sums, "vfxengine-x86_64-pc-windows-msvc.zip"), hex);
  assert.equal(expectedSha256(sums, "missing.zip"), null);
});

test("findFileRecursive locates binary in nested folder", () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "vfx-npm-test-"));
  try {
    fs.mkdirSync(path.join(tmp, "inner"));
    const name = process.platform === "win32" ? "vfxengine.exe" : "vfxengine";
    const p = path.join(tmp, "inner", name);
    fs.writeFileSync(p, "dummy");
    assert.equal(findFileRecursive(tmp, name), p);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});