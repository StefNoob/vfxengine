#!/usr/bin/env node
"use strict";
const fs = require("node:fs");

const pkg = JSON.parse(fs.readFileSync("package.json", "utf8"));
const cargo = fs.readFileSync("Cargo.toml", "utf8");
const m = cargo.match(/^version\s*=\s*"([^"]+)"/m);
if (!m) {
  console.error("Could not find version in Cargo.toml");
  process.exit(1);
}
const cargoVersion = m[1];
const tagArg = (process.argv[2] || "").trim();

if (pkg.version !== cargoVersion) {
  console.error(`Version mismatch: package.json=${pkg.version} vs Cargo.toml=${cargoVersion}`);
  process.exit(1);
}
if (tagArg && tagArg !== "dev") {
  const tagVer = tagArg.replace(/^v/, "");
  if (tagVer !== cargoVersion) {
    console.error(`Tag ${tagArg} (${tagVer}) does not match Cargo.toml/package.json version ${cargoVersion}`);
    process.exit(1);
  }
}
console.log(`[verify-version] OK: version=${cargoVersion}${tagArg ? " tag=" + tagArg : ""}`);
