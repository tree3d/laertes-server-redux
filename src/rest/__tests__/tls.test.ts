import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { loadTls } from "../tls.js";

// The working-pair path needs a real private key, which is never committed;
// it is verified live against the mkcert pair (see AGENTS.md).
test("a missing or broken pair reports a reason instead of throwing", () => {
  const dir = mkdtempSync(path.join(tmpdir(), "tls-"));
  try {
    const cert = path.join(dir, "cert.pem");
    const key = path.join(dir, "key.pem");
    const missing = loadTls(cert, key);
    assert.ok("reason" in missing && missing.reason.includes("cert:regen"));
    writeFileSync(cert, "not a certificate");
    writeFileSync(key, "not a key");
    const broken = loadTls(cert, key);
    assert.ok("reason" in broken && broken.reason.startsWith("invalid certificate or key"));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
