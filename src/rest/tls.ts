import { readFileSync } from "node:fs";
import { createSecureContext } from "node:tls";

export type TlsMaterial = { cert: Buffer; key: Buffer };

/**
 * Reads the PEM pair for the HTTPS listener. Never throws: a missing or broken
 * pair only costs HTTPS (`reason` says why), the HTTP listener keeps running.
 */
export function loadTls(certPath: string, keyPath: string): { tls: TlsMaterial } | { reason: string } {
  try {
    const tls = { cert: readFileSync(certPath), key: readFileSync(keyPath) };
    createSecureContext(tls); // rejects malformed PEM and a key that doesn't match
    return { tls };
  } catch (err) {
    const missing = (err as NodeJS.ErrnoException).code === "ENOENT";
    return {
      reason: missing
        ? `no certificate at ${certPath} / ${keyPath} (run: npm run cert:regen)`
        : `invalid certificate or key: ${(err as Error).message}`,
    };
  }
}
