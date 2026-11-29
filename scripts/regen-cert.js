// Regenerate the .certs/ HTTPS pair for localhost plus this machine's CURRENT
// LAN addresses (the cert is address-bound, so run this again after a DHCP
// change). The mkcert CA is untouched, so devices that already trust it keep
// trusting the new cert.
// Usage: npm run cert:regen   (restart the server afterwards)
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync } from "node:fs";
import { hostname, networkInterfaces } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const CERTS_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../.certs");

// External IPv4 addresses on real (non-virtual) adapters
const lanIps = Object.entries(networkInterfaces())
  .filter(([name]) => !/loopback|vethernet|vmware|virtualbox|hyper-v|wsl|docker/i.test(name))
  .flatMap(([, addrs]) => addrs ?? [])
  .filter((a) => a.family === "IPv4" && !a.internal && !a.address.startsWith("169.254."))
  .map((a) => a.address);

// mkcert from PATH, else the winget package dir
function findMkcert() {
  try {
    execFileSync("mkcert", ["-version"], { stdio: "pipe" });
    return "mkcert";
  } catch {
    // not on PATH (shells opened before the winget install don't see the alias)
  }
  const packages = path.join(process.env.LOCALAPPDATA ?? "", "Microsoft", "WinGet", "Packages");
  if (existsSync(packages)) {
    for (const dir of readdirSync(packages)) {
      const exe = path.join(packages, dir, "mkcert.exe");
      if (/mkcert/i.test(dir) && existsSync(exe)) return exe;
    }
  }
  throw new Error("mkcert not found. Install it (winget install FiloSottile.mkcert), then run: mkcert -install");
}

const names = [...new Set(["localhost", "127.0.0.1", "::1", hostname().toLowerCase(), ...lanIps])];
mkdirSync(CERTS_DIR, { recursive: true });
execFileSync(findMkcert(), ["-key-file", "key.pem", "-cert-file", "cert.pem", ...names], {
  cwd: CERTS_DIR,
  stdio: "inherit",
});
console.log(`\nCert written to .certs/ for: ${names.join(", ")}\nRestart the server to pick it up.`);
