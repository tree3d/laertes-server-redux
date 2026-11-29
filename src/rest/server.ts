import { createServer as createHttpsServer } from "node:https";
import { serve } from "@hono/node-server";
import { config } from "../config.js";
import { sweepMailbox } from "../mailbox/store.js";
import { logger } from "../logger.js";
import { createApp } from "./app.js";
import { loadTls } from "./tls.js";

const app = createApp();

serve({ fetch: app.fetch, port: config.port, hostname: config.host }, (info) => {
  logger.info(`REST server listening on http://${config.host}:${info.port}`);
});

// HTTPS serves the same app next to HTTP. Any problem with it is logged and
// leaves the HTTP listener running.
if (config.https.port !== 0) {
  const { port, host, certPath, keyPath } = config.https;
  const loaded = loadTls(certPath, keyPath);
  if ("reason" in loaded) {
    logger.info(`HTTPS disabled: ${loaded.reason}`);
  } else {
    const secure = serve(
      { fetch: app.fetch, port, hostname: host, createServer: createHttpsServer, serverOptions: loaded.tls },
      (info) => logger.info(`REST server listening on https://${host}:${info.port}`),
    );
    secure.on("error", (err) => logger.error("HTTPS listener failed", { error: String(err) }));
  }
}

// Expire old mail and delete unreferenced blobs at startup and hourly.
sweepMailbox();
setInterval(sweepMailbox, 60 * 60 * 1000).unref();
