import { Hono } from "hono";
import { createReadStream } from "node:fs";
import { Readable } from "node:stream";
import { downloadBlob, uploadBlob } from "../../mailbox/blobs.js";
import * as mailbox from "../../mailbox/store.js";
import { MailboxError } from "../../mailbox/types.js";

const STATUS: Record<MailboxError["code"], 400 | 401 | 404 | 409 | 413 | 422> = {
  unauthorized: 401, not_found: 404, invalid: 400, conflict: 409, too_large: 413,
  INVALID_APP_RECIPIENT: 400, RECIPIENT_NOT_LIVE: 409, KIND_NOT_HANDLED: 422,
};
const STRUCTURED = new Set<MailboxError["code"]>(["INVALID_APP_RECIPIENT", "RECIPIENT_NOT_LIVE", "KIND_NOT_HANDLED"]);

function bearerToken(c: { req: { header: (name: string) => string | undefined } }): string {
  const [scheme, token] = (c.req.header("authorization") ?? "").split(" ");
  return scheme?.toLowerCase() === "bearer" && token ? token : "";
}

export const mailboxRoute = new Hono();

mailboxRoute.onError((err, c) => {
  if (err instanceof MailboxError) {
    return c.json(STRUCTURED.has(err.code) ? { code: err.code, message: err.message, ...err.details } : { error: err.message }, STATUS[err.code]);
  }
  throw err;
});

mailboxRoute.post("/mailbox/agents", async (c) => c.json(mailbox.registerApp(await c.req.json().catch(() => undefined))));
mailboxRoute.post("/mailbox/agents/offline", (c) => c.json(mailbox.goOffline(bearerToken(c))));

mailboxRoute.get("/mailbox/apps", (c) => {
  const status = c.req.query("status");
  if (status !== undefined && status !== "live") throw new MailboxError("invalid", "status filter must be live");
  return c.json({ apps: mailbox.listApps(bearerToken(c), { kind: c.req.query("kind"), liveOnly: status === "live" }) });
});

mailboxRoute.post("/mailbox/messages", async (c) => c.json(await mailbox.send(bearerToken(c), await c.req.json().catch(() => undefined))));

mailboxRoute.get("/mailbox/messages", async (c) => {
  const number = (name: string) => (c.req.query(name) ? Number(c.req.query(name)) : undefined);
  return c.json(await mailbox.poll({
    token: bearerToken(c), max: number("max"), waitMs: number("wait_ms"),
    baseUrl: new URL(c.req.url).origin, signal: c.req.raw.signal,
  }));
});

mailboxRoute.post("/mailbox/ack", async (c) => {
  const body = await c.req.json<{ message_ids?: unknown }>().catch(() => ({ message_ids: undefined }));
  return c.json(mailbox.ack(bearerToken(c), body.message_ids));
});
mailboxRoute.post("/mailbox/nack", async (c) => c.json(mailbox.nack(bearerToken(c), await c.req.json().catch(() => undefined))));

mailboxRoute.post("/mailbox/blobs", async (c) => {
  const app = mailbox.authenticate(bearerToken(c));
  const stream = c.req.raw.body;
  const source = stream ? Readable.fromWeb(stream as import("node:stream/web").ReadableStream<Uint8Array>) : (async function* () {})();
  const mime = (c.req.header("Content-Type") ?? "application/octet-stream").split(";", 1)[0].trim();
  return c.json(await uploadBlob(app.name, source, mime, c.req.header("X-Content-Sha256")));
});

// Supports conditional and single-range requests so receivers can resume.
mailboxRoute.get("/mailbox/blobs/:sha256", (c) => {
  const app = mailbox.authenticate(bearerToken(c));
  const blob = downloadBlob(app.name, c.req.param("sha256"));
  const etag = `"${blob.sha256}"`;
  c.header("ETag", etag); c.header("Cache-Control", "private, immutable"); c.header("Accept-Ranges", "bytes");
  if (c.req.header("If-None-Match") === etag) return c.body(null, 304);
  let start = 0, end = blob.size - 1, partial = false;
  const range = c.req.header("Range"), ifRange = c.req.header("If-Range");
  if (range && (!ifRange || ifRange === etag)) {
    const match = /^bytes=(\d*)-(\d*)$/.exec(range);
    if (!match || (!match[1] && !match[2]) || blob.size === 0) { c.header("Content-Range", `bytes */${blob.size}`); return c.body(null, 416); }
    if (!match[1]) { start = Math.max(0, blob.size - Number(match[2])); if (Number(match[2]) < 1) start = blob.size; }
    else { start = Number(match[1]); if (match[2]) end = Math.min(end, Number(match[2])); }
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start > end || start >= blob.size) {
      c.header("Content-Range", `bytes */${blob.size}`); return c.body(null, 416);
    }
    partial = true; c.header("Content-Range", `bytes ${start}-${end}/${blob.size}`);
  }
  c.header("Content-Type", blob.mime); c.header("Content-Length", String(Math.max(0, end - start + 1)));
  if (!blob.size) return c.body(null, 200);
  return c.body(Readable.toWeb(createReadStream(blob.localPath, { start, end })) as ReadableStream<Uint8Array>, partial ? 206 : 200);
});
