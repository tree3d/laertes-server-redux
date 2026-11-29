import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { after, test } from "node:test";

// Isolated state: config reads these once, at import.
const root = await mkdtemp(path.join(os.tmpdir(), "gateway-redux-mailbox-"));
process.env.MAILBOX_DB_PATH = path.join(root, "mailbox.sqlite");
process.env.MAILBOX_BLOB_DIR = path.join(root, "blobs");
const { createApp } = await import("../../rest/app.js");
const { closeDb } = await import("../db.js");
const { sweepMailbox } = await import("../store.js");

const app = createApp();
after(async () => { closeDb(); await rm(root, { recursive: true, force: true }); });

async function call(method: string, route: string, token?: string, body?: unknown, headers: Record<string, string> = {}) {
  const init: RequestInit = { method, headers: { ...(token ? { authorization: `Bearer ${token}` } : {}), ...headers } };
  if (body instanceof Uint8Array) init.body = body;
  else if (body !== undefined) { init.body = JSON.stringify(body); (init.headers as Record<string, string>)["content-type"] = "application/json"; }
  const response = await app.request(route, init);
  const type = response.headers.get("content-type") ?? "";
  return { status: response.status, body: type.includes("json") ? await response.json() as any : await response.arrayBuffer() };
}
const register = async (name: string, handles: string[] = ["media.ready"]) =>
  (await call("POST", "/mailbox/agents", undefined, { name, role: "app", delivery_mode: "lease", handles, description: `${name} app` })).body.token as string;

test("only app registrations are accepted, and re-registering rotates the token", async () => {
  assert.equal((await call("POST", "/mailbox/agents", undefined, { name: "coder-abc" })).status, 400);
  assert.equal((await call("POST", "/mailbox/agents", undefined, { name: "x", role: "app", delivery_mode: "v5" })).status, 400);
  const first = await register("rotating");
  const second = await register("rotating");
  assert.notEqual(first, second);
  assert.equal((await call("GET", "/mailbox/apps", first)).status, 401);
  assert.equal((await call("GET", "/mailbox/apps", second)).status, 200);
});

test("ai-sketch flow: directory, blob upload, send, leased poll, download, ack", async () => {
  const sketch = await register("ai-sketch");
  const peer = await register("peer");
  const apps = (await call("GET", "/mailbox/apps?kind=media.ready&status=live", sketch)).body.apps;
  for (const name of ["ai-sketch", "peer"]) assert.ok(apps.some((a: any) => a.name === name), name);
  assert.equal(apps.find((a: any) => a.name === "peer").description, "peer app");

  const bytes = new Uint8Array(Buffer.from("fake png bytes"));
  const sha256 = createHash("sha256").update(bytes).digest("hex");
  const upload = await call("POST", "/mailbox/blobs", sketch, bytes, { "content-type": "image/png" });
  assert.deepEqual(upload.body, { sha256, size: bytes.length, mime: "image/png", existed: false });

  const sent = await call("POST", "/mailbox/messages", sketch, {
    to: "peer", kind: "media.ready", body: "Canvas from AI Sketch: test", payload: { title: "test" },
    attachments: [{ sha256, mime: "image/png", name: "test.png" }],
  });
  assert.equal(sent.status, 200);
  assert.equal(sent.body.recipient.name, "peer");
  assert.equal(sent.body.recipient.status, "live");

  // Heartbeat polls never claim mail.
  assert.deepEqual((await call("GET", "/mailbox/messages?wait_ms=0&max=0", peer)).body.messages, []);
  const polled = (await call("GET", "/mailbox/messages?wait_ms=0&max=1", peer)).body.messages;
  assert.equal(polled.length, 1);
  const [message] = polled;
  assert.equal(message.recipient, "peer");
  assert.equal(message.from, "ai-sketch");
  assert.equal(message.kind, "media.ready");
  assert.equal(message.attempt, 1);
  assert.deepEqual(message.payload, { title: "test" });
  assert.equal(message.attachments[0].sha256, sha256);
  assert.ok(message.attachments[0].url.endsWith(`/mailbox/blobs/${sha256}`));

  // Leased: not delivered twice while the lease holds.
  assert.deepEqual((await call("GET", "/mailbox/messages?max=1", peer)).body.messages, []);
  const download = await call("GET", `/mailbox/blobs/${sha256}`, peer);
  assert.equal(download.status, 200);
  assert.deepEqual(new Uint8Array(download.body as ArrayBuffer), bytes);
  const range = await app.request(`/mailbox/blobs/${sha256}`, { headers: { authorization: `Bearer ${peer}`, range: "bytes=5-" } });
  assert.equal(range.status, 206);
  assert.equal(Buffer.from(await range.arrayBuffer()).toString(), "png bytes");
  // A third app can neither see the blob nor learn that it exists.
  const stranger = await register("stranger");
  assert.equal((await call("GET", `/mailbox/blobs/${sha256}`, stranger)).status, 404);

  assert.deepEqual((await call("POST", "/mailbox/ack", peer, { message_ids: [message.id] })).body, { acked: 1 });
  assert.deepEqual((await call("POST", "/mailbox/ack", peer, { message_ids: [message.id] })).body, { acked: 0 });
});

test("app addressing errors use the structured codes the receiver maps to exceptions", async () => {
  const sender = await register("sender");
  const textOnly = await register("text-only", ["text.note"]);
  const unknown = await call("POST", "/mailbox/messages", sender, { to: "nobody", body: "hi" });
  assert.equal(unknown.status, 400);
  assert.equal(unknown.body.code, "INVALID_APP_RECIPIENT");
  const unhandled = await call("POST", "/mailbox/messages", sender, { to: "text-only", kind: "media.ready", body: "hi" });
  assert.equal(unhandled.status, 422);
  assert.equal(unhandled.body.code, "KIND_NOT_HANDLED");
  assert.deepEqual(unhandled.body.handles, ["text.note"]);
  assert.equal((await call("POST", "/mailbox/agents/offline", textOnly)).status, 200);
  const offline = await call("POST", "/mailbox/messages", sender, { to: "text-only", kind: "text.note", body: "hi" });
  assert.equal(offline.status, 409);
  assert.equal(offline.body.code, "RECIPIENT_NOT_LIVE");
  assert.equal(offline.body.recipient.status, "offline");
  // Queueing for an offline app is an explicit opt-out.
  assert.equal((await call("POST", "/mailbox/messages", sender, { to: "text-only", kind: "text.note", body: "hi", require_live: false })).status, 200);
  const missingBlob = await call("POST", "/mailbox/messages", sender, { to: "sender", body: "x", attachments: [{ sha256: "a".repeat(64), mime: "image/png" }] });
  assert.equal(missingBlob.status, 400);
});

test("nack retry backs off, nack without retry dead-letters, and the sweep keeps live mail", async () => {
  const from = await register("nack-from");
  const to = await register("nack-to");
  await call("POST", "/mailbox/messages", from, { to: "nack-to", kind: "media.ready", body: "first" });
  const [first] = (await call("GET", "/mailbox/messages?max=1", to)).body.messages;
  assert.deepEqual((await call("POST", "/mailbox/nack", to, { message_ids: [first.id], reason: "handler_error", retry: true })).body, { nacked: 1 });
  // Released, but held back by the retry backoff.
  assert.deepEqual((await call("GET", "/mailbox/messages?max=1", to)).body.messages, []);
  assert.equal((await call("POST", "/mailbox/nack", to, { message_ids: [first.id], reason: "handler_error", retry: true })).status, 409);

  await call("POST", "/mailbox/messages", from, { to: "nack-to", kind: "media.ready", body: "second" });
  const polled = (await call("GET", "/mailbox/messages?max=1", to)).body.messages;
  assert.equal(polled[0].body, "second");
  await call("POST", "/mailbox/nack", to, { message_ids: [polled[0].id], reason: "invalid_message", retry: false });
  sweepMailbox();
  assert.equal((await call("GET", "/mailbox/messages?max=10", to)).body.remaining, 1); // only the backed-off first message
});

test("inline attachments are stored as blobs", async () => {
  const from = await register("inline-from");
  const to = await register("inline-to");
  const inline = Buffer.from("tiny").toString("base64");
  assert.equal((await call("POST", "/mailbox/messages", from, { to: "inline-to", body: "x", attachments: [{ inline_base64: inline, mime: "image/png" }] })).status, 200);
  const [message] = (await call("GET", "/mailbox/messages?max=1", to)).body.messages;
  assert.equal(message.attachments[0].size, 4);
  assert.equal(Buffer.from((await call("GET", `/mailbox/blobs/${message.attachments[0].sha256}`, to)).body as ArrayBuffer).toString(), "tiny");
});
