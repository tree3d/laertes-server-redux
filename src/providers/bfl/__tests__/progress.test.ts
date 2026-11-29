import assert from "node:assert/strict";
import { after, afterEach, test } from "node:test";
import { setTimeout as delay } from "node:timers/promises";
import { Hono } from "hono";
import { config } from "../../../config.js";
import { generateImageStreamRoute } from "../../../rest/routes/generate-image-stream.js";
import { createApp } from "../../../rest/app.js";
import { streamGeneration } from "../../../rest/generation-stream.js";
import { createBflClient, runIndependentBflJobs } from "../client.js";
import type { GenerationProgressEvent } from "../../progress.js";

const originalKey = config.bflApiKey, originalFetch = globalThis.fetch;
config.bflApiKey = "mock-key";
const logger = { info() {}, warn() {}, error() {} };
const submitted = { id: "job", polling_url: "https://api.bfl.ai/v1/get_result?id=job" };
const ready = { id: "job", status: "Ready", result: { sample: "https://cdn.example/final.png" } };
afterEach(() => { globalThis.fetch = originalFetch; });
after(() => { config.bflApiKey = originalKey; });

function mockReplies(replies: unknown[]): typeof fetch {
  return async () => { assert.ok(replies.length, "Unexpected extra request"); return Response.json(replies.shift()); };
}
function events(text: string) {
  return text.trim().split(/\n\n/).map(block => {
    const event = /^event: (.*)$/m.exec(block)![1];
    const data = block.split("\n").filter(l => l.startsWith("data: ")).map(l => l.slice(6)).join("\n");
    return { event, data: event === "error" ? data : JSON.parse(data) };
  });
}
function request(body: unknown) { return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }; }

test("BFL reports stages and raw numeric changes, suppressing repeated polls and arbitrary preview contents", async () => {
  const reports: GenerationProgressEvent[] = [];
  const fetch = mockReplies([submitted,
    { id: "job", status: "Pending", progress: null }, { id: "job", status: "Pending", progress: null },
    { id: "job", status: "Reasoning", progress: "50%" },
    { id: "job", status: "Generating", progress: 0.25, preview: { secret: "not relayed" } },
    { id: "job", status: "Generating", progress: 0.25 },
    { id: "job", status: "Generating", progress: 0.5 }, ready]);
  const result = await createBflClient({ apiKey: "mock", fetch, pollIntervalMs: 1 }).generate("flux-3-image", {}, logger, undefined,
    { index: 2, total: 4, onProgress: e => { reports.push(e); } });
  assert.deepEqual(reports.map(e => [e.stage, e.progress]), [["Submitted", null], ["Pending", null], ["Reasoning", null], ["Generating", 0.25], ["Generating", 0.5], ["Ready", null]]);
  for (const report of reports) {
    assert.equal(report.jobId, "job"); assert.equal(report.index, 2); assert.equal(report.total, 4);
    assert.ok(report.elapsedMs >= 0); assert.equal("preview" in report, false);
  }
  assert.equal(result.url, ready.result.sample);
});

test("unchanged stages report elapsed time again after ten seconds", async t => {
  let now = 100_000;
  t.mock.method(Date, "now", () => now);
  const reports: GenerationProgressEvent[] = [];
  const replies = [submitted, { id: "job", status: "Reasoning" }, { id: "job", status: "Reasoning" }, { id: "job", status: "Reasoning" }, ready];
  const times = [100_000, 101_000, 102_000, 111_000, 112_000];
  const fetch: typeof globalThis.fetch = async () => { now = times.shift()!; return Response.json(replies.shift()); };
  await createBflClient({ apiKey: "mock", fetch, pollIntervalMs: 1 }).generate("flux-3-image", {}, logger, undefined,
    { index: 0, total: 1, onProgress: e => { reports.push(e); } });
  assert.deepEqual(reports.map(e => [e.stage, e.elapsedMs]), [["Submitted", 0], ["Reasoning", 1000], ["Reasoning", 11000], ["Ready", 12000]]);
});

test("progress consumer errors do not discard a paid result; mismatched jobs never emit a report", async () => {
  const fetch = mockReplies([submitted, ready]);
  const result = await createBflClient({ apiKey: "mock", fetch, pollIntervalMs: 1 }).generate("flux-3-image", {}, logger, undefined,
    { index: 0, total: 1, onProgress() { throw new Error("consumer failed"); } });
  assert.equal(result.url, ready.result.sample);
  const reports: GenerationProgressEvent[] = [];
  await assert.rejects(createBflClient({ apiKey: "mock", fetch: mockReplies([submitted, { ...ready, id: "other" }]), pollIntervalMs: 1 }).generate("flux-3-image", {}, logger, undefined,
    { index: 0, total: 1, onProgress: e => { reports.push(e); } }), /different task id/);
  assert.deepEqual(reports.map(e => e.stage), ["Submitted"]);
});

test("failed independent options keep their original progress indexes", async () => {
  const reports: GenerationProgressEvent[] = [];
  const result = await runIndependentBflJobs(3, async index => {
    const id = `job-${index}`;
    return createBflClient({ apiKey: "mock", pollIntervalMs: 1, fetch: mockReplies([
      { ...submitted, id }, index === 1 ? { id, status: "Content Moderated" } : { ...ready, id },
    ]) }).generate("flux-3-image", {}, logger, undefined, { index, total: 3, onProgress: e => { reports.push(e); } });
  }, logger);
  assert.equal(result.length, 2);
  assert.deepEqual(reports.map(e => [e.index, e.stage]), [[0, "Submitted"], [0, "Ready"], [1, "Submitted"], [1, "Content Moderated"], [2, "Submitted"], [2, "Ready"]]);
});

test("image SSE emits ordered progress and an unchanged final payload without partial images", async () => {
  globalThis.fetch = mockReplies([submitted, { id: "job", status: "Reasoning", progress: null }, { id: "job", status: "Generating", progress: null }, ready]);
  const response = await generateImageStreamRoute.request("/v1/images/generate/stream", request({ provider: "bfl", prompt: "Teapot", resolution: "768sq" }));
  assert.match(response.headers.get("Content-Type")!, /text\/event-stream/);
  const emitted = events(await response.text());
  assert.deepEqual(emitted.map(e => e.event), ["start", "progress", "progress", "progress", "progress", "done"]);
  assert.deepEqual(emitted.filter(e => e.event === "progress").map(e => e.data.stage), ["Submitted", "Reasoning", "Generating", "Ready"]);
  assert.deepEqual(emitted.at(-1)!.data, { images: [{ provider: "bfl", mimeType: "image/png", url: ready.result.sample }] });
});

test("terminal BFL failures emit a stage followed by one error instead of done", async () => {
  globalThis.fetch = mockReplies([submitted, { id: "job", status: "Request Moderated" }]);
  const response = await generateImageStreamRoute.request("/v1/images/generate/stream", request({ provider: "bfl", prompt: "Teapot" }));
  const emitted = events(await response.text());
  assert.deepEqual(emitted.map(e => e.event), ["start", "progress", "progress", "error"]);
  assert.equal(emitted[2].data.stage, "Request Moderated");
  assert.match(emitted[3].data, /Request Moderated/);
});

test("cancelling the SSE response stops polling and prevents the next independent job", async () => {
  let posts = 0, polls = 0;
  globalThis.fetch = async (_url, init) => {
    if (init?.method === "POST") { posts++; return Response.json(submitted); }
    polls++; return Response.json({ id: "job", status: "Generating" });
  };
  const response = await generateImageStreamRoute.request("/v1/images/generate/stream", request({ provider: "bfl", prompt: "Teapot", n: 3 }));
  const reader = response.body!.getReader();
  const decoder = new TextDecoder(); let received = "";
  while (!received.includes('"stage":"Submitted"')) {
    const part = await reader.read(); assert.equal(part.done, false); received += decoder.decode(part.value);
  }
  await reader.cancel(); await delay(40);
  assert.equal(posts, 1); assert.equal(polls, 0);
});

test("stream helper preserves partial preview ordering, including providers without stage reports", async () => {
  const app = new Hono().post("/", c => streamGeneration(c, async (_signal, emit) => {
    emit("partial", { index: 0, partialIndex: 0, mimeType: "image/png", base64: "aGVsbG8=" });
    emit("partial", { index: 0, partialIndex: 1, mimeType: "image/png", base64: "d29ybGQ=" });
    return { images: [] };
  }));
  const response = await app.request("/", { method: "POST" });
  const emitted = events(await response.text());
  assert.deepEqual(emitted.map(e => e.event), ["start", "partial", "partial", "done"]);
  assert.deepEqual(emitted.slice(1, 3).map(e => e.data.partialIndex), [0, 1]);
});

test("the streaming route rejects invalid requests before submitting any job", async () => {
  globalThis.fetch = async () => { throw new Error("Must not submit"); };
  const app = createApp();
  const image = await app.request("/v1/images/generate/stream", request({ provider: "bfl", prompt: "Edit", safetyTolerance: 2 }));
  assert.equal(image.status, 400);
});
