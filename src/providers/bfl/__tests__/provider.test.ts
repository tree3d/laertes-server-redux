import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import { config } from "../../../config.js";
import { generateImageRequestSchema } from "../../../schemas/generate-image.js";
import { createBflClient, encodeBflMedia, runIndependentBflJobs, validatePollingUrl } from "../client.js";
import { bflProvider, buildBflImagePayload } from "../provider.js";
import { bflImageRequestSchema } from "../schema.js";
import type { GenerationProgressEvent } from "../../progress.js";

const logger = { info() {}, warn() {}, error() {} };
const reference = "data:image/png;base64,aGVsbG8=";
const signedImage = "https://cdn.example/image.png?signature=exact%2Bbytes&expires=123";
const polling = "https://api.us1.bfl.ai/v1/get_result?id=job";
const originalFetch = globalThis.fetch;
const originalKey = config.bflApiKey;
beforeEach(() => { config.bflApiKey = "test-key"; });
afterEach(() => { globalThis.fetch = originalFetch; config.bflApiKey = originalKey; });

function image(extra: Record<string, unknown> = {}) { return bflImageRequestSchema.parse({ provider: "bfl", prompt: "A red teapot", ...extra }); }
function response(value: unknown, status = 200) { return new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } }); }
function submit(id = "job", cost: number | null = 4.1) { return { id, polling_url: `${polling.split("?")[0]}?id=${id}`, cost }; }
function ready(extra: Record<string, unknown> = {}) { return { id: "job", status: "Ready", result: { sample: signedImage }, ...extra }; }

test("image defaults and up to ten BFL references", () => {
  const parsed = generateImageRequestSchema.parse({ provider: "bfl", prompt: "A layout", referenceImages: Array(10).fill(reference) });
  assert.equal(parsed.model, "flux-3-image");
  assert.equal(image().resolution, "1k");
  assert.equal(image().aspectRatio, "auto");
  assert.equal(image().grounding, true);
  assert.equal(generateImageRequestSchema.safeParse({ provider: "bfl", prompt: "A layout", referenceImages: Array(11).fill(reference) }).success, false);
});

for (const field of ["seed", "mask", "size", "quality", "width", "height", "mode", "input_image", "outputFormat", "strength", "checkpoint", "loras", "layout"]) {
  test(`Flux3 image rejects unsupported ${field} before any paid submission`, () => {
    assert.equal(generateImageRequestSchema.safeParse({ provider: "bfl", prompt: "Edit", [field]: field === "loras" ? [] : "unsupported" }).success, false);
  });
}

test("image payload preserves layout prompt, reference order, and explicit false controls and fixed safety", async () => {
  const prompt = 'White wall.\nid | bbox | desc\n1 | [100,200,900,800] | "OPEN" in blue';
  const payload = await buildBflImagePayload(image({ prompt, referenceImages: [reference, "https://example.com/reference.jpg"], grounding: false, safetyTolerance: 4, resolution: "1.5k" }));
  assert.deepEqual(payload, { prompt, aspect_ratio: "auto", resolution: "1.5k", grounding: false, safety_tolerance: 4, version: "latest", images: ["aGVsbG8=", "https://example.com/reference.jpg"] });
  assert.equal("images" in await buildBflImagePayload(image()), false);
  assert.equal("n" in payload, false);
});

test("media conversion handles explicit data URIs and passes hosted URLs through without fetching", async () => {
  globalThis.fetch = async () => { throw new Error("Media URLs must not be fetched by the gateway"); };
  assert.equal(await encodeBflMedia(reference, "image"), "aGVsbG8=");
  assert.equal(await encodeBflMedia(signedImage, "image"), signedImage);
  await assert.rejects(encodeBflMedia("data:image/png;base64,", "image"), /Invalid/);
  await assert.rejects(encodeBflMedia("data:video/mp4;base64,aGVsbG8=", "image"), /Invalid/);
  await assert.rejects(encodeBflMedia("data:image/png;base64,%%%", "image"), /Invalid/);
});

test("async client follows the regional polling URL, all pending stages, and passes signed outputs through", async () => {
  const requests: { url: string; init?: RequestInit }[] = [];
  const replies = [submit(), { id: "job", status: "Pending" }, { id: "job", status: "Reasoning" }, { id: "job", status: "Generating" }, ready({ cost: 4.8 })];
  const fetchMock: typeof fetch = async (url, init) => { requests.push({ url: String(url), init }); return response(replies.shift()); };
  const result = await createBflClient({ apiKey: "mock-key", fetch: fetchMock, pollIntervalMs: 1 }).generate("flux-3-image", { prompt: "Teapot" }, logger);
  assert.equal(result.url, signedImage);
  assert.deepEqual(requests.map((r) => r.url), ["https://api.bfl.ai/v1/flux-3-image", polling, polling, polling, polling]);
  assert.equal(JSON.parse(String(requests[0].init?.body)).safety_tolerance, 4);
  for (const { init } of requests) {
    assert.equal(new Headers(init?.headers).get("x-key"), "mock-key");
    assert.equal(init?.redirect, "error");
  }
});

test("polling retries network/429/5xx failures without creating another paid job", async () => {
  let posts = 0, polls = 0;
  const fetchMock: typeof fetch = async (_url, init) => {
    if (init?.method === "POST") { posts++; return response(submit()); }
    polls++;
    if (polls === 1) throw new TypeError("network temporarily unavailable");
    if (polls === 2) return response({}, 429);
    if (polls === 3) return response({}, 503);
    return response(ready());
  };
  const result = await createBflClient({ fetch: fetchMock, pollIntervalMs: 1 }).generate("flux-3-image", {}, logger);
  assert.equal(result.url, signedImage);
  assert.equal(posts, 1);
  assert.equal(polls, 4);
});

for (const status of ["Error", "Request Moderated", "Content Moderated", "No Card Generated", "Task not found", "Unexpected"]) {
  test(`async client terminates on ${status}`, async () => {
    let requests = 0;
    const fetchMock: typeof fetch = async () => response(++requests === 1 ? submit() : { id: "job", status });
    await assert.rejects(createBflClient({ fetch: fetchMock, pollIntervalMs: 1 }).generate("flux-3-image", {}, logger), /failed:/);
    assert.equal(requests, 2);
  });
}

test("missing key fails before reading files or making requests", async () => {
  config.bflApiKey = "";
  globalThis.fetch = async () => { throw new Error("Must not fetch"); };
  await assert.rejects(bflProvider.generate(image({ referenceImages: ["nonexistent.png"] }), { logger }), /BFL_API_KEY is not set/);
});

test("a failed POST is never automatically retried", async () => {
  let calls = 0;
  const fetchMock: typeof fetch = async () => { calls++; throw new TypeError("lost submission response"); };
  await assert.rejects(createBflClient({ fetch: fetchMock }).generate("flux-3-image", {}, logger), /lost submission/);
  assert.equal(calls, 1);
});

test("polling fails immediately on authentication failure and malformed JSON", async () => {
  for (const bad of [response({}, 401), new Response("not json"), response({ id: "different", status: "Ready", result: { sample: signedImage } }), response(ready({ result: {} }))]) {
    let calls = 0;
    const fetchMock: typeof fetch = async () => ++calls === 1 ? response(submit()) : bad;
    await assert.rejects(createBflClient({ fetch: fetchMock, pollIntervalMs: 1 }).generate("flux-3-image", {}, logger));
    assert.equal(calls, 2);
  }
});

test("API keys are restricted to secure BFL API hosts; untrusted polling URLs never get a request", async () => {
  assert.equal(validatePollingUrl(polling), polling);
  assert.equal(validatePollingUrl("https://api.bfl.ai/v1/get_result?id=job"), "https://api.bfl.ai/v1/get_result?id=job");
  for (const url of ["http://api.bfl.ai/v1/get_result", "https://api.bfl.ai.attacker.test/poll", "https://cdn.bfl.ai/output", "https://attacker.test/poll", "https://user:password@api.bfl.ai/poll", "https://api.bfl.ai:123/poll"]) {
    assert.throws(() => validatePollingUrl(url));
    let calls = 0;
    const fetchMock: typeof fetch = async () => { calls++; return response({ ...submit(), polling_url: url }); };
    await assert.rejects(createBflClient({ fetch: fetchMock }).generate("flux-3-image", {}, logger));
    assert.equal(calls, 1);
  }
});

test("timeout and cancellation stop waiting without clearing queues or submitting further jobs", async () => {
  let calls = 0;
  const fetchMock: typeof fetch = async () => response(++calls === 1 ? submit() : { id: "job", status: "Pending" });
  await assert.rejects(createBflClient({ fetch: fetchMock, timeoutMs: 20, pollIntervalMs: 2 }).generate("flux-3-image", {}, logger), /timed out/);
  const controller = new AbortController();
  controller.abort(new Error("caller cancelled"));
  calls = 0;
  await assert.rejects(createBflClient({ fetch: fetchMock }).generate("flux-3-image", {}, logger, controller.signal), /caller cancelled/);
  assert.equal(calls, 0);
  await assert.rejects(runIndependentBflJobs(3, async () => { calls++; return "image"; }, logger, controller.signal));
  assert.equal(calls, 0);
});

test("n submits separate jobs and preserves successes when another option fails", async () => {
  let count = 0;
  const results = await runIndependentBflJobs(3, async () => { count++; if (count === 2) throw new Error("moderated"); return `image-${count}`; }, logger);
  assert.deepEqual(results, ["image-1", "image-3"]);
  assert.equal(count, 3);
  await assert.rejects(runIndependentBflJobs(2, async () => { throw new Error("failed"); }, logger), /All 2 BFL/);
});

test("the provider queues independent jobs without batch parameters or CDN downloads", async () => {
  const posts: Record<string, any>[] = [];
  let current = "", urlIndex = 0;
  globalThis.fetch = async (url, init) => {
    const path = new URL(String(url));
    if (init?.method === "POST") {
      posts.push(JSON.parse(String(init.body)));
      current = `option-${posts.length}`;
      return response(submit(current));
    }
    assert.equal(path.hostname, "api.us1.bfl.ai");
    assert.equal(path.searchParams.get("id"), current);
    return response({ id: current, status: "Ready", cost: 4.1, result: { sample: `https://cdn.example/${++urlIndex}.png` } });
  };
  // Production polling interval gives this test realistic sequential timing.
  const progress: GenerationProgressEvent[] = [];
  const onProgress = (event: GenerationProgressEvent) => { progress.push(event); };
  const images = await bflProvider.generate(image({ n: 2 }), { logger, onProgress });
  assert.equal(images.length, 2);
  assert.deepEqual(images.map((image) => image.url), ["https://cdn.example/1.png", "https://cdn.example/2.png"]);
  assert.equal(posts.length, 2);
  assert.deepEqual(progress.map(({ index, total, stage }) => ({ index, total, stage })), [
    { index: 0, total: 2, stage: "Submitted" }, { index: 0, total: 2, stage: "Ready" },
    { index: 1, total: 2, stage: "Submitted" }, { index: 1, total: 2, stage: "Ready" },
  ]);
  for (const body of posts) {
    assert.equal("n" in body, false);
    assert.equal("num_images" in body, false);
    assert.equal("provider" in body, false);
    assert.equal("model" in body, false);
    assert.equal(body.safety_tolerance, 4);
  }
});
