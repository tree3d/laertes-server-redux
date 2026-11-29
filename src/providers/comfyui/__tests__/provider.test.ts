import assert from "node:assert/strict";
import { test } from "node:test";
import { config } from "../../../config.js";
import { listProviders } from "../../index.js";
import { generateImageRequestSchema } from "../../../schemas/generate-image.js";
import { buildKrea2Workflow, comfyuiProvider } from "../provider.js";
import { comfyuiImageRequestSchema } from "../schema.js";
import { useEnvCheckpoints } from "./env-checkpoints.js";

useEnvCheckpoints();

const logger = { info() {}, warn() {}, error() {} };
const input = () => comfyuiImageRequestSchema.parse({ provider: "comfyui", prompt: "a ceramic teapot", seed: 42 });
const json = (value: unknown, status = 200) => new Response(JSON.stringify(value), {
  status, headers: { "Content-Type": "application/json" },
});
const completed = (id: string, outputs: Record<string, { images: { filename: string; subfolder: string; type: string }[] }> = { "22": { images: [{ filename: "final image.png", subfolder: "nested folder", type: "temp" }] } }) =>
  json({ [id]: { status: { completed: true, status_str: "success" }, outputs } });

async function mockFetch(handler: typeof fetch, run: () => Promise<void>) {
  const original = globalThis.fetch;
  globalThis.fetch = handler;
  try { await run(); } finally { globalThis.fetch = original; }
}

test("REST schema validates local Krea2 without accepting edit or cloud knobs", async () => {
  assert.ok(listProviders().includes("comfyui"));
  const parsed = generateImageRequestSchema.parse({
    provider: "comfyui", prompt: "teapot", n: 2, resolution: "2K", aspectRatio: "16:9", seed: 0,
  });
  assert.equal(parsed.provider, "comfyui");
  assert.deepEqual(parsed, { provider: "comfyui", prompt: "teapot", n: 2, model: "krea2", resolution: "2K", aspectRatio: "16:9", seed: 0 });
  for (const fields of [{ referenceImages: ["photo.png"] }, { size: "1024x1024" }, { quality: "high" },
    { resolution: "8K" }, { seed: -1 }, { seed: 0.5 }, { seed: 2 ** 32 }, { model: "other" }]) {
    assert.equal(generateImageRequestSchema.safeParse({ ...input(), ...fields }).success, false);
  }
});

test("three options submit independent batch-one workflows with seed wraparound and return only final bytes", async () => {
  const seeds: unknown[] = [];
  const clientIds = new Set<string>();
  const calls: string[] = [];
  const bytes = Buffer.from("unchanged-image-bytes");
  await mockFetch(async (url, init) => {
    const endpoint = new URL(String(url));
    calls.push(endpoint.pathname);
    if (endpoint.pathname === "/prompt") {
      const body = JSON.parse(String(init?.body));
      seeds.push(body.prompt["2"].inputs.seed);
      assert.equal(body.prompt["19"].inputs.seed, body.prompt["2"].inputs.seed);
      assert.equal(body.prompt["6"].inputs.batch_size, 1);
      assert.equal(body.prompt["6"].inputs.width, 688);
      clientIds.add(body.client_id);
      return json({ prompt_id: `job-${seeds.length}`, node_errors: {} });
    }
    if (endpoint.pathname.startsWith("/history/")) return completed(endpoint.pathname.split("/").at(-1)!);
    assert.equal(endpoint.pathname, "/view");
    assert.equal(endpoint.searchParams.get("filename"), "final image.png");
    assert.equal(endpoint.searchParams.get("subfolder"), "nested folder");
    assert.equal(endpoint.searchParams.get("type"), "temp");
    return new Response(bytes, { headers: { "Content-Type": "image/png" } });
  }, async () => {
    const images = await comfyuiProvider.generate({ ...input(), n: 3, seed: 2 ** 32 - 1 }, { logger });
    assert.deepEqual(seeds, [2 ** 32 - 1, 0, 1]);
    assert.equal(clientIds.size, 3);
    assert.deepEqual(calls, ["/prompt", "/history/job-1", "/view", "/prompt", "/history/job-2", "/view", "/prompt", "/history/job-3", "/view"]);
    assert.equal(images.length, 3);
    for (const image of images) assert.deepEqual(image, { provider: "comfyui", mimeType: "image/png", base64: bytes.toString("base64") });
  });
});

test("workflow keeps proven sampler settings, final output topology, and valid graph links", async () => {
  const workflow = await buildKrea2Workflow({ ...input(), resolution: "2K", aspectRatio: "16:9" }, 17);
  assert.equal(workflow["6"].inputs.width, 1360);
  assert.equal(workflow["6"].inputs.height, 768);
  assert.equal(workflow["2"].inputs.steps, 8);
  assert.equal(workflow["19"].inputs.steps, 4);
  assert.equal(workflow["19"].inputs.denoise, 0.1);
  assert.deepEqual(workflow["22"].inputs.images, ["20", 0]);
  assert.equal(workflow["34"], undefined);
  for (const node of Object.values(workflow)) {
    for (const value of Object.values(node.inputs)) {
      if (Array.isArray(value)) assert.ok(workflow[value[0]], `dangling link ${value[0]}`);
    }
  }
});

test("a transient history failure is polled again without re-submitting", async () => {
  let submissions = 0;
  let polls = 0;
  await mockFetch(async (url) => {
    const endpoint = new URL(String(url)).pathname;
    if (endpoint === "/prompt") { submissions++; return json({ prompt_id: "retry" }); }
    if (endpoint === "/history/retry") return ++polls === 1 ? json({ error: "busy" }, 503) : completed("retry");
    return new Response("image", { headers: { "Content-Type": "image/png" } });
  }, async () => {
    assert.equal((await comfyuiProvider.generate(input(), { logger })).length, 1);
    assert.equal(submissions, 1);
    assert.equal(polls, 2);
  });
});

test("execution errors win over completed=true and preserve the failing node detail", async () => {
  await mockFetch(async (url) => new URL(String(url)).pathname === "/prompt" ? json({ prompt_id: "failed" }) :
    json({ failed: { status: { completed: true, status_str: "error", messages: [["execution_error", { exception_message: "out of memory", node_id: "19" }]] } } }), async () => {
    await assert.rejects(comfyuiProvider.generate(input(), { logger }), /out of memory.*node 19/);
  });
});

test("a base preview never substitutes for a missing final image", async () => {
  await mockFetch(async (url) => new URL(String(url)).pathname === "/prompt" ? json({ prompt_id: "base-only" }) :
    completed("base-only", { "4": { images: [{ filename: "base.png", subfolder: "", type: "temp" }] } }), async () => {
    await assert.rejects(comfyuiProvider.generate(input(), { logger }), /no final Krea2 image/);
  });
});

test("rejected or dropped submissions never retry", async () => {
  for (const response of [() => json({ error: "missing model", node_errors: { "9": { errors: ["missing model"] } } }, 400),
    () => { throw new Error("connection dropped"); }]) {
    let calls = 0;
    await mockFetch(async () => { calls++; return response(); }, async () => {
      await assert.rejects(comfyuiProvider.generate(input(), { logger }));
      assert.equal(calls, 1);
    });
  }
});

test("caller cancellation removes only its own queued job and frees the GPU if it is running", async () => {
  for (const running of [false, true]) {
    const controller = new AbortController();
    const calls: string[] = [];
    const bodies: Record<string, unknown> = {};
    await mockFetch(async (url, init) => {
      const endpoint = new URL(String(url)).pathname;
      calls.push(`${init?.method ?? "GET"} ${endpoint}`);
      if (init?.body) bodies[endpoint] = JSON.parse(String(init.body));
      if (endpoint === "/prompt") return json({ prompt_id: "cancelled" });
      if (endpoint === "/queue" && !init?.method) return json({ queue_running: running ? [[1, "cancelled", {}]] : [[2, "someone-else", {}]], queue_pending: [] });
      if (endpoint === "/queue" || endpoint === "/interrupt") return json({});
      controller.abort();
      return json({});
    }, async () => {
      await assert.rejects(comfyuiProvider.generate(input(), { logger, signal: controller.signal }), { name: "AbortError" });
      assert.deepEqual(bodies["/queue"], { delete: ["cancelled"] });
      assert.equal(calls.includes("POST /interrupt"), running, "interrupt only when our own job is the running one");
      if (running) assert.deepEqual(bodies["/interrupt"], { prompt_id: "cancelled" });
    });
  }
});

test("timeout cancels its own prompt instead of leaving it on the GPU", async () => {
  const original = config.comfyuiImageTimeoutMs;
  config.comfyuiImageTimeoutMs = 20;
  const calls: string[] = [];
  try {
    await mockFetch(async (url, init) => {
      const endpoint = new URL(String(url)).pathname;
      calls.push(`${init?.method ?? "GET"} ${endpoint}`);
      if (endpoint === "/prompt") return json({ prompt_id: "slow" });
      if (endpoint === "/queue" && !init?.method) return json({ queue_running: [[1, "slow", {}]] });
      return json({});
    }, async () => {
      await assert.rejects(comfyuiProvider.generate(input(), { logger }), /timed out for prompt slow/);
      assert.ok(calls.includes("POST /queue") && calls.includes("POST /interrupt"));
    });
  } finally { config.comfyuiImageTimeoutMs = original; }
});

test("concurrent requests are queued in the gateway: the second job is not submitted until the first finished", async () => {
  const events: string[] = [];
  let count = 0;
  await mockFetch(async (url, init) => {
    const endpoint = new URL(String(url)).pathname;
    if (endpoint === "/prompt") { const id = `job-${++count}`; events.push(`submit ${id}`); return json({ prompt_id: id }); }
    if (endpoint.startsWith("/history/")) { const id = endpoint.split("/").at(-1)!; await new Promise((r) => setTimeout(r, 20)); events.push(`done ${id}`); return completed(id); }
    return new Response("image", { headers: { "Content-Type": "image/png" } });
  }, async () => {
    await Promise.all([comfyuiProvider.generate(input(), { logger }), comfyuiProvider.generate(input(), { logger })]);
    assert.deepEqual(events, ["submit job-1", "done job-1", "submit job-2", "done job-2"]);
  });
});

test("concurrent requests are queued in the gateway: the second job is not submitted until the first finished", async () => {
  const events: string[] = [];
  let count = 0;
  await mockFetch(async (url) => {
    const endpoint = new URL(String(url)).pathname;
    if (endpoint === "/prompt") { const id = `job-${++count}`; events.push(`submit ${id}`); return json({ prompt_id: id }); }
    if (endpoint.startsWith("/history/")) { const id = endpoint.split("/").at(-1)!; await new Promise((r) => setTimeout(r, 20)); events.push(`done ${id}`); return completed(id); }
    return new Response("image", { headers: { "Content-Type": "image/png" } });
  }, async () => {
    await Promise.all([comfyuiProvider.generate(input(), { logger }), comfyuiProvider.generate(input(), { logger })]);
    assert.deepEqual(events, ["submit job-1", "done job-1", "submit job-2", "done job-2"]);
  });
});
