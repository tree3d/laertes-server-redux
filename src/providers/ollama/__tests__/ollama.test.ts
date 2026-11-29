import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";

// Set before config loads; the repo .env never overrides existing variables.
process.env.OLLAMA_URL = "http://127.0.0.1:11434";
process.env.OLLAMA_CONTAINER_NAME = "ollama";

const { chatLlm, getLlmStatus, listLlmModels } = await import("../../../core/llm.js");
const { resetOllamaCaches } = await import("../provider.js");
const { getOllamaDockerStatus, setDockerRunner, startOllamaContainer, stopOllamaContainer } = await import("../docker.js");
const { LlmError } = await import("../../llm-types.js");
const { createApp } = await import("../../../rest/app.js");

const json = (value: unknown, status = 200) =>
  new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });

interface Call { path: string; body?: any }
let calls: Call[] = [];
const originalFetch = globalThis.fetch;

function mockOllama(opts: { thinking?: boolean; installed?: boolean; down?: boolean; chat?: any; models?: string[] } = {}) {
  calls = [];
  globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
    const path = new URL(String(url)).pathname;
    calls.push({ path, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    if (opts.down) throw new TypeError("fetch failed");
    if (path === "/api/tags") return json({ models: (opts.models ?? ["qwen3.8:27b"]).map((name) => ({ name, size: 17, digest: "abc", details: { parameter_size: "27.3B", quantization_level: "Q4_K_M" } })) });
    if (path === "/api/version") return json({ version: "0.40.5" });
    if (path === "/api/ps") return json({ models: [{ name: "qwen3.8:27b", size_vram: 9, expires_at: "2026-01-01T00:00:00Z" }] });
    if (path === "/api/show") {
      if (opts.installed === false) return json({ error: "not found" }, 404);
      return json({ capabilities: opts.thinking ? ["completion", "thinking"] : ["completion"] });
    }
    if (path === "/api/chat") return json(opts.chat ?? { message: { content: "hello", thinking: "hmm" }, done_reason: "stop", load_duration: 1e9, prompt_eval_count: 5, eval_count: 7 });
    if (path === "/api/pull") return new Response('{"status":"pulling manifest"}\n{"total":100,"completed":50}\n{"status":"success"}\n');
    if (path === "/api/generate") return json({ done: true });
    return json({}, 404);
  }) as typeof fetch;
}

const waitFor = async (check: () => Promise<boolean>) => {
  for (let i = 0; i < 100; i++) { if (await check()) return; await new Promise((r) => setTimeout(r, 10)); }
  throw new Error("condition not reached");
};

beforeEach(() => { resetOllamaCaches(); });
afterEach(async () => { globalThis.fetch = originalFetch; setDockerRunner(async () => ""); await stopOllamaContainer(); setDockerRunner(); });

test("sends the Ollama chat payload and returns text, thinking and timing", async () => {
  mockOllama({ thinking: true });
  const result = await chatLlm({
    model: "qwen3.8:27b", system: "be brief", user: "hi", images: ["data:image/png;base64,QUJD"], json: true, think: false,
    keepAlive: 0, options: { temperature: 0.2 },
  });
  const chat = calls.find((c) => c.path === "/api/chat")!.body;
  assert.deepEqual(chat, {
    model: "qwen3.8:27b",
    messages: [{ role: "system", content: "be brief" }, { role: "user", content: "hi", images: ["QUJD"] }],
    stream: false, think: false, format: "json", options: { temperature: 0.2 }, keep_alive: 0,
  });
  assert.equal(result.provider, "ollama");
  assert.equal(result.text, "hello");
  assert.equal(result.thinking, "hmm");
  assert.equal(result.timing.loadMs, 1000);
  assert.equal(result.timing.promptTokens, 5);
});

test("models without the thinking capability get think:false and report it as not applied", async () => {
  mockOllama({ thinking: false });
  const result = await chatLlm({ user: "hi", model: "other:7b", think: true });
  const chat = calls.find((c) => c.path === "/api/chat")!.body;
  assert.equal(chat.think, false);
  assert.equal("format" in chat, false);
  assert.deepEqual(chat.messages, [{ role: "user", content: "hi" }]);
  assert.equal(chat.model, "other:7b");
  assert.equal(result.thinkingApplied, false);
});

test("think levels pass through to thinking models; capability lookups are cached", async () => {
  mockOllama({ thinking: true });
  const result = await chatLlm({ model: "qwen3.8:27b", user: "hi", think: "high" });
  await chatLlm({ model: "qwen3.8:27b", user: "again" });
  assert.equal(calls.find((c) => c.path === "/api/chat")!.body.think, "high");
  assert.equal(result.thinkingApplied, true);
  assert.equal(calls.filter((c) => c.path === "/api/show").length, 1);
  await assert.rejects(chatLlm({ model: "qwen3.8:27b", user: "hi", think: "extreme" }));
});

test("errors: empty reply, uninstalled model, Ollama not running", async () => {
  mockOllama({ chat: { message: { content: "" } } });
  await assert.rejects(chatLlm({ model: "qwen3.8:27b", user: "x" }), (e: any) => e instanceof LlmError && e.code === "EMPTY_RESPONSE");
  mockOllama({ installed: false });
  await assert.rejects(chatLlm({ user: "x", model: "nope:1b" }), (e: any) => e.code === "MODEL_NOT_INSTALLED" && e.status === 404);
  mockOllama({ down: true });
  await assert.rejects(chatLlm({ model: "qwen3.8:27b", user: "x" }), (e: any) => e.code === "OLLAMA_UNAVAILABLE" && e.status === 503 && e.retryable);
});

test("requires a model and rejects unknown fields, other providers and non-base64 images before touching the network", async () => {
  mockOllama();
  await assert.rejects(chatLlm({ user: "x" }), /model/); // no default model
  await assert.rejects(chatLlm({ model: "qwen3.8:27b", user: "x", surprise: 1 }));
  await assert.rejects(chatLlm({ model: "qwen3.8:27b", user: "x", provider: "openai" }));
  await assert.rejects(chatLlm({ model: "qwen3.8:27b", user: "x", images: ["./photo.png"] }));
  assert.equal(calls.length, 0);
});

test("status and model listing report installed/loaded models and capabilities", async () => {
  mockOllama({ thinking: true });
  const status = await getLlmStatus();
  assert.equal(status.up, true);
  assert.equal(status.version, "0.40.5");
  assert.equal("defaultModel" in status, false);
  assert.deepEqual(status.models[0].capabilities, ["completion", "thinking"]);
  const listing = await listLlmModels();
  assert.deepEqual({ ...listing.models[0], capabilities: undefined }, {
    name: "qwen3.8:27b", sizeBytes: 17, digest: "abc", modifiedAt: undefined, parameterSize: "27.3B", quantization: "Q4_K_M",
    capabilities: undefined, thinking: true, loaded: true, vramBytes: 9,
  });
  mockOllama({ down: true });
  const down = await listLlmModels();
  assert.equal(down.up, false);
  assert.deepEqual(down.models, []);
});

test("docker status reflects the live container: missing, stopped, waiting, ready", async () => {
  mockOllama({ down: true });
  setDockerRunner(async () => { throw new Error("No such object: ollama"); });
  assert.equal((await getOllamaDockerStatus()).status, "error");
  setDockerRunner(async () => "exited");
  assert.equal((await getOllamaDockerStatus()).status, "idle");
  setDockerRunner(async () => "running");
  assert.equal((await getOllamaDockerStatus()).status, "starting");
  mockOllama();
  const ready = await getOllamaDockerStatus();
  assert.deepEqual([ready.status, ready.container, ready.url], ["ready", "ollama", "http://127.0.0.1:11434"]);
});

test("start runs docker start, pulls only a missing model, loads it, then reports ready", async () => {
  const commands: string[][] = [];
  let running = false;
  setDockerRunner(async (args) => { commands.push(args); if (args[0] === "start") running = true; return running ? "running" : "exited"; });
  mockOllama({ models: [] });
  const first = await startOllamaContainer("gemma3:4b");
  assert.equal(first.status, "starting");
  assert.equal(first.model, "gemma3:4b");
  await waitFor(async () => (await getOllamaDockerStatus()).status === "ready");
  assert.deepEqual(commands[0], ["start", "ollama"]);
  assert.deepEqual(calls.find((c) => c.path === "/api/pull")!.body, { name: "gemma3:4b", stream: true });
  assert.deepEqual(calls.find((c) => c.path === "/api/generate")!.body, { model: "gemma3:4b", prompt: "", stream: false });

  // Already on disk: no registry call.
  mockOllama({ models: ["qwen3.8:27b"] });
  await startOllamaContainer("qwen3.8:27b");
  await waitFor(async () => (await getOllamaDockerStatus()).status === "ready");
  assert.equal(calls.some((c) => c.path === "/api/pull"), false);
  assert.equal(calls.find((c) => c.path === "/api/generate")!.body.model, "qwen3.8:27b");

  // No model requested: nothing is downloaded or loaded (there is no default model).
  mockOllama({ models: [] });
  const bare = await startOllamaContainer();
  assert.equal("model" in bare, false);
  await waitFor(async () => (await getOllamaDockerStatus()).status === "ready");
  assert.equal(calls.some((c) => c.path === "/api/pull" || c.path === "/api/generate"), false);
});

test("a failed start is reported as lastError, and stop cancels and stops the container", async () => {
  setDockerRunner(async (args) => { if (args[0] === "start") throw new Error("No such container: ollama"); return "exited"; });
  mockOllama({ down: true });
  await startOllamaContainer();
  await waitFor(async () => (await getOllamaDockerStatus()).lastError !== undefined);
  assert.match((await getOllamaDockerStatus()).lastError!, /No such container/);

  const commands: string[][] = [];
  setDockerRunner(async (args) => { commands.push(args); return "exited"; });
  const stopped = await stopOllamaContainer();
  assert.equal(stopped.status, "idle");
  assert.deepEqual(commands.at(-1), ["stop", "ollama"]);
});

test("REST exposes chat, models and docker control", async () => {
  const app = createApp();
  mockOllama();
  setDockerRunner(async () => "running");
  assert.equal((await (await app.request("/v1/llm/docker")).json() as any).status, "ready");
  assert.equal((await app.request("/v1/llm/docker/start", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ model: 5 }) })).status, 400);
  const chat = await app.request("/v1/llm/chat", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ model: "qwen3.8:27b", user: "hi" }) });
  assert.equal(((await chat.json()) as any).result.text, "hello");
  assert.equal((await app.request("/v1/llm/models")).status, 200);
});
