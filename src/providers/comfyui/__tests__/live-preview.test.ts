import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { test } from "node:test";
import { config } from "../../../config.js";
import type { PartialImageEvent } from "../../types.js";
import { addLivePreview, PREVIEW_NODE, resetPreviewNodeCache, wantsLivePreview } from "../live-preview.js";
import { comfyuiProvider } from "../provider.js";
import { comfyuiImageRequestSchema } from "../schema.js";
import { useEnvCheckpoints } from "./env-checkpoints.js";

useEnvCheckpoints();

const logger = { info() {}, warn() {}, error() {} };
const input = () => comfyuiImageRequestSchema.parse({ provider: "comfyui", prompt: "a ceramic teapot", seed: 1 });
const json = (value: unknown) => new Response(JSON.stringify(value), { headers: { "Content-Type": "application/json" } });
const workflowFile = async (name: string) => JSON.parse(await readFile(path.join(config.repoRoot, "comfyui-workflows", name), "utf8"));

test("preview node is spliced in front of each distinct sampler model, without mutating the input", async () => {
  const t2i = await workflowFile("krea2_t2i_API.json");
  assert.equal(wantsLivePreview(t2i), true);
  const before = JSON.stringify(t2i);
  const out = addLivePreview(t2i);
  assert.equal(JSON.stringify(t2i), before);
  const previews = Object.entries(out).filter(([, n]) => n.class_type === PREVIEW_NODE);
  assert.equal(previews.length, 1, "two passes sharing one model share one preview node");
  assert.deepEqual(previews[0][1].inputs.model, ["21", 0]);
  assert.equal(previews[0][1].inputs.preview_frames, 1);
  assert.equal(previews[0][1].inputs.max_resolution, 1024);
  for (const id of ["2", "19"]) assert.deepEqual(out[id].inputs.model, [previews[0][0], 0]);
  assert.equal(wantsLivePreview(out), false, "never adds a second preview");
  assert.equal(addLivePreview(t2i, true)[previews[0][0]].inputs.max_resolution, 512);

  for (const name of ["krea2_inpaint_API.json", "qwen21_edit_API.json", "flux3_klein_edit_API.json", "moss_t2i_API.json", "qwen21_t2i_API.json"]) {
    const wf = await workflowFile(name);
    assert.equal(wantsLivePreview(wf), true, name);
    const rewired = addLivePreview(wf);
    const samplers = Object.values(rewired).filter((n) => /KSampler$|Guider|^SamplerCustom/.test(n.class_type) && "model" in n.inputs);
    assert.ok(samplers.length > 0, name);
    for (const s of samplers) assert.match(String((s.inputs.model as [string, number])[0]), /^livePreview\d+$/, name);
  }
});

class FakeSocket {
  static instances: FakeSocket[] = [];
  static failOpen = false;
  static order: string[] = [];
  listeners = new Map<string, ((e: any) => void)[]>();
  closed = false;
  constructor(public url: string) {
    FakeSocket.instances.push(this);
    FakeSocket.order.push("ws-new");
    queueMicrotask(() => this.emit(FakeSocket.failOpen ? "error" : "open", {}));
  }
  addEventListener(type: string, fn: (e: any) => void) { this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]); }
  removeEventListener() {}
  emit(type: string, event: unknown) { for (const fn of this.listeners.get(type) ?? []) fn(event); }
  send(data: string) { this.emit("message", { data }); }
  close() { this.closed = true; }
}

async function withComfy(opts: { hasNode: boolean }, run: (log: { prompts: any[]; calls: string[] }) => Promise<void>) {
  const originalFetch = globalThis.fetch, originalWs = globalThis.WebSocket;
  FakeSocket.instances = []; FakeSocket.failOpen = false; FakeSocket.order = [];
  resetPreviewNodeCache();
  const log = { prompts: [] as any[], calls: [] as string[] };
  globalThis.WebSocket = FakeSocket as unknown as typeof WebSocket;
  globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
    const endpoint = new URL(String(url));
    log.calls.push(endpoint.pathname);
    if (endpoint.pathname.startsWith("/object_info/")) return json(opts.hasNode ? { [PREVIEW_NODE]: {} } : {});
    if (endpoint.pathname === "/prompt") {
      FakeSocket.order.push("prompt");
      const body = JSON.parse(String(init?.body));
      log.prompts.push(body);
      // ComfyUI streams frames while sampling; the socket must already be addressed to this client id.
      const socket = FakeSocket.instances.find((s) => s.url.endsWith(`clientId=${body.client_id}`));
      queueMicrotask(() => {
        socket?.send(JSON.stringify({ type: "kj_preview_override", data: { image: "AAA", mime: "image/jpeg" } }));
        socket?.send(JSON.stringify({ type: "kj_preview_override", data: { image: "BBB", mime: "video/mp4" } }));
        socket?.send(JSON.stringify({ type: "kj_preview_override", data: { image: "CCC" } }));
        socket?.send(JSON.stringify({ type: "progress", data: { value: 1, max: 8 } }));
      });
      return json({ prompt_id: "job-1", node_errors: {} });
    }
    if (endpoint.pathname.startsWith("/history/")) {
      return json({ "job-1": { status: { completed: true, status_str: "success" }, outputs: { "22": { images: [{ filename: "f.png", subfolder: "", type: "temp" }] } } } });
    }
    return new Response(Buffer.from("final"), { headers: { "Content-Type": "image/png" } });
  }) as typeof fetch;
  try { await run(log); } finally { globalThis.fetch = originalFetch; globalThis.WebSocket = originalWs; }
}

test("streams per-step previews on the prompt's own client id, socket opened first and closed after", async () => {
  await withComfy({ hasNode: true }, async (log) => {
    const events: PartialImageEvent[] = [];
    const images = await comfyuiProvider.generate({ ...input(), n: 1 }, { logger, onPartialImage: (e) => events.push(e) });
    assert.equal(images.length, 1);
    assert.deepEqual(events, [
      { index: 0, partialIndex: 0, mimeType: "image/jpeg", base64: "AAA" },
      { index: 0, partialIndex: 1, mimeType: "image/jpeg", base64: "CCC" },
    ]);
    assert.deepEqual(FakeSocket.order, ["ws-new", "prompt"]);
    assert.equal(FakeSocket.instances.length, 1);
    assert.equal(FakeSocket.instances[0].closed, true);
    assert.ok(Object.values(log.prompts[0].prompt).some((n: any) => n.class_type === PREVIEW_NODE));
  });
});

test("no callback, no preview node on the server, or a socket that fails to open: generation runs unchanged", async () => {
  await withComfy({ hasNode: true }, async (log) => {
    await comfyuiProvider.generate({ ...input(), n: 1 }, { logger });
    assert.equal(FakeSocket.instances.length, 0);
    assert.ok(!log.calls.some((c) => c.startsWith("/object_info/")));
    assert.ok(!Object.values(log.prompts[0].prompt).some((n: any) => n.class_type === PREVIEW_NODE));
  });
  await withComfy({ hasNode: false }, async (log) => {
    const events: PartialImageEvent[] = [];
    await comfyuiProvider.generate({ ...input(), n: 1 }, { logger, onPartialImage: (e) => events.push(e) });
    assert.equal(FakeSocket.instances.length, 0);
    assert.equal(events.length, 0);
    assert.ok(!Object.values(log.prompts[0].prompt).some((n: any) => n.class_type === PREVIEW_NODE));
  });
  await withComfy({ hasNode: true }, async (log) => {
    FakeSocket.failOpen = true;
    const images = await comfyuiProvider.generate({ ...input(), n: 1 }, { logger, onPartialImage: () => assert.fail("no previews expected") });
    assert.equal(images.length, 1);
    assert.ok(!Object.values(log.prompts[0].prompt).some((n: any) => n.class_type === PREVIEW_NODE));
  });
});

test("each option of an n>1 request streams under its own index", async () => {
  await withComfy({ hasNode: true }, async () => {
    const events: PartialImageEvent[] = [];
    await comfyuiProvider.generate({ ...input(), n: 2 }, { logger, onPartialImage: (e) => events.push(e) });
    assert.deepEqual(events.map((e) => [e.index, e.partialIndex]), [[0, 0], [0, 1], [1, 0], [1, 1]]);
    assert.equal(FakeSocket.instances.length, 2);
    assert.ok(FakeSocket.instances.every((s) => s.closed));
  });
});
