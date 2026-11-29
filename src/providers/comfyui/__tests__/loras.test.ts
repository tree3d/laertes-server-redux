import assert from "node:assert/strict";
import { test } from "node:test";
import sharp from "sharp";
import { listLoras } from "../../../core/list-loras.js";
import { createApp } from "../../../rest/app.js";
import { generateImageRequestSchema } from "../../../schemas/generate-image.js";
import { buildKrea2InpaintWorkflow, prepareInpaint } from "../inpaint.js";
import { applyLoraStack, listComfyLoras, resolveComfyLoras, type ComfyWorkflow } from "../loras.js";
import { buildKrea2Workflow, comfyuiProvider } from "../provider.js";
import { comfyuiImageRequestSchema } from "../schema.js";
import { useEnvCheckpoints } from "./env-checkpoints.js";

useEnvCheckpoints();

const logger = { info() {}, warn() {}, error() {} };
const selection = [{ name: "krea2/detail.safetensors", strength: 0.75 }, { name: "krea2/style.safetensors", strength: -0.5 }];
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
const uri = (bytes: Buffer) => `data:image/png;base64,${bytes.toString("base64")}`;

async function withFetch(handler: typeof fetch, run: () => Promise<void>) {
  const original = globalThis.fetch;
  globalThis.fetch = handler;
  try { await run(); } finally { globalThis.fetch = original; }
}

// Check topology by walking all links: missing nodes or cycles could otherwise
// pass assertions on just the sampler and leave generation unexecutable.
function checkGraph(workflow: ComfyWorkflow) {
  const finished = new Set<string>(), active = new Set<string>();
  function visit(id: string) {
    assert.ok(workflow[id], `missing node ${id}`);
    assert.ok(!active.has(id), `cycle at ${id}`);
    if (finished.has(id)) return;
    active.add(id);
    for (const value of Object.values(workflow[id].inputs)) {
      if (Array.isArray(value) && value.length === 2 && typeof value[0] === "string") visit(value[0]);
    }
    active.delete(id); finished.add(id);
  }
  for (const id of Object.keys(workflow)) visit(id);
}

test("request schema accepts ordered LoRA pairs and rejects invalid ones", () => {
  const candidate = { provider: "comfyui", prompt: "teapot", n: 1, loras: selection };
  assert.deepEqual(generateImageRequestSchema.parse(candidate).provider, "comfyui");
  for (const model of ["krea2", "krea2-inpaint"]) {
    assert.ok(generateImageRequestSchema.safeParse({ ...candidate, model,
      ...(model === "krea2" ? {} : { referenceImages: ["base.png"], mask: "mask.png" }) }).success);
  }
  for (const loras of [[{ name: "krea2/detail.safetensors" }], [{ name: "detail", strength: "1" }],
    [{ name: "../detail", strength: 1 }], [{ name: "C:\\models\\detail", strength: 1 }], [{ name: "/detail", strength: 1 }],
    [{ name: "krea2/../detail", strength: 1 }], [{ name: "krea2//detail", strength: 1 }], [{ name: "detail", strength: Infinity }],
    [{ name: "detail", strength: NaN }], [{ name: "detail", strength: 101 }], [{ name: "detail", strength: -101 }],
    [{ ...selection[0], on: false }], Array.from({ length: 17 }, (_, i) => ({ name: `krea2/${i}.safetensors`, strength: 1 })),
    [selection[0], { ...selection[0], name: "krea2\\detail.safetensors" }]]) {
    assert.equal(generateImageRequestSchema.safeParse({ ...candidate, loras }).success, false);
  }
  assert.ok(generateImageRequestSchema.safeParse({ ...candidate, loras: [{ ...selection[0], strength: 0 }] }).success);
  assert.equal(generateImageRequestSchema.safeParse({ provider: "openai", prompt: "test", loras: selection }).success, false);
});

test("live catalog scopes nested files to the base family and preserves exact filenames", async () => {
  let requests = 0;
  await withFetch(async (url, init) => {
    assert.equal(new URL(String(url)).pathname, "/models/loras");
    assert.ok(init?.signal); requests++;
    return json(["krea2\\style.safetensors", "krea2/detailers/detail.safetensors", "krea2\\style.safetensors",
      "klein/other.safetensors", "unscoped.safetensors", "krea2/notes.txt", "krea20/wrong.safetensors",
      "krea2/../unsafe.safetensors", "/krea2/absolute.safetensors"]);
  }, async () => {
    for (const model of ["krea2", "krea2-inpaint"]) {
      const result = await listLoras({ provider: "comfyui", model });
      assert.deepEqual(result, { supported: true, provider: "comfyui", model, modelFamily: "krea2",
        loras: ["krea2/detailers/detail.safetensors", "krea2\\style.safetensors"].sort() });
    }
    assert.equal(requests, 2); // No stale gateway cache or filesystem fallback.
    assert.equal((await listLoras({ provider: "openai", model: "gpt-image-2" })).supported, false);
    await assert.rejects(listLoras({ provider: "unknown" }), /Unknown provider/);
    await assert.rejects(listComfyLoras("klein"), /No ComfyUI model family/);
    assert.equal(requests, 2);
  });
});

test("catalog distinguishes an empty family from failed/malformed discovery and honors cancellation", async () => {
  for (const response of [() => json([], 503), () => json({ files: [] }), () => json(["file", 42]),
    () => { throw new Error("offline"); }]) {
    await withFetch(async () => response(), async () => { await assert.rejects(listComfyLoras("krea2")); });
  }
  await withFetch(async () => json(["klein/only.safetensors"]), async () => {
    assert.deepEqual((await listComfyLoras("krea2")).loras, []);
  });
  const controller = new AbortController(); controller.abort();
  await withFetch(async () => { throw new Error("must not fetch"); }, async () => {
    await assert.rejects(listComfyLoras("krea2", controller.signal), { name: "AbortError" });
  });
});

test("REST LoRA catalog route is mounted", async () => {
  await withFetch(async () => json(["krea2\\detail.safetensors"]), async () => {
    const app = createApp();
    const response = await app.request("/v1/images/loras?provider=comfyui&model=krea2-inpaint");
    assert.equal(response.status, 200);
    const result = await response.json() as { modelFamily: string; loras: string[] };
    assert.equal(result.modelFamily, "krea2");
    assert.deepEqual(result.loras, ["krea2\\detail.safetensors"]);
    assert.equal((await app.request("/v1/images/loras?model=../krea2")).status, 400);
    assert.equal((await app.request("/v1/images/loras?provider=openai")).status, 200);
  });
});

test("two-pass generation uses the ordered stack on both samplers and both prompt encodes", async () => {
  const input = comfyuiImageRequestSchema.parse({ provider: "comfyui", prompt: "test", loras: selection });
  const workflow = await buildKrea2Workflow(input, 42);
  assert.deepEqual(workflow.gateway_lora_1.inputs.model, ["9", 0]);
  assert.deepEqual(workflow.gateway_lora_1.inputs.clip, ["7", 0]);
  assert.deepEqual(workflow.gateway_lora_2.inputs.model, ["gateway_lora_1", 0]);
  assert.deepEqual(workflow.gateway_lora_2.inputs.clip, ["gateway_lora_1", 1]);
  assert.equal(workflow.gateway_lora_2.inputs.strength_model, -0.5);
  assert.equal(workflow.gateway_lora_2.inputs.strength_clip, -0.5);
  assert.deepEqual(workflow["21"].inputs.model, ["gateway_lora_2", 0]);
  for (const id of ["2", "19"]) assert.deepEqual(workflow[id].inputs.model, ["21", 0]);
  for (const id of ["11", "18"]) assert.deepEqual(workflow[id].inputs.clip, ["gateway_lora_2", 1]);
  checkGraph(workflow);
  const empty = await buildKrea2Workflow({ ...input, loras: [] }, 42);
  assert.deepEqual(empty, await buildKrea2Workflow({ ...input, loras: undefined }, 42));
});

test("full and masked inpaint apply LoRAs before DifferentialDiffusion without changing strength", async () => {
  const source = uri(await sharp({ create: { width: 64, height: 64, channels: 3, background: "#808080" } }).png().toBuffer());
  const mask = uri(await sharp(Buffer.concat([Buffer.alloc(2048, 255), Buffer.alloc(2048)]), { raw: { width: 64, height: 64, channels: 1 } }).png().toBuffer());
  for (const masking of [undefined, mask]) {
    const input = comfyuiImageRequestSchema.parse({ provider: "comfyui", model: "krea2-inpaint", prompt: "test", referenceImages: [source], mask: masking, strength: 35, loras: selection });
    const workflow = await buildKrea2InpaintWorkflow(input, 42, await prepareInpaint(input));
    assert.deepEqual(workflow["4"].inputs.model, ["gateway_lora_2", 0]);
    assert.deepEqual(workflow["8"].inputs.clip, ["gateway_lora_2", 1]);
    assert.deepEqual(workflow.gateway_lora_1.inputs.model, ["1", 0]);
    assert.deepEqual(workflow.gateway_lora_1.inputs.clip, ["2", 0]);
    assert.deepEqual([workflow["13"].inputs.steps, workflow["14"].inputs.step], [8, 5]);
    checkGraph(workflow);
  }
});

test("stale and wrong-family selections fail before GPU submission", async () => {
  let requests = 0;
  await withFetch(async (url) => {
    assert.equal(new URL(String(url)).pathname, "/models/loras"); requests++;
    return json(["krea2\\detail.safetensors", "klein\\other.safetensors"]);
  }, async () => {
    for (const name of ["krea2/missing.safetensors", "klein/other.safetensors"]) {
      const input = comfyuiImageRequestSchema.parse({ provider: "comfyui", prompt: "test", loras: [{ name, strength: 1 }] });
      await assert.rejects(comfyuiProvider.generate(input, { logger }), /not available/);
    }
    assert.equal(requests, 2);
    assert.deepEqual(await resolveComfyLoras("krea2", [{ name: "krea2/detail.safetensors", strength: 0 }]), [{ name: "krea2\\detail.safetensors", strength: 0 }]);
  });
});

test("one discovery validates the stack for independently submitted n images and preserves zero", async () => {
  let discoveries = 0, submissions = 0;
  const seeds: unknown[] = [];
  await withFetch(async (url, init) => {
    const endpoint = new URL(String(url)).pathname;
    if (endpoint === "/models/loras") { discoveries++; return json(["krea2\\detail.safetensors"]); }
    if (endpoint === "/prompt") {
      const workflow = JSON.parse(String(init?.body)).prompt;
      assert.equal(workflow.gateway_lora_1.inputs.lora_name, "krea2\\detail.safetensors");
      assert.equal(workflow.gateway_lora_1.inputs.strength_model, 0);
      assert.equal(workflow.gateway_lora_1.inputs.strength_clip, 0);
      seeds.push(workflow["2"].inputs.seed);
      return json({ prompt_id: `job-${++submissions}` });
    }
    if (endpoint.startsWith("/history/")) return json({ [endpoint.split("/").at(-1)!]: {
      status: { completed: true }, outputs: { "22": { images: [{ filename: "final.png", type: "temp" }] } },
    } });
    assert.equal(endpoint, "/view"); return new Response("image", { headers: { "Content-Type": "image/png" } });
  }, async () => {
    const input = comfyuiImageRequestSchema.parse({ provider: "comfyui", prompt: "test", n: 2, seed: 42, loras: [{ ...selection[0], strength: 0 }] });
    assert.equal((await comfyuiProvider.generate(input, { logger })).length, 2);
    assert.deepEqual(seeds, [42, 43]);
    assert.equal(discoveries, 1); assert.equal(submissions, 2);
  });
});

test("stack refuses node collisions before changing the graph", () => {
  const workflow: ComfyWorkflow = { gateway_lora_1: { class_type: "Other", inputs: {} } };
  const before = structuredClone(workflow);
  assert.throws(() => applyLoraStack(workflow, selection, ["model", 0], ["clip", 0]), /collision/);
  assert.deepEqual(workflow, before);
});
