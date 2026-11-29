import assert from "node:assert/strict";
import { test } from "node:test";
import sharp from "sharp";
import { config } from "../../../config.js";
import { listCheckpoints } from "../../../core/list-checkpoints.js";
import { createApp } from "../../../rest/app.js";
import { generateImageRequestSchema } from "../../../schemas/generate-image.js";
import { applyCheckpoint, chooseCheckpoint, listComfyCheckpoints, resolveComfyCheckpoint } from "../checkpoints.js";
import { buildKrea2InpaintWorkflow, prepareInpaint } from "../inpaint.js";
import { buildKrea2Workflow, comfyuiProvider } from "../provider.js";
import { comfyuiImageRequestSchema } from "../schema.js";

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
const info = (type: string, names: string[], dynamic = false) => json({ [type]: { input: { required: {
  [type === "UNETLoader" ? "unet_name" : "model_name"]: dynamic ? ["COMBO", { options: names }] : [names, {}],
} } } });
const unets = ["krea2\\turbo.safetensors", "qwen-image-2.1-bf16.safetensors", "qwen-image-2.1-int8.safetensors", "qwen-image-edit-2511.safetensors",
  "qwen3-vl.safetensors", "klein.safetensors", "krea2/../unsafe.safetensors"];
const ggufs = ["krea2\\turbo-Q8.gguf", "Qwen-Image-2_1-Q8.gguf", "qwen-image-edit-2511.gguf", "other.gguf"];
const logger = { info() {}, warn() {}, error() {} };
const uri = (bytes: Buffer) => `data:image/png;base64,${bytes.toString("base64")}`;

async function withFetch(handler: typeof fetch, run: () => Promise<void>) {
  const original = globalThis.fetch; globalThis.fetch = handler;
  try { await run(); } finally { globalThis.fetch = original; }
}
const catalogs: typeof fetch = async (url) => new URL(String(url)).pathname.endsWith("UNETLoader")
  ? info("UNETLoader", unets) : info("GGUFLoaderKJ", ggufs, true);

test("checkpoint pairs share family filtering across modes, including static and dynamic loader combos", async () => {
  await withFetch(catalogs, async () => {
    for (const model of ["krea2", "krea2-inpaint"]) {
      assert.deepEqual(await listCheckpoints({ model }), { supported: true, provider: "comfyui", model, modelFamily: "krea2",
        checkpoints: ["krea2\\turbo-Q8.gguf", "krea2\\turbo.safetensors"].sort() });
    }
    for (const model of ["qwen21", "qwen21-edit"]) {
      assert.deepEqual((await listComfyCheckpoints(model)).checkpoints,
        ["Qwen-Image-2_1-Q8.gguf", "qwen-image-2.1-int8.safetensors", "qwen-image-2.1-bf16.safetensors"].sort());
    }
    assert.equal((await listCheckpoints({ provider: "openai" })).supported, false);
    await assert.rejects(listCheckpoints({ provider: "unknown" }), /Unknown provider/);
  });
});

test("discovery handles absent optional loaders and empty families without hiding failed or malformed catalogs", async () => {
  await withFetch(async (url) => String(url).endsWith("UNETLoader") ? info("UNETLoader", ["other.safetensors"]) : json({}), async () => {
    assert.deepEqual((await listComfyCheckpoints("krea2")).checkpoints, []);
  });
  await withFetch(async (url) => String(url).endsWith("UNETLoader") ? json({}, 404) : info("GGUFLoaderKJ", ggufs, true), async () => {
    assert.deepEqual((await listComfyCheckpoints("krea2")).checkpoints, ["krea2\\turbo-Q8.gguf"]);
  });
  for (const response of [() => json({}, 503), () => json(null), () => json({ UNETLoader: {} }),
    () => json({ UNETLoader: { input: { required: { unet_name: [[42], {}] } } } }), () => json({})]) {
    await withFetch(async () => response(), async () => { await assert.rejects(listComfyCheckpoints("krea2")); });
  }
  const controller = new AbortController(); controller.abort();
  await withFetch(async () => { throw new Error("must not fetch"); }, async () => {
    await assert.rejects(listComfyCheckpoints("krea2", controller.signal), { name: "AbortError" });
  });
});

test("selected checkpoints use exact catalog spelling without wrong-family or fuzzy substitutions", async () => {
  await withFetch(catalogs, async () => {
    assert.equal(await resolveComfyCheckpoint("krea2", "krea2/turbo.safetensors"), "krea2\\turbo.safetensors");
    for (const name of ["qwen-image-2.1-bf16.safetensors", "turbo.safetensors", "krea2/missing.safetensors"]) {
      await assert.rejects(resolveComfyCheckpoint("krea2", name), /not available/);
    }
    await assert.rejects(resolveComfyCheckpoint("qwen21-edit", "qwen-image-edit-2511.safetensors"), /not available/);
  });
  await withFetch(async () => { throw new Error("must not fetch"); }, async () => {
    assert.equal(await resolveComfyCheckpoint("krea2", undefined), undefined);
  });
});

test("requests accept explicit checkpoint selection and cloud branches reject it", async () => {
  const candidate = { provider: "comfyui", prompt: "test", n: 1, checkpoint: unets[0] };
  assert.equal((generateImageRequestSchema.parse(candidate) as { checkpoint?: string }).checkpoint, unets[0]);
  for (const checkpoint of ["", "/model", "C:\\model", "../model", "krea2/../model"]) {
    assert.equal(generateImageRequestSchema.safeParse({ ...candidate, checkpoint }).success, false);
  }
  for (const provider of ["openai", "bfl"]) {
    assert.equal(generateImageRequestSchema.safeParse({ ...candidate, provider }).success, false);
  }
  await withFetch(catalogs, async () => {
    const app = createApp();
    const result = await app.request("/v1/images/checkpoints?provider=comfyui&model=qwen21-edit");
    assert.equal(result.status, 200);
    assert.equal((await result.json() as { modelFamily: string }).modelFamily, "qwen21");
    assert.equal((await app.request("/v1/images/checkpoints?model=../krea2")).status, 400);
  });
});

test("checkpoint replacement precedes LoRAs on both Krea2 modes and takes precedence over environment defaults", async () => {
  const source = uri(await sharp({ create: { width: 64, height: 64, channels: 3, background: "#808080" } }).png().toBuffer());
  const mask = uri(await sharp({ create: { width: 64, height: 64, channels: 3, background: "#ffffff" } }).png().toBuffer());
  const previous = config.comfyuiKrea2Unet; config.comfyuiKrea2Unet = "krea2_env.safetensors";
  try {
    for (const checkpoint of ["krea2_selected.safetensors", "krea2_selected.gguf"]) {
      for (const model of ["krea2", "krea2-inpaint"] as const) {
        const input = comfyuiImageRequestSchema.parse({ provider: "comfyui", model, prompt: "test", checkpoint,
          ...(model === "krea2" ? {} : { referenceImages: [source], mask }), loras: [{ name: "krea2/detail.safetensors", strength: 0.5 }] });
        const workflow = model === "krea2" ? await buildKrea2Workflow(input, 42)
          : await buildKrea2InpaintWorkflow(input, 42, await prepareInpaint(input));
        const id = model === "krea2" ? "9" : "1";
        assert.equal(workflow[id].class_type, checkpoint.endsWith(".gguf") ? "GGUFLoaderKJ" : "UNETLoader");
        assert.equal(workflow[id].inputs[checkpoint.endsWith(".gguf") ? "model_name" : "unet_name"], checkpoint);
        assert.deepEqual(workflow.gateway_lora_1.inputs.model, [id, 0]);
        if (checkpoint.endsWith(".gguf")) {
          assert.equal(workflow[id].inputs.unet_name, undefined);
          assert.equal(workflow[id].inputs.extra_model_name, "none");
        }
      }
    }
  } finally { config.comfyuiKrea2Unet = previous; }
});

test("provider validates a checkpoint once before n independent jobs and rejects stale selections before POST", async () => {
  let lookups = 0, submissions = 0;
  const input = comfyuiImageRequestSchema.parse({ provider: "comfyui", prompt: "test", checkpoint: "krea2/turbo-Q8.gguf", n: 2, seed: 42 });
  await withFetch(async (url, init) => {
    const endpoint = new URL(String(url)).pathname;
    if (endpoint.startsWith("/object_info/")) { lookups++; return catalogs(url, init); }
    if (endpoint === "/prompt") {
      const graph = JSON.parse(String(init?.body)).prompt;
      assert.equal(graph["9"].class_type, "GGUFLoaderKJ");
      assert.equal(graph["9"].inputs.model_name, "krea2\\turbo-Q8.gguf");
      assert.equal(graph["2"].inputs.seed, 42 + submissions);
      return json({ prompt_id: `job-${++submissions}` });
    }
    if (endpoint.startsWith("/history/")) return json({ [endpoint.split("/").at(-1)!]: { status: { completed: true },
      outputs: { "22": { images: [{ filename: "final.png" }] } } } });
    assert.equal(endpoint, "/view"); return new Response("bytes", { headers: { "Content-Type": "image/png" } });
  }, async () => {
    assert.equal((await comfyuiProvider.generate(input, { logger })).length, 2);
    assert.equal(lookups, 2); assert.equal(submissions, 2);
  });
  await withFetch(catalogs, async () => {
    await assert.rejects(comfyuiProvider.generate({ ...input, checkpoint: "krea2/missing.safetensors" }, { logger }), /not available/);
  });
});

test("loader replacement has no stale GGUF parameters when switching back to a standard checkpoint", () => {
  const graph = { loader: { class_type: "UNETLoader", inputs: {} as Record<string, unknown> } };
  applyCheckpoint(graph, "loader", "krea2.gguf");
  applyCheckpoint(graph, "loader", "krea2.safetensors");
  assert.deepEqual(graph.loader.inputs, { unet_name: "krea2.safetensors", weight_dtype: "default" });
  assert.throws(() => applyCheckpoint(graph, "missing", "krea2.gguf"), /Missing model loader/);
});

test("an omitted checkpoint uses the user's .env default, else the first live catalog entry; the repo names none", async () => {
  const keys = ["comfyuiKrea2Unet", "comfyuiQwen21Unet", "comfyuiFlux3KleinUnet", "comfyuiSdxlCheckpoint", "comfyuiMossUnet"] as const;
  const saved = keys.map((key) => config[key]);
  for (const key of keys) config[key] = undefined;
  try {
    await withFetch(catalogs, async () => {
      assert.deepEqual(await chooseCheckpoint("krea2", "krea2/turbo.safetensors"), { checkpoint: "krea2\\turbo.safetensors", source: "request" });
      assert.deepEqual(await chooseCheckpoint("krea2", undefined), { checkpoint: "krea2\\turbo-Q8.gguf", source: "catalog" });
      config.comfyuiKrea2Unet = "krea2_env.safetensors";
      assert.deepEqual(await chooseCheckpoint("krea2", undefined), { checkpoint: "krea2_env.safetensors", source: "env" });
      config.comfyuiKrea2Unet = undefined;
    });
    let submitted: string | undefined;
    await withFetch(async (url, init) => {
      const endpoint = new URL(String(url)).pathname;
      if (endpoint.startsWith("/object_info/")) return catalogs(url, init);
      if (endpoint === "/prompt") { submitted = JSON.parse(String(init?.body)).prompt["9"].inputs.model_name; return json({ prompt_id: "job" }); }
      if (endpoint.startsWith("/history/")) return json({ job: { status: { completed: true }, outputs: { "22": { images: [{ filename: "final.png" }] } } } });
      return new Response("bytes", { headers: { "Content-Type": "image/png" } });
    }, async () => {
      const input = comfyuiImageRequestSchema.parse({ provider: "comfyui", model: "krea2", prompt: "test" });
      assert.equal((await comfyuiProvider.generate(input, { logger })).length, 1);
      assert.equal(submitted, "krea2\\turbo-Q8.gguf");
    });
    // Nothing installed for the family: a clear error, and nothing is queued.
    await withFetch(async (url) => {
      const endpoint = new URL(String(url)).pathname;
      assert.ok(endpoint.startsWith("/object_info/"), `unexpected ${endpoint}`);
      return endpoint.endsWith("UNETLoader") ? info("UNETLoader", ["other.safetensors"]) : info("GGUFLoaderKJ", [], true);
    }, async () => {
      const input = comfyuiImageRequestSchema.parse({ provider: "comfyui", model: "krea2", prompt: "test" });
      await assert.rejects(comfyuiProvider.generate(input, { logger }), /krea2 has no checkpoint to run/);
    });
  } finally { keys.forEach((key, i) => { config[key] = saved[i]; }); }
});
