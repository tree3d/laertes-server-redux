import assert from "node:assert/strict";
import { test } from "node:test";
import { generateImageRequestSchema } from "../../../schemas/generate-image.js";
import { comfyuiImageRequestSchema } from "../schema.js";
import { buildMossWorkflow } from "../provider.js";
import { listComfyCheckpoints, resolveComfyCheckpoint } from "../checkpoints.js";

const parse = (extra: Record<string, unknown> = {}) =>
  comfyuiImageRequestSchema.parse({ provider: "comfyui", model: "moss", prompt: "a red scarf on a chair", ...extra });

test("moss defaults: 25 steps, CFG 2.5, er_sde, shift 5, final-size Flux 2 latent", async () => {
  const workflow = await buildMossWorkflow(parse(), 77);
  assert.equal(workflow["1"].class_type, "UNETLoader");
  assert.equal(workflow["1"].inputs.unet_name, ""); // the repo ships no main model
  assert.equal(workflow["2"].inputs.type, "moss_image");
  assert.equal(workflow["3"].inputs.vae_name, "flux2-vae.safetensors");
  assert.equal(workflow["5"].inputs.text, "a red scarf on a chair");
  assert.equal(workflow["14"].inputs.text, "");
  assert.equal(workflow["7"].inputs.steps, 25);
  assert.equal(workflow["9"].inputs.sampler_name, "er_sde");
  assert.equal(workflow["10"].class_type, "CFGGuider");
  assert.equal(workflow["10"].inputs.cfg, 2.5);
  assert.equal(workflow["15"].inputs.shift, 5);
  assert.equal(workflow["8"].inputs.noise_seed, 77);
  assert.equal(workflow["6"].class_type, "EmptyFlux2LatentImage");
  assert.deepEqual([workflow["6"].inputs.width, workflow["6"].inputs.height], [1024, 1024]);
  assert.deepEqual(workflow["13"].inputs.images, ["12", 0]);
  for (const node of Object.values(workflow)) {
    for (const value of Object.values(node.inputs)) {
      if (Array.isArray(value) && value.length === 2 && typeof value[0] === "string") assert.ok(workflow[value[0]], `dangling link to ${value[0]}`);
    }
  }
});

test("moss sampling options, checkpoint, dimensions and layer guidance are applied", async () => {
  const workflow = await buildMossWorkflow(parse({ checkpoint: "moss-other.safetensors", steps: 40, cfg: 4, sampler: "euler",
    negativePrompt: "blurry", slg: true, resolution: "2K", aspectRatio: "16:9" }), 1);
  assert.equal(workflow["1"].inputs.unet_name, "moss-other.safetensors");
  assert.equal(workflow["7"].inputs.steps, 40);
  assert.equal(workflow["10"].inputs.cfg, 4);
  assert.equal(workflow["9"].inputs.sampler_name, "euler");
  assert.equal(workflow["14"].inputs.text, "blurry");
  assert.deepEqual([workflow["6"].inputs.width, workflow["6"].inputs.height], [2048, 1152]);
  assert.equal(workflow["40"].class_type, "SkipLayerGuidanceDiTSimple");
  assert.deepEqual(workflow["40"].inputs.model, ["15", 0]);
  assert.deepEqual(workflow["10"].inputs.model, ["40", 0]);
  assert.deepEqual(workflow["7"].inputs.model, ["40", 0]);
});

test("moss LoRAs stack on the checkpoint and encoder before the AuraFlow shift and both encodes", async () => {
  const workflow = await buildMossWorkflow(parse({ loras: [{ name: "moss/a.safetensors", strength: 0.6 }, { name: "moss/b.safetensors", strength: 0 }] }), 1);
  assert.deepEqual(workflow["gateway_lora_1"].inputs.model, ["1", 0]);
  assert.deepEqual(workflow["gateway_lora_1"].inputs.clip, ["2", 0]);
  assert.deepEqual(workflow["gateway_lora_2"].inputs.model, ["gateway_lora_1", 0]);
  assert.equal(workflow["gateway_lora_2"].inputs.strength_model, 0);
  assert.deepEqual(workflow["15"].inputs.model, ["gateway_lora_2", 0]);
  assert.deepEqual(workflow["5"].inputs.clip, ["gateway_lora_2", 1]);
  assert.deepEqual(workflow["14"].inputs.clip, ["gateway_lora_2", 1]);
});

test("moss validates its sampling fields across the request schema", () => {
  const base = { provider: "comfyui", model: "moss", prompt: "x" };
  assert.equal(generateImageRequestSchema.safeParse({ ...base, steps: 30, cfg: 3, sampler: "euler", negativePrompt: "n", slg: false, resolution: "2K" }).success, true);
  for (const fields of [{ steps: 7 }, { steps: 101 }, { cfg: 0.5 }, { cfg: 11 }, { sampler: "dpmpp" }, { referenceImages: ["a.png"] }, { mask: "m.png" }, { strength: 50 }]) {
    assert.equal(generateImageRequestSchema.safeParse({ ...base, ...fields }).success, false, JSON.stringify(fields));
  }
  assert.equal(generateImageRequestSchema.safeParse({ provider: "comfyui", model: "krea2", prompt: "x", steps: 20 }).success, false);
});

test("the moss checkpoint catalog lists every diffusion model with moss in its filename", async () => {
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async () => new Response(JSON.stringify({ UNETLoader: { input: { required: { unet_name: [[
    "krea2-turbo.safetensors", "moss-image-base.safetensors", "moss-other.safetensors",
    "moss-finetune.safetensors", "mosspath/other.safetensors", "sub\\moss-custom.safetensors"], {}] } } } }))) as typeof fetch;
  try {
    const catalog = await listComfyCheckpoints("moss");
    assert.equal(catalog.modelFamily, "moss");
    assert.deepEqual(catalog.checkpoints, ["moss-finetune.safetensors", "moss-image-base.safetensors",
      "moss-other.safetensors", "sub\\moss-custom.safetensors"]);
    assert.equal(await resolveComfyCheckpoint("moss", "sub/moss-custom.safetensors"), "sub\\moss-custom.safetensors");
    await assert.rejects(() => resolveComfyCheckpoint("moss", "krea2-turbo.safetensors"), /not available/);
  } finally { globalThis.fetch = realFetch; }
});
