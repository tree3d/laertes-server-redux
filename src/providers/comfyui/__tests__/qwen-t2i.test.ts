import assert from "node:assert/strict";
import { test } from "node:test";
import { generateImageRequestSchema } from "../../../schemas/generate-image.js";
import { comfyuiImageRequestSchema } from "../schema.js";
import { buildQwenT2iWorkflow } from "../provider.js";

const parse = (extra: Record<string, unknown> = {}) =>
  comfyuiImageRequestSchema.parse({ provider: "comfyui", model: "qwen21", prompt: "a red bicycle", ...extra });

test("qwen21 text-to-image follows its graph and 1K/2K/4K megapixel sizes", async () => {
  const w = await buildQwenT2iWorkflow(parse(), 9);
  assert.equal(w["459:451"].inputs.unet_name, ""); // the repo ships no main model
  assert.equal(w["459:453"].inputs.type, "qwen_image");
  assert.equal(w["459:454"].inputs.vae_name, "texture_fix_vae_for_qwen_image_2.1_bf16.safetensors");
  assert.equal(w["459:452"].inputs.prompt, "a red bicycle");
  assert.equal(w["459:452"].inputs.resolution, 1024);
  assert.equal(w["459:458"].inputs.seed, 9);
  assert.equal(w["459:458"].inputs.steps, 25);
  assert.equal(w["459:458"].inputs.cfg, 1);
  assert.equal(w["459:458"].inputs.sampler_name, "euler");
  assert.equal(w["459:456"].class_type, "EmptyLatentImage");
  assert.deepEqual([w["459:456"].inputs.width, w["459:456"].inputs.height], [1016, 1016]);
  assert.deepEqual(w["461"].inputs.images, ["459:457", 0]);
  assert.equal(w["13"], undefined);
  const wide = await buildQwenT2iWorkflow(parse({ resolution: "2K", aspectRatio: "16:9" }), 1);
  assert.deepEqual([wide["459:456"].inputs.width, wide["459:456"].inputs.height], [1928, 1088]);
  for (const node of Object.values(w)) for (const v of Object.values(node.inputs)) {
    if (Array.isArray(v) && v.length === 2 && typeof v[0] === "string") assert.ok(w[v[0]], `dangling link ${v[0]}`);
  }
});

test("qwen21 checkpoint and LoRAs go on the loader and encoder before cache-free sampling", async () => {
  const w = await buildQwenT2iWorkflow(parse({ checkpoint: "qwen-image-2.1-alt.safetensors",
    loras: [{ name: "qwen21/a.safetensors", strength: 0.7 }] }), 1);
  assert.equal(w["459:451"].inputs.unet_name, "qwen-image-2.1-alt.safetensors");
  assert.deepEqual(w["gateway_lora_1"].inputs.model, ["459:451", 0]);
  assert.deepEqual(w["gateway_lora_1"].inputs.clip, ["459:453", 0]);
  assert.deepEqual(w["459:458"].inputs.model, ["gateway_lora_1", 0]);
  assert.deepEqual(w["459:452"].inputs.clip, ["gateway_lora_1", 1]);
});

test("qwen21 is text-to-image only", () => {
  const base = { provider: "comfyui", model: "qwen21", prompt: "x" };
  assert.equal(generateImageRequestSchema.safeParse({ ...base, resolution: "2K", aspectRatio: "4:5" }).success, true);
  for (const f of [{ referenceImages: ["a.png"] }, { mask: "m.png" }, { strength: 30 }, { steps: 20 }, { feather: 2 }]) {
    assert.equal(generateImageRequestSchema.safeParse({ ...base, ...f }).success, false, JSON.stringify(f));
  }
});
