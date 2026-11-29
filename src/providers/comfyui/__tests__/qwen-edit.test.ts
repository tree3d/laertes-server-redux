import assert from "node:assert/strict";
import { test } from "node:test";
import sharp from "sharp";
import { config } from "../../../config.js";
import { generateImageRequestSchema } from "../../../schemas/generate-image.js";
import { listComfyLoras } from "../loras.js";
import { stitchMaskedEdit } from "../masked-edit.js";
import { comfyuiProvider } from "../provider.js";
import { buildQwenEditWorkflow, prepareQwenEdit } from "../qwen-edit.js";
import { comfyuiImageRequestSchema } from "../schema.js";
import { useEnvCheckpoints } from "./env-checkpoints.js";

useEnvCheckpoints();

const uri = (bytes: Buffer) => `data:image/png;base64,${bytes.toString("base64")}`;
const logger = { info() {}, warn() {}, error() {} };
const json = (value: unknown) => new Response(JSON.stringify(value), { headers: { "Content-Type": "application/json" } });
const green = (width: number, height: number) => sharp({ create: { width, height, channels: 4, background: "#00ff00" } }).png().toBuffer();

async function fixture() {
  const width = 1027, height = 769;
  const pixels = Buffer.alloc(width * height * 4);
  const maskPixels = Buffer.alloc(width * height);
  const alpha = Buffer.alloc(width * height * 4, 255);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = y * width + x;
    pixels[i * 4] = x % 256; pixels[i * 4 + 1] = y % 256; pixels[i * 4 + 2] = (x + y) % 256; pixels[i * 4 + 3] = x < 10 ? 0 : 255;
    maskPixels[i] = x >= 400 && x < 550 && y >= 300 && y < 430 ? 255 : 0;
    alpha[i * 4 + 3] = maskPixels[i]; // White RGB everywhere: selection is alpha.
  }
  const source = await sharp(pixels, { raw: { width, height, channels: 4 } }).png().toBuffer();
  const mask = await sharp(maskPixels, { raw: { width, height, channels: 1 } }).png().toBuffer();
  const alphaMask = await sharp(alpha, { raw: { width, height, channels: 4 } }).png().toBuffer();
  const input = comfyuiImageRequestSchema.parse({ provider: "comfyui", model: "qwen21-edit", prompt: "Refine the selected object", referenceImages: [uri(source)], mask: uri(mask), feather: 0, seed: 42 });
  return { input, source, mask, alphaMask, pixels, maskPixels, width, height };
}

test("Qwen 2.1 edit validates base/reference/mask inputs without accepting inpaint knobs", () => {
  const candidate = { provider: "comfyui", model: "qwen21-edit", prompt: "edit", n: 1, referenceImages: ["base.png", "ref.png"], mask: "mask.png", checkpoint: "qwen-image-2.1-bf16.safetensors" };
  assert.equal(generateImageRequestSchema.parse(candidate).model, "qwen21-edit");
  assert.equal(generateImageRequestSchema.parse({ ...candidate, mask: undefined, referenceImages: ["base.png"] }).model, "qwen21-edit");
  for (const fields of [{ referenceImages: [] }, { referenceImages: ["a", "b", "c"] }, { strength: 30 }, { resolution: "1K" }, { aspectRatio: "1:1" }, { quality: "high" }, { model: "qwen21" }]) {
    assert.equal(generateImageRequestSchema.safeParse({ ...candidate, ...fields }).success, false);
  }
  for (const model of ["krea2", "krea2-inpaint"]) assert.equal(generateImageRequestSchema.safeParse({ ...candidate, model }).success, false);
});

test("Qwen uses its own LoRA family and never offers Krea2 or legacy qwen folders", async () => {
  const original = globalThis.fetch;
  globalThis.fetch = async () => json(["qwen21\\style.safetensors", "krea2\\detail.safetensors", "qwen\\legacy.safetensors"]);
  try { assert.deepEqual((await listComfyLoras("qwen21-edit")).loras, ["qwen21\\style.safetensors"]); }
  finally { globalThis.fetch = original; }
});

test("masked Qwen crop uses 32px alignment and preserves the complete source outside grayscale or alpha selections", async () => {
  const f = await fixture();
  for (const mask of [f.mask, f.alphaMask]) {
    const prepared = await prepareQwenEdit({ ...f.input, mask: uri(mask) });
    const { edit } = prepared;
    assert.equal(edit.processingWidth % 32, 0); assert.equal(edit.processingHeight % 32, 0);
    assert.ok(edit.processingWidth <= 1024 && edit.processingHeight <= 1024);
    const bytes = await stitchMaskedEdit(edit, await green(edit.processingWidth, edit.processingHeight), 0);
    const metadata = await sharp(bytes).metadata();
    assert.deepEqual([metadata.width, metadata.height], [f.width, f.height]);
    const result = await sharp(bytes).ensureAlpha().raw().toBuffer();
    for (let i = 0; i < f.maskPixels.length; i++) {
      if (!f.maskPixels[i]) assert.deepEqual(result.subarray(i * 4, i * 4 + 4), f.pixels.subarray(i * 4, i * 4 + 4));
      else assert.deepEqual([...result.subarray(i * 4, i * 4 + 4)], [0, 255, 0, 255]);
    }
  }
});

test("mask omission edits the full odd-size canvas, including edges, and empty masks remain errors", async () => {
  const { input, width, height } = await fixture();
  const prepared = await prepareQwenEdit({ ...input, mask: undefined });
  const result = await stitchMaskedEdit(prepared.edit, await green(prepared.edit.processingWidth, prepared.edit.processingHeight), 0);
  const decoded = await sharp(result).raw().toBuffer({ resolveWithObject: true });
  assert.deepEqual([decoded.info.width, decoded.info.height], [width, height]);
  for (let i = 0; i < decoded.data.length; i += 4) assert.deepEqual([...decoded.data.subarray(i, i + 4)], [0, 255, 0, 255]);
  const empty = await sharp({ create: { width, height, channels: 3, background: "#000000" } }).png().toBuffer();
  await assert.rejects(prepareQwenEdit({ ...input, mask: uri(empty) }), /mask is empty/);
  await assert.rejects(prepareQwenEdit({ ...input, mask: uri(await green(64, 64)) }), /dimensions must match/);
});

test("Qwen graph retains its reference encoder latent, cache and 25-step sampler without example files or dangling links", async () => {
  const f = await fixture();
  const input = { ...f.input, loras: [{ name: "qwen21/detail.safetensors", strength: 0.5 }], checkpoint: "qwen-image-2.1-Q8.gguf" };
  const prepared = await prepareQwenEdit({ ...input, referenceImages: [...input.referenceImages!, uri(await green(83, 61))] });
  const workflow = await buildQwenEditWorkflow(input, 77, prepared);
  assert.equal(workflow["459:451"].class_type, "GGUFLoaderKJ");
  assert.equal(workflow["459:451"].inputs.model_name, input.checkpoint);
  assert.equal(workflow["459:458"].inputs.seed, 77);
  assert.equal(workflow["459:458"].inputs.steps, 25);
  assert.equal(workflow["459:458"].inputs.sampler_name, "euler");
  assert.equal(workflow["459:458"].inputs.scheduler, "simple");
  assert.equal(workflow["459:458"].inputs.cfg, 1);
  assert.equal(workflow["459:458"].inputs.denoise, 1);
  assert.deepEqual(workflow["459:458"].inputs.latent_image, ["459:474", 2]);
  assert.deepEqual(workflow["459:469"].inputs.model, ["gateway_lora_1", 0]);
  assert.deepEqual(workflow["459:474"].inputs.clip, ["gateway_lora_1", 1]);
  assert.deepEqual(workflow["459:474"].inputs["images.image_1"], ["470", 0]);
  assert.deepEqual(workflow["459:474"].inputs["images.image_2"], ["qwen_reference_2", 0]);
  assert.equal(workflow["459:474"].inputs.resolution, 0);
  assert.equal(workflow["459:474"].inputs.negative_prompt, "");
  assert.equal(workflow["470"].class_type, "ETN_LoadImageBase64");
  assert.equal(workflow["461"].class_type, "PreviewImage");
  assert.deepEqual(workflow["461"].inputs.images, ["459:457", 0]);
  for (const id of ["472", "475", "459:456", "459:468", "459:470"]) assert.equal(workflow[id], undefined);
  const done = new Set<string>(), active = new Set<string>();
  function visit(id: string) {
    assert.ok(workflow[id]); assert.ok(!active.has(id), `cycle at ${id}`);
    if (done.has(id)) return;
    active.add(id);
    for (const value of Object.values(workflow[id].inputs)) if (Array.isArray(value) && value.length === 2) visit(value[0]);
    active.delete(id); done.add(id);
  }
  for (const id of Object.keys(workflow)) visit(id);
});

test("explicit Qwen checkpoint wins over its environment default without using Krea2 loader settings", async () => {
  const previous = config.comfyuiQwen21Unet; config.comfyuiQwen21Unet = "qwenImage21_env.safetensors";
  try {
    const { input } = await fixture(); const prepared = await prepareQwenEdit(input);
    const defaults = await buildQwenEditWorkflow(input, 42, prepared);
    assert.equal(defaults["459:451"].inputs.unet_name, config.comfyuiQwen21Unet);
    const explicit = await buildQwenEditWorkflow({ ...input, checkpoint: "qwenImage21_chosen.safetensors" }, 42, prepared);
    assert.equal(explicit["459:451"].inputs.unet_name, "qwenImage21_chosen.safetensors");
    assert.equal(explicit["459:474"].inputs["images.image_2"], undefined);
  } finally { config.comfyuiQwen21Unet = previous; }
});

test("Qwen provider returns full canvases for independent seed-wrapped jobs and reads only its final preview", async () => {
  const { input, width, height } = await fixture();
  const prepared = await prepareQwenEdit(input);
  const output = await green(prepared.edit.processingWidth, prepared.edit.processingHeight);
  const original = globalThis.fetch;
  let submits = 0; const seeds: unknown[] = [];
  globalThis.fetch = async (url, init) => {
    const endpoint = new URL(String(url));
    if (endpoint.pathname === "/prompt") {
      const graph = JSON.parse(String(init?.body)).prompt;
      assert.equal(graph["459:474"].inputs.prompt, input.prompt);
      seeds.push(graph["459:458"].inputs.seed);
      return json({ prompt_id: `qwen-${++submits}` });
    }
    if (endpoint.pathname.startsWith("/history/")) return json({ [endpoint.pathname.split("/").at(-1)!]: {
      status: { completed: true }, outputs: { "461": { images: [{ filename: "final.png", type: "temp" }] }, "other": { images: [{ filename: "other.png" }] } },
    } });
    assert.equal(endpoint.pathname, "/view"); assert.equal(endpoint.searchParams.get("filename"), "final.png");
    return new Response(output, { headers: { "Content-Type": "image/png" } });
  };
  try {
    const images = await comfyuiProvider.generate({ ...input, n: 2, seed: 2 ** 32 - 1 }, { logger });
    assert.deepEqual(seeds, [2 ** 32 - 1, 0]); assert.equal(images.length, 2);
    for (const image of images) {
      assert.equal(image.mimeType, "image/png");
      const metadata = await sharp(Buffer.from(image.base64!, "base64")).metadata();
      assert.deepEqual([metadata.width, metadata.height], [width, height]);
    }
    globalThis.fetch = async (url) => new URL(String(url)).pathname === "/prompt" ? json({ prompt_id: "missing" })
      : json({ missing: { status: { completed: true }, outputs: { other: { images: [{ filename: "wrong.png" }] } } } });
    await assert.rejects(comfyuiProvider.generate(input, { logger }), /no final Qwen 2.1 image/);
  } finally { globalThis.fetch = original; }
});
