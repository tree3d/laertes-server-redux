import assert from "node:assert/strict";
import { test } from "node:test";
import sharp from "sharp";
import { generateImageRequestSchema } from "../../../schemas/generate-image.js";
import { comfyuiImageRequestSchema } from "../schema.js";
import { comfyuiProvider } from "../provider.js";
import { buildKrea2InpaintWorkflow, computeInpaintStepSplit, finishInpaint, prepareInpaint } from "../inpaint.js";
import { useEnvCheckpoints } from "./env-checkpoints.js";

useEnvCheckpoints();

const uri = (bytes: Buffer) => `data:image/png;base64,${bytes.toString("base64")}`;
const logger = { info() {}, warn() {}, error() {} };

async function fixture() {
  const width = 83, height = 61;
  const raw = Buffer.alloc(width * height * 4);
  const maskRaw = Buffer.alloc(width * height);
  const alphaRaw = Buffer.alloc(width * height * 4, 255);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      raw[i * 4] = x; raw[i * 4 + 1] = y; raw[i * 4 + 2] = x + y; raw[i * 4 + 3] = x < 3 ? 0 : 255;
      const selected = x >= 20 && x < 50 && y >= 10 && y < 45;
      maskRaw[i] = selected ? 255 : 0;
      alphaRaw[i * 4 + 3] = maskRaw[i];
    }
  }
  const [source, mask, alphaMask] = await Promise.all([
    sharp(raw, { raw: { width, height, channels: 4 } }).png().toBuffer(),
    sharp(maskRaw, { raw: { width, height, channels: 1 } }).png().toBuffer(),
    sharp(alphaRaw, { raw: { width, height, channels: 4 } }).png().toBuffer(),
  ]);
  const input = comfyuiImageRequestSchema.parse({ provider: "comfyui", model: "krea2-inpaint", prompt: "refine the sketch with clean shading",
    referenceImages: [uri(source)], strength: 30, seed: 11, feather: 0 });
  return { input, source, mask, alphaMask, maskRaw, width, height };
}

const green = (width: number, height: number) => sharp({ create: { width, height, channels: 4, background: "#00ff00" } }).png().toBuffer();

test("inpaint accepts a base, prompt and strength with or without a mask", () => {
  const candidate = { provider: "comfyui", model: "krea2-inpaint", prompt: "refine", n: 1,
    referenceImages: ["sketch.png"], strength: 30, feather: 0 };
  assert.equal(generateImageRequestSchema.parse(candidate).model, "krea2-inpaint");
  assert.equal(generateImageRequestSchema.parse({ ...candidate, mask: "mask.png" }).model, "krea2-inpaint");
  for (const fields of [{ referenceImages: [] }, { referenceImages: ["a", "b"] }, { strength: 0 }, { strength: 101 },
    { strength: 20.5 }, { feather: 1.5 }, { resolution: "2K" }, { aspectRatio: "16:9" }, { cropPadding: 0.3 }]) {
    assert.equal(generateImageRequestSchema.safeParse({ ...candidate, ...fields }).success, false);
  }
  for (const model of ["krea2", "moss"]) {
    assert.equal(generateImageRequestSchema.safeParse({ ...candidate, model, mask: "mask.png" }).success, false);
  }
});

test("strength uses the proven sigma split, always retaining at least three real sampling steps", () => {
  const cases = [[100, 8, 0], [90, 8, 1], [50, 8, 4], [35, 8, 5], [25, 12, 9], [10, 30, 27], [1, 66, 63]];
  for (const [strength, steps, splitStep] of cases) assert.deepEqual(computeInpaintStepSplit(strength), { steps, splitStep });
  for (let strength = 1; strength <= 100; strength++) {
    const { steps, splitStep } = computeInpaintStepSplit(strength);
    assert.ok(steps <= 66 && steps - splitStep >= 3);
  }
});

test("whole-image input is padded to 16px without shifting or resampling any source pixel", async () => {
  const { input, source, width, height } = await fixture();
  const prepared = await prepareInpaint(input);
  assert.deepEqual([prepared.alignedWidth, prepared.alignedHeight], [96, 64]);
  const original = await sharp(source).ensureAlpha().raw().toBuffer();
  const cropped = await sharp(prepared.sourceImage).extract({ left: 0, top: 0, width, height }).ensureAlpha().raw().toBuffer();
  assert.deepEqual(cropped, original);
  assert.equal(prepared.hasMask, false);
  const mask = await sharp(prepared.maskImage).removeAlpha().greyscale().raw().toBuffer();
  assert.equal(mask.length, 96 * 64);
  assert.ok(mask.every((value) => value === 255));
});

test("masked inputs preserve coordinates for both grayscale and inverted alpha masks", async () => {
  const { input, mask, alphaMask, maskRaw, width, height } = await fixture();
  for (const image of [mask, alphaMask]) {
    const prepared = await prepareInpaint({ ...input, mask: uri(image) });
    assert.equal(prepared.hasMask, true);
    assert.deepEqual(prepared.maskPixels, maskRaw);
    const sent = await sharp(prepared.maskImage).extract({ left: 0, top: 0, width, height }).removeAlpha().greyscale().raw().toBuffer();
    assert.deepEqual(sent, maskRaw);
  }
});

test("full-image graph retains VAE/noise/sigma sampling and returns an unshrunk full decode", async () => {
  const { input } = await fixture();
  const prepared = await prepareInpaint(input);
  const workflow = await buildKrea2InpaintWorkflow(input, 99, prepared);
  assert.equal(workflow["4"].class_type, "DifferentialDiffusion");
  assert.equal(workflow["10"].class_type, "SetLatentNoiseMask");
  assert.deepEqual(workflow["14"].inputs.sigmas, ["13", 0]);
  assert.deepEqual(workflow["17"].inputs.sigmas, ["14", 1]);
  assert.equal(workflow["13"].inputs.denoise, 1);
  assert.deepEqual([workflow["13"].inputs.steps, workflow["14"].inputs.step], [10, 7]);
  assert.equal(workflow["11"].inputs.amount, 1);
  assert.equal(workflow["15"].inputs.noise_seed, 99);
  assert.equal(workflow["8"].inputs.text, input.prompt);
  assert.deepEqual(workflow["23"].inputs.images, ["18", 0]);
  assert.equal(workflow["21"], undefined);
  for (const node of Object.values(workflow)) {
    for (const value of Object.values(node.inputs)) if (Array.isArray(value)) assert.ok(workflow[value[0]], `dangling link ${value[0]}`);
  }
});

test("masked graph preserves the expand, color-match, shrink and cutout chain", async () => {
  const { input, mask } = await fixture();
  const prepared = await prepareInpaint({ ...input, mask: uri(mask), feather: 8 });
  const workflow = await buildKrea2InpaintWorkflow({ ...input, mask: uri(mask), feather: 8 }, 99, prepared);
  assert.equal(workflow["7"].inputs.grow, 5);
  assert.equal(workflow["7"].inputs.blur, 8);
  assert.equal(workflow["21"].inputs.blur, 8);
  assert.equal(workflow["19"].class_type, "INPAINT_ColorMatch");
  assert.equal(workflow["22"].class_type, "ETN_ApplyMaskToImage");
  assert.deepEqual(workflow["23"].inputs.images, ["22", 0]);
  assert.equal(workflow["24"], undefined);
  for (const node of Object.values(workflow)) {
    for (const value of Object.values(node.inputs)) if (Array.isArray(value)) assert.ok(workflow[value[0]], `dangling link ${value[0]}`);
  }
});

test("masked final output is full-size and preserves all unselected RGBA pixels at feather zero", async () => {
  const { input, source, mask, maskRaw, width, height } = await fixture();
  const prepared = await prepareInpaint({ ...input, mask: uri(mask) });
  // Deliberately return alpha everywhere; the gateway must still honor exact mask boundaries.
  const final = await finishInpaint(prepared, await green(prepared.alignedWidth, prepared.alignedHeight), 0);
  const before = await sharp(source).ensureAlpha().raw().toBuffer();
  const after = await sharp(final).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  assert.deepEqual([after.info.width, after.info.height], [width, height]);
  for (let i = 0; i < width * height; i++) {
    assert.deepEqual(after.data.subarray(i * 4, i * 4 + 4), maskRaw[i] ? Buffer.from([0, 255, 0, 255]) : before.subarray(i * 4, i * 4 + 4));
  }
});

test("no mask and all-white mask both refine the entire canvas, including its edges", async () => {
  const { input, width, height } = await fixture();
  for (const fields of [{}, { mask: uri(await green(width, height)) , maskChannel: "alpha" as const }]) {
    const prepared = await prepareInpaint({ ...input, ...fields });
    assert.equal(prepared.hasMask, false);
    const final = await finishInpaint(prepared, await green(prepared.alignedWidth, prepared.alignedHeight), 8);
    const after = await sharp(final).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    assert.deepEqual([after.info.width, after.info.height], [width, height]);
    for (let i = 0; i < width * height; i++) assert.deepEqual(after.data.subarray(i * 4, i * 4 + 4), Buffer.from([0, 255, 0, 255]));
  }
});

test("explicitly empty masks, mismatched dimensions and non-cutout results are rejected", async () => {
  const { input, mask } = await fixture();
  const empty = await sharp({ create: { width: 83, height: 61, channels: 4, background: "#00000000" } }).png().toBuffer();
  await assert.rejects(prepareInpaint({ ...input, mask: uri(empty) }), /mask is empty.*omit mask/);
  await assert.rejects(prepareInpaint({ ...input, mask: uri(await green(32, 32)) }), /dimensions must match/);
  const prepared = await prepareInpaint({ ...input, mask: uri(mask) });
  await assert.rejects(finishInpaint(prepared, await green(32, 32), 0), /unexpected dimensions/);
  const opaque = await sharp(await green(prepared.alignedWidth, prepared.alignedHeight)).removeAlpha().png().toBuffer();
  await assert.rejects(finishInpaint(prepared, opaque, 0), /no alpha cutout/);
});

test("provider submits independent inpaint jobs and returns final canvases", async () => {
  const { input, width, height } = await fixture();
  const originalFetch = globalThis.fetch;
  const seeds: number[] = [];
  globalThis.fetch = async (url, init) => {
    const endpoint = new URL(String(url));
    if (endpoint.pathname === "/prompt") {
      const workflow = JSON.parse(String(init?.body)).prompt;
      seeds.push(workflow["15"].inputs.noise_seed);
      assert.equal(workflow["11"].inputs.amount, 1);
      assert.deepEqual([workflow["13"].inputs.steps, workflow["14"].inputs.step], [10, 7]);
      return new Response(JSON.stringify({ prompt_id: `inpaint-${seeds.length}` }));
    }
    if (endpoint.pathname.startsWith("/history/")) return new Response(JSON.stringify({ [`inpaint-${seeds.length}`]: {
      status: { completed: true, status_str: "success" }, outputs: { "23": { images: [{ filename: "inpaint.png", type: "temp" }] } },
    } }));
    assert.equal(endpoint.pathname, "/view");
    return new Response(new Uint8Array(await green(96, 64)), { headers: { "Content-Type": "image/png" } });
  };
  try {
    const images = await comfyuiProvider.generate({ ...input, n: 2 }, { logger });
    assert.deepEqual(seeds, [11, 12]);
    for (const image of images) {
      const meta = await sharp(Buffer.from(image.base64!, "base64")).metadata();
      assert.equal(image.mimeType, "image/png");
      assert.deepEqual([meta.width, meta.height], [width, height]);
    }
  } finally { globalThis.fetch = originalFetch; }
});
