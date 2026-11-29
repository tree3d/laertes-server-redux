import assert from "node:assert/strict";
import { test } from "node:test";
import sharp from "sharp";
import { generateImageRequestSchema } from "../../../schemas/generate-image.js";
import { comfyuiImageRequestSchema } from "../schema.js";
import { buildSdxlInpaintWorkflow, computeInpaintStepSplit, prepareInpaint } from "../inpaint.js";
import { listComfyCheckpoints, resolveComfyCheckpoint } from "../checkpoints.js";

const uri = (bytes: Buffer) => `data:image/png;base64,${bytes.toString("base64")}`;

async function fixture(extra: Record<string, unknown> = {}) {
  const width = 83, height = 61;
  const source = await sharp({ create: { width, height, channels: 4, background: "#808080" } }).png().toBuffer();
  const maskRaw = Buffer.alloc(width * height);
  for (let y = 10; y < 45; y++) for (let x = 20; x < 50; x++) maskRaw[y * width + x] = 255;
  const mask = await sharp(maskRaw, { raw: { width, height, channels: 1 } }).png().toBuffer();
  const input = comfyuiImageRequestSchema.parse({ provider: "comfyui", model: "sdxl-inpaint", prompt: "clean lineart",
    referenceImages: [uri(source)], strength: 60, seed: 5, feather: 8, checkpoint: "anima-turbo/turbo-a.safetensors", ...extra });
  return { input, mask };
}

test("sdxl strength uses the base-10 sigma split with at least three real steps", () => {
  const cases = [[100, 10, 0], [90, 10, 1], [60, 10, 4], [35, 10, 6], [25, 10, 7], [20, 15, 12], [10, 30, 27], [1, 66, 63]];
  for (const [strength, steps, splitStep] of cases) assert.deepEqual(computeInpaintStepSplit(strength, 10), { steps, splitStep });
  for (let strength = 1; strength <= 100; strength++) {
    const { steps, splitStep } = computeInpaintStepSplit(strength, 10);
    assert.ok(steps <= 66 && steps - splitStep >= 3);
  }
});

test("sdxl-inpaint validates its contract across the request schema", () => {
  const base = { provider: "comfyui", model: "sdxl-inpaint", prompt: "x", referenceImages: ["a.png"], strength: 50 };
  assert.equal(generateImageRequestSchema.safeParse(base).success, true);
  assert.equal(generateImageRequestSchema.safeParse({ ...base, mask: "m.png", feather: 4 }).success, true);
  for (const fields of [{ referenceImages: [] }, { strength: 0 }, { strength: 101 }, { feather: 1.5 }, { resolution: "2K" },
    { aspectRatio: "1:1" }, { cropPadding: 0.2 }]) {
    assert.equal(generateImageRequestSchema.safeParse({ ...base, ...fields }).success, false, JSON.stringify(fields));
  }
  assert.equal(generateImageRequestSchema.safeParse({ ...base, checkpoint: "illustrious/sdxl-a.safetensors" }).success, true);
  assert.equal(generateImageRequestSchema.safeParse({ ...base, model: "krea2", referenceImages: undefined, strength: 50 }).success, false);
});

test("masked sdxl graph sets sigma split, prompt, seed and feather, and pads to multiples of 16", async () => {
  const { input, mask } = await fixture();
  const prepared = await prepareInpaint({ ...input, mask: uri(mask) });
  assert.equal(prepared.alignedWidth, 96);
  assert.equal(prepared.alignedHeight, 64);
  const workflow = await buildSdxlInpaintWorkflow({ ...input, strength: 35 }, 99, prepared);
  assert.equal(workflow["1"].class_type, "CheckpointLoaderSimple");
  assert.equal(workflow["1"].inputs.ckpt_name, "anima-turbo/turbo-a.safetensors");
  assert.equal(workflow["12"].class_type, "BasicGuider");
  assert.equal(workflow["8"].inputs.text, "masterpiece, best quality, score_7, clean lineart");
  assert.equal(workflow["15"].inputs.noise_seed, 99);
  assert.equal(workflow["13"].inputs.steps, 10);
  assert.equal(workflow["14"].inputs.step, 6);
  assert.equal(workflow["11"].inputs.amount, 1);
  assert.equal(workflow["7"].inputs.blur, 8);
  assert.deepEqual(workflow["23"].inputs.images, ["22", 0]);
});

test("full-image sdxl refinement bypasses the seam nodes and leaves a valid graph", async () => {
  const { input } = await fixture();
  const prepared = await prepareInpaint(input);
  assert.equal(prepared.hasMask, false);
  const workflow = await buildSdxlInpaintWorkflow(input, 1, prepared);
  assert.deepEqual(workflow["23"].inputs.images, ["18", 0]);
  for (const id of ["7", "19", "20", "21", "22"]) assert.equal(workflow[id], undefined);
  for (const node of Object.values(workflow)) {
    for (const value of Object.values(node.inputs)) {
      if (Array.isArray(value) && value.length === 2 && typeof value[0] === "string") assert.ok(workflow[value[0]], `dangling link to ${value[0]}`);
    }
  }
});

test("sdxl LoRAs chain on the checkpoint's MODEL and CLIP outputs", async () => {
  const { input } = await fixture({ loras: [{ name: "sdxl/a.safetensors", strength: 0.5 }, { name: "sdxl/b.safetensors", strength: 0 }] });
  const workflow = await buildSdxlInpaintWorkflow(input, 1, await prepareInpaint(input));
  assert.deepEqual(workflow["gateway_lora_1"].inputs.model, ["1", 0]);
  assert.deepEqual(workflow["gateway_lora_1"].inputs.clip, ["2", 0]);
  assert.deepEqual(workflow["gateway_lora_2"].inputs.model, ["gateway_lora_1", 0]);
  assert.equal(workflow["gateway_lora_2"].inputs.strength_model, 0);
  assert.deepEqual(workflow["4"].inputs.model, ["gateway_lora_2", 0]);
  assert.deepEqual(workflow["8"].inputs.clip, ["gateway_lora_2", 1]);
  assert.deepEqual(workflow["9"].inputs.vae, ["3", 0]);
});

test("each profile folder selects its own graph, guider, steps and loaders", async () => {
  const cases: Record<string, { loader: string; guider: string; steps: number; sampler: string }> = {
    "anima-turbo/turbo-a.safetensors": { loader: "CLIPLoader", guider: "BasicGuider", steps: 10, sampler: "er_sde" },
    "anima\\nested\\regular-b.safetensors": { loader: "CLIPLoader", guider: "CFGGuider", steps: 30, sampler: "er_sde" },
    "illustrious/sdxl-a.safetensors": { loader: "none", guider: "CFGGuider", steps: 20, sampler: "euler_ancestral" },
  }; // MOSS has its own tests
  for (const checkpoint of Object.keys(cases)) {
    const { input } = await fixture({ checkpoint, strength: 100 });
    const workflow = await buildSdxlInpaintWorkflow(input, 1, await prepareInpaint(input));
    const want = cases[checkpoint];
    assert.equal(workflow["1"].inputs.ckpt_name, checkpoint);
    assert.equal(workflow["12"].class_type, want.guider, checkpoint);
    assert.equal(workflow["13"].inputs.steps, want.steps, checkpoint);
    assert.equal(workflow["16"].inputs.sampler_name, want.sampler, checkpoint);
    assert.equal(workflow["2"]?.class_type ?? "none", want.loader, checkpoint);
    if (want.loader === "none") assert.deepEqual(workflow["8"].inputs.clip, ["1", 1]);
    else assert.deepEqual(workflow["8"].inputs.clip, ["2", 0]);
    if (want.guider === "CFGGuider") {
      assert.ok(Number(workflow["12"].inputs.cfg) > 1);
      assert.equal(workflow[(workflow["12"].inputs.negative as string[])[0]].class_type, "CLIPTextEncode");
    }
  }
});

test("strength splits each profile's own base schedule", async () => {
  const { input } = await fixture({ checkpoint: "anima/regular-b.safetensors", strength: 50 });
  const workflow = await buildSdxlInpaintWorkflow(input, 1, await prepareInpaint(input));
  assert.equal(workflow["13"].inputs.steps, 30);
  assert.equal(workflow["14"].inputs.step, 15);
});

test("a checkpoint outside the profile folders is rejected, and there is no built-in default", async () => {
  for (const checkpoint of ["root.safetensors", "other/x.safetensors", "anima-turbo.safetensors"]) {
    const { input } = await fixture({ checkpoint });
    await assert.rejects(async () => buildSdxlInpaintWorkflow(input, 1, await prepareInpaint(input)), /not in an sdxl-inpaint profile folder/);
  }
  const { input: plain } = await fixture({ checkpoint: undefined });
  await assert.rejects(async () => buildSdxlInpaintWorkflow(plain, 1, await prepareInpaint(plain)), /needs a checkpoint/);
});

test("the sdxl checkpoint catalog is read live: every file in a profile folder, from the loader that profile needs", async () => {
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string) => new Response(JSON.stringify(String(url).endsWith("/UNETLoader")
    ? { UNETLoader: { input: { required: { unet_name: [["moss\\new-moss.safetensors", "moss-root.safetensors", "anima/in-unet.safetensors"], {}] } } } }
    : { CheckpointLoaderSimple: { input: { required: {
      ckpt_name: [["illustrious\\added-today.safetensors", "anima-turbo/turbo-a.safetensors", "anima/sub/regular.safetensors",
        "root.safetensors", "sd15/old.safetensors", "moss/in-checkpoints.safetensors"], {}] } } } }))) as typeof fetch;
  try {
    const catalog = await listComfyCheckpoints("sdxl-inpaint");
    assert.deepEqual(catalog.checkpoints, ["anima-turbo/turbo-a.safetensors", "anima/sub/regular.safetensors",
      "illustrious\\added-today.safetensors", "moss\\new-moss.safetensors"]);
    assert.equal(catalog.modelFamily, "sdxl");
    assert.equal(await resolveComfyCheckpoint("sdxl-inpaint", "moss/new-moss.safetensors"), "moss\\new-moss.safetensors");
    await assert.rejects(() => resolveComfyCheckpoint("sdxl-inpaint", "moss/in-checkpoints.safetensors"), /not available/);
    await assert.rejects(() => resolveComfyCheckpoint("sdxl-inpaint", "root.safetensors"), /not available/);
  } finally { globalThis.fetch = realFetch; }
});

test("MOSS runs through UNETLoader with the required 4-step LoRA, AuraFlow shift and the split sigma schedule", async () => {
  const { input } = await fixture({ checkpoint: "moss/moss-a.safetensors", strength: 60, prompt: "a red scarf" });
  const workflow = await buildSdxlInpaintWorkflow(input, 1, await prepareInpaint(input));
  assert.equal(workflow["1"].class_type, "UNETLoader");
  assert.equal(workflow["1"].inputs.unet_name, "moss/moss-a.safetensors");
  assert.equal(workflow["2"].inputs.type, "moss_image");
  assert.equal(workflow["25"].class_type, "LoraLoaderModelOnly");
  assert.equal(workflow["25"].inputs.lora_name, "moss\\moss_image_sft_4step_v2.0.safetensors");
  assert.equal(workflow["25"].inputs.strength_model, 1);
  assert.deepEqual(workflow["26"].inputs.model, ["25", 0]);
  assert.deepEqual(workflow["4"].inputs.model, ["26", 0]);
  assert.equal(workflow["12"].class_type, "BasicGuider");
  assert.equal(workflow["8"].inputs.text, "a red scarf");
  // base 4, strength 60 -> 2 remaining < 3, so the schedule grows to 5 steps with split 2
  assert.equal(workflow["13"].inputs.steps, 5);
  assert.equal(workflow["14"].inputs.step, 2);
  const full = await fixture({ checkpoint: "moss/moss-a.safetensors", strength: 100 });
  const w100 = await buildSdxlInpaintWorkflow(full.input, 1, await prepareInpaint(full.input));
  assert.equal(w100["13"].inputs.steps, 4);
  assert.equal(w100["14"].inputs.step, 0);
});

test("MOSS user LoRAs stack after the required adapter and before the AuraFlow shift", async () => {
  const { input } = await fixture({ checkpoint: "moss/moss-a.safetensors", loras: [{ name: "sdxl/a.safetensors", strength: 0.5 }] });
  const workflow = await buildSdxlInpaintWorkflow(input, 1, await prepareInpaint(input));
  assert.deepEqual(workflow["gateway_lora_1"].inputs.model, ["25", 0]);
  assert.deepEqual(workflow["26"].inputs.model, ["gateway_lora_1", 0]);
  assert.deepEqual(workflow["8"].inputs.clip, ["gateway_lora_1", 1]);
});
