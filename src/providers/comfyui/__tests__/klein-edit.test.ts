import assert from "node:assert/strict";
import { test } from "node:test";
import sharp from "sharp";
import { generateImageRequestSchema } from "../../../schemas/generate-image.js";
import { comfyuiImageRequestSchema } from "../schema.js";
import { buildKleinEditWorkflow, prepareInpaint } from "../inpaint.js";
import { listComfyCheckpoints, resolveComfyCheckpoint } from "../checkpoints.js";
import { listComfyLoras, resolveComfyLoras } from "../loras.js";

const png = async (width: number, height: number, color: string) =>
  `data:image/png;base64,${(await sharp({ create: { width, height, channels: 3, background: color } }).png().toBuffer()).toString("base64")}`;
const maskPng = async (width: number, height: number) => {
  const square = await sharp({ create: { width: 20, height: 20, channels: 3, background: "#ffffff" } }).png().toBuffer();
  const data = await sharp({ create: { width, height, channels: 3, background: "#000000" } })
    .composite([{ input: square, left: 10, top: 10 }]).png().toBuffer();
  return `data:image/png;base64,${data.toString("base64")}`;
};
const parse = (extra: Record<string, unknown>) =>
  comfyuiImageRequestSchema.parse({ provider: "comfyui", model: "flux3-klein-edit", prompt: "make the shirt red", ...extra });

function linksAreValid(workflow: Record<string, { inputs: Record<string, unknown> }>) {
  for (const node of Object.values(workflow)) {
    for (const value of Object.values(node.inputs)) {
      if (Array.isArray(value) && value.length === 2 && typeof value[0] === "string") assert.ok(workflow[value[0]], `dangling link to ${value[0]}`);
    }
  }
}

test("klein edit with a mask and a second reference keeps its topology and technique LoRAs", async () => {
  const input = parse({ referenceImages: [await png(50, 40, "#336699"), await png(30, 30, "#ff0000")], mask: await maskPng(50, 40), feather: 0 });
  const prepared = await prepareInpaint(input, 16, true);
  assert.equal(prepared.hasMask, true);
  assert.deepEqual([prepared.alignedWidth, prepared.alignedHeight], [64, 48]);
  assert.ok(prepared.reference);
  const workflow = await buildKleinEditWorkflow(input, 99, prepared);
  assert.equal(workflow["1"].inputs.unet_name, ""); // the repo ships no main model
  assert.equal(workflow["2"].inputs.type, "flux3");
  assert.equal(workflow["17"].inputs.text, "make the shirt red");
  assert.equal(workflow["24"].inputs.noise_seed, 99);
  assert.equal(workflow["23"].inputs.steps, 15);
  assert.equal(workflow["100"].inputs.guidance, 3.5);
  assert.equal(typeof workflow["14"].inputs.image, "string");
  assert.equal(typeof workflow["40"].inputs.image, "string");
  assert.deepEqual(workflow["22"].inputs.conditioning, ["20", 0]);
  assert.deepEqual(workflow["33"].inputs.model, ["1", 0]);
  assert.match(String(workflow["33"].inputs.lora_name), /lenovo_flux_klein9b/);
  assert.deepEqual(workflow["34"].inputs.model, ["33", 0]);
  assert.match(String(workflow["34"].inputs.lora_name), /consistency-V2/);
  assert.deepEqual(workflow["13"].inputs.model, ["34", 0]);
  assert.deepEqual(workflow["17"].inputs.clip, ["34", 1]);
  assert.deepEqual(workflow["32"].inputs.images, ["31", 0]);
  linksAreValid(workflow);
});

test("klein edit without a second reference or mask drops those branches and reads the decoded frame", async () => {
  const input = parse({ referenceImages: [await png(48, 48, "#336699")] });
  const prepared = await prepareInpaint(input, 16, true);
  assert.equal(prepared.hasMask, false);
  const workflow = await buildKleinEditWorkflow(input, 1, prepared);
  for (const id of ["20", "35", "36", "40", "28", "29", "30", "31"]) assert.equal(workflow[id], undefined, `node ${id} should be gone`);
  assert.deepEqual(workflow["22"].inputs.conditioning, ["19", 0]);
  assert.deepEqual(workflow["32"].inputs.images, ["27", 0]);
  linksAreValid(workflow);
});

test("klein user LoRAs and checkpoint apply after the required adapters", async () => {
  const input = parse({ referenceImages: [await png(48, 48, "#336699")], checkpoint: "other-flux3-klein.safetensors",
    loras: [{ name: "klein/style/a.safetensors", strength: 0.5 }, { name: "klein/style/b.safetensors", strength: 0 }] });
  const workflow = await buildKleinEditWorkflow(input, 1, await prepareInpaint(input, 16, true));
  assert.equal(workflow["1"].inputs.unet_name, "other-flux3-klein.safetensors");
  assert.deepEqual(workflow["gateway_lora_1"].inputs.model, ["34", 0]);
  assert.deepEqual(workflow["gateway_lora_1"].inputs.clip, ["34", 1]);
  assert.deepEqual(workflow["gateway_lora_2"].inputs.model, ["gateway_lora_1", 0]);
  assert.equal(workflow["gateway_lora_2"].inputs.strength_model, 0);
  assert.deepEqual(workflow["13"].inputs.model, ["gateway_lora_2", 0]);
  assert.deepEqual(workflow["17"].inputs.clip, ["gateway_lora_2", 1]);
  assert.deepEqual(workflow["34"].inputs.model, ["33", 0]); // required adapters are not rewired onto the user stack
  linksAreValid(workflow);
});

test("klein edit validates its request shape across surfaces", async () => {
  const base = { provider: "comfyui", model: "flux3-klein-edit", prompt: "x" };
  const image = await png(32, 32, "#112233");
  assert.equal(generateImageRequestSchema.safeParse({ ...base, referenceImages: [image] }).success, true);
  assert.equal(generateImageRequestSchema.safeParse({ ...base, referenceImages: [image, image], mask: image, feather: 4 }).success, true);
  for (const fields of [{}, { referenceImages: [image, image, image] }, { referenceImages: [image], strength: 50 },
    { referenceImages: [image], resolution: "2K" }, { referenceImages: [image], aspectRatio: "16:9" },
    { referenceImages: [image], cropPadding: 0.2 }, { referenceImages: [image], feather: 2.5 }, { referenceImages: [image], steps: 20 }]) {
    assert.equal(generateImageRequestSchema.safeParse({ ...base, ...fields }).success, false, JSON.stringify(Object.keys(fields)));
  }
});

test("klein catalogs: Flux 3 Klein weights only, klein/ LoRAs only, required adapters cannot be repeated", async () => {
  const realFetch = globalThis.fetch;
  globalThis.fetch = (async (url: string | URL | Request) => {
    const path = new URL(String(url)).pathname;
    if (path === "/models/loras") return new Response(JSON.stringify([
      "klein\\edit\\lenovo_flux_klein9b.safetensors", "klein\\style\\a.safetensors", "krea2\\x.safetensors", "klein/turbo/t.safetensors", "root.safetensors"]));
    return new Response(JSON.stringify({ UNETLoader: { input: { required: { unet_name: [[
      "krea2-turbo.safetensors", "flux3-klein-base.safetensors", "flux2-klein-other.safetensors",
      "sub\\flux-3-klein-extra.safetensors", "moss-image-base.safetensors"], {}] } } } }));
  }) as typeof fetch;
  try {
    const checkpoints = await listComfyCheckpoints("flux3-klein-edit");
    assert.equal(checkpoints.modelFamily, "klein");
    assert.deepEqual(checkpoints.checkpoints, ["flux3-klein-base.safetensors", "sub\\flux-3-klein-extra.safetensors"]);
    assert.equal(await resolveComfyCheckpoint("flux3-klein-edit", "sub/flux-3-klein-extra.safetensors"), "sub\\flux-3-klein-extra.safetensors");
    await assert.rejects(() => resolveComfyCheckpoint("flux3-klein-edit", "flux2-klein-other.safetensors"), /not available/);
    const loras = await listComfyLoras("flux3-klein-edit");
    assert.deepEqual(loras.loras, ["klein\\edit\\lenovo_flux_klein9b.safetensors", "klein\\style\\a.safetensors", "klein/turbo/t.safetensors"].sort());
    assert.deepEqual(await resolveComfyLoras("flux3-klein-edit", [{ name: "klein/style/a.safetensors", strength: 1 }]),
      [{ name: "klein\\style\\a.safetensors", strength: 1 }]);
    await assert.rejects(() => resolveComfyLoras("flux3-klein-edit", [{ name: "klein/edit/lenovo_flux_klein9b.safetensors", strength: 1 }]), /required technique LoRAs/);
  } finally { globalThis.fetch = realFetch; }
});
