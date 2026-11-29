import { readFile } from "node:fs/promises";
import path from "node:path";
import sharp from "sharp";
import { config } from "../../config.js";
import { loadReferenceImage } from "../shared/load-image.js";
import { applyCheckpoint } from "./checkpoints.js";
import { applyLoraStack, type ComfyWorkflow } from "./loras.js";
import { prepareMaskedEdit, type PreparedMaskedEdit } from "./masked-edit.js";
import type { ComfyuiImageRequest } from "./schema.js";

export interface PreparedQwenEdit { edit: PreparedMaskedEdit; reference?: Buffer }

export async function prepareQwenEdit(input: ComfyuiImageRequest): Promise<PreparedQwenEdit> {
  const [edit, reference] = await Promise.all([
    prepareMaskedEdit(input),
    input.referenceImages?.[1] ? loadReferenceImage(input.referenceImages[1], 1) : undefined,
  ]);
  return { edit, reference: reference ? await sharp(reference.buffer).rotate().toColourspace("srgb").png().toBuffer() : undefined };
}

/** Qwen Image 2.1 edit encoder/cache/25-step sampler topology. */
export async function buildQwenEditWorkflow(input: ComfyuiImageRequest, seed: number, prepared: PreparedQwenEdit): Promise<ComfyWorkflow> {
  const workflow: ComfyWorkflow = JSON.parse(await readFile(path.join(config.repoRoot, "comfyui-workflows", "qwen21_edit_API.json"), "utf8"));
  workflow["470"].inputs.image = prepared.edit.sourceCrop.toString("base64");
  workflow["459:474"].inputs.prompt = input.prompt;
  workflow["459:458"].inputs.seed = seed;
  if (prepared.reference) {
    workflow.qwen_reference_2 = { class_type: "ETN_LoadImageBase64", inputs: { image: prepared.reference.toString("base64") } };
    workflow["459:474"].inputs["images.image_2"] = ["qwen_reference_2", 0];
  }
  applyCheckpoint(workflow, "459:451", input.checkpoint ?? config.comfyuiQwen21Unet);
  if (config.comfyuiQwen21Clip) workflow["459:453"].inputs.clip_name = config.comfyuiQwen21Clip;
  if (config.comfyuiQwen21Vae) workflow["459:454"].inputs.vae_name = config.comfyuiQwen21Vae;
  applyLoraStack(workflow, input.loras, ["459:451", 0], ["459:453", 0]);
  return workflow;
}
