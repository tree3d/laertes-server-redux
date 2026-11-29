import { readFile } from "node:fs/promises";
import path from "node:path";
import sharp from "sharp";
import { config } from "../../config.js";
import { loadReferenceImage } from "../shared/load-image.js";
import { normalizeComfyMask } from "./image-input.js";
import type { ComfyuiImageRequest } from "./schema.js";
import { applyLoraStack } from "./loras.js";
import { applyCheckpoint, requireCheckpoint } from "./checkpoints.js";
import { MOSS_4STEP_LORA, sdxlProfile } from "./sdxl-models.js";

type Workflow = Record<string, { class_type: string; inputs: Record<string, unknown> }>;
export interface PreparedInpaint {
  sourcePixels: Buffer;
  width: number;
  height: number;
  alignedWidth: number;
  alignedHeight: number;
  sourceImage: Buffer;
  maskImage: Buffer;
  maskPixels: Buffer;
  hasMask: boolean;
  /** Optional second reference (flux3-klein-edit), EXIF-oriented PNG. */
  reference?: Buffer;
}

/** Sigma-split step formula: Krea2 uses base 8, SDXL base 10 (both keep at least 3 real steps). */
export function computeInpaintStepSplit(strengthPercent: number, baseSteps = 8): { steps: number; splitStep: number } {
  const strength = Math.max(0.01, Math.min(1, strengthPercent / 100));
  let steps = baseSteps;
  let remaining = Math.round(strength * steps);
  if (remaining < 3) {
    steps = Math.min(66, Math.round(3 / strength));
    remaining = 3;
  }
  return { steps, splitStep: Math.max(0, steps - remaining) };
}

export async function prepareInpaint(input: ComfyuiImageRequest, align = 16, allowReference = false): Promise<PreparedInpaint> {
  if (!input.referenceImages?.length || input.referenceImages.length > (allowReference ? 2 : 1)) {
    throw new Error(allowReference ? `${input.model} requires one base image and at most one extra reference` : `${input.model} requires exactly one base image`);
  }
  const [source, mask] = await Promise.all([
    loadReferenceImage(input.referenceImages[0], 0),
    input.mask ? loadReferenceImage(input.mask, 1) : undefined,
  ]);
  const decoded = await sharp(source.buffer).rotate().toColourspace("srgb").ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const { width, height } = decoded.info;
  const maskPixels = mask ? await normalizeComfyMask(mask.buffer, width, height, input.maskChannel) : Buffer.alloc(width * height, 255);
  if (!maskPixels.some((value) => value > 0)) throw new Error(`${input.model} mask is empty; omit mask to refine the full image`);
  const hasMask = !!mask && !maskPixels.every((value) => value === 255);
  const alignedWidth = Math.ceil(width / align) * align, alignedHeight = Math.ceil(height / align) * align;
  const right = alignedWidth - width, bottom = alignedHeight - height;
  // Align by padding the right/bottom edges, never resampling sketch geometry.
  const sourceImage = await sharp(decoded.data, { raw: { width, height, channels: 4 } })
    .extend({ right, bottom, extendWith: "copy" }).png().toBuffer();
  let maskSharp = sharp(maskPixels, { raw: { width, height, channels: 1 } })
    .extend({ right, bottom, background: hasMask ? "#000000" : "#ffffff" });
  // Pre-blur plus the expand/shrink-mask feather settings.
  // A full selection is left uniformly white, including its alignment padding.
  if (hasMask && (input.feather ?? 8) > 0) maskSharp = maskSharp.blur(input.feather ?? 8);
  const maskImage = await maskSharp.png().toBuffer();
  const second = allowReference && input.referenceImages[1] ? await loadReferenceImage(input.referenceImages[1], 2) : undefined;
  const reference = second ? await sharp(second.buffer).rotate().toColourspace("srgb").png().toBuffer() : undefined;
  return { sourcePixels: decoded.data, width, height, alignedWidth, alignedHeight, sourceImage, maskImage, maskPixels, hasMask, reference };
}

/** Whole-image refinement needs no color-matched cutout or shrunk mask, which would leave an unrefined border. */
function bypassSeamNodes(workflow: Workflow): void {
  workflow["23"].inputs.images = ["18", 0];
  workflow["10"].inputs.mask = ["6", 0];
  for (const id of ["7", "19", "20", "21", "22"]) delete workflow[id];
}

/** Card-recommended negative prompt for regular (non-turbo) Anima models. */
const ANIMA_NEGATIVE = "worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration";

/**
 * Fast-drawing inpaint (model id "sdxl-inpaint") on a selectable checkpoint: Illustrious SDXL bundles or
 * Anima models, each with its own graph and settings picked by the checkpoint's folder (see sdxl-models.ts),
 * behind one shared strength dial (a sigma split over the profile's base steps).
 */
export async function buildSdxlInpaintWorkflow(input: ComfyuiImageRequest, seed: number, prepared: PreparedInpaint): Promise<Workflow> {
  const checkpoint = requireCheckpoint("sdxl-inpaint", input.checkpoint);
  const profile = sdxlProfile(checkpoint);
  const workflow: Workflow = JSON.parse(await readFile(path.join(config.repoRoot, "comfyui-workflows", profile.workflow), "utf8"));
  const feather = input.feather ?? 8;
  // Live spelling from the catalog when requested. MOSS lives in diffusion_models (UNETLoader).
  if (profile.loader === "unet") workflow["1"].inputs.unet_name = checkpoint;
  else workflow["1"].inputs.ckpt_name = checkpoint;
  workflow["5"].inputs.image = prepared.sourceImage.toString("base64");
  workflow["6"].inputs.mask = prepared.maskImage.toString("base64");
  // Both families are trained on quality-tag prefixes (model cards); "safe" is deliberately not forced.
  workflow["8"].inputs.text = profile.family === "moss" ? input.prompt
    : `masterpiece, best quality, ${profile.family === "anima" ? "score_7, " : ""}${input.prompt}`;
  workflow["15"].inputs.noise_seed = seed;
  workflow["11"].inputs.amount = 1;
  workflow["7"].inputs.grow = Math.max(4, Math.round(feather * 0.65));
  workflow["7"].inputs.blur = feather;
  workflow["21"].inputs.blur = feather;
  const { steps, splitStep } = computeInpaintStepSplit(input.strength ?? 90, profile.baseSteps);
  workflow["13"].inputs.steps = steps;
  workflow["14"].inputs.step = splitStep;
  if (profile.family === "anima" && !profile.turbo) {
    // Regular Anima: CFG 4 with the card's negative prompt (turbo runs CFG 1 on the plain guider).
    workflow["24"] = { class_type: "CLIPTextEncode", inputs: { text: ANIMA_NEGATIVE, clip: ["2", 0] } };
    workflow["12"] = { class_type: "CFGGuider", inputs: { cfg: 4, model: ["4", 0], positive: ["8", 0], negative: ["24", 0] } };
  }
  if (profile.family === "moss") {
    workflow["25"].inputs.lora_name = MOSS_4STEP_LORA;
    // User LoRAs follow the required 4-step adapter and precede the AuraFlow shift.
    applyLoraStack(workflow, input.loras, ["25", 0], ["2", 0]);
  } else applyLoraStack(workflow, input.loras, ["1", 0], profile.family === "anima" ? ["2", 0] : ["1", 1]);
  if (!prepared.hasMask) bypassSeamNodes(workflow);
  return workflow;
}

export async function buildKrea2InpaintWorkflow(input: ComfyuiImageRequest, seed: number, prepared: PreparedInpaint): Promise<Workflow> {
  const workflow: Workflow = JSON.parse(await readFile(path.join(config.repoRoot, "comfyui-workflows", "krea2_inpaint_API.json"), "utf8"));
  const feather = input.feather ?? 8;
  workflow["5"].inputs.image = prepared.sourceImage.toString("base64");
  workflow["6"].inputs.mask = prepared.maskImage.toString("base64");
  workflow["8"].inputs.text = input.prompt;
  workflow["15"].inputs.noise_seed = seed;
  workflow["11"].inputs.amount = 1;
  workflow["7"].inputs.grow = Math.max(4, Math.round(feather * 0.65));
  workflow["7"].inputs.blur = feather;
  workflow["21"].inputs.blur = feather;
  const { steps, splitStep } = computeInpaintStepSplit(input.strength ?? 90);
  workflow["13"].inputs.steps = steps;
  workflow["14"].inputs.step = splitStep;
  applyCheckpoint(workflow, "1", input.checkpoint ?? config.comfyuiKrea2Unet);
  if (config.comfyuiKrea2Clip) workflow["2"].inputs.clip_name = config.comfyuiKrea2Clip;
  if (config.comfyuiKrea2Vae) workflow["3"].inputs.vae_name = config.comfyuiKrea2Vae;
  applyLoraStack(workflow, input.loras, ["1", 0], ["2", 0]);
  if (!prepared.hasMask) bypassSeamNodes(workflow);
  return workflow;
}

/**
 * Flux 3 Klein instruction edit (model id "flux3-klein-edit"): the base is
 * VAE-encoded and fed as a ReferenceLatent (plus an optional second reference at ~1 MP), the mask drives
 * SetLatentNoiseMask, and the graph's own color-match/shrink nodes produce an RGBA cutout. Sampling is fixed at
 * 15 steps euler/simple, FluxGuidance 3.5, with the two technique LoRAs always applied before user LoRAs.
 */
export async function buildKleinEditWorkflow(input: ComfyuiImageRequest, seed: number, prepared: PreparedInpaint): Promise<Workflow> {
  const workflow: Workflow = JSON.parse(await readFile(path.join(config.repoRoot, "comfyui-workflows", "flux3_klein_edit_API.json"), "utf8"));
  workflow["14"].inputs.image = prepared.sourceImage.toString("base64");
  workflow["15"].inputs.mask = prepared.maskImage.toString("base64");
  workflow["17"].inputs.text = input.prompt;
  workflow["24"].inputs.noise_seed = seed;
  if (prepared.reference) {
    workflow["40"].inputs.image = prepared.reference.toString("base64");
  } else {
    for (const id of ["40", "36", "35", "20"]) delete workflow[id];
    workflow["22"].inputs.conditioning = ["19", 0];
  }
  applyCheckpoint(workflow, "1", input.checkpoint ?? config.comfyuiFlux3KleinUnet);
  if (config.comfyuiFlux3KleinClip) workflow["2"].inputs.clip_name = config.comfyuiFlux3KleinClip;
  if (config.comfyuiFlux3KleinVae) workflow["3"].inputs.vae_name = config.comfyuiFlux3KleinVae;
  applyLoraStack(workflow, input.loras, ["34", 0], ["34", 1]);
  if (!prepared.hasMask) {
    // Whole-image edit: read the decoded frame so the shrunk-mask cutout cannot leave an unedited border.
    workflow["32"].inputs.images = ["27", 0];
    for (const id of ["28", "29", "30", "31"]) delete workflow[id];
  }
  return workflow;
}

/** Composite the graph's cutout, then discard only model-alignment padding. */
export async function finishInpaint(prepared: PreparedInpaint, generated: Buffer, feather: number): Promise<Buffer> {
  const metadata = await sharp(generated).metadata();
  if (metadata.width !== prepared.alignedWidth || metadata.height !== prepared.alignedHeight) {
    throw new Error(`Inpaint returned unexpected dimensions ${metadata.width}x${metadata.height}; expected ${prepared.alignedWidth}x${prepared.alignedHeight}`);
  }
  if (prepared.hasMask && !metadata.hasAlpha) throw new Error("Masked inpaint returned no alpha cutout");
  const result = await sharp(generated).extract({ left: 0, top: 0, width: prepared.width, height: prepared.height })
    .toColourspace("srgb").ensureAlpha().raw().toBuffer();
  if (!prepared.hasMask) {
    return sharp(result, { raw: { width: prepared.width, height: prepared.height, channels: 4 } }).png().toBuffer();
  }
  const pixels = Buffer.from(prepared.sourcePixels);
  for (let i = 0; i < prepared.width * prepared.height; i++) {
    const offset = i * 4;
    // The graph supplies its own feathered alpha. At feather zero, additionally
    // clip it to the caller's exact mask so untouched pixels stay byte-identical.
    const a = result[offset + 3] / 255 * (feather === 0 ? prepared.maskPixels[i] / 255 : 1);
    if (a === 0) continue;
    const sourceAlpha = pixels[offset + 3] / 255, outputAlpha = a + sourceAlpha * (1 - a);
    for (let c = 0; c < 3; c++) {
      pixels[offset + c] = Math.round((result[offset + c] * a + pixels[offset + c] * sourceAlpha * (1 - a)) / outputAlpha);
    }
    pixels[offset + 3] = Math.round(outputAlpha * 255);
  }
  return sharp(pixels, { raw: { width: prepared.width, height: prepared.height, channels: 4 } }).png().toBuffer();
}
