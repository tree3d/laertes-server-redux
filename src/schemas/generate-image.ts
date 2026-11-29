import { z } from "zod";
import { bflImageRequestSchema } from "../providers/bfl/schema.js";
import { validateBflBoundingBoxes } from "../providers/bfl/bounding-boxes.js";
import { comfyuiImageRequestSchema } from "../providers/comfyui/schema.js";
import { OPENAI_HIGH_EFFORT_MODELS, openaiImageRequestSchema } from "../providers/openai/schema.js";

const baseUnion = z.discriminatedUnion("provider", [
  openaiImageRequestSchema,
  comfyuiImageRequestSchema,
  bflImageRequestSchema,
]);

const EDIT_MODES = new Set(["krea2-inpaint", "sdxl-inpaint", "qwen21-edit", "flux3-klein-edit"]);
const WIDTH_HEIGHT_RE = /^(\d+)x(\d+)$/;

// Cross-field checks live here: a discriminated-union member must stay a plain ZodObject.
export const generateImageRequestSchema = baseUnion.superRefine((data, ctx) => {
  const issue = (field: string, message: string) => ctx.addIssue({ code: z.ZodIssueCode.custom, path: [field], message });

  if (data.provider === "bfl") {
    validateBflBoundingBoxes(data.boundingBoxes, data.referenceImages?.length ?? 0, ctx);
    return;
  }

  if (data.provider === "comfyui") {
    const names = data.loras?.map(({ name }) => name.replace(/\\/g, "/"));
    if (names && new Set(names).size !== names.length) issue("loras", "Each LoRA may appear only once (slash variants count as the same name)");
    if (EDIT_MODES.has(data.model)) {
      const twoRefs = data.model === "qwen21-edit" || data.model === "flux3-klein-edit";
      if (twoRefs ? !data.referenceImages?.length : data.referenceImages?.length !== 1) {
        issue("referenceImages", twoRefs ? `${data.model} requires one base image and at most one extra reference` : `${data.model} requires exactly one source image`);
      }
      if (data.resolution !== undefined) issue("resolution", `${data.model} keeps the source size; resolution is for text-to-image only`);
      if (data.aspectRatio !== undefined) issue("aspectRatio", `${data.model} keeps the source size; aspectRatio is for text-to-image only`);
      if (data.model !== "qwen21-edit" && data.cropPadding !== undefined) issue("cropPadding", "cropPadding is for qwen21-edit only");
      if (data.model !== "qwen21-edit" && data.feather !== undefined && !Number.isInteger(data.feather)) issue("feather", `${data.model} feather must be an integer`);
    } else {
      if (data.referenceImages?.length) issue("referenceImages", "krea2/moss/qwen21 are text-to-image only; use an edit or inpaint model with a base image");
      for (const field of ["mask", "maskChannel", "feather", "cropPadding"] as const) {
        if (data[field] !== undefined) issue(field, `${field} requires an edit or inpaint model`);
      }
    }
    if (data.model !== "moss") {
      for (const field of ["steps", "cfg", "sampler", "negativePrompt", "slg"] as const) {
        if (data[field] !== undefined) issue(field, `${field} requires model moss`);
      }
    }
    if (data.strength !== undefined && data.model !== "krea2-inpaint" && data.model !== "sdxl-inpaint") issue("strength", "strength requires model krea2-inpaint or sdxl-inpaint");
    return;
  }

  // openai
  if (data.mask && !data.referenceImages?.length) issue("mask", "mask requires at least one referenceImages entry — the image being masked");
  if ((data.quality === "xhigh" || data.quality === "max") && !OPENAI_HIGH_EFFORT_MODELS.has(data.model)) {
    issue("quality", `quality "${data.quality}" is only supported by GPT Image 2.5 and 2.6 models`);
  }
  if (data.size === "auto") return;
  const match = WIDTH_HEIGHT_RE.exec(data.size);
  if (!match) return issue("size", `Invalid size "${data.size}": expected "auto" or WIDTHxHEIGHT`);
  const width = Number(match[1]), height = Number(match[2]);
  if (width % 16 !== 0 || height % 16 !== 0) issue("size", `size "${data.size}" must have both edges divisible by 16`);
  if (width / height < 1 / 3 || width / height > 3) issue("size", `size "${data.size}" aspect ratio must be between 1:3 and 3:1`);
  if (width > 3840 || height > 3840) issue("size", `size "${data.size}" exceeds the 3840px maximum edge`);
  if (width * height < 655_360 || width * height > 8_294_400) issue("size", `size "${data.size}" must contain 655,360-8,294,400 pixels`);
});

export type GenerateImageRequest = z.infer<typeof generateImageRequestSchema>;
