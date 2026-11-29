import { z } from "zod";
import { baseImageRequestSchema } from "../../schemas/base.js";
import { loraSelectionSchema } from "../../schemas/loras.js";
import { checkpointNameSchema } from "../../schemas/checkpoints.js";

export const comfyuiImageRequestSchema = baseImageRequestSchema.extend({
  provider: z.literal("comfyui"),
  model: z.enum(["krea2", "krea2-inpaint", "sdxl-inpaint", "moss", "qwen21", "qwen21-edit", "flux3-klein-edit"]).default("krea2"),
  checkpoint: checkpointNameSchema.optional(),
  loras: z.array(loraSelectionSchema).max(16).optional()
    .describe("Ordered name/strength pairs from the LoRA catalog. At most 16; strength applies to model and CLIP."),
  resolution: z.enum(["1K", "2K", "4K"]).optional()
    .describe("Text-to-image only: approximate output long edge, default 1K"),
  aspectRatio: z.enum(["1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"])
    .optional(),
  seed: z.number().int().min(0).max(4_294_967_295).optional()
    .describe("Optional repeatable seed. For n > 1, each independent job increments it modulo 2^32."),
  referenceImages: z.array(z.string().min(1)).max(2).optional()
    .describe("Edit/inpaint modes: the picture to edit first. qwen21-edit and flux3-klein-edit allow one extra reference."),
  mask: z.string().min(1).optional().describe("Mask path or data URI in source coordinates; omit to edit the entire base image"),
  maskChannel: z.enum(["auto", "alpha", "luminance"]).optional()
    .describe("Local edits/inpaint: auto uses alpha if any transparency exists, otherwise luminance. Opaque/white selects edits; transparent/black preserves."),
  feather: z.number().min(0).max(64).optional().describe("Local edits/inpaint: mask seam feather in source pixels (default 8; 0 preserves unselected pixels exactly); inpaint requires an integer"),
  cropPadding: z.number().min(0).max(1).optional().describe("qwen21-edit masked context padding fraction, default 0.35"),
  steps: z.number().int().min(8).max(100).optional().describe("moss only: sampling steps (default 25)"),
  cfg: z.number().min(1).max(10).optional().describe("moss only: CFG scale (default 2.5)"),
  sampler: z.enum(["er_sde", "euler"]).optional().describe("moss only: sampler (default er_sde)"),
  negativePrompt: z.string().max(4000).optional().describe("moss only: negative prompt (default empty)"),
  slg: z.boolean().optional().describe("moss only: layer-22 skip-layer guidance for the first half of sampling (default false)"),
  strength: z.number().int().min(1).max(100).optional().describe("krea2-inpaint / sdxl-inpaint only: 1-100 percent inpaint power (default 90). Lower values preserve base structure; strength splits the sigma schedule and keeps at least 3 sampling steps."),
}).strict();

export type ComfyuiImageRequest = z.infer<typeof comfyuiImageRequestSchema>;
