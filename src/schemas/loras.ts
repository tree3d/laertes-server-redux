import { z } from "zod";

/** ComfyUI-relative model names, never gateway or ComfyUI filesystem paths. */
export const loraNameSchema = z.string().min(1).refine((name) => {
  const parts = name.replace(/\\/g, "/").split("/");
  return !/[\x00-\x1f:]/.test(name) && parts.every((part) => part !== "" && part !== "." && part !== "..");
}, "Use a relative LoRA name from the catalog, without absolute paths or traversal");

export const loraSelectionSchema = z.object({
  name: loraNameSchema,
  strength: z.number().finite().min(-100).max(100)
    .describe("LoRA weight for both model and CLIP, not inpaint percent. Zero disables its effect; negative values invert it."),
}).strict();

export const loraListRequestSchema = z.object({
  provider: z.string().min(1).default("comfyui"),
  model: z.string().regex(/^[\w-]+$/).default("krea2"),
}).strict();

export type LoraSelection = z.infer<typeof loraSelectionSchema>;
