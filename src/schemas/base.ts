import { z } from "zod";

export const baseImageRequestSchema = z.object({
  prompt: z.string().min(1).max(4000).describe("Text description of the image to generate"),
  n: z.number().int().min(1).max(4).default(1).describe("Number of images to generate"),
  // Local providers override this with their supported LoRA schema. Cloud
  // branches must reject a supplied stack rather than silently strip it.
  loras: z.never().optional(),
  checkpoint: z.never().optional(),
  referenceImages: z
    .array(z.string())
    .max(7)
    .optional()
    .describe(
      "Up to 7 reference images to condition generation on (image-to-image / edit). Each entry is either a local file path or a data URI (data:image/png;base64,...).",
    ),
});

export type BaseImageRequest = z.infer<typeof baseImageRequestSchema>;
