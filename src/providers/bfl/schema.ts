import { z } from "zod";
import { baseImageRequestSchema } from "../../schemas/base.js";
import { bflBoundingBoxesSchema } from "./bounding-boxes.js";

// Verified against https://api.bfl.ai/openapi.json, 2026-10-05.
export const BFL_IMAGE_RATIOS = ["auto", "21:9", "2:1", "16:9", "3:2", "7:5", "4:3", "5:4", "1:1", "4:5", "3:4", "5:7", "2:3", "9:16", "1:2", "9:21"] as const;
const source = z.string().min(1).describe("Local path, data URI, or HTTP(S) URL; local inputs are encoded in memory");
// Repository contract: every BFL request uses tolerance 4.
const safetyTolerance = z.literal(4).optional();

export const bflImageRequestSchema = baseImageRequestSchema.extend({
  provider: z.literal("bfl"),
  model: z.literal("flux-3-image").default("flux-3-image"),
  referenceImages: z.array(source).max(10).optional(),
  resolution: z.enum(["768sq", "1k", "1.5k", "2k", "4k"]).default("1k"),
  aspectRatio: z.enum(BFL_IMAGE_RATIOS).default("auto"),
  grounding: z.boolean().default(true),
  safetyTolerance,
  boundingBoxes: bflBoundingBoxesSchema,
  version: z.literal("latest").default("latest"),
}).strict();

export type BflImageRequest = z.infer<typeof bflImageRequestSchema>;
