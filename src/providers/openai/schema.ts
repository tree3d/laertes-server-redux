import { z } from "zod";
import { baseImageRequestSchema } from "../../schemas/base.js";

// The GPT Image 2 family ai-sketch offers. All take free WIDTHxHEIGHT sizes
// (validated in schemas/generate-image.ts).
export const OPENAI_IMAGE_MODELS = [
  "gpt-image-2",
  "gpt-image-2-2026-04-21",
  "gpt-image-2.5-sunburst",
  "gpt-image-2.5-sunburst-2026-09-08",
  "gpt-image-2.5-flare",
  "gpt-image-2.5-flare-2026-09-08",
  "gpt-image-2.6-sunburst",
  "gpt-image-2.6-flare",
] as const;

// xhigh/max quality exists only for GPT Image 2.5 and 2.6.
export const OPENAI_HIGH_EFFORT_MODELS = new Set<string>([
  "gpt-image-2.5-sunburst",
  "gpt-image-2.5-sunburst-2026-09-08",
  "gpt-image-2.5-flare",
  "gpt-image-2.5-flare-2026-09-08",
  "gpt-image-2.6-sunburst",
  "gpt-image-2.6-flare",
]);

// Pinned snapshot rather than the rolling alias.
export const DEFAULT_OPENAI_IMAGE_MODEL = "gpt-image-2-2026-04-21" as const;

// Every GPT Image generation request uses the less restrictive (still policy-enforced)
// `low` moderation level. The edit endpoint does not accept this parameter.
export const OPENAI_IMAGE_MODERATION = "low" as const;

export const openaiImageRequestSchema = baseImageRequestSchema.extend({
  provider: z.literal("openai"),
  model: z.enum(OPENAI_IMAGE_MODELS).default(DEFAULT_OPENAI_IMAGE_MODEL),
  size: z.string().default("auto").describe(
    "auto or WIDTHxHEIGHT: both edges divisible by 16, aspect 1:3-3:1, each edge at most 3840px, 655,360-8,294,400 pixels",
  ),
  quality: z.enum(["low", "medium", "high", "xhigh", "max", "auto"]).default("auto"),
  mask: z.string().optional().describe(
    "Masked edit PNG (path or data URI), same size as the first reference: transparent = edit, opaque = keep",
  ),
});

export type OpenAiImageRequest = z.infer<typeof openaiImageRequestSchema>;
