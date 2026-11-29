import { z } from "zod";

export const LLM_PROVIDERS = ["ollama"] as const;

// Ollama expects raw base64 in message.images (no data: prefix). A data: URI
// is accepted and stripped.
const imageSchema = z
  .string()
  .min(1)
  .transform((value) => value.replace(/^data:[^;,]+;base64,/i, "").replace(/\s+/g, ""))
  .refine((value) => /^[A-Za-z0-9+/]+={0,2}$/.test(value), "must be base64 image bytes or a data:image/...;base64 URI");

/**
 * One chat completion with a caller-chosen installed model.
 */
export const llmChatRequestSchema = z
  .object({
    provider: z.enum(LLM_PROVIDERS).default("ollama"),
    model: z.string().trim().min(1).max(300).describe("Installed Ollama model tag (see /v1/llm/models)"),
    system: z.string().max(1_000_000).optional(),
    user: z.string().min(1).max(4_000_000),
    images: z.array(imageSchema).max(16).default([]),
    json: z.boolean().default(false).describe("Ollama format:json — constrained JSON decoding"),
    think: z
      .union([z.boolean(), z.enum(["low", "medium", "high"])])
      .default(true)
      .describe(
        "Reasoning. true/false, or a level (low|medium|high, for models such as gpt-oss that take levels). " +
          "Sent only to models that advertise the thinking capability (see /v1/llm/models); others get think:false and thinkingApplied is false.",
      ),
    keepAlive: z
      .union([z.number().int().min(-1), z.string().regex(/^-?\d+(\.\d+)?(ms|s|m|h)?$/)])
      .optional()
      .describe("Ollama keep_alive; 0 unloads the model right after the reply"),
    options: z.record(z.unknown()).optional().describe("Ollama sampling options (temperature, top_k, num_predict, ...)"),
    timeoutMs: z.number().int().min(1_000).max(60 * 60 * 1000).optional(),
  })
  .strict();

export const llmStatusRequestSchema = z
  .object({ provider: z.enum(LLM_PROVIDERS).default("ollama") })
  .strict();

export type LlmChatRequest = z.infer<typeof llmChatRequestSchema>;
