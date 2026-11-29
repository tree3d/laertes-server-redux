import { logger } from "../logger.js";
import { ollamaChat, ollamaStatus } from "../providers/ollama/provider.js";
import type { LlmChatResult, LlmModelInfo, LlmServiceStatus } from "../providers/llm-types.js";
import { llmChatRequestSchema, llmStatusRequestSchema } from "../schemas/llm.js";

export async function chatLlm(rawInput: unknown, signal?: AbortSignal): Promise<LlmChatResult> {
  return ollamaChat(llmChatRequestSchema.parse(rawInput), { logger, signal });
}

export async function getLlmStatus(rawInput: unknown = {}, signal?: AbortSignal): Promise<LlmServiceStatus> {
  llmStatusRequestSchema.parse(rawInput);
  return ollamaStatus({ logger, signal });
}

export interface LlmModelListing {
  provider: string;
  up: boolean;
  models: Array<LlmModelInfo & { loaded: boolean; vramBytes?: number }>;
  error?: string;
}

/** Installed models with a loaded flag. Read-only. */
export async function listLlmModels(rawInput: unknown = {}, signal?: AbortSignal): Promise<LlmModelListing> {
  const status = await getLlmStatus(rawInput, signal);
  const loaded = new Map(status.loaded.map((m) => [m.name, m]));
  return {
    provider: status.provider,
    up: status.up,
    models: status.models.map((m) => ({
      ...m,
      loaded: loaded.has(m.name),
      ...(loaded.get(m.name)?.sizeVramBytes !== undefined ? { vramBytes: loaded.get(m.name)!.sizeVramBytes } : {}),
    })),
    ...(status.error ? { error: status.error } : {}),
  };
}
