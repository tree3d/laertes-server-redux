import type { Logger } from "../logger.js";

export interface LlmChatResult {
  provider: string;
  model: string;
  /** message.content — the model's reply. */
  text: string;
  /** message.thinking, when the model produced reasoning apart from its answer. */
  thinking?: string;
  /** True when `think` was actually sent (the model advertises the thinking capability). */
  thinkingApplied: boolean;
  doneReason?: string;
  timing: {
    totalMs: number;
    /** Ollama-reported, nanoseconds converted to ms. */
    loadMs?: number;
    promptTokens?: number;
    outputTokens?: number;
  };
}

export interface LlmModelInfo {
  name: string;
  sizeBytes?: number;
  digest?: string;
  modifiedAt?: string;
  parameterSize?: string;
  quantization?: string;
  /** Ollama /api/show capabilities (completion, vision, tools, thinking, ...). Absent if it could not be read. */
  capabilities?: string[];
  /** Advertises the thinking capability: `think` has an effect on this model. */
  thinking?: boolean;
}

export interface LlmLoadedModel {
  name: string;
  sizeVramBytes?: number;
  expiresAt?: string;
}

export interface LlmServiceStatus {
  provider: string;
  /** Ollama answers HTTP /api/tags. */
  up: boolean;
  version?: string;
  models: LlmModelInfo[];
  loaded: LlmLoadedModel[];
  /** up and at least one model installed — safe to send work. */
  ready: boolean;
  error?: string;
}

export interface LlmProviderContext {
  logger: Logger;
  signal?: AbortSignal;
}

export class LlmError extends Error {
  constructor(
    readonly code: string,
    message: string,
    readonly status: number,
    readonly retryable = false,
    readonly details?: Record<string, unknown>,
  ) {
    super(message);
  }
}
