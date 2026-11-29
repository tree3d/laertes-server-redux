import { config } from "../../config.js";
import type { LlmChatRequest } from "../../schemas/llm.js";
import { LlmError, type LlmChatResult, type LlmLoadedModel, type LlmModelInfo, type LlmProviderContext, type LlmServiceStatus } from "../llm-types.js";
import { getJson, type TagsResponse } from "./client.js";

/**
 * Local Ollama: non-streaming /api/chat. `think` is sent as requested to models
 * that advertise the thinking capability (asked of /api/show for that exact model,
 * cached 60s) and as `false` to every other model, so imported models without a
 * thinking parser don't spend their budget reasoning. Chat never pulls a model;
 * the caller downloads one explicitly (POST /v1/llm/docker/start { model }).
 */

const CAPABILITY_TTL_MS = 60_000;
const capabilityCache = new Map<string, { capabilities: string[]; expiresAt: number }>();

export function resetOllamaCaches(): void {
  capabilityCache.clear();
}

const unavailable = () => new LlmError(
  "OLLAMA_UNAVAILABLE",
  `Ollama isn't reachable at ${config.ollama.url}. Start the container (POST /v1/llm/docker/start) and retry.`,
  503,
  true,
);

async function getCapabilities(model: string, signal?: AbortSignal): Promise<string[]> {
  const cached = capabilityCache.get(model);
  if (cached && cached.expiresAt > Date.now()) return cached.capabilities;
  let res: Response;
  try {
    res = await fetch(`${config.ollama.url}/api/show`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
      signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(15_000)]) : AbortSignal.timeout(15_000),
    });
  } catch {
    signal?.throwIfAborted();
    throw unavailable();
  }
  if (res.status === 404) {
    throw new LlmError("MODEL_NOT_INSTALLED", `Model "${model}" is not installed in Ollama. Start the container with it (POST /v1/llm/docker/start { "model": "${model}" }) to pull it.`, 404);
  }
  if (!res.ok) {
    const detail = (await res.text().catch(() => "")).slice(0, 300);
    throw new LlmError("OLLAMA_ERROR", `Ollama model information responded ${res.status}${detail ? `: ${detail}` : ""}`, 502);
  }
  const data = (await res.json()) as { capabilities?: unknown };
  const capabilities = Array.isArray(data.capabilities) ? data.capabilities.filter((c): c is string => typeof c === "string") : [];
  capabilityCache.set(model, { capabilities, expiresAt: Date.now() + CAPABILITY_TTL_MS });
  return capabilities;
}

const nsToMs = (ns: unknown) => (typeof ns === "number" ? Math.round(ns / 1e6) : undefined);

export async function ollamaChat(input: LlmChatRequest, ctx: LlmProviderContext): Promise<LlmChatResult> {
  const started = Date.now();
  const model = input.model;
  const timeoutMs = input.timeoutMs ?? config.ollama.timeoutMs;
  const thinkingSupported = (await getCapabilities(model, ctx.signal)).includes("thinking");
  const userMessage: Record<string, unknown> = { role: "user", content: input.user };
  if (input.images.length) userMessage.images = input.images;
  const timeout = AbortSignal.timeout(timeoutMs);
  let res: Response;
  try {
    res = await fetch(`${config.ollama.url}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        messages: [...(input.system ? [{ role: "system", content: input.system }] : []), userMessage],
        stream: false,
        think: thinkingSupported ? input.think : false,
        ...(input.json ? { format: "json" } : {}),
        ...(input.options ? { options: input.options } : {}),
        ...(input.keepAlive !== undefined ? { keep_alive: input.keepAlive } : {}),
      }),
      signal: ctx.signal ? AbortSignal.any([ctx.signal, timeout]) : timeout,
    });
  } catch {
    ctx.signal?.throwIfAborted();
    if (timeout.aborted) throw new LlmError("TIMEOUT", `Ollama did not answer within ${Math.round(timeoutMs / 1000)}s`, 504, true);
    throw unavailable();
  }
  if (!res.ok) {
    const detail = (await res.text().catch(() => "")).slice(0, 300);
    const status = res.status === 404 ? 404 : res.status >= 500 ? 502 : 400;
    throw new LlmError(res.status === 404 ? "MODEL_NOT_INSTALLED" : "OLLAMA_ERROR", `Ollama responded ${res.status}${detail ? `: ${detail}` : ""}`, status, res.status >= 500);
  }
  const data = (await res.json()) as {
    message?: { content?: string; thinking?: string };
    done_reason?: string;
    load_duration?: number;
    prompt_eval_count?: number;
    eval_count?: number;
  };
  const text = data.message?.content;
  if (!text) throw new LlmError("EMPTY_RESPONSE", "Ollama returned no text", 502, true);
  ctx.logger.info("ollama chat", { model, images: input.images.length, json: input.json, ms: Date.now() - started });
  return {
    provider: "ollama",
    model,
    text,
    ...(data.message?.thinking ? { thinking: data.message.thinking } : {}),
    thinkingApplied: thinkingSupported,
    ...(data.done_reason ? { doneReason: data.done_reason } : {}),
    timing: {
      totalMs: Date.now() - started,
      loadMs: nsToMs(data.load_duration),
      promptTokens: data.prompt_eval_count,
      outputTokens: data.eval_count,
    },
  };
}

interface PsResponse {
  models?: Array<{ name?: string; model?: string; size_vram?: number; expires_at?: string }>;
}

/** Installed and loaded models. Read-only; a stopped Ollama reports `up: false`. */
export async function ollamaStatus(ctx: LlmProviderContext): Promise<LlmServiceStatus> {
  const base = { provider: "ollama" };
  try {
    const [tags, version, ps] = await Promise.all([
      getJson<TagsResponse>("/api/tags", 4000, ctx.signal),
      getJson<{ version?: string }>("/api/version", 4000, ctx.signal).catch(() => ({}) as { version?: string }),
      getJson<PsResponse>("/api/ps", 4000, ctx.signal).catch(() => ({}) as PsResponse),
    ]);
    const models: LlmModelInfo[] = await Promise.all(
      (tags.models ?? []).map(async (m) => {
        const name = m.name ?? m.model ?? "";
        const capabilities = await getCapabilities(name, ctx.signal).catch(() => undefined);
        return {
          name,
          sizeBytes: m.size,
          digest: m.digest,
          modifiedAt: m.modified_at,
          parameterSize: m.details?.parameter_size,
          quantization: m.details?.quantization_level,
          ...(capabilities ? { capabilities, thinking: capabilities.includes("thinking") } : {}),
        };
      }),
    );
    const loaded: LlmLoadedModel[] = (ps.models ?? []).map((m) => ({ name: m.name ?? m.model ?? "", sizeVramBytes: m.size_vram, expiresAt: m.expires_at }));
    return {
      ...base,
      up: true,
      version: version.version,
      models,
      loaded,
      ready: models.length > 0,
    };
  } catch (error) {
    ctx.signal?.throwIfAborted();
    return { ...base, up: false, models: [], loaded: [], ready: false, error: error instanceof Error ? error.message : String(error) };
  }
}
