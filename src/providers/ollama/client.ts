import { config } from "../../config.js";

/** Small JSON helpers for the local Ollama HTTP API (`OLLAMA_URL`). */

export async function getJson<T>(path: string, timeoutMs: number, signal?: AbortSignal): Promise<T> {
  const timeout = AbortSignal.timeout(timeoutMs);
  const res = await fetch(`${config.ollama.url}${path}`, { signal: signal ? AbortSignal.any([signal, timeout]) : timeout });
  if (!res.ok) throw new Error(`Ollama ${path} responded ${res.status}`);
  return (await res.json()) as T;
}

/** Ollama answers /api/tags. Never throws, except when `signal` aborts. */
export async function isOllamaUp(signal?: AbortSignal): Promise<boolean> {
  try {
    await getJson("/api/tags", 3000, signal);
    return true;
  } catch {
    signal?.throwIfAborted();
    return false;
  }
}

export interface TagsResponse {
  models?: Array<{ name?: string; model?: string; size?: number; digest?: string; modified_at?: string; details?: { parameter_size?: string; quantization_level?: string } }>;
}
