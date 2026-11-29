import { readFile } from "node:fs/promises";
import { setTimeout as delay } from "node:timers/promises";
import { config } from "../../config.js";
import type { Logger } from "../../logger.js";
import type { GenerationProgressEvent } from "../progress.js";

const API = "https://api.bfl.ai";
const pending = new Set(["Pending", "Reasoning", "Generating"]);
const resultSchemaError = "BFL returned an invalid task response";

function httpUrl(value: unknown): string {
  if (typeof value !== "string") throw new Error("BFL returned no result URL");
  const url = new URL(value);
  if (!["https:", "http:"].includes(url.protocol) || url.username || url.password) throw new Error("BFL returned an invalid URL");
  return value;
}

// The returned polling URL may point to a regional BFL API. Never forward the
// API key to a result CDN, arbitrary host, redirect, or an insecure connection.
export function validatePollingUrl(value: unknown): string {
  const original = httpUrl(value);
  const url = new URL(original);
  if (url.protocol !== "https:" || url.port || !/^api(?:\.[a-z0-9-]+)?\.bfl\.ai$/.test(url.hostname)) {
    throw new Error("BFL returned an untrusted polling URL");
  }
  return original;
}

/** BFL accepts URLs or base64. Read local inputs once, without temp files. */
export async function encodeBflMedia(source: string, kind: "image"): Promise<string> {
  if (/^https?:\/\//i.test(source)) return httpUrl(source);
  if (source.startsWith("data:")) {
    const match = /^data:([^;,]+);base64,([A-Za-z0-9+/]+={0,2})$/.exec(source);
    if (!match || match[2].length % 4 !== 0 || !match[1].startsWith(`${kind}/`)) {
      throw new Error(`Invalid BFL ${kind} data URI; expected nonempty base64 ${kind} bytes`);
    }
    return match[2];
  }
  const bytes = await readFile(source);
  if (!bytes.length) throw new Error(`BFL ${kind} input is empty`);
  return bytes.toString("base64");
}

type Json = Record<string, any>;
export interface BflTaskResult {
  url: string;
  mimeType?: string;
}

export function createBflClient(options: { apiKey?: string; timeoutMs?: number; pollIntervalMs?: number; fetch?: typeof fetch } = {}) {
  const apiKey = options.apiKey ?? config.bflApiKey;
  const timeoutMs = options.timeoutMs ?? config.bflRequestTimeoutMs;
  const pollIntervalMs = options.pollIntervalMs ?? 1500;
  const request = options.fetch ?? fetch;
  function requireKey(): string {
    if (!apiKey?.trim()) throw new Error("BFL_API_KEY is not set — required for the bfl provider");
    return apiKey;
  }
  async function json(url: string, init: RequestInit, signal: AbortSignal): Promise<Json> {
    const response = await request(url, {
      ...init,
      headers: { "x-key": requireKey(), "Content-Type": "application/json" },
      redirect: "error",
      signal: AbortSignal.any([signal, AbortSignal.timeout(60_000)]),
    });
    if (!response.ok) {
      // Don't echo upstream bodies: validation responses can repeat input media.
      await response.body?.cancel();
      throw new BflHttpError(response.status);
    }
    const body: unknown = await response.json();
    if (!body || typeof body !== "object" || Array.isArray(body)) throw new Error(resultSchemaError);
    return body as Json;
  }
  return {
    requireKey,
    async generate(endpoint: "flux-3-image", payload: Json, logger: Logger, callerSignal?: AbortSignal,
      report?: { index: number; total: number; onProgress?: (event: GenerationProgressEvent) => void }): Promise<BflTaskResult> {
      requireKey();
      const started = Date.now();
      const timeout = AbortSignal.timeout(timeoutMs);
      const signal = callerSignal ? AbortSignal.any([timeout, callerSignal]) : timeout;
      try {
        signal.throwIfAborted();
        // Never retry submission: a lost response can still represent a paid job.
        const submission = await json(`${API}/v1/${endpoint}`, {
          method: "POST",
          // Enforce the repository contract at the HTTP boundary as well.
          body: JSON.stringify({ ...payload, safety_tolerance: 4 }),
        }, signal);
        if (typeof submission.id !== "string" || !submission.id) throw new Error(resultSchemaError);
        const pollingUrl = validatePollingUrl(submission.polling_url);
        logger.info(`BFL ${endpoint} submitted`, { id: submission.id });
        let previousStage: string | undefined, previousProgress: number | null = null, lastReportAt = 0;
        const emitProgress = (stage: string, rawProgress: unknown) => {
          if (!report?.onProgress || signal.aborted) return;
          const progress = typeof rawProgress === "number" && Number.isFinite(rawProgress) ? rawProgress : null;
          const now = Date.now();
          if (stage === previousStage && progress === previousProgress && now - lastReportAt < 10_000) return;
          previousStage = stage; previousProgress = progress; lastReportAt = now;
          try {
            report.onProgress({ provider: "bfl", index: report.index, total: report.total, jobId: submission.id,
              stage, progress, elapsedMs: Math.max(0, now - started) });
          } catch {
            // A consumer failure must not strand an already paid generation.
            logger.warn("BFL progress consumer failed; continuing generation");
          }
        };
        emitProgress("Submitted", null);
        while (true) {
          await delay(pollIntervalMs, undefined, { signal });
          let polled: Json;
          try {
            polled = await json(pollingUrl, { method: "GET" }, signal);
          } catch (error) {
            if (signal.aborted) throw error;
            if (error instanceof BflHttpError && error.status !== 429 && error.status < 500) throw error;
            // Only network failures, request timeouts, and transient HTTP statuses
            // retry; malformed JSON/responses must fail explicitly.
            if (!(error instanceof BflHttpError) && !(error instanceof TypeError) && !(error instanceof Error && error.name === "TimeoutError")) throw error;
            logger.warn("BFL polling temporarily failed; retrying", { id: submission.id, error: String(error) });
            continue;
          }
          if (polled.id !== submission.id) throw new Error("BFL polling returned a different task id");
          if (typeof polled.status === "string") emitProgress(polled.status, polled.progress);
          if (pending.has(polled.status)) continue;
          if (polled.status !== "Ready") throw new Error(`BFL task ${submission.id} failed: ${String(polled.status)}`);
          const url = httpUrl(polled.result?.sample);
          return {
            url,
            mimeType: typeof polled.result?.content_type === "string" ? polled.result.content_type : undefined,
          };
        }
      } catch (error) {
        if (callerSignal?.aborted) throw callerSignal.reason ?? new Error("BFL request cancelled; submitted work may still run and be billed");
        if (timeout.aborted) throw new Error(`BFL timed out after ${timeoutMs}ms; submitted work may still run and be billed`);
        throw error;
      }
    },
  };
}

class BflHttpError extends Error {
  constructor(readonly status: number) {
    const hint = status === 401 || status === 403 ? "; check BFL_API_KEY and model access" : status === 402 ? "; check BFL credits" : "";
    super(`BFL HTTP ${status}${hint}`);
  }
}

export async function runIndependentBflJobs<T>(n: number, run: (index: number) => Promise<T>, logger: Logger, signal?: AbortSignal): Promise<T[]> {
  const results: T[] = [];
  const errors: string[] = [];
  for (let i = 0; i < n; i++) {
    signal?.throwIfAborted();
    try {
      results.push(await run(i));
    } catch (error) {
      if (signal?.aborted) throw error;
      errors.push(error instanceof Error ? error.message : String(error));
      logger.error(`BFL job ${i + 1}/${n} failed`, { error: errors.at(-1) });
    }
  }
  if (!results.length) throw new Error(`All ${errors.length} BFL request(s) failed: ${errors.join("; ")}`);
  if (errors.length) logger.warn(`Returning ${results.length}/${n} successful BFL results`);
  return results;
}
