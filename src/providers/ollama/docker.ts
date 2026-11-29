import { execFile } from "node:child_process";
import { config } from "../../config.js";
import { logger } from "../../logger.js";
import { getJson, isOllamaUp, type TagsResponse } from "./client.js";

/**
 * Start/stop control for an existing local Ollama Docker container
 * (`OLLAMA_CONTAINER_NAME`). Docker and Ollama's own API are the source of
 * truth: a container started or stopped elsewhere still reports correctly.
 * The one exception is a start launched here: while it runs, its progress
 * (pull %, loading into memory) is the status, and "ready" appears only once
 * Ollama answers and the requested model (if any) is loaded.
 */

export type OllamaDockerState = "idle" | "starting" | "ready" | "error";
export interface OllamaDockerStatus {
  status: OllamaDockerState;
  message: string | null;
  container: string;
  url: string;
  /** Model being prepared by a start in progress. */
  model?: string;
  /** Why the most recent start launched here failed, until the next start. */
  lastError?: string;
}

type DockerRunner = (args: string[], timeoutMs: number) => Promise<string>;

const runDocker: DockerRunner = (args, timeoutMs) => new Promise((resolve, reject) => {
  execFile("docker", args, { timeout: timeoutMs, windowsHide: true }, (error, stdout, stderr) => {
    if (error) reject(new Error(stderr?.trim() || error.message));
    else resolve(stdout.trim());
  });
});
let docker: DockerRunner = runDocker;

/** Test hook: replace the docker CLI. */
export function setDockerRunner(runner?: DockerRunner): void {
  docker = runner ?? runDocker;
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** null: the container doesn't exist, or the Docker CLI/daemon is unreachable. */
async function containerState(): Promise<string | null> {
  try {
    return await docker(["inspect", "--format", "{{.State.Status}}", config.ollama.container], 20_000);
  } catch {
    return null;
  }
}

/** Never re-asks the registry for a model already on disk (a moved tag would silently swap it). */
async function hasModelLocally(model: string): Promise<boolean> {
  try {
    const { models } = await getJson<TagsResponse>("/api/tags", 5000);
    return Array.isArray(models) && models.some((m) => m.name === model || m.model === model);
  } catch {
    return false;
  }
}

/** Pull the model only if it is missing, then load it into memory with a zero-token generate. */
async function heatModel(model: string, deadline: number, onProgress: (message: string) => void): Promise<void> {
  const remaining = () => AbortSignal.timeout(Math.max(1000, deadline - Date.now()));
  if (await hasModelLocally(model)) {
    onProgress(`${model} is already on disk; skipping the pull`);
  } else {
    onProgress(`Pulling ${model}…`);
    const res = await fetch(`${config.ollama.url}/api/pull`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: model, stream: true }),
      signal: remaining(),
    });
    if (!res.ok || !res.body) throw new Error(`Ollama pull failed (${res.status})`);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let end: number;
      while ((end = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, end).trim();
        buffer = buffer.slice(end + 1);
        if (!line) continue;
        const event = JSON.parse(line) as { error?: string; status?: string; total?: number; completed?: number };
        if (event.error) throw new Error(event.error);
        if (event.total && event.completed) onProgress(`Pulling ${model}… ${Math.round((event.completed / event.total) * 100)}%`);
        else if (event.status) onProgress(`${event.status} ${model}…`);
      }
    }
  }
  onProgress(`Loading ${model} into memory…`);
  const loaded = await fetch(`${config.ollama.url}/api/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model, prompt: "", stream: false }),
    signal: remaining(),
  });
  if (!loaded.ok) throw new Error(`Could not load ${model} (${loaded.status})`);
}

// Set only while a start launched here runs; cleared when it settles.
let starting: { model?: string; message: string } | null = null;
let startToken = 0;
let lastError: string | undefined;

const describe = (status: OllamaDockerState, message: string | null, extra: Partial<OllamaDockerStatus> = {}): OllamaDockerStatus => ({
  status, message, container: config.ollama.container, url: config.ollama.url,
  ...(lastError ? { lastError } : {}), ...extra,
});

export async function getOllamaDockerStatus(): Promise<OllamaDockerStatus> {
  if (starting) return describe("starting", starting.message, starting.model ? { model: starting.model } : {});
  const state = await containerState();
  if (state === null) return describe("error", `Container "${config.ollama.container}" not found, or Docker is not running`);
  if (state !== "running") return describe("idle", null);
  return (await isOllamaUp())
    ? describe("ready", null)
    : describe("starting", "Container is up; waiting for Ollama to answer…");
}

/**
 * Starts the container in the background; poll the status. With `model`, it is pulled if missing and
 * loaded into memory; without one, no model is downloaded or loaded.
 */
export async function startOllamaContainer(model?: string): Promise<OllamaDockerStatus> {
  if (starting) return getOllamaDockerStatus();
  const token = ++startToken;
  lastError = undefined;
  starting = { model, message: "Starting the container…" };
  const deadline = Date.now() + config.ollama.startTimeoutMs;
  const progress = (message: string) => { if (token === startToken && starting) starting.message = message; };
  void (async () => {
    try {
      await docker(["start", config.ollama.container], 60_000);
      if (token !== startToken) return;
      progress("Waiting for Ollama to answer…");
      while (!(await isOllamaUp())) {
        if (token !== startToken) return;
        if (Date.now() >= deadline) throw new Error(`Ollama did not come up within ${Math.round(config.ollama.startTimeoutMs / 60_000)} minutes`);
        await sleep(2000);
      }
      if (model) await heatModel(model, deadline, progress);
      if (token !== startToken) return;
      logger.info("Local Ollama container ready", { container: config.ollama.container, ...(model ? { model } : {}) });
    } catch (error) {
      if (token !== startToken) return;
      lastError = error instanceof Error ? error.message : String(error);
      logger.error("Local Ollama failed to start", { container: config.ollama.container, error: lastError });
    } finally {
      if (token === startToken) starting = null;
    }
  })();
  return getOllamaDockerStatus();
}

/** Stops the container and cancels a start in progress. */
export async function stopOllamaContainer(): Promise<OllamaDockerStatus> {
  startToken++;
  starting = null;
  try {
    await docker(["stop", config.ollama.container], 60_000);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    logger.error("Local Ollama failed to stop", { container: config.ollama.container, error: message });
    return describe("error", message);
  }
  logger.info("Local Ollama container stopped", { container: config.ollama.container });
  return describe("idle", null);
}
