import { config } from "../../config.js";
import { checkpointNameSchema } from "../../schemas/checkpoints.js";
import type { ProviderCheckpointCatalog } from "../types.js";
import type { ComfyWorkflow } from "./loras.js";
import { localModelFamily, normalizeModelName } from "./models.js";
import { findSdxlProfile } from "./sdxl-models.js";

/** Supports both static combos and KJ's dynamic COMBO options. */
function comboOptions(field: unknown): string[] {
  if (!Array.isArray(field)) throw new Error("ComfyUI checkpoint catalog returned a malformed loader combo");
  const [first, second] = field;
  const options = Array.isArray(first) ? first : first === "COMBO" ? second?.options : undefined;
  if (!Array.isArray(options) || !options.every((name) => typeof name === "string")) {
    throw new Error("ComfyUI checkpoint catalog returned invalid loader filenames");
  }
  return options;
}

async function loaderNames(type: "UNETLoader" | "GGUFLoaderKJ", signal?: AbortSignal): Promise<string[] | undefined> {
  signal?.throwIfAborted();
  const timeout = AbortSignal.timeout(10_000);
  const response = await fetch(`${config.comfyuiBaseUrl}/object_info/${type}`, {
    signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
  });
  if (response.status === 404) return undefined; // An optional loader may be absent.
  if (!response.ok) throw new Error(`ComfyUI checkpoint catalog failed for ${type} (${response.status})`);
  const info = await response.json() as Record<string, { input?: { required?: Record<string, unknown> } }>;
  if (!info || typeof info !== "object" || Array.isArray(info)) throw new Error("ComfyUI checkpoint catalog returned invalid object_info");
  if (!Object.hasOwn(info, type)) return undefined;
  return comboOptions(info[type]?.input?.required?.[type === "UNETLoader" ? "unet_name" : "model_name"]);
}

/** Supported sdxl-inpaint checkpoints that this ComfyUI actually lists in CheckpointLoaderSimple. */
async function simpleLoaderNames(type: "CheckpointLoaderSimple" | "UNETLoader", field: string, signal?: AbortSignal): Promise<string[]> {
  signal?.throwIfAborted();
  const timeout = AbortSignal.timeout(10_000);
  const response = await fetch(`${config.comfyuiBaseUrl}/object_info/${type}`, {
    signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
  });
  if (!response.ok) throw new Error(`ComfyUI checkpoint catalog failed for ${type} (${response.status})`);
  const info = await response.json() as Record<string, { input?: { required?: Record<string, unknown> } }>;
  if (!info || typeof info !== "object" || !Object.hasOwn(info, type)) throw new Error(`ComfyUI has no ${type} loader`);
  return comboOptions(info[type]?.input?.required?.[field]);
}

/** Every file this ComfyUI lists in an sdxl-inpaint profile folder, from the loader that profile needs. */
async function listSdxlCheckpoints(model: string, signal?: AbortSignal): Promise<ProviderCheckpointCatalog> {
  const [checkpointFiles, unetFiles] = await Promise.all([
    simpleLoaderNames("CheckpointLoaderSimple", "ckpt_name", signal),
    simpleLoaderNames("UNETLoader", "unet_name", signal),
  ]);
  const installed = [
    ...checkpointFiles.filter((name) => findSdxlProfile(name)?.loader === "checkpoint"),
    ...unetFiles.filter((name) => findSdxlProfile(name)?.loader === "unet"),
  ];
  const checkpoints = [...new Map(installed.filter((name) => checkpointNameSchema.safeParse(name).success)
    .map((name) => [normalizeModelName(name), name])).values()].sort();
  return { provider: "comfyui", model, modelFamily: "sdxl", checkpoints };
}

export async function listComfyCheckpoints(model: string, signal?: AbortSignal): Promise<ProviderCheckpointCatalog> {
  const modelFamily = localModelFamily(model);
  if (modelFamily === "sdxl") return listSdxlCheckpoints(model, signal);
  if (modelFamily === "moss") {
    // Any diffusion-model filename whose basename contains "moss" (fine-tunes included).
    const unet = await simpleLoaderNames("UNETLoader", "unet_name", signal);
    const checkpoints = [...new Map(unet.filter((name) => checkpointNameSchema.safeParse(name).success &&
      /moss/i.test(name.split(/[\\/]/).at(-1) ?? "")).map((name) => [normalizeModelName(name), name])).values()].sort();
    return { provider: "comfyui", model, modelFamily, checkpoints };
  }
  if (modelFamily === "klein") {
    // The basename names Flux 3 Klein diffusion weights.
    const unet = await simpleLoaderNames("UNETLoader", "unet_name", signal);
    const checkpoints = [...new Map(unet.filter((name) => checkpointNameSchema.safeParse(name).success &&
      /flux[-_ ]?3[-_ ]?klein/i.test(name.split(/[\\/]/).at(-1) ?? "")).map((name) => [normalizeModelName(name), name])).values()].sort();
    return { provider: "comfyui", model, modelFamily, checkpoints };
  }
  const [unet, gguf] = await Promise.all([loaderNames("UNETLoader", signal), loaderNames("GGUFLoaderKJ", signal)]);
  if (!unet && !gguf) throw new Error("ComfyUI has no supported checkpoint loaders (UNETLoader/GGUFLoaderKJ)");
  const belongs = modelFamily === "krea2" ? /krea2/i : /qwen[-_ ]?image[-_ ]?2[._]?1/i;
  const names = [...(unet ?? []).filter((name) => !/\.gguf$/i.test(name)), ...(gguf ?? []).filter((name) => /\.gguf$/i.test(name))];
  const checkpoints = [...new Map(names.filter((name) => checkpointNameSchema.safeParse(name).success && belongs.test(name))
    .map((name) => [normalizeModelName(name), name])).values()].sort();
  return { provider: "comfyui", model, modelFamily, checkpoints };
}

/** The user's own `.env` default for a model, if any. The repo ships none. */
export function configuredCheckpoint(model: string): string | undefined {
  switch (localModelFamily(model)) {
    case "krea2": return config.comfyuiKrea2Unet;
    case "qwen21": return config.comfyuiQwen21Unet;
    case "klein": return config.comfyuiFlux3KleinUnet;
    case "sdxl": return config.comfyuiSdxlCheckpoint;
    case "moss": return config.comfyuiMossUnet;
  }
}

/**
 * The checkpoint a job runs: the request's pick (checked against a fresh catalog), else the user's
 * `.env` default, else the first entry of the live catalog, so an omitted checkpoint ("gateway
 * default") still runs on something this ComfyUI actually has. The repo names no model itself.
 */
export async function chooseCheckpoint(model: string, checkpoint: string | undefined,
  signal?: AbortSignal): Promise<{ checkpoint: string; source: "request" | "env" | "catalog" }> {
  const requested = await resolveComfyCheckpoint(model, checkpoint, signal);
  if (requested !== undefined) return { checkpoint: requested, source: "request" };
  const configured = configuredCheckpoint(model);
  if (configured) return { checkpoint: configured, source: "env" };
  const [first] = (await listComfyCheckpoints(model, signal)).checkpoints;
  if (!first) {
    throw new Error(`${model} has no checkpoint to run: ComfyUI lists none for it (GET /v1/images/checkpoints?provider=comfyui&model=${model})`);
  }
  return { checkpoint: first, source: "catalog" };
}

/** For graph builders called with an already chosen checkpoint (generate always chooses one first). */
export function requireCheckpoint(model: string, checkpoint: string | undefined): string {
  const chosen = checkpoint ?? configuredCheckpoint(model);
  if (!chosen) {
    throw new Error(`${model} needs a checkpoint: pick one from GET /v1/images/checkpoints?provider=comfyui&model=${model}`);
  }
  return chosen;
}

/** Reject stale or cross-family names, never substitute a fuzzy/basename match. */
export async function resolveComfyCheckpoint(model: string, checkpoint: string | undefined,
  signal?: AbortSignal): Promise<string | undefined> {
  if (checkpoint === undefined) return undefined;
  const catalog = await listComfyCheckpoints(model, signal);
  const name = catalog.checkpoints.find((candidate) => normalizeModelName(candidate) === normalizeModelName(checkpoint));
  if (!name) throw new Error(`Checkpoint "${checkpoint}" is not available for ${model}; refresh the checkpoint catalog`);
  return name;
}

/** Both loaders output MODEL at socket 0, so downstream links stay valid. */
export function applyCheckpoint(workflow: ComfyWorkflow, nodeId: string, checkpoint?: string): void {
  if (checkpoint === undefined) return;
  if (!workflow[nodeId]) throw new Error(`Missing model loader node ${nodeId}`);
  workflow[nodeId] = /\.gguf$/i.test(checkpoint) ? {
    class_type: "GGUFLoaderKJ",
    inputs: { model_name: checkpoint, extra_model_name: "none", dequant_dtype: "default", patch_dtype: "default",
      patch_on_device: false, enable_fp16_accumulation: false, attention_override: "none" },
  } : {
    ...workflow[nodeId], class_type: "UNETLoader", inputs: { unet_name: checkpoint, weight_dtype: "default" },
  };
}
