import { acquireComfySlot } from "./gate.js";
import { randomInt, randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { config } from "../../config.js";
import type { GeneratedImage, ImageProvider, ProviderContext } from "../types.js";
import { comfyuiImageRequestSchema, type ComfyuiImageRequest } from "./schema.js";
import { stitchMaskedEdit } from "./masked-edit.js";
import { buildKleinEditWorkflow, buildKrea2InpaintWorkflow, buildSdxlInpaintWorkflow, finishInpaint, prepareInpaint } from "./inpaint.js";
import { applyLoraStack, listComfyLoras, resolveComfyLoras } from "./loras.js";
import { applyCheckpoint, chooseCheckpoint, listComfyCheckpoints } from "./checkpoints.js";
import { buildQwenEditWorkflow, prepareQwenEdit } from "./qwen-edit.js";
import { addLivePreview, hasPreviewNode, isRemoteComfy, openPreviewSocket, wantsLivePreview, type PreviewSocket } from "./live-preview.js";

type Workflow = Record<string, { class_type: string; inputs: Record<string, unknown> }>;
export interface HistoryEntry {
  status?: { completed?: boolean; status_str?: string; messages?: [string, Record<string, string>][] };
  outputs?: Record<string, { images?: { filename: string; subfolder?: string; type?: string }[] }>;
}

// Krea2 two-pass graph: generate at final size / 1.5 (multiples of 16), then a 1.5x upscale refine pass.
export async function buildKrea2Workflow(input: ComfyuiImageRequest, seed: number): Promise<Workflow> {
  const workflow: Workflow = JSON.parse(await readFile(
    path.join(config.repoRoot, "comfyui-workflows", "krea2_t2i_API.json"), "utf8",
  ));
  const [w, h] = (input.aspectRatio ?? "1:1").split(":").map(Number);
  const long = { "1K": 1024, "2K": 2048, "4K": 4096 }[input.resolution ?? "1K"];
  const finalW = w >= h ? long : Math.round(long * w / h);
  const finalH = w >= h ? Math.round(long * h / w) : long;
  const toLatent = (px: number) => Math.max(16, Math.round(px / 1.5 / 16) * 16);
  workflow["27"].inputs.value = input.prompt;
  workflow["6"].inputs.width = toLatent(finalW);
  workflow["6"].inputs.height = toLatent(finalH);
  workflow["6"].inputs.batch_size = 1;
  workflow["2"].inputs.seed = seed;
  workflow["19"].inputs.seed = seed;
  applyCheckpoint(workflow, "9", input.checkpoint ?? config.comfyuiKrea2Unet);
  if (config.comfyuiKrea2Clip) workflow["7"].inputs.clip_name = config.comfyuiKrea2Clip;
  if (config.comfyuiKrea2Vae) workflow["8"].inputs.vae_name = config.comfyuiKrea2Vae;
  applyLoraStack(workflow, input.loras, ["9", 0], ["7", 0]);
  return workflow;
}

// MOSS text-to-image graph: Flux 2 latents at the final size (no upscale pass), ModelSamplingAuraFlow shift 5,
// CFGGuider with a real negative prompt.
export async function buildMossWorkflow(input: ComfyuiImageRequest, seed: number): Promise<Workflow> {
  const workflow: Workflow = JSON.parse(await readFile(
    path.join(config.repoRoot, "comfyui-workflows", "moss_t2i_API.json"), "utf8"));
  const [w, h] = (input.aspectRatio ?? "1:1").split(":").map(Number);
  const long = { "1K": 1024, "2K": 2048, "4K": 4096 }[input.resolution ?? "1K"];
  const align = (px: number) => Math.max(16, Math.round(px / 16) * 16);
  workflow["1"].inputs.unet_name = input.checkpoint ?? config.comfyuiMossUnet ?? "";
  workflow["5"].inputs.text = input.prompt;
  workflow["14"].inputs.text = input.negativePrompt ?? "";
  workflow["6"].inputs.width = align(w >= h ? long : long * w / h);
  workflow["6"].inputs.height = align(w >= h ? long * h / w : long);
  workflow["6"].inputs.batch_size = 1;
  workflow["8"].inputs.noise_seed = seed;
  workflow["7"].inputs.steps = input.steps ?? 25;
  workflow["9"].inputs.sampler_name = input.sampler ?? "er_sde";
  workflow["10"].inputs.cfg = input.cfg ?? 2.5;
  applyLoraStack(workflow, input.loras, ["1", 0], ["2", 0]);
  if (input.slg) {
    workflow["40"] = { class_type: "SkipLayerGuidanceDiTSimple",
      inputs: { model: ["15", 0], double_layers: "", single_layers: "22", start_percent: 0, end_percent: 0.5 } };
    workflow["7"].inputs.model = ["40", 0];
    workflow["10"].inputs.model = ["40", 0];
  }
  return workflow;
}

// Qwen Image 2.1 text-to-image graph: TextEncodeQwenImage21 (CFG 1, no negative), KSampler euler/simple 25 steps,
// its texture-fix VAE. Dimensions target 0.98/2/4 megapixels (1 MP = 1024x1024, multiples of 8) for any aspect ratio.
export async function buildQwenT2iWorkflow(input: ComfyuiImageRequest, seed: number): Promise<Workflow> {
  const workflow: Workflow = JSON.parse(await readFile(
    path.join(config.repoRoot, "comfyui-workflows", "qwen21_t2i_API.json"), "utf8"));
  const [w, h] = (input.aspectRatio ?? "1:1").split(":").map(Number);
  const area = { "1K": 0.98, "2K": 2, "4K": 4 }[input.resolution ?? "1K"] * 1024 * 1024;
  const align = (px: number) => Math.max(8, Math.round(px / 8) * 8);
  workflow["459:452"].inputs.prompt = input.prompt;
  workflow["459:456"].inputs.width = align(Math.sqrt(area * w / h));
  workflow["459:456"].inputs.height = align(Math.sqrt(area * h / w));
  workflow["459:458"].inputs.seed = seed;
  applyCheckpoint(workflow, "459:451", input.checkpoint ?? config.comfyuiQwen21Unet);
  if (config.comfyuiQwen21Clip) workflow["459:453"].inputs.clip_name = config.comfyuiQwen21Clip;
  if (config.comfyuiQwen21Vae) workflow["459:454"].inputs.vae_name = config.comfyuiQwen21Vae;
  applyLoraStack(workflow, input.loras, ["459:451", 0], ["459:453", 0]);
  return workflow;
}

export async function request(endpoint: string, deadline: number, signal?: AbortSignal, init?: RequestInit): Promise<Response> {
  signal?.throwIfAborted();
  const remaining = deadline - Date.now();
  if (remaining <= 0) throw new Error("ComfyUI generation timed out");
  const timeout = AbortSignal.timeout(Math.min(10_000, remaining));
  const response = await fetch(`${config.comfyuiBaseUrl}${endpoint}`, {
    ...init, signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
  });
  if (!response.ok) throw new Error(`ComfyUI ${endpoint} failed (${response.status}): ${await response.text()}`);
  return response;
}

export async function waitForOutputs(promptId: string, deadline: number, signal?: AbortSignal): Promise<HistoryEntry> {
  let failures = 0;
  while (Date.now() < deadline) {
    signal?.throwIfAborted();
    let history: Record<string, HistoryEntry>;
    try {
      history = await (await request(`/history/${encodeURIComponent(promptId)}`, deadline, signal)).json() as Record<string, HistoryEntry>;
      failures = 0;
    } catch (error) {
      signal?.throwIfAborted();
      if (++failures >= 5) throw new Error(`ComfyUI polling failed for prompt ${promptId}: ${String(error)}`);
      await sleep(Math.min(1500, Math.max(1, deadline - Date.now())), undefined, { signal });
      continue;
    }
    const entry = history[promptId];
    // Check errors first: failed histories can also mark completed=true.
    if (entry?.status?.status_str === "error") {
      const detail = entry.status.messages?.find(([kind]) => kind === "execution_error")?.[1];
      throw new Error(`ComfyUI prompt ${promptId} failed: ${detail?.exception_message ?? detail?.exception_type ?? "workflow execution error"}${detail?.node_id ? ` (node ${detail.node_id})` : ""}`);
    }
    if (entry?.status?.completed) return entry;
    await sleep(Math.min(1500, Math.max(1, deadline - Date.now())), undefined, { signal });
  }
  throw new Error(`ComfyUI generation timed out for prompt ${promptId}; the gateway cancels its own job`);
}

/** Free the GPU for a job nobody is waiting for. Touches only this prompt id: removes it if still pending, and
 * interrupts only if /queue shows it is the one running, so another app's job is never stopped. Best effort. */
export async function cancelOwnPrompt(promptId: string, logger: ProviderContext["logger"]): Promise<void> {
  const call = (endpoint: string, init?: RequestInit) =>
    fetch(`${config.comfyuiBaseUrl}${endpoint}`, { ...init, signal: AbortSignal.timeout(5_000) });
  const post = (endpoint: string, body: unknown) =>
    call(endpoint, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  try {
    await post("/queue", { delete: [promptId] });
    const queue = await (await call("/queue")).json() as { queue_running?: unknown[][] };
    const running = (queue.queue_running ?? []).some((item) => item?.[1] === promptId);
    if (running) await post("/interrupt", { prompt_id: promptId });
    logger.info("Cancelled local ComfyUI job nobody is waiting for", { promptId, interrupted: running });
  } catch (error) {
    logger.warn("Could not cancel local ComfyUI job; it may keep running", { promptId, error: String(error) });
  }
}

export const comfyuiProvider: ImageProvider<ComfyuiImageRequest> = {
  name: "comfyui",
  schema: comfyuiImageRequestSchema,
  listLoras: (model, ctx) => listComfyLoras(model, ctx.signal),
  listCheckpoints: (model, ctx) => listComfyCheckpoints(model, ctx.signal),
  async generate(input, ctx: ProviderContext): Promise<GeneratedImage[]> {
    ctx.signal?.throwIfAborted();
    const chosen = await chooseCheckpoint(input.model, input.checkpoint, ctx.signal);
    if (chosen.source !== "request") ctx.logger.info("No checkpoint requested; using the gateway default", { model: input.model, ...chosen });
    input = { ...input, checkpoint: chosen.checkpoint };
    input = { ...input, loras: await resolveComfyLoras(input.model, input.loras, ctx.signal) };
    const qwen = input.model === "qwen21-edit" ? await prepareQwenEdit(input) : undefined;
    const edit = qwen?.edit;
    const sdxl = input.model === "sdxl-inpaint";
    // Anima (Qwen-Image VAE 8x + DiT patch 2) and Krea2 both need multiples of 16.
    const klein = input.model === "flux3-klein-edit";
    const inpaint = input.model === "krea2-inpaint" || sdxl || klein ? await prepareInpaint(input, 16, klein) : undefined;
    const moss = input.model === "moss";
    const qwenT2i = input.model === "qwen21";
    const outputNode = qwen || qwenT2i ? "461" : klein ? "32" : inpaint ? "23" : moss ? "13" : "22";
    const images: GeneratedImage[] = [];
    for (let i = 0; i < input.n; i++) {
      ctx.signal?.throwIfAborted();
      const seed = input.seed === undefined ? randomInt(0, 2 ** 32) : (input.seed + i) % (2 ** 32);
      const workflow = qwen ? await buildQwenEditWorkflow(input, seed, qwen)
        : inpaint ? await (sdxl ? buildSdxlInpaintWorkflow : klein ? buildKleinEditWorkflow : buildKrea2InpaintWorkflow)(input, seed, inpaint)
        : moss ? await buildMossWorkflow(input, seed) : qwenT2i ? await buildQwenT2iWorkflow(input, seed) : await buildKrea2Workflow(input, seed);
      // Wait here, not in ComfyUI's queue; the deadline only starts once the job really starts.
      const release = await acquireComfySlot(ctx.signal);
      const deadline = Date.now() + config.comfyuiImageTimeoutMs;
      let promptId: string;
      let history: HistoryEntry;
      try {
        // Live per-step previews (see live-preview.ts): only for a caller that can receive them, and only
        // where the server has the preview node. The socket must be open before the prompt is queued and
        // share its client id, because ComfyUI sends preview frames only to the client that queued it.
        const clientId = randomUUID();
        let preview: PreviewSocket | undefined;
        let queued: Workflow = workflow;
        if (ctx.onPartialImage && wantsLivePreview(workflow) && await hasPreviewNode(ctx.signal)) {
          let partialIndex = 0;
          preview = await openPreviewSocket(clientId, (frame) => ctx.onPartialImage?.({ index: i, partialIndex: partialIndex++, ...frame }), ctx.signal);
          if (preview) queued = addLivePreview(workflow, isRemoteComfy(config.comfyuiBaseUrl));
        }
        try {
          // Never retry submission: a dropped response may still have queued GPU work.
          const submitted = await (await request("/prompt", deadline, ctx.signal, {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ prompt: queued, client_id: clientId }),
          })).json() as { prompt_id?: string; error?: unknown; node_errors?: unknown };
          if (typeof submitted.prompt_id !== "string" || !submitted.prompt_id || submitted.error ||
              (submitted.node_errors && Object.keys(submitted.node_errors).length > 0)) {
            throw new Error(`ComfyUI rejected the ${input.model} workflow: ${JSON.stringify(submitted)}`);
          }
          promptId = submitted.prompt_id;
          ctx.logger.info("Queued local ComfyUI image", { promptId, seed, index: i, model: input.model,
            ...(preview ? { livePreview: true } : {}),
            ...(input.checkpoint ? { checkpoint: input.checkpoint } : {}),
            ...(input.loras?.length ? { loras: input.loras } : {}),
            ...(edit ? { crop: edit.crop, processingWidth: edit.processingWidth, processingHeight: edit.processingHeight } : {}),
            ...(inpaint ? { width: inpaint.alignedWidth, height: inpaint.alignedHeight, strength: input.strength ?? 90, masked: inpaint.hasMask } : {}) });
          try {
            history = await waitForOutputs(promptId, deadline, ctx.signal);
          } catch (error) {
            if (ctx.signal?.aborted || Date.now() >= deadline) await cancelOwnPrompt(promptId, ctx.logger);
            throw error;
          }
        } finally { preview?.close(); }

      } finally { release(); }
      // Only the final PreviewImage, never the base-pass preview or another user's output.
      const output = history.outputs?.[outputNode]?.images?.[0];
      if (!output || typeof output.filename !== "string" || !output.filename) {
        throw new Error(`ComfyUI prompt ${promptId} returned no final ${qwen || qwenT2i ? "Qwen 2.1" : sdxl ? "SDXL" : klein ? "Flux 3 Klein" : moss ? "MOSS" : "Krea2"} image (node ${outputNode})`);
      }
      const params = new URLSearchParams({ filename: output.filename, subfolder: output.subfolder ?? "", type: output.type ?? "temp" });
      const response = await request(`/view?${params}`, deadline, ctx.signal);
      const mimeType = response.headers.get("content-type")?.split(";")[0].trim() ?? "image/png";
      if (!mimeType.startsWith("image/")) throw new Error(`ComfyUI returned a non-image result: ${mimeType}`);
      let bytes: Buffer = Buffer.from(await response.arrayBuffer());
      if (!bytes.length) throw new Error(`ComfyUI prompt ${promptId} returned an empty image`);
      if (edit) {
        ctx.signal?.throwIfAborted();
        bytes = await stitchMaskedEdit(edit, bytes, input.feather ?? 8);
      }
      if (inpaint) {
        ctx.signal?.throwIfAborted();
        bytes = await finishInpaint(inpaint, bytes, input.feather ?? 8);
      }
      images.push({ provider: "comfyui", mimeType: edit || inpaint ? "image/png" : mimeType, base64: bytes.toString("base64") });
    }
    return images;
  },
};
