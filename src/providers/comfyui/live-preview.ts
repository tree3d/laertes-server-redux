import { config } from "../../config.js";

/**
 * Live per-step previews for local ComfyUI image workflows: a KJNodes `ModelPreviewOverrideKJ` node is
 * spliced in front of each sampler's model, so it taps the model that actually
 * drives generation, and streams every step's preview over ComfyUI's own
 * websocket as a `kj_preview_override` message. Nothing is written to disk.
 *
 * The node is added to a copy of the workflow only where the target server has
 * it installed — never baked into a workflow file — so a server without KJNodes
 * still runs the job, just without previews.
 */
export const PREVIEW_NODE = "ModelPreviewOverrideKJ";

type WorkflowNode = { class_type: string; inputs: Record<string, unknown>; _meta?: { title: string } };
type Workflow = Record<string, WorkflowNode>;

// Nodes that sample with a model: their `model` input is what the preview taps.
// A scheduler's model (BasicScheduler, only read for sigmas) is left alone.
const SAMPLER_CLASS = /KSampler|Guider|^SamplerCustom/;
const isLink = (v: unknown): v is [string, number] => Array.isArray(v) && v.length === 2 && typeof v[0] === "string";

const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "::1", "[::1]"]);
export function isRemoteComfy(baseUrl: string): boolean {
  try { return !LOOPBACK_HOSTS.has(new URL(baseUrl).hostname); } catch { return true; }
}

// Image models (4-D latents) get one JPEG frame per step. Remote servers
// stream every step over the network, so they send a smaller, lower-quality one.
export function previewNodeInputs(model: [string, number], remote: boolean): Record<string, unknown> {
  return {
    model,
    max_resolution: remote ? 512 : 1024,
    jpeg_quality: remote ? 70 : 80,
    suppress_default_preview: true,
    preview_frames: 1,
    preview_fps: 13,
    tiny_vae: "none",
  };
}

/** Whether a workflow would gain a preview: it samples, and has none already. */
export function wantsLivePreview(workflow: Workflow): boolean {
  const nodes = Object.values(workflow);
  if (nodes.some((n) => n?.class_type === PREVIEW_NODE)) return false;
  return nodes.some((n) => SAMPLER_CLASS.test(n?.class_type ?? "") && isLink(n.inputs?.model));
}

/**
 * A copy of the workflow with one preview node per distinct model source feeding
 * its samplers (a two-pass workflow whose passes share a model gets one node;
 * separate models, one each), the samplers rewired through it.
 */
export function addLivePreview(workflow: Workflow, remote = false): Workflow {
  const wf = structuredClone(workflow);
  const previewFor = new Map<string, string>();
  let n = 0;
  for (const [id, node] of Object.entries(wf)) {
    if (!SAMPLER_CLASS.test(node?.class_type ?? "") || !isLink(node.inputs?.model)) continue;
    const source = node.inputs.model;
    const key = `${source[0]}:${source[1]}`;
    if (!previewFor.has(key)) {
      const previewId = `livePreview${++n}`;
      wf[previewId] = { class_type: PREVIEW_NODE, inputs: previewNodeInputs(source, remote), _meta: { title: "Live preview" } };
      previewFor.set(key, previewId);
    }
    wf[id].inputs.model = [previewFor.get(key)!, 0];
  }
  return wf;
}

// Whether the server has the preview node. Cached per server; an unreachable
// server or an unknown class counts as "no" (an unknown class answers 200 {}).
const NODE_CHECK_TTL_MS = 5 * 60 * 1000;
const nodeChecks = new Map<string, { at: number; has: boolean }>();
export async function hasPreviewNode(signal?: AbortSignal): Promise<boolean> {
  const key = config.comfyuiBaseUrl;
  const cached = nodeChecks.get(key);
  if (cached && Date.now() - cached.at < NODE_CHECK_TTL_MS) return cached.has;
  let has = false;
  try {
    const timeout = AbortSignal.timeout(5000);
    const response = await fetch(`${key}/object_info/${PREVIEW_NODE}`, { signal: signal ? AbortSignal.any([signal, timeout]) : timeout });
    has = response.ok && Boolean(((await response.json()) as Record<string, unknown> | null)?.[PREVIEW_NODE]);
  } catch {
    signal?.throwIfAborted();
  }
  nodeChecks.set(key, { at: Date.now(), has });
  return has;
}
/** Test hook: forget cached node lookups. */
export function resetPreviewNodeCache(): void { nodeChecks.clear(); }

const PREVIEW_MIME = /^image\/(jpeg|png|webp)$/;

export interface PreviewSocket { close(): void }

/**
 * Opens a websocket for `clientId` and forwards each `kj_preview_override`
 * frame to `onFrame`. ComfyUI sends those only to the client id that queued the
 * prompt, so the caller MUST queue the prompt with this same id — and only
 * after this resolves, or the first steps can be emitted before ComfyUI knows
 * the client. The socket belongs to one prompt, so no frame needs attributing.
 * Resolves with undefined (previews simply off) if the socket can't open within
 * 5s; a preview problem never fails the generation.
 */
export async function openPreviewSocket(
  clientId: string,
  onFrame: (frame: { mimeType: string; base64: string }) => void,
  signal?: AbortSignal,
): Promise<PreviewSocket | undefined> {
  const url = `${config.comfyuiBaseUrl.replace(/^http/, "ws")}/ws?clientId=${encodeURIComponent(clientId)}`;
  let socket: WebSocket;
  try { socket = new WebSocket(url); } catch { return undefined; }
  const opened = await new Promise<boolean>((resolve) => {
    const timer = setTimeout(() => resolve(false), 5000);
    const done = (ok: boolean) => { clearTimeout(timer); signal?.removeEventListener("abort", onAbort); resolve(ok); };
    const onAbort = () => done(false);
    signal?.addEventListener("abort", onAbort, { once: true });
    socket.addEventListener("open", () => done(true), { once: true });
    socket.addEventListener("error", () => done(false), { once: true });
  });
  if (!opened) { try { socket.close(); } catch { /* already closed */ } return undefined; }
  socket.addEventListener("message", (event) => {
    if (typeof event.data !== "string") return; // binary frames are ComfyUI's own previews, not the KJ node's
    let message: { type?: string; data?: { image?: unknown; mime?: unknown } };
    try { message = JSON.parse(event.data); } catch { return; }
    if (message.type !== "kj_preview_override") return;
    const { image, mime } = message.data ?? {};
    if (typeof image !== "string" || !image) return;
    const mimeType = typeof mime === "string" && PREVIEW_MIME.test(mime) ? mime : mime === undefined ? "image/jpeg" : undefined;
    if (mimeType) onFrame({ mimeType, base64: image });
  });
  socket.addEventListener("error", () => { try { socket.close(); } catch { /* already closed */ } });
  return { close: () => { try { socket.close(); } catch { /* already closed */ } } };
}
