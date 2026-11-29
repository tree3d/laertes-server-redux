import { config } from "../../config.js";
import { loraNameSchema, type LoraSelection } from "../../schemas/loras.js";
import type { ProviderLoraCatalog } from "../types.js";
import { localModelFamily, normalizeModelName as normalized } from "./models.js";

/** Klein edit's built-in technique adapters (flux3_klein_edit_API.json nodes 33/34), always applied at strength 1. */
export const KLEIN_EDIT_LORAS = ["klein/edit/lenovo_flux_klein9b.safetensors", "klein/edit/Flux2-Klein-9B-consistency-V2.safetensors"];

export type ComfyWorkflow = Record<string, { class_type: string; inputs: Record<string, unknown> }>;
type Link = [string, number];

export async function listComfyLoras(model: string, signal?: AbortSignal): Promise<ProviderLoraCatalog> {
  const modelFamily = localModelFamily(model);
  signal?.throwIfAborted();
  const timeout = AbortSignal.timeout(10_000);
  const response = await fetch(`${config.comfyuiBaseUrl}/models/loras`, {
    signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
  });
  if (!response.ok) throw new Error(`ComfyUI LoRA catalog failed (${response.status})`);
  const names: unknown = await response.json();
  if (!Array.isArray(names) || !names.every((name) => typeof name === "string")) {
    throw new Error("ComfyUI LoRA catalog returned an invalid filename list");
  }
  const loras = [...new Set(names.filter((name: string) =>
    loraNameSchema.safeParse(name).success && normalized(name).split("/")[0].toLowerCase() === modelFamily &&
    name.toLowerCase().endsWith(".safetensors")))].sort();
  return { provider: "comfyui", model, modelFamily, loras };
}

/** Fresh discovery once per request; exact live spelling goes to the loader. */
export async function resolveComfyLoras(model: string, selections: LoraSelection[] | undefined,
  signal?: AbortSignal): Promise<LoraSelection[] | undefined> {
  if (!selections?.length) return selections;
  const catalog = await listComfyLoras(model, signal);
  const names = new Map(catalog.loras.map((name) => [normalized(name), name]));
  return selections.map(({ name, strength }) => {
    const liveName = names.get(normalized(name));
    if (!liveName) throw new Error(`LoRA "${name}" is not available for ${model}; refresh the LoRA catalog`);
    if (model === "flux3-klein-edit" && KLEIN_EDIT_LORAS.some((required) => normalized(required) === normalized(liveName))) {
      throw new Error("flux3-klein-edit already loads its required technique LoRAs; do not include them in loras");
    }
    return { name: liveName, strength };
  });
}

/** Standard LoraLoader nodes chain the ordered model+CLIP stack. */
export function applyLoraStack(workflow: ComfyWorkflow, selections: LoraSelection[] | undefined,
  sourceModel: Link, sourceClip: Link): void {
  if (!selections?.length) return;
  const originalNodes = Object.values(workflow);
  const ids = selections.map((_, i) => `gateway_lora_${i + 1}`);
  if (ids.some((id) => Object.hasOwn(workflow, id))) throw new Error("LoRA node ID collision");
  let model = sourceModel, clip = sourceClip;
  selections.forEach(({ name, strength }, i) => {
    workflow[ids[i]] = { class_type: "LoraLoader", inputs: { model, clip, lora_name: name, strength_model: strength, strength_clip: strength } };
    model = [ids[i], 0]; clip = [ids[i], 1];
  });
  // Only existing consumers are rewired; rewiring injected loaders would cycle.
  for (const node of originalNodes) {
    for (const [key, value] of Object.entries(node.inputs)) {
      if (!Array.isArray(value) || value.length !== 2) continue;
      if (value[0] === sourceModel[0] && value[1] === sourceModel[1]) node.inputs[key] = model;
      else if (value[0] === sourceClip[0] && value[1] === sourceClip[1]) node.inputs[key] = clip;
    }
  }
}
