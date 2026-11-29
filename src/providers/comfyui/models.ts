export type LocalModelFamily = "krea2" | "qwen21" | "sdxl" | "moss" | "klein";

// Modes share their base family's catalogs (and LoRA folder).
const modelFamilies: Record<string, LocalModelFamily> = {
  krea2: "krea2", "krea2-inpaint": "krea2",
  qwen21: "qwen21", "qwen21-edit": "qwen21",
  "sdxl-inpaint": "sdxl",
  moss: "moss",
  "flux3-klein-edit": "klein",
};

export function localModelFamily(model: string): LocalModelFamily {
  if (!Object.hasOwn(modelFamilies, model)) throw new Error(`No ComfyUI model family registered for model "${model}"`);
  return modelFamilies[model];
}

export const normalizeModelName = (name: string) => name.replace(/\\/g, "/");
