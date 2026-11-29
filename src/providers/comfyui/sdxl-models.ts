import { normalizeModelName } from "./models.js";

/**
 * Sampler profiles for the `sdxl-inpaint` mode. Each profile needs its own graph and settings, so a
 * checkpoint's profile comes from the first folder of its path inside ComfyUI's models folder. The
 * catalog is read live from ComfyUI; no model filenames are listed here.
 *
 * - `checkpoints/illustrious/`: merged SDXL bundles (own CLIP + VAE), CFG guider with a negative prompt.
 * - `checkpoints/anima/`: Anima (Cosmos-Predict2 based) weights; CLIP and VAE load separately. Regular
 *   models need CFG ~4 and many more steps (model card).
 * - `checkpoints/anima-turbo/`: distilled Anima (CFG 1, no negative prompt).
 * - `diffusion_models/moss/`: MOSS Image weights (UNETLoader), distilled by the required 4-step LoRA.
 */
export interface SdxlCheckpointProfile {
  family: "illustrious" | "anima" | "moss";
  /** `checkpoint`: CheckpointLoaderSimple (checkpoints/). `unet`: UNETLoader (diffusion_models/). */
  loader: "checkpoint" | "unet";
  turbo: boolean;
  /** Step count of the full schedule that `strength` splits (base steps). */
  baseSteps: number;
  workflow: "sdxl_inpaint_API.json" | "anima_inpaint_API.json" | "moss_inpaint_API.json";
}

export const SDXL_PROFILES: Readonly<Record<string, SdxlCheckpointProfile>> = {
  illustrious: { family: "illustrious", turbo: false, baseSteps: 20, loader: "checkpoint", workflow: "sdxl_inpaint_API.json" },
  anima: { family: "anima", turbo: false, baseSteps: 30, loader: "checkpoint", workflow: "anima_inpaint_API.json" },
  "anima-turbo": { family: "anima", turbo: true, baseSteps: 10, loader: "checkpoint", workflow: "anima_inpaint_API.json" },
  moss: { family: "moss", turbo: true, baseSteps: 4, loader: "unet", workflow: "moss_inpaint_API.json" },
};

const PROFILE_FOLDERS = Object.entries(SDXL_PROFILES)
  .map(([folder, profile]) => `${profile.loader === "unet" ? "diffusion_models" : "checkpoints"}/${folder}/`).join(", ");

/** The profile named by the checkpoint's first folder, if any. */
export function findSdxlProfile(checkpoint: string): SdxlCheckpointProfile | undefined {
  const parts = normalizeModelName(checkpoint).split("/");
  return parts.length > 1 && Object.hasOwn(SDXL_PROFILES, parts[0]) ? SDXL_PROFILES[parts[0]] : undefined;
}

export function sdxlProfile(checkpoint: string): SdxlCheckpointProfile {
  const profile = findSdxlProfile(checkpoint);
  if (!profile) throw new Error(`"${checkpoint}" is not in an sdxl-inpaint profile folder (${PROFILE_FOLDERS})`);
  return profile;
}

/** MOSS Image is distilled by this LoRA (always strength 1); without it the 4-step schedule is meaningless. */
export const MOSS_4STEP_LORA = "moss\\moss_image_sft_4step_v2.0.safetensors";
