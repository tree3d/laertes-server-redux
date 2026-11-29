import type { z } from "zod";
import type { Logger } from "../logger.js";
import type { GenerationProgressEvent } from "./progress.js";

// No `path` — the server never persists generated images to disk. A provider
// returns whatever it actually has: inline bytes (base64) and/or a hosted URL,
// passed straight through to the caller.
export interface GeneratedImage {
  provider: string;
  mimeType?: string;
  base64?: string;
  url?: string;
}

// A partial preview of an in-progress image, emitted by a provider that
// supports streaming generation (OpenAI's gpt-image models, and local ComfyUI
// via a per-step preview node — see providers/comfyui/live-preview.ts).
// `index` is which of the request's `n` images this belongs to (0-based);
// `partialIndex` is the 0-based sequence of previews within that one image.
export interface PartialImageEvent {
  index: number;
  partialIndex: number;
  mimeType: string;
  base64: string;
}

export interface ProviderContext {
  logger: Logger;
  // Optional: providers can emit preview images, lifecycle reports, and/or
  // honor cancellation. Providers without callbacks return a final result.
  signal?: AbortSignal;
  onPartialImage?: (event: PartialImageEvent) => void;
  onProgress?: (event: GenerationProgressEvent) => void;
}

export interface ProviderLoraCatalog {
  provider: string;
  model: string;
  modelFamily: string;
  loras: string[];
}

export interface ProviderCheckpointCatalog {
  provider: string;
  model: string;
  modelFamily: string;
  checkpoints: string[];
}

export interface ImageProvider<TInput = unknown> {
  readonly name: string;
  readonly schema: z.ZodType<TInput, z.ZodTypeDef, any>;
  generate(input: TInput, ctx: ProviderContext): Promise<GeneratedImage[]>;
  // Optional live local-model catalogs (ComfyUI only).
  listLoras?(model: string, ctx: ProviderContext): Promise<ProviderLoraCatalog>;
  listCheckpoints?(model: string, ctx: ProviderContext): Promise<ProviderCheckpointCatalog>;
}
