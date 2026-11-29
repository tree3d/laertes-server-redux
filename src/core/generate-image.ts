import { logger } from "../logger.js";
import { getProvider } from "../providers/index.js";
import type { GeneratedImage, PartialImageEvent } from "../providers/types.js";
import { generateImageRequestSchema } from "../schemas/generate-image.js";
import type { GenerationProgressEvent } from "../providers/progress.js";

export interface GenerateImageOptions {
  // Reporting and cancellation are provider capabilities; unsupported
  // callbacks are ignored and ordinary final generation still works.
  signal?: AbortSignal;
  onPartialImage?: (event: PartialImageEvent) => void;
  onProgress?: (event: GenerationProgressEvent) => void;
}

export async function generateImage(rawInput: unknown, options: GenerateImageOptions = {}): Promise<GeneratedImage[]> {
  const input = generateImageRequestSchema.parse(rawInput);
  const provider = getProvider(input.provider);
  if (!provider) throw new Error(`Unknown provider: ${input.provider}`);
  return provider.generate(input, { logger, signal: options.signal, onPartialImage: options.onPartialImage, onProgress: options.onProgress });
}
