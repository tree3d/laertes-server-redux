import OpenAI, { toFile } from "openai";
import type {
  ImageEditCompletedEvent,
  ImageEditStreamEvent,
  ImageGenCompletedEvent,
  ImageGenStreamEvent,
} from "openai/resources/images.js";
import { config } from "../../config.js";
import { loadReferenceImage } from "../shared/load-image.js";
import type { GeneratedImage, ImageProvider, ProviderContext } from "../types.js";
import { OPENAI_IMAGE_MODERATION, openaiImageRequestSchema, type OpenAiImageRequest } from "./schema.js";

/**
 * OpenAI documents xhigh/max for GPT Image 2.5/2.6. The installed SDK's quality
 * union predates those values, so keep this narrow cast at the API boundary.
 */
function toSdkImageQuality(quality: OpenAiImageRequest["quality"]): "low" | "medium" | "high" | "auto" {
  return quality as "low" | "medium" | "high" | "auto";
}

let client: OpenAI | undefined;

function getClient(): OpenAI {
  if (!config.openaiApiKey) throw new Error("OPENAI_API_KEY is not set — required for the openai provider");
  client ??= new OpenAI({ apiKey: config.openaiApiKey });
  return client;
}

// One OpenAI call per image, never OpenAI's own `n` batching: batched images
// share generation state and come out visibly correlated.
async function generateOneImage(input: OpenAiImageRequest, imageIndex: number, ctx: ProviderContext): Promise<GeneratedImage> {
  const openai = getClient();
  const references = input.referenceImages?.length
    ? await Promise.all(input.referenceImages.map((source, index) => loadReferenceImage(source, index)))
    : undefined;
  // Masked edit: transparent where OpenAI should edit, same size as the first reference.
  const mask = input.mask ? await loadReferenceImage(input.mask, 0) : undefined;

  // Streamed so bytes keep flowing during long edits: a silent non-streaming
  // call was observed being dropped by the network path after ~3 minutes.
  const streamParams = { stream: true as const, partial_images: 3 as const };
  const common = { model: input.model, prompt: input.prompt, n: 1, size: input.size, quality: toSdkImageQuality(input.quality), ...streamParams };
  const stream: AsyncIterable<ImageEditStreamEvent | ImageGenStreamEvent> = references
    ? await openai.images.edit({
        ...common,
        image: await Promise.all(references.map((image) => toFile(image.buffer, image.filename, { type: image.mimeType }))),
        ...(mask ? { mask: await toFile(mask.buffer, "mask.png", { type: mask.mimeType }) } : {}),
      }, { signal: ctx.signal })
    : await openai.images.generate({ ...common, moderation: OPENAI_IMAGE_MODERATION }, { signal: ctx.signal });

  let completed: ImageEditCompletedEvent | ImageGenCompletedEvent | undefined;
  for await (const event of stream) {
    if (event.type === "image_edit.completed" || event.type === "image_generation.completed") {
      completed = event;
    } else {
      ctx.onPartialImage?.({
        index: imageIndex,
        partialIndex: event.partial_image_index,
        mimeType: `image/${event.output_format}`,
        base64: event.b64_json,
      });
    }
  }
  // A stream that ends without a completed image was filtered after generation.
  if (!completed?.b64_json) throw new Error("OpenAI returned no image: the result was filtered after generation");
  return { provider: "openai", mimeType: "image/png", base64: completed.b64_json };
}

export const openaiProvider: ImageProvider<OpenAiImageRequest> = {
  name: "openai",
  schema: openaiImageRequestSchema,
  async generate(input, ctx: ProviderContext): Promise<GeneratedImage[]> {
    const images: GeneratedImage[] = [];
    const errors: string[] = [];
    for (let i = 0; i < input.n && !ctx.signal?.aborted; i++) {
      try {
        images.push(await generateOneImage(input, i, ctx));
      } catch (error) {
        // Keep images that already succeeded in an n>1 batch.
        errors.push(error instanceof Error ? error.message : String(error));
        ctx.logger.error(`OpenAI image ${i + 1}/${input.n} failed`, { error: errors.at(-1) });
      }
    }
    if (images.length === 0 && errors.length > 0) {
      throw new Error(`All ${errors.length} OpenAI image request(s) failed: ${errors.join("; ")}`);
    }
    return images;
  },
};
