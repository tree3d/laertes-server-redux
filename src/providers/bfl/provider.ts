import type { ImageProvider } from "../types.js";
import { createBflClient, encodeBflMedia, runIndependentBflJobs } from "./client.js";
import { bflImageRequestSchema, type BflImageRequest } from "./schema.js";
import { buildBflBoxPrompt } from "./bounding-boxes.js";

export async function buildBflImagePayload(input: BflImageRequest): Promise<Record<string, unknown>> {
  return {
    prompt: buildBflBoxPrompt(input.prompt, input.boundingBoxes),
    aspect_ratio: input.aspectRatio,
    resolution: input.resolution,
    grounding: input.grounding,
    safety_tolerance: 4,
    version: input.version,
    ...(input.referenceImages?.length ? { images: await Promise.all(input.referenceImages.map((image) => encodeBflMedia(image, "image"))) } : {}),
  };
}

export const bflProvider: ImageProvider<BflImageRequest> = {
  name: "bfl",
  schema: bflImageRequestSchema,
  async generate(input, ctx) {
    const client = createBflClient();
    client.requireKey();
    ctx.signal?.throwIfAborted();
    const payload = await buildBflImagePayload(input);
    return runIndependentBflJobs(input.n, async (index) => {
      const result = await client.generate("flux-3-image", payload, ctx.logger, ctx.signal, { index, total: input.n, onProgress: ctx.onProgress });
      return { provider: "bfl", mimeType: result.mimeType ?? "image/png", url: result.url };
    }, ctx.logger, ctx.signal);
  },
};
