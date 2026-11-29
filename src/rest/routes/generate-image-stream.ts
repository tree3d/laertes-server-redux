import { zValidator } from "@hono/zod-validator";
import { Hono } from "hono";
import { generateImage } from "../../core/generate-image.js";
import { generateImageRequestSchema } from "../../schemas/generate-image.js";
import { streamGeneration } from "../generation-stream.js";

/**
 * SSE variant of POST /v1/images/generate — for a caller that wants partial-
 * image previews as they arrive and the ability to cancel mid-generation,
 * neither of which a plain request/response can do. OpenAI and local ComfyUI
 * emit `partial` images; BFL emits `progress` stages. Other providers can return start/done.
 *
 * Events emitted, in order: one `start`, zero or more `partial`/`progress`, then
 * one of `done`, `cancelled`, or `error`.
 *
 * Cancellation: the caller aborts its fetch (closes the connection). Hono
 * exposes that as `c.req.raw.signal`, which is wired straight into an
 * AbortController passed down to the provider — for OpenAI this actually
 * aborts the upstream HTTP request/stream, not just our own bookkeeping.
 */
export const generateImageStreamRoute = new Hono().post(
  "/v1/images/generate/stream",
  zValidator("json", generateImageRequestSchema, (result, c) => {
    if (!result.success) {
      const message = result.error.issues.map((issue) => `${issue.path.join(".")}: ${issue.message}`).join("; ");
      return c.json({ error: message }, 400);
    }
  }),
  async (c) => {
    const input = c.req.valid("json");

    return streamGeneration(c, async (signal, emit) => {
      const images = await generateImage(input, {
        signal,
        onPartialImage: (event) => emit("partial", event),
        onProgress: (event) => emit("progress", event),
      });
      return {
        images: images.map((image) => ({
          provider: image.provider,
          mimeType: image.mimeType,
          ...(image.base64 ? { base64: image.base64 } : {}),
          ...(image.url ? { url: image.url } : {}),
        })),
      };
    });
  },
);
