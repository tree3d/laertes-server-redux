import { zValidator } from "@hono/zod-validator";
import { Hono } from "hono";
import { generateImage } from "../../core/generate-image.js";
import { generateImageRequestSchema } from "../../schemas/generate-image.js";

export const generateImageRoute = new Hono().post(
  "/v1/images/generate",
  // Default zValidator failure hook returns `{ error: <ZodError object> }` — an
  // object, not a string, unlike every other error response this server sends
  // (see rest/app.ts's onError). A caller that does `new Error(data.error)` or
  // template-stringifies it silently gets "[object Object]". Flatten to a plain
  // string here so `error` is always a string across every failure path.
  zValidator("json", generateImageRequestSchema, (result, c) => {
    if (!result.success) {
      const message = result.error.issues.map((issue) => `${issue.path.join(".")}: ${issue.message}`).join("; ");
      return c.json({ error: message }, 400);
    }
  }),
  async (c) => {
    const input = c.req.valid("json");
    const images = await generateImage(input, { signal: c.req.raw.signal });
    // Pass-through only — nothing is saved server-side. Each image carries
    // whatever the provider actually returned: inline bytes (openai) and/or a
    // hosted url (bfl).
    return c.json({
      images: images.map((image) => ({
        provider: image.provider,
        mimeType: image.mimeType,
        ...(image.base64 ? { base64: image.base64 } : {}),
        ...(image.url ? { url: image.url } : {}),
      })),
    });
  },
);
