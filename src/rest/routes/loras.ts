import { zValidator } from "@hono/zod-validator";
import { Hono } from "hono";
import { listLoras } from "../../core/list-loras.js";
import { loraListRequestSchema } from "../../schemas/loras.js";

export const lorasRoute = new Hono().get("/v1/images/loras",
  zValidator("query", loraListRequestSchema, (result, c) => {
    if (!result.success) return c.json({ error: result.error.issues.map((issue) => `${issue.path.join(".")}: ${issue.message}`).join("; ") }, 400);
  }),
  async (c) => c.json(await listLoras(c.req.valid("query"), c.req.raw.signal)),
);
