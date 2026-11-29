import { zValidator } from "@hono/zod-validator";
import { Hono } from "hono";
import { listCheckpoints } from "../../core/list-checkpoints.js";
import { checkpointListRequestSchema } from "../../schemas/checkpoints.js";

export const checkpointsRoute = new Hono().get("/v1/images/checkpoints",
  zValidator("query", checkpointListRequestSchema, (result, c) => {
    if (!result.success) return c.json({ error: result.error.issues.map((issue) => `${issue.path.join(".")}: ${issue.message}`).join("; ") }, 400);
  }), async (c) => c.json(await listCheckpoints(c.req.valid("query"), c.req.raw.signal)),
);
