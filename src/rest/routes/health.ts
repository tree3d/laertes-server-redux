import { Hono } from "hono";
import { listProviders } from "../../providers/index.js";

export const healthRoute = new Hono().get("/healthz", (c) =>
  c.json({ status: "ok", providers: listProviders() }),
);
