import { Hono } from "hono";
import { logger } from "../logger.js";
import { checkpointsRoute } from "./routes/checkpoints.js";
import { generateImageRoute } from "./routes/generate-image.js";
import { generateImageStreamRoute } from "./routes/generate-image-stream.js";
import { healthRoute } from "./routes/health.js";
import { llmRoute } from "./routes/llm.js";
import { lorasRoute } from "./routes/loras.js";
import { mailboxRoute } from "./routes/mailbox.js";

export function createApp(): Hono {
  const app = new Hono();
  app.route("/", healthRoute);
  app.route("/", generateImageRoute);
  app.route("/", generateImageStreamRoute);
  app.route("/", lorasRoute);
  app.route("/", checkpointsRoute);
  app.route("/", mailboxRoute);
  app.route("/", llmRoute);

  app.onError((err, c) => {
    logger.error("Unhandled REST error", { error: String(err) });
    return c.json({ error: err.message }, 500);
  });

  return app;
}
