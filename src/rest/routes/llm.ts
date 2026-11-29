import { zValidator } from "@hono/zod-validator";
import { Hono, type Context } from "hono";
import { z } from "zod";
import { chatLlm, listLlmModels } from "../../core/llm.js";
import { getOllamaDockerStatus, startOllamaContainer, stopOllamaContainer } from "../../providers/ollama/docker.js";
import { LlmError } from "../../providers/llm-types.js";
import { llmChatRequestSchema, llmStatusRequestSchema } from "../../schemas/llm.js";

function validationFailure(result: { success: boolean; error?: { issues: Array<{ path: PropertyKey[]; message: string }> } }, c: Context) {
  if (result.success || !result.error) return;
  const message = result.error.issues.map((issue) => `${issue.path.join(".")}: ${issue.message}`).join("; ");
  return c.json({ error: { code: "INVALID_REQUEST", message, retryable: false } }, 400);
}

function errorResponse(error: unknown, c: Context) {
  if (error instanceof LlmError) {
    return c.json(
      { error: { code: error.code, message: error.message, retryable: error.retryable, ...(error.details ? { details: error.details } : {}) } },
      error.status as 400,
    );
  }
  const message = error instanceof Error ? error.message : String(error);
  return c.json({ error: { code: "INTERNAL_ERROR", message, retryable: false } }, 500);
}

const startBody = z.object({ model: z.string().trim().min(1).max(300).optional() }).strict();

export const llmRoute = new Hono()
  .post("/v1/llm/chat", zValidator("json", llmChatRequestSchema, validationFailure), async (c) => {
    try {
      return c.json({ result: await chatLlm(c.req.valid("json"), c.req.raw.signal) });
    } catch (error) {
      return errorResponse(error, c);
    }
  })
  .get("/v1/llm/models", zValidator("query", llmStatusRequestSchema, validationFailure), async (c) => {
    try {
      return c.json(await listLlmModels(c.req.valid("query"), c.req.raw.signal));
    } catch (error) {
      return errorResponse(error, c);
    }
  })
  // Local Ollama Docker container: live status, background start (pulls the model if missing), stop.
  .get("/v1/llm/docker", async (c) => c.json(await getOllamaDockerStatus()))
  .post("/v1/llm/docker/start", async (c) => {
    const parsed = startBody.safeParse(await c.req.json().catch(() => ({})));
    if (!parsed.success) return validationFailure(parsed, c)!;
    return c.json(await startOllamaContainer(parsed.data.model), 202);
  })
  .post("/v1/llm/docker/stop", async (c) => c.json(await stopOllamaContainer()));
