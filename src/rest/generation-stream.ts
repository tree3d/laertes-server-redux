import type { Context } from "hono";
import { streamSSE } from "hono/streaming";

/** Ordered events; cancellation also handles a disconnected response reader. */
export function streamGeneration(c: Context, run: (
  signal: AbortSignal, emit: (event: "partial" | "progress", data: unknown) => void,
) => Promise<unknown>): Response {
  return streamSSE(c, async (stream) => {
    const controller = new AbortController();
    const onAbort = () => controller.abort();
    stream.onAbort(onAbort);
    c.req.raw.signal.addEventListener("abort", onAbort);
    if (c.req.raw.signal.aborted) onAbort();
    let writes = Promise.resolve();
    const emit = (event: "partial" | "progress", data: unknown) => {
      if (controller.signal.aborted) return;
      writes = writes.then(async () => {
        if (!controller.signal.aborted) await stream.writeSSE({ event, data: JSON.stringify(data) });
      }).catch(onAbort);
    };
    try {
      await stream.writeSSE({ event: "start", data: "{}" });
      controller.signal.throwIfAborted();
      const result = await run(controller.signal, emit);
      await writes;
      controller.signal.throwIfAborted();
      await stream.writeSSE({ event: "done", data: JSON.stringify(result) });
    } catch (error) {
      await writes;
      await stream.writeSSE(controller.signal.aborted
        ? { event: "cancelled", data: "{}" }
        : { event: "error", data: error instanceof Error ? error.message : String(error) });
    } finally {
      c.req.raw.signal.removeEventListener("abort", onAbort);
    }
  });
}
