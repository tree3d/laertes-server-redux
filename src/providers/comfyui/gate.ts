import { config } from "../../config.js";

/** FIFO gate: at most `config.comfyuiMaxInflight` of this gateway's image jobs sit in ComfyUI at once. Extra
 * requests wait here, in memory, instead of piling into a local ComfyUI queue that cannot absorb them.
 * Waiting is abortable and leaves no trace in ComfyUI. */
const waiters: Array<() => void> = [];
let active = 0;

export async function acquireComfySlot(signal?: AbortSignal): Promise<() => void> {
  signal?.throwIfAborted();
  if (active >= config.comfyuiMaxInflight) {
    await new Promise<void>((resolve, reject) => {
      const grant = () => { signal?.removeEventListener("abort", onAbort); resolve(); };
      const onAbort = () => {
        const at = waiters.indexOf(grant);
        if (at >= 0) waiters.splice(at, 1);
        reject(signal!.reason);
      };
      waiters.push(grant);
      signal?.addEventListener("abort", onAbort, { once: true });
    });
  } else {
    active++;
  }
  // A woken waiter inherits the releasing job's slot, so `active` is unchanged on hand-off.
  let released = false;
  return () => {
    if (released) return;
    released = true;
    const next = waiters.shift();
    if (next) next(); else active--;
  };
}

export function comfySlotStats(): { active: number; waiting: number } {
  return { active, waiting: waiters.length };
}
