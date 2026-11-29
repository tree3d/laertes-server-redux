import { logger } from "../logger.js";
import { getProvider, listProviders } from "../providers/index.js";
import type { ProviderLoraCatalog } from "../providers/types.js";
import { loraListRequestSchema } from "../schemas/loras.js";

export type LoraCatalogResult =
  | ({ supported: true } & ProviderLoraCatalog)
  | { supported: false; provider: string; model: string; reason: string };

/** Optional provider capability so future local model families share this API. */
export async function listLoras(request: unknown, signal?: AbortSignal): Promise<LoraCatalogResult> {
  const { provider: providerName, model } = loraListRequestSchema.parse(request);
  const provider = getProvider(providerName);
  if (!provider) throw new Error(`Unknown provider: ${providerName} (known: ${listProviders().join(", ")})`);
  if (!provider.listLoras) {
    return { supported: false, provider: providerName, model, reason: `Provider "${providerName}" does not expose a LoRA catalog` };
  }
  return { supported: true, ...await provider.listLoras(model, { logger, signal }) };
}
