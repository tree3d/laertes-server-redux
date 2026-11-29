import { logger } from "../logger.js";
import { getProvider, listProviders } from "../providers/index.js";
import type { ProviderCheckpointCatalog } from "../providers/types.js";
import { checkpointListRequestSchema } from "../schemas/checkpoints.js";

export type CheckpointCatalogResult =
  | ({ supported: true } & ProviderCheckpointCatalog)
  | { supported: false; provider: string; model: string; reason: string };

export async function listCheckpoints(request: unknown, signal?: AbortSignal): Promise<CheckpointCatalogResult> {
  const { provider: providerName, model } = checkpointListRequestSchema.parse(request);
  const provider = getProvider(providerName);
  if (!provider) throw new Error(`Unknown provider: ${providerName} (known: ${listProviders().join(", ")})`);
  if (!provider.listCheckpoints) {
    return { supported: false, provider: providerName, model, reason: `Provider "${providerName}" does not expose a checkpoint catalog` };
  }
  return { supported: true, ...await provider.listCheckpoints(model, { logger, signal }) };
}
