import type { ImageProvider } from "./types.js";

const providers = new Map<string, ImageProvider<any>>();

export function registerProvider(provider: ImageProvider<any>): void {
  if (providers.has(provider.name)) {
    throw new Error(`Provider "${provider.name}" is already registered`);
  }
  providers.set(provider.name, provider);
}

export function getProvider(name: string): ImageProvider<any> | undefined {
  return providers.get(name);
}

export function listProviders(): string[] {
  return [...providers.keys()];
}
