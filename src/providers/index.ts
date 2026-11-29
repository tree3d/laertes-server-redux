import { bflProvider } from "./bfl/provider.js";
import { comfyuiProvider } from "./comfyui/provider.js";
import { openaiProvider } from "./openai/provider.js";
import { registerProvider } from "./registry.js";

registerProvider(openaiProvider);
registerProvider(bflProvider);
registerProvider(comfyuiProvider);

export { getProvider, listProviders } from "./registry.js";
