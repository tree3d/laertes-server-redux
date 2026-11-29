import { config } from "../../../config.js";

/** Stand-ins for a user's `.env` checkpoint choices, for tests that call generate without picking one. */
export function useEnvCheckpoints(): void {
  Object.assign(config, {
    comfyuiKrea2Unet: "krea2-turbo.safetensors",
    comfyuiQwen21Unet: "qwen-image-2.1-bf16.safetensors",
    comfyuiFlux3KleinUnet: "flux3-klein-base.safetensors",
    comfyuiSdxlCheckpoint: "anima-turbo/turbo-a.safetensors",
    comfyuiMossUnet: "moss-image-base.safetensors",
  });
}
