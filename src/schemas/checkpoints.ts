import { z } from "zod";
import { loraListRequestSchema, loraNameSchema } from "./loras.js";

export const checkpointListRequestSchema = loraListRequestSchema;
export const checkpointNameSchema = loraNameSchema.describe("Local ComfyUI checkpoint: exact relative name from the checkpoint catalog; overrides the workflow/environment default");
export type CheckpointListRequest = z.infer<typeof checkpointListRequestSchema>;
