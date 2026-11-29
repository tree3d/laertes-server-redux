import { fileURLToPath } from "node:url";
import path from "node:path";
import { z } from "zod";

// Repo root .env, loaded regardless of the process's cwd.
const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
try {
  process.loadEnvFile(path.join(repoRoot, ".env"));
} catch {
  // No .env file present: use whatever is already in process.env.
}

const envSchema = z.object({
  OPENAI_API_KEY: z.string().optional(),
  BFL_API_KEY: z.string().optional(),
  BFL_REQUEST_TIMEOUT_MS: z.coerce.number().int().positive().default(15 * 60 * 1000),
  // Already-running ComfyUI; this gateway never starts or modifies it.
  COMFYUI_BASE_URL: z.string().url().default("http://127.0.0.1:8188"),
  COMFYUI_IMAGE_TIMEOUT_MS: z.coerce.number().int().positive().default(600_000),
  COMFYUI_MAX_INFLIGHT: z.coerce.number().int().min(1).max(8).default(1),
  COMFYUI_KREA2_UNET: z.string().optional(),
  COMFYUI_KREA2_CLIP: z.string().optional(),
  COMFYUI_KREA2_VAE: z.string().optional(),
  COMFYUI_SDXL_CHECKPOINT: z.string().optional(),
  COMFYUI_MOSS_UNET: z.string().optional(),
  COMFYUI_QWEN21_UNET: z.string().optional(),
  COMFYUI_QWEN21_CLIP: z.string().optional(),
  COMFYUI_QWEN21_VAE: z.string().optional(),
  COMFYUI_FLUX3_KLEIN_UNET: z.string().optional(),
  COMFYUI_FLUX3_KLEIN_CLIP: z.string().optional(),
  COMFYUI_FLUX3_KLEIN_VAE: z.string().optional(),
  // Local Ollama (prompt assist), usually the Docker container below.
  OLLAMA_URL: z.string().url().default("http://127.0.0.1:11434"),
  OLLAMA_TIMEOUT_MS: z.coerce.number().int().positive().default(10 * 60 * 1000),
  // Existing container started/stopped by /v1/llm/docker/*. Models are always chosen by the caller.
  OLLAMA_CONTAINER_NAME: z.string().min(1).default("ollama"),
  OLLAMA_START_TIMEOUT_MS: z.coerce.number().int().positive().default(15 * 60 * 1000),
  MAILBOX_DB_PATH: z.string().optional(),
  MAILBOX_BLOB_DIR: z.string().optional(),
  MAILBOX_BLOB_MAX_BYTES: z.coerce.number().int().positive().default(4 * 1024 ** 3),
  MAILBOX_LEASE_SECONDS: z.coerce.number().positive().default(300),
  MAILBOX_MAX_ATTEMPTS: z.coerce.number().int().positive().default(5),
  MAILBOX_BLOB_ORPHAN_SECONDS: z.coerce.number().positive().default(3600),
  MAILBOX_APP_LIVE_SECONDS: z.coerce.number().positive().default(60),
  HOST: z.string().min(1).default("127.0.0.1"),
  PORT: z.coerce.number().int().positive().default(3780),
  // HTTPS listener, served next to HTTP when the PEM pair exists. 0 disables it.
  HTTPS_PORT: z.coerce.number().int().min(0).max(65535).default(3781),
  HTTPS_HOST: z.string().min(1).optional(),
  TLS_CERT: z.string().min(1).optional(),
  TLS_KEY: z.string().min(1).optional(),
});

const parsed = envSchema.parse(process.env);

export const config = {
  repoRoot,
  openaiApiKey: parsed.OPENAI_API_KEY,
  bflApiKey: parsed.BFL_API_KEY,
  bflRequestTimeoutMs: parsed.BFL_REQUEST_TIMEOUT_MS,
  comfyuiBaseUrl: parsed.COMFYUI_BASE_URL.replace(/\/$/, ""),
  comfyuiImageTimeoutMs: parsed.COMFYUI_IMAGE_TIMEOUT_MS,
  comfyuiMaxInflight: parsed.COMFYUI_MAX_INFLIGHT,
  comfyuiKrea2Unet: parsed.COMFYUI_KREA2_UNET,
  comfyuiKrea2Clip: parsed.COMFYUI_KREA2_CLIP,
  comfyuiKrea2Vae: parsed.COMFYUI_KREA2_VAE,
  comfyuiSdxlCheckpoint: parsed.COMFYUI_SDXL_CHECKPOINT,
  comfyuiMossUnet: parsed.COMFYUI_MOSS_UNET,
  comfyuiQwen21Unet: parsed.COMFYUI_QWEN21_UNET,
  comfyuiQwen21Clip: parsed.COMFYUI_QWEN21_CLIP,
  comfyuiQwen21Vae: parsed.COMFYUI_QWEN21_VAE,
  comfyuiFlux3KleinUnet: parsed.COMFYUI_FLUX3_KLEIN_UNET,
  comfyuiFlux3KleinClip: parsed.COMFYUI_FLUX3_KLEIN_CLIP,
  comfyuiFlux3KleinVae: parsed.COMFYUI_FLUX3_KLEIN_VAE,
  ollama: {
    url: parsed.OLLAMA_URL.replace(/\/$/, ""),
    timeoutMs: parsed.OLLAMA_TIMEOUT_MS,
    container: parsed.OLLAMA_CONTAINER_NAME,
    startTimeoutMs: parsed.OLLAMA_START_TIMEOUT_MS,
  },
  mailbox: {
    dbPath: path.resolve(repoRoot, parsed.MAILBOX_DB_PATH ?? "state/mailbox.sqlite"),
    blobDir: path.resolve(repoRoot, parsed.MAILBOX_BLOB_DIR ?? "state/mailbox-blobs"),
    blobMaxBytes: parsed.MAILBOX_BLOB_MAX_BYTES,
    leaseSeconds: parsed.MAILBOX_LEASE_SECONDS,
    maxAttempts: parsed.MAILBOX_MAX_ATTEMPTS,
    blobOrphanSeconds: parsed.MAILBOX_BLOB_ORPHAN_SECONDS,
    appLiveSeconds: parsed.MAILBOX_APP_LIVE_SECONDS,
  },
  port: parsed.PORT,
  host: parsed.HOST,
  https: {
    port: parsed.HTTPS_PORT,
    host: parsed.HTTPS_HOST ?? parsed.HOST,
    certPath: path.resolve(repoRoot, parsed.TLS_CERT ?? ".certs/cert.pem"),
    keyPath: path.resolve(repoRoot, parsed.TLS_KEY ?? ".certs/key.pem"),
  },
};
