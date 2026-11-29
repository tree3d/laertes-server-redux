# Agent instructions: image gateway (redux)

This repo is a REST-only gateway whose single client is ai-sketch.
Keep only what ai-sketch uses: there is no CLI, MCP server, frontend, cost tracking,
balance, usage log, video, music or 3D. Adding a capability means ai-sketch needs it.

## Running

`npm run build` then `npm start` (or `npm run dev`). HTTP on `PORT` (default **3780**),
HTTPS on `HTTPS_PORT` (default **3781**) when `.certs/cert.pem`/`key.pem` exist
(`npm run cert:regen`). A missing or broken pair only disables HTTPS. Both bind `HOST`
(default `127.0.0.1`). There is no auth. Config is read from the repo-root `.env`
(see `.env.example`). Checks: `npm run typecheck`, `npm test`.

## Invariants

- **Generated images are never saved server-side.** Results are inline base64 (OpenAI,
  ComfyUI) or the provider's hosted URL (BFL), passed through unchanged. Local edit and
  inpaint canvases are composed in memory.
- **`n` images means `n` independent provider calls**, never a provider's native batch.
- **ComfyUI is already running and owned by its user.** Never install, start, stop or
  reconfigure it, download models, or inspect its filesystem. The gateway only queues
  its own jobs, polls their history, reads `/view`, and on cancel/timeout removes or
  interrupts only its own prompt id. `COMFYUI_MAX_INFLIGHT` (default 1) gates how many
  of this gateway's jobs sit in ComfyUI at once.
- OpenAI and BFL calls cost money. Never call them as a test without the user's approval.
  A BFL submission is never retried; polling retries only transient failures.

## Endpoints (what ai-sketch calls)

### Image generation

- `POST /v1/images/generate` → `{ images: [{ provider, mimeType, base64?, url? }] }`.
- `POST /v1/images/generate/stream` → SSE with the same request body: `start`, zero or
  more `partial` (`{ index, partialIndex, mimeType, base64 }`, OpenAI and ComfyUI) or
  `progress` (BFL stages), then one `done` (the JSON payload above), `error` or
  `cancelled`. Closing the connection cancels the job.

The body is validated by `src/schemas/generate-image.ts`, a union on `provider`:

- `openai`: `model` is one of the GPT Image 2 / 2.5 / 2.6 ids in
  `src/providers/openai/schema.ts`; `size` is `auto` or `WIDTHxHEIGHT` (edges divisible by
  16, ratio 1:3–3:1, edge ≤ 3840, 655,360–8,294,400 px); `quality` up to `high`, or
  `xhigh`/`max` on 2.5/2.6. With `referenceImages` it is an edit; `mask` is a PNG,
  transparent = edit. Generation uses `moderation: "low"`. Calls stream so partial
  previews keep the connection alive.
- `bfl`: `model: "flux-3-image"`, `resolution`, `aspectRatio`, `grounding`,
  `safetyTolerance` (only 4, always sent as 4), up to 10 `referenceImages`, and optional
  `boundingBoxes` (layout rows `id/bbox/desc`, or edit rows `id/from/src_bbox/tgt_bbox/desc`
  with references), appended to the prompt as JSON. Returns a signed hosted URL that
  expires after an hour.
- `comfyui`: local models with optional `checkpoint`, `seed` (incremented per image), and
  `loras` (≤ 16 ordered `{ name, strength }`, strength −100..100, 0 kept as 0):
  - `krea2`, `moss`, `qwen21`: text-to-image with `resolution` (1K/2K/4K) and
    `aspectRatio`. `moss` also takes `steps`, `cfg`, `sampler`, `negativePrompt`, `slg`.
  - `krea2-inpaint`, `sdxl-inpaint`: one base image, optional `mask`, `strength` 1–100
    (default 90, a sigma split), integer `feather`. No mask = full-image refinement.
    An `sdxl-inpaint` checkpoint's folder picks its graph and sampler (`sdxl-models.ts`):
    `checkpoints/illustrious/`, `checkpoints/anima/`, `checkpoints/anima-turbo/`, or
    `diffusion_models/moss/` (run with the MOSS 4-step LoRA).
  - `qwen21-edit`, `flux3-klein-edit`: instruction edits of a base image plus at most one
    extra reference. Qwen crops around the mask in the gateway and stitches back;
    `cropPadding` applies to Qwen only. Klein loads its two technique LoRAs itself and
    rejects them in `loras`.
  - Masks: `maskChannel` `auto` (alpha if any transparency, else luminance), `alpha` or
    `luminance`. Opaque/white = edit, transparent/black = keep (the opposite of OpenAI).
    At `feather: 0` every unselected pixel is preserved exactly. Results keep the source's
    oriented dimensions.
  - Workflows live in `comfyui-workflows/*.json`. Final outputs: krea2 `22`, moss `13`,
    qwen21/qwen21-edit `461`, krea2-inpaint/sdxl-inpaint `23`, klein `32`.
  - Live previews splice KJNodes' `ModelPreviewOverrideKJ` into an in-memory copy of the
    workflow when the caller streams and the node exists (one websocket per job).

### Model catalogs (ComfyUI)

- `GET /v1/images/checkpoints?provider=comfyui&model=<model>`
- `GET /v1/images/loras?provider=comfyui&model=<model>`

Both return `{ supported: true, provider, model, modelFamily, checkpoints | loras }`, read
live from ComfyUI (`/object_info/*`, `/models/loras`) on every call. Families and LoRA
folders: `krea2` (krea2, krea2-inpaint), `moss`, `qwen21` (qwen21, qwen21-edit), `sdxl`,
`klein`. A requested checkpoint or LoRA is checked against a fresh catalog before any
job is queued; stale, wrong-family or fuzzy names are rejected. Precedence: request
`checkpoint` > the user's `COMFYUI_*` `.env` default > the first entry of the live catalog
(ai-sketch's "Gateway default"). An empty catalog fails before anything is queued. Never
commit model filenames for the main model: workflows leave it blank and the code names none.

### Prompt assist (local Ollama in Docker)

Ollama runs at `OLLAMA_URL` (default `http://127.0.0.1:11434`), normally the Docker
container `OLLAMA_CONTAINER_NAME` (default `ollama`), which must already exist.

- `POST /v1/llm/chat`: `{ model, system?, user, images?, json?, think?, keepAlive?, options?,
  timeoutMs? }` → `{ result: { provider: "ollama", model, text, thinking?, thinkingApplied,
  doneReason?, timing } }`. `model` is required (there is no default model). `think` (true/false or
  low/medium/high) is sent to models with the thinking capability; every other model gets
  `think: false`. `images` are base64 (a data URI prefix is stripped). Chat never pulls a
  model: an unknown model is `404 MODEL_NOT_INSTALLED`, and a stopped Ollama is
  `503 OLLAMA_UNAVAILABLE` (retryable).
- `GET /v1/llm/models`: `{ provider, up, models: [{ name, parameterSize, quantization,
  capabilities, thinking, loaded, vramBytes? }], error? }`.
  Read-only; a stopped Ollama gives `up: false, models: []`.
- `GET /v1/llm/docker`: `{ status, message, container, url, model?, lastError? }`, live from
  `docker inspect` and Ollama's API. `status` is `idle` (container stopped), `starting`,
  `ready`, or `error` (container missing or Docker not running).
- `POST /v1/llm/docker/start` `{ model? }` (202): `docker start` and waits for Ollama. With a
  `model`, pulls it only if it is not already on disk, then loads it into memory; without one,
  nothing is downloaded or loaded. The gateway never picks a model itself. Runs in the
  background; poll the status, whose `message` shows progress. A failed start is reported
  in `lastError` until the next start. `OLLAMA_START_TIMEOUT_MS` (default 15 min) bounds it.
- `POST /v1/llm/docker/stop`: cancels a start in progress and runs `docker stop`.

LLM errors are `{ error: { code, message, retryable } }`. Never commit machine-specific
values (hosts, users, keys, paths); they belong in `.env`.

### Mailbox (apps only)

State is `state/mailbox.sqlite` plus `state/mailbox-blobs/`. Only `role: "app"`
registrations are accepted. Requests are snake_case, responses camelCase.

- `POST /mailbox/agents` `{ name, role: "app", delivery_mode?: "lease", handles, description? }`
  → `{ agent_id, token }`. Re-registering a name reclaims its inbox and rotates the token.
- Everything below needs `Authorization: Bearer <token>`, and every call is a heartbeat.
- `GET /mailbox/apps?kind=&status=live` → `{ apps: [{ name, status, connected, lastSeenAt,
  handles, description? }] }`. An app is `live` while it has a poll open or was seen within
  `MAILBOX_APP_LIVE_SECONDS`, and `offline` after `POST /mailbox/agents/offline`.
- `POST /mailbox/messages` `{ to, body, kind?, payload?, attachments?, require_live?, reply_to? }`
  → `{ message_id, delivered_to, warnings, recipient }`. `to` is one exact app name.
  Errors: `400 INVALID_APP_RECIPIENT`, `422 KIND_NOT_HANDLED` (with `handles`),
  `409 RECIPIENT_NOT_LIVE` (with `recipient`; `require_live: false` queues anyway).
- `GET /mailbox/messages?wait_ms=&max=` long-polls (≤ 25s) and leases messages for
  `MAILBOX_LEASE_SECONDS`. `max=0` is a heartbeat that claims nothing. Delivery is
  at-least-once: `POST /mailbox/ack { message_ids }`, or `POST /mailbox/nack
  { message_ids, reason, retry, detail? }`. A retry backs off; `retry: false` or
  `MAILBOX_MAX_ATTEMPTS` dead-letters.
- `POST /mailbox/blobs` (raw body, `Content-Type`, optional `X-Content-Sha256`) →
  `{ sha256, size, mime, existed }`. Attachments reference blobs by `sha256`, or carry
  `inline_base64` up to 256 KiB. `GET /mailbox/blobs/:sha256` serves only the uploader or a
  recipient of a live message (others get 404), with Range and ETag.
- Unacked mail expires after 24h, and acked or expired mail is deleted 24h later. A blob
  is deleted once no message references it (a never-attached upload after
  `MAILBOX_BLOB_ORPHAN_SECONDS`).
