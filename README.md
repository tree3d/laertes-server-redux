# Image gateway (redux)

A minimal REST gateway that serves ai-sketch and nothing else:
image generation (GPT Image, FLUX 3, local ComfyUI), ComfyUI model catalogs, the
prompt-assist LLM on a local Ollama Docker container (with start/stop), and an app-only
mailbox for exchanging images with other apps.

## Requirements

- **Node.js 22.13 or newer** (the mailbox uses `node:sqlite`).
- **A running ComfyUI server** for the local models (Krea2, MOSS, Qwen 2.1, SDXL/Anima
  inpaint and live render, Flux 3 Klein edit) and their checkpoint/LoRA catalogs. Set
  `COMFYUI_BASE_URL` (default `http://127.0.0.1:8188`). The gateway never installs, starts
  or configures ComfyUI; it only queues its own jobs. ComfyUI needs these custom node packs:
  - [comfyui-tooling-nodes](https://github.com/Acly/comfyui-tooling-nodes) (base64 image and mask input)
  - [comfyui-inpaint-nodes](https://github.com/Acly/comfyui-inpaint-nodes) (mask grow/shrink, color match)
  - [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) (Sage attention for Krea2,
    GGUF checkpoints, live previews)

  The main model is never fixed: ai-sketch picks it from the live catalog of what your
  ComfyUI has, and "Gateway default" runs the first one listed (or your `.env` choice). For `sdxl-inpaint`, the folder a checkpoint sits in tells the gateway how to
  run it: `checkpoints/illustrious/`, `checkpoints/anima/`, `checkpoints/anima-turbo/` or
  `diffusion_models/moss/`. Text encoders, VAEs and required LoRAs are still named in
  `comfyui-workflows/*.json`; some can be overridden with the `COMFYUI_*` variables in
  `.env.example`.
- **Docker** with an Ollama container for prompt assist (see below).
- **API keys** only for the cloud providers you use: `OPENAI_API_KEY` (GPT Image) and
  `BFL_API_KEY` (FLUX 3).

## Run

```sh
npm install
cp .env.example .env     # fill in the keys you need
npm run build
npm start                # http://127.0.0.1:3780 and https://127.0.0.1:3781
```

Prompt assist needs Docker and an Ollama container, created once (GPU example):

```sh
docker run -d --gpus=all -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
```

The gateway starts and stops that container. It ships no default model: the user picks one, and
starting the container with that model downloads it if missing.

HTTPS starts when `.certs/cert.pem` and `.certs/key.pem` exist (`npm run cert:regen`,
needs mkcert). `HTTPS_PORT=0` disables it.

Point ai-sketch at it:

```sh
SKETCH_IMAGE_GATEWAY_URL=http://127.0.0.1:3780
```

The mailbox follows the same variable unless ai-sketch sets `SKETCH_MAILBOX_URL`.

`npm run dev` runs with reload; `npm test` runs the tests; `npm run typecheck` checks types.

See [AGENTS.md](AGENTS.md) for the endpoints and their contracts.

## License

[Apache License 2.0](LICENSE)
