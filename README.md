# Ollama Dashboard

A self-hosted dashboard for [Ollama](https://ollama.com): manage models, chat with them
locally, and watch your GPU/RAM usage — all from a single FastAPI web app with a
zero-build vanilla JS frontend.

**Built by SamWijayarathne.**

![Dashboard](docs/screenshot-dashboard.png)

## Features

- **Dashboard** — health status, installed models, GPU status (with real memory usage),
  RAM usage, quick actions and a preview of installed models.
- **Models** — pull, create from a Modelfile, copy and delete models, plus **load/unload
  a model into memory** with a running badge, stop button and an eviction warning when
  memory is tight.
- **Chat** — streaming responses, temperature / max-token / system-prompt controls,
  Markdown rendering with syntax highlighting and conversation persistence.
- **Images** — generate images locally through
  [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (Vulkan or CPU)
  with GGUF weights such as Z-Image Turbo: prompt, negative prompt, size, steps, CFG,
  seed and batch controls, plus a saved gallery with download/delete and a fullscreen
  **Album view** (click any saved image or the result's Full screen button) with
  prev/next navigation, keyboard shortcuts (←/→, Home/End, Esc) and swipe support,
  plus zoom (toolbar +/−, mouse wheel, pinch, double-click, `+`/`-`/`0` keys) with
  drag-to-pan when zoomed.
  The **Hide images / Show images** button collapses the generated-image gallery,
  masks the latest result image, and remembers the choice in the browser.
  Ollama's image
  models (`x/z-image-turbo`, `x/flux2-klein`, ...) are Apple MLX only, so the Models
  page blocks pulling them with a pointer to this page instead of failing mid-stream.
- **Videos** — text-to-video (and image-to-video) through the same
  [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) build using
  its native async `vid_gen` job API: Wan / LTX / HunyuanVideo profiles, width/height,
  frames, FPS, steps, CFG, flow shift, sampler, seed, output container (WebM, MP4, AVI,
  animated WebP) and an optional start image. Progress streams from the job's polling
  endpoint with cancel support, and finished clips are saved to a local gallery with
  playback/seek, download and delete. Missing video weights can be fetched from the
  page's **Model weights** panel with resumable, checksum-verified downloads.
- **System** — host, OS, CPU and RAM details, Ollama server configuration, and detailed
  GPU reporting:
  - **AMD (Linux, sysfs `amdgpu`)** — per-device VRAM *and* GTT/UMA pools, with the
    integrated-GPU pool surfaced as "shared with CPU" memory.
  - **NVIDIA** — `nvidia-smi` totals/usage.
  - **Apple Silicon** — unified memory flag.
  - Plus how much memory the loaded Ollama models are currently holding.

## Quick start

```bash
git clone <your-fork-url> ollama-dashboard
cd ollama-dashboard
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Ollama must be reachable (defaults to http://localhost:11434)
python main.py
```

Then open <http://localhost:8080>.

The server listens on `127.0.0.1` by default. Set `SERVER_HOST=0.0.0.0` only if you
want to reach the dashboard from other machines — it has no login, so keep it behind
your own auth/proxy. See [Privacy](#privacy).

## Configuration

Everything is configured through environment variables (see `config.py`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_TIMEOUT` | `120` | Request timeout (seconds) |
| `SERVER_HOST` | `127.0.0.1` | Bind address (loopback only unless you opt in) |
| `SERVER_PORT` | `8080` | Bind port |
| `DASHBOARD_VERSION` | `1.0.0` | Version shown in the UI |
| `DASHBOARD_AUTHOR` | `SamWijayarathne` | Name in the sidebar lockup, welcome banner, System page and API docs (**not** the footer) |
| `DASHBOARD_AUTHOR_URL` | `https://github.com/samwijayarathne` | Link behind the maintainer name on the System page and in the API docs |
| `DASHBOARD_REPO_URL` | `https://github.com/samwijayarathne/OllamaDashboard` | Repository used by the API docs license link |
| `CORS_ORIGINS` | `http://localhost:8080,http://127.0.0.1:8080,http://[::1]:8080` | Comma-separated origins allowed to call the API |
| `SD_SERVER_URL` | `http://127.0.0.1:1234` | stable-diffusion.cpp server URL (auto-started when unreachable) |
| `SD_SERVER_BIN` | auto-discovered | Path to `sd-server`; empty checks `PATH`, `~/stable-diffusion.cpp/build/bin` and `~/Projects/stable-diffusion.cpp/build/bin` |
| `SD_MODEL_DIR` | auto-discovered | Folder with the diffusion GGUF, text-encoder GGUF and VAE; empty checks `~/models/*` and `./models` |
| `SD_DIFFUSION_MODEL` | auto-discovered | Explicit diffusion model file (`--diffusion-model`) |
| `SD_LLM` | auto-discovered | Explicit text encoder file (`--llm`) |
| `SD_VAE` | auto-discovered | Explicit VAE file (`--vae`) |
| `SD_EXTRA_ARGS` | `--attn-type diffusion=flash` | Extra arguments passed to `sd-server` (shell quoting supported) |
| `SD_TIMEOUT` | `600` | Image generation timeout in seconds |
| `SD_AUTOSTART` | `true` | Start `sd-server` automatically on the first generation |
| `SD_OUTPUT_DIR` | `data/generated` | Folder for generated PNGs (gitignored) |
| `SD_MLX_ONLY_MODELS` | `x/z-image-turbo,x/flux2-klein` | Ollama model names blocked by the pull guard (supports a trailing `*`) |
| `SD_VIDEO_MODEL_DIR` | auto-discovered | Folder with the video diffusion model, text encoder and VAE; empty scans video-looking folders under `~/models` |
| `SD_VIDEO_DIFFUSION_MODEL` | auto-discovered | Explicit video diffusion model file (`--diffusion-model`) |
| `SD_VIDEO_T5XXL` | auto-discovered | Explicit UMT5/T5 text encoder (`--t5xxl`) used by Wan models |
| `SD_VIDEO_LLM` | auto-discovered | Explicit LLM text encoder (`--llm`) used by LTX and HunyuanVideo |
| `SD_VIDEO_VAE` | auto-discovered | Explicit video VAE (`--vae`) |
| `SD_VIDEO_HIGH_NOISE_MODEL` | auto-discovered | Explicit high-noise model (`--high-noise-diffusion-model`) for Wan 2.2 dual-stage setups |
| `SD_VIDEO_EMBEDDINGS_CONNECTORS` | auto-discovered | Explicit embeddings/connectors file (`--embeddings-connectors`) |
| `SD_VIDEO_AUDIO_VAE` | auto-discovered | Explicit audio VAE (`--audio-vae`) for audio-capable video models |
| `SD_VIDEO_EXTRA_ARGS` | empty | Extra arguments passed to `sd-server` for video (empty reuses `SD_EXTRA_ARGS`) |
| `SD_VIDEO_TIMEOUT` | `1800` | Video generation timeout in seconds |
| `SD_VIDEO_OUTPUT_DIR` | `data/generated/videos` | Folder for generated clips (gitignored) |
| `SD_DOWNLOAD_DIR` | auto (`SD_VIDEO_MODEL_DIR` / `SD_MODEL_DIR`, else `~/models`) | Root folder for weights downloaded from the Videos page (the pack's folder is created inside it) |
| `SD_ALLOW_DOWNLOADS` | `true` | Allow on-demand video model pack downloads from the Videos page (`false` disables them) |

Everything except the sidebar footer credit can be changed at runtime — see
[Attribution](#attribution) for which surface reads which variable.

## Image generation (stable-diffusion.cpp)

Ollama's image models (`x/z-image-turbo`, `x/flux2-klein`, ...) are published as Apple
MLX checkpoints only, so pulling them on Linux/AMD fails. The dashboard routes image
generation to a local [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
build instead, using GGUF weights on Vulkan (or CPU).

1. Build `stable-diffusion.cpp` with Vulkan support (use `-DSD_CPU=ON` for CPU-only):

   ```bash
   git clone https://github.com/leejet/stable-diffusion.cpp
   cmake -S stable-diffusion.cpp -B stable-diffusion.cpp/build -DSD_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
   cmake --build stable-diffusion.cpp/build -j
   ```

   The dashboard auto-discovers `sd-server` from `PATH`,
   `~/stable-diffusion.cpp/build/bin` or `~/Projects/stable-diffusion.cpp/build/bin`.
   Set `SD_SERVER_BIN` to point at another build.

2. Put the three components for your model in one folder (or set
   `SD_DIFFUSION_MODEL`, `SD_LLM` and `SD_VAE` individually):

   ```
   ~/models/z-image-turbo/
     z_image_turbo-Q4_K.gguf             # diffusion model (--diffusion-model)
     Qwen3-4B-Instruct-2507-Q4_K_M.gguf  # text encoder (--llm)
     ae.safetensors                      # VAE (--vae)
   ```

   Any per-model folder under `~/models/` (or `SD_MODEL_DIR`) is scanned; component
   files can be GGUF or safetensors. Each folder becomes a selectable image model in
   the **Model** dropdown on the Images page: the diffusion file is paired with the
   text encoder and VAE found in the same folder, and the choice is remembered in the
   browser. `GET /api/image/models` returns the same list (with `missing` components
   for incomplete folders, which are shown disabled). See the stable-diffusion.cpp
   docs (`docs/models/z_image.md`, `docs/models/flux2.md`) for weight sources and
   licensing.

3. Open **Images** in the sidebar. The status banner shows what was discovered. The
   first generation starts `sd-server` automatically, loads the selected weights and
   keeps the server warm for later requests. Selecting a different model restarts the
   managed `sd-server` with that model's weights before generating (and reports the
   model used in the result). Switching to an image model is refused with `409` while
   a video generation job is still running. Set `SD_AUTOSTART=false` if you prefer to
   run `sd-server` yourself and point `SD_SERVER_URL` at it (an external server keeps
   whatever weights it was started with; a request for another model is rejected).

To edit an existing photo instead of generating from scratch, use **Edit a photo
(optional)** on the Images page: pick a PNG or JPEG (up to 15 MB), describe the change
in the prompt and adjust **Denoising strength** (default `0.65`; lower keeps more of the
original photo, higher follows the prompt more closely). The dashboard sends the image
to `POST /sdapi/v1/img2img` (`init_images` plus `denoising_strength`) and sets the output
width/height from the source photo, rounded to multiples of 8 and capped at 2048.
**Edit this image** under a result loads it back as the next source for iterative edits,
and the result metadata reports the mode and strength used.

Z-Image Turbo defaults in the UI are 512 × 512, 8 steps and CFG 1.0. Generated PNGs are
saved under `data/generated/` (override with `SD_OUTPUT_DIR`) and served only by the
dashboard. `sd-server` output is written to `data/logs/sd-server.log`.

## Video generation (stable-diffusion.cpp)

The **Videos** page uses the same `sd-server` binary as image generation, but loads
video weights and talks to the native async job API (`POST /sdcpp/v1/vid_gen`,
`GET /sdcpp/v1/jobs/{id}`, `POST /sdcpp/v1/jobs/{id}/cancel`) instead of the
synchronous image endpoint. Build requirements are identical to the image section
above — a recent `stable-diffusion.cpp` build is needed because older builds do not
serve `/sdcpp/v1` at all (check `GET /sdcpp/v1/capabilities`).

1. Put a video model's components in one folder (or set the `SD_VIDEO_*` paths
   individually), or let the dashboard download the bundled low-VRAM pack (see
   below). Wan 2.1/2.2 needs the diffusion model, a UMT5 text encoder (`--t5xxl`)
   and the VAE; LTX and HunyuanVideo use an LLM text encoder (`--llm`), and LTX
   also needs its embeddings connectors plus an optional audio VAE. Wan 2.2
   dual-stage setups also need the high-noise model.

   ```
   ~/models/wan21-t2v/
     Wan2.1-T2V-1.3B-Q8_0.gguf            # diffusion model (--diffusion-model)
     umt5-xxl-encoder-Q4_K_M.gguf         # text encoder (--t5xxl)
     wan_2.1_vae.safetensors              # VAE (--vae)
   ```

   Folders whose names or contents look like video weights (`wan`, `ltx`,
   `hunyuan`, `high_noise`, `audio_vae`, ...) are auto-discovered under `~/models`,
   and the status banner lists whichever slots are still missing.

   ### Downloading weights from the dashboard

   The **Model weights** panel on the Videos page can fetch a curated pack without
   leaving the browser (currently **Wan 2.1 T2V 1.3B**: the Q8_0 diffusion model,
   the UMT5-XXL Q4_K_M text encoder and the Wan 2.1 VAE — about 5.4 GB). A download
   only starts when you click the button:

   - Files come straight from `huggingface.co`
     (`off-grid-ai/Wan2.1-T2V-1.3B-GGUF` and `off-grid-ai/Video-Companions-GGUF`).
     Only HTTPS URLs under that host are accepted, and no prompt or other data is
     sent with the request.
   - Transfers stream to `<file>.part`, so an interrupted or cancelled download
     resumes from the last byte on the next **Download** / **Resume download**
     click (an incomplete file left at its final name is picked up too). Completed
     files are verified against their exact byte size and SHA-256 before being
     renamed into place, and only one download runs at a time.
   - Progress (bytes, speed, ETA, current file) is polled from
     `GET /api/video/downloads`; **Cancel** keeps the partial file for resuming.
     Download job records live in the dashboard process only, so after a restart
     the panel still reflects the files on disk and the next click resumes any
     `.part`.
   - Weights are written to `~/models/wan21-t2v/` by default. When
     `SD_VIDEO_MODEL_DIR` is set (one flat model folder) the files go directly into
     it; when `SD_DOWNLOAD_DIR` is set the pack folder is created under that root.
   - Set `SD_ALLOW_DOWNLOADS=false` to disable downloads completely (the panel stays
     visible but read-only and `POST /api/video/downloads` returns `503`).

   The 1.3B pack is a good fit for integrated GPUs: the **Wan 2.1 T2V 1.3B (low
   VRAM)** profile defaults to 832 × 480, 33 frames, 20 steps, CFG 6 and flow shift
   3. Larger models (Wan 2.1 T2V 14B, Wan 2.2 TI2V 5B, LTX 2.3, HunyuanVideo 1.5)
   still need manual weights from their Hugging Face repositories.

2. Open **Videos** in the sidebar. Pick a profile (Wan 2.1 T2V 1.3B, Wan 2.1 T2V,
   Wan 2.2 TI2V 5B, LTX 2.3 dev, HunyuanVideo 1.5 T2V) or leave it on *Auto* — the loaded server's
   `defaults_by_mode.vid_gen` capabilities seed the form when available, and the profile
   then applies its own defaults and size/frame constraints. A profile's `features` list
   hides inputs it cannot use (`flow_shift`, `init_image`; `init_image` also falls back
   to the server's `features_by_mode.vid_gen` flag).

3. Generate. Only one video job runs at a time (a second submit returns `409`), the
   progress bar follows the job's stage/step counts, and **Cancel** asks `sd-server` to
   stop it. A `409` reply attaches the page to the running job so its progress and
   **Cancel** button are available; when `sd-server` is unreachable, **Cancel** clears
   the job locally instead of failing. The dashboard shares `SD_SERVER_URL` with image
   generation: when the dashboard manages the process it restarts `sd-server` with the
   matching weights when you switch between images and videos, and an external server is
   only reused when its capabilities advertise `vid_gen`. The **Stop server** button
   appears for a managed process so you can free VRAM without restarting the dashboard.

Finished clips are saved under `data/generated/videos/` (override with
`SD_VIDEO_OUTPUT_DIR`) and listed in the gallery. Files are served by the dashboard with
HTTP Range support, so seeking works in the browser. Job state lives in the dashboard
process only — after a restart the saved clips remain but the job list starts empty. A
managed `sd-server` that crashes or is restarted while a job is queued or generating
finalizes that job as failed (`server_stopped`) so it cannot block new submissions.

## Attribution

The **sidebar footer** is the original author's credit and is **fixed**. Every other
branding surface is **editable** through the environment.

| Where | Rendered as | Source |
| --- | --- | --- |
| Sidebar header lockup | **Ollama** / *BY author* | `DASHBOARD_AUTHOR` |
| Welcome banner (Dashboard) | `BUILT BY AUTHOR` badge | `DASHBOARD_AUTHOR` |
| System → Configuration | `Maintainer: author` | `DASHBOARD_AUTHOR`, `DASHBOARD_AUTHOR_URL` |
| OpenAPI metadata (`/docs`) | description, contact and license | `DASHBOARD_AUTHOR`, `DASHBOARD_AUTHOR_URL`, `DASHBOARD_REPO_URL` |
| **Sidebar footer** | `Ollama Dashboard v1.0.0 · by SamWijayarathne` | **fixed — not configurable** |

The footer is a single, non-wrapping line (`templates/base.html` plus `.sidebar-brand` /
`.sidebar-credit` in `static/css/style.css`), so it always reads as one sentence inside
the 260 px sidebar instead of splitting into a title line and a version line.
"Ollama Dashboard" links to the project repository and the name links to the author's
GitHub profile.

Its three values come from read-only properties in `config.py` — `credit_author`,
`credit_author_url`, `credit_repo_url`, backed by the `AUTHOR_NAME`,
`AUTHOR_GITHUB_URL` and `PROJECT_REPO_URL` constants. There is no environment variable
and no setter for them, so `DASHBOARD_AUTHOR` cannot change or remove the footer credit.
The version in the footer still follows `DASHBOARD_VERSION`.

Rebrand everything else without touching templates:

```bash
DASHBOARD_AUTHOR="Your Name" \
DASHBOARD_AUTHOR_URL="https://github.com/you" \
DASHBOARD_REPO_URL="https://github.com/you/ollama-dashboard" \
python main.py
```

The lockup then reads *BY YOUR NAME*, the banner `BUILT BY YOUR NAME`, the System page
`Maintainer: Your Name`, and `/docs` shows your contact — while the footer keeps
crediting **SamWijayarathne**.

## Privacy

Ollama Dashboard is local-only by design: no telemetry, no analytics, no accounts.
Chat transcripts live in your browser's `localStorage` only, and the server keeps no
database and no prompt log.

The dashboard *does* display local machine telemetry (memory, disk, GPU, loaded
models) on the System page, so the server binds to `127.0.0.1` and only accepts API
calls from loopback origins by default. If you expose it on a network, put it behind
your own auth/reverse proxy — the app has no login.

All frontend assets (highlight.js, Font Awesome) are vendored under `static/vendor/`,
so the pages make no external network requests and work completely offline. Full details
are in [PRIVACY.md](PRIVACY.md).

## Project layout

```
main.py               FastAPI app, page routes, template rendering
config.py             Settings (env-driven) + fixed author attribution
PRIVACY.md            Data handling: what is stored, exposed and never shared
ollama_api/
  routes.py           REST API (/api/health, /api/models*, /api/chat, /api/image*, /api/video*, /api/system, ...)
  services.py         Ollama client + host/GPU/memory detection
  image_service.py    stable-diffusion.cpp discovery, lifecycle, img_gen and vid_gen clients
templates/            Jinja2 pages (base, index, models, chat, images, videos, system)
static/css/style.css  Theme and components
static/js/            Per-page vanilla JS (dashboard, models, chat, images, videos, system, utils)
static/vendor/        Local copies of highlight.js and Font Awesome (no CDN at runtime)
```

## API

`GET /api/health`, `GET /api/models`, `GET /api/models/{name}/`, `POST /api/models/pull`,
`POST /api/models/create`, `POST /api/models/copy`, `POST /api/models/load`,
`POST /api/models/unload`, `DELETE /api/models/{name}`, `POST /api/chat` (SSE),
`POST /api/generate` (SSE), `POST /api/embed`, `GET /api/ps`, `GET /api/system`,
`GET /api/info`, `GET /api/image/status`, `GET /api/image/models`,
`POST /api/image/generate` (optional `model` id from `/api/image/models`, plus
`init_image` and `denoising_strength` for img2img photo edits),
`GET /api/image/outputs`, `GET /api/image/outputs/{filename}`,
`DELETE /api/image/outputs/{filename}`, `POST /api/image/server/stop`,
`GET /api/video/status`, `GET /api/video/models`, `POST /api/video/generate`,
`GET /api/video/jobs`, `GET /api/video/jobs/{job_id}`,
`POST /api/video/jobs/{job_id}/cancel`, `GET /api/video/outputs`,
`GET /api/video/outputs/{filename}`, `DELETE /api/video/outputs/{filename}`,
`POST /api/video/server/stop`, `GET /api/video/downloads`,
`POST /api/video/downloads`, `GET /api/video/downloads/{job_id}`,
`POST /api/video/downloads/{job_id}/cancel`.
Interactive docs at `/docs`.

## License

[MIT](LICENSE) © SamWijayarathne — use it, fork it and rebrand it (see
[Attribution](#attribution)). The sidebar footer credit is the one fixed surface and
stays visible on forks.

---

Made by **SamWijayarathne** — powered by [Ollama](https://ollama.com) and FastAPI.
