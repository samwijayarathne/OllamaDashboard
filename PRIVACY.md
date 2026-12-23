# Privacy

Ollama Dashboard is a **local, self-hosted** application. It has no accounts, no
telemetry, no analytics and no servers of its own. Nothing you do in the dashboard is
sent anywhere except to the Ollama server you configure.

## What the app stores

- **Chat history, settings and drafts** live in your browser's `localStorage`
  (`ollama-dashboard-chat`, `ollama-dashboard-model`). The "Clear chat" button removes
  them. They never leave your machine.
- **No server-side storage.** The FastAPI process keeps no database, no cookies and no
  log of prompts or responses.
- **Generated images** (Images page) are written as PNG files to `data/generated/`
  (gitignored, override with `SD_OUTPUT_DIR`) and served only by the dashboard. The
  `sd-server` process log lives in `data/logs/sd-server.log`. Deleting an image in the
  gallery removes the file from disk; nothing is uploaded anywhere.
- **Generated videos** (Videos page) are written as WebM/MP4/AVI/WebP files to
  `data/generated/videos/` (gitignored, override with `SD_VIDEO_OUTPUT_DIR`) and served
  only by the dashboard. Video job records (prompt, parameters, progress) live in the
  dashboard process memory only and disappear when it restarts; the saved clips stay
  until you delete them in the gallery. Deleting a clip removes the file from disk;
  nothing is uploaded anywhere.
- **Downloaded model weights** (Videos page → Model weights) are written to the local
  model folder (`~/models/<pack>/`, or `SD_VIDEO_MODEL_DIR` / `SD_DOWNLOAD_DIR`) with
  `.part` files while a transfer is in progress. Download progress lives in the
  dashboard process memory only; cancelling or failing keeps the `.part` file so a
  retry can resume from it.
- **No personal data is committed to this repository.** The only identity detail in the
  code is the sidebar footer credit (`SamWijayarathne`), which is public project
  attribution and is intentionally fixed — see
  [Attribution](README.md#attribution). The author name shown everywhere else
  (sidebar lockup, welcome banner, System page, API docs) also defaults to
  `SamWijayarathne`, but operators can change it with `DASHBOARD_AUTHOR` /
  `DASHBOARD_AUTHOR_URL`, so a deployment only exposes identity data its operator
  chose to publish.

## What the app exposes

- `GET /api/system` reports **machine telemetry** — host memory, disk usage, GPU model
  and memory, and the list of loaded models — to whoever can reach the dashboard. It is
  probed locally (`/proc/meminfo`, `nvidia-smi`, `/sys/class/drm`, `shutil`) and never
  uploaded.
- To keep that data on your machine, the server binds to `127.0.0.1` by default and CORS
  is limited to loopback origins. Only set `SERVER_HOST=0.0.0.0` / `CORS_ORIGINS` on a
  trusted network: the dashboard has **no authentication**.
- Ollama itself is contacted at `OLLAMA_HOST` (default `http://localhost:11434`).
- Image and video generation talk to a local stable-diffusion.cpp server at
  `SD_SERVER_URL` (default `http://127.0.0.1:1234`). The dashboard can start that server
  itself with the local weight files you provide; prompts, start images and generated
  images or videos stay on your machine.

## Third-party requests

The dashboard loads nothing from a CDN: Font Awesome 6.5.1 and highlight.js 11.9.0 are
vendored under `static/vendor/` (including their licenses), and Markdown rendering is
handled locally by `utils.js`. The pages load no remote scripts, stylesheets, fonts or
images, so normal use works fully offline and opening the dashboard shares no data or
IP address with third parties.

The one opt-in exception is the **Model weights** panel on the Videos page: clicking
**Download** makes the dashboard fetch the listed weight files over HTTPS directly from
`huggingface.co` (`off-grid-ai/Wan2.1-T2V-1.3B-GGUF` and
`off-grid-ai/Video-Companions-GGUF`). The request carries only the file download itself
— no prompts, usage data or identifiers — and nothing is fetched until you click.
Setting `SD_ALLOW_DOWNLOADS=false` disables this feature completely.

## Outbound links

The sidebar footer credit links to the project repository and to
`https://github.com/samwijayarathne`. It is the only fixed link pair; the maintainer link
on the System page and the contact/license links in `/docs` follow `DASHBOARD_AUTHOR_URL`
and `DASHBOARD_REPO_URL`. All of them open in a new tab with
`rel="noopener noreferrer"`, so the dashboard passes no referrer, no window handle and no
query data — nothing is sent unless you click one of those links. There are no analytics
or tracking pixels.

## Reporting accidental data

If you spot personal data committed to this repository by mistake, open an issue (or
contact the maintainer privately if it is sensitive) so it can be removed from the code
and from the git history.
