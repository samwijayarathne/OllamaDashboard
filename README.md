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
| `CORS_ORIGINS` | `http://localhost:8080,http://127.0.0.1:8080,http://[::1]:8080` | Comma-separated origins allowed to call the API |

There is **no** environment variable for the author credit — see [Attribution](#attribution).

## Attribution

The author credit is part of the project and is **fixed**. It appears in five places:

| Where | Rendered as | Links to |
| --- | --- | --- |
| Sidebar header lockup | **Ollama** / *BY SAMWIJAYARATHNE* | — |
| Welcome banner (Dashboard) | `BUILT BY SAMWIJAYARATHNE` badge | — |
| Sidebar footer | `Ollama Dashboard v1.0.0 · by SamWijayarathne` | `Ollama Dashboard` → repository, name → GitHub profile |
| System → Configuration | `Maintainer: SamWijayarathne` | GitHub profile |
| OpenAPI metadata (`/docs`) | description, contact and license | GitHub profile / repository `LICENSE` |

The sidebar footer is deliberately a **single, non-wrapping line** (`templates/base.html`
plus `.sidebar-brand` / `.sidebar-credit` in `static/css/style.css`), so it always reads
as one sentence inside the 260 px sidebar instead of splitting into a title line and a
version line: `Ollama Dashboard v1.0.0 · by SamWijayarathne`, where "Ollama Dashboard"
links to the repository, the author name links to the GitHub profile, and the version in
between comes from `DASHBOARD_VERSION`.

It is defined in exactly one place — `AUTHOR_NAME`, `AUTHOR_HANDLE`,
`AUTHOR_GITHUB_URL` and `PROJECT_REPO_URL` in `config.py` — and exposed as read-only
properties (`settings.dashboard_author`, `settings.dashboard_author_url`,
`settings.dashboard_repo_url`). No environment variable, CLI flag or constructor
argument can override it: there is deliberately no `DASHBOARD_AUTHOR` or
`DASHBOARD_REPO_URL` setting, so forks always keep the credit visible.

## Privacy

Ollama Dashboard is local-only by design: no telemetry, no analytics, no accounts.
Chat transcripts live in your browser's `localStorage` only, and the server keeps no
database and no prompt log.

The dashboard *does* display local machine telemetry (memory, disk, GPU, loaded
models) on the System page, so the server binds to `127.0.0.1` and only accepts API
calls from loopback origins by default. If you expose it on a network, put it behind
your own auth/reverse proxy — the app has no login.

Full details — including the third-party CDN requests the pages make and how to
remove them — are in [PRIVACY.md](PRIVACY.md).

## Project layout

```
main.py               FastAPI app, page routes, template rendering
config.py             Settings (env-driven) + fixed author attribution
PRIVACY.md            Data handling: what is stored, exposed and never shared
ollama_api/
  routes.py           REST API (/api/health, /api/models*, /api/chat, /api/system, ...)
  services.py         Ollama client + host/GPU/memory detection
templates/            Jinja2 pages (base, index, models, chat, system)
static/css/style.css  Theme and components
static/js/            Per-page vanilla JS (dashboard, models, chat, system, utils)
```

## API

`GET /api/health`, `GET /api/models`, `GET /api/models/{name}/`, `POST /api/models/pull`,
`POST /api/models/create`, `POST /api/models/copy`, `POST /api/models/load`,
`POST /api/models/unload`, `DELETE /api/models/{name}`, `POST /api/chat` (SSE),
`POST /api/generate` (SSE), `POST /api/embed`, `GET /api/ps`, `GET /api/system`,
`GET /api/info`. Interactive docs at `/docs`.

## License

[MIT](LICENSE) © SamWijayarathne — use it, fork it and extend it. The in-app author
credit is fixed and stays visible on forks (see [Attribution](#attribution)).

---

Made by **SamWijayarathne** — powered by [Ollama](https://ollama.com) and FastAPI.
