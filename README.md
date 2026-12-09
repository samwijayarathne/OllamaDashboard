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

## Configuration

Everything is configured through environment variables (see `config.py`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_TIMEOUT` | `120` | Request timeout (seconds) |
| `SERVER_HOST` | `0.0.0.0` | Bind address |
| `SERVER_PORT` | `8080` | Bind port |
| `DASHBOARD_VERSION` | `1.0.0` | Version shown in the UI |
| `DASHBOARD_AUTHOR` | `SamWijayarathne` | Author credit shown in the sidebar, welcome banner and System page |
| `DASHBOARD_REPO_URL` | *(empty)* | When set, the sidebar credit links to your repo (GitHub icon) |

### Branding

The app ships with an author credit instead of hard-coded personal copy, so forks stay
usable by anyone:

- Sidebar lockup: **Ollama** / *by SamWijayarathne*
- Welcome banner tag: `BUILT BY SAMWIJAYARATHNE`
- Sidebar footer: `Ollama Dashboard v1.0.0 · by SamWijayarathne`
- System → Configuration: `Maintainer: SamWijayarathne`

Set `DASHBOARD_AUTHOR`, `DASHBOARD_REPO_URL` and `DASHBOARD_VERSION` to rebrand a fork
without touching templates:

```bash
DASHBOARD_AUTHOR="Your Name" \
DASHBOARD_REPO_URL="https://github.com/you/ollama-dashboard" \
python main.py
```

## Project layout

```
main.py               FastAPI app, page routes, template rendering
config.py             Settings (env-driven) + version/author branding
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

[MIT](LICENSE) © SamWijayarathne — use it, fork it, rebrand it (see [Branding](#branding)).

---

Made by **SamWijayarathne** — powered by [Ollama](https://ollama.com) and FastAPI.
