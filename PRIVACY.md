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

## Third-party requests

The pages load Font Awesome, highlight.js and marked from public CDNs
(`cdnjs.cloudflare.com`, `cdn.jsdelivr.net`), so opening the dashboard makes requests to
those CDNs and shares your IP with them, exactly as any CDN-backed website does.

If you need a fully offline / no-third-party install, download those assets and serve
them from `static/`, then point the `<link>` / `<script>` tags in `templates/base.html`
at the local copies.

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
