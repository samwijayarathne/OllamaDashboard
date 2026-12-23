"""Ollama Dashboard - FastAPI Application Entry Point."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config import settings
from ollama_api.image_service import image_service
from ollama_api.routes import router as api_router

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Release the managed stable-diffusion.cpp server when the app exits."""
    yield
    await image_service.shutdown()


app = FastAPI(
    lifespan=lifespan,
    title="Ollama Dashboard",
    description=(
        "A dashboard for managing and chatting with local Ollama models. "
        f"Built by {settings.dashboard_author}."
    ),
    version=settings.dashboard_version,
    # Editable branding (DASHBOARD_AUTHOR*); the sidebar footer credit is the
    # only fixed placement.
    contact={"name": settings.dashboard_author, "url": settings.dashboard_author_url},
    license_info={"name": "MIT", "url": f"{settings.dashboard_repo_url}/blob/main/LICENSE"},
)

# CORS middleware. The UI is served same-origin, so this only affects external
# API clients; origins are limited to loopback by default because /api/system
# reports local machine telemetry that must not be readable cross-site.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router)

# Templates and static files
templates = Jinja2Templates(directory=TEMPLATES_DIR)

if not os.path.exists(STATIC_DIR):
    os.makedirs(STATIC_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _asset_version() -> str:
    """Cache-busting token derived from the newest file under static/."""
    newest = 0
    for root, _dirs, files in os.walk(STATIC_DIR):
        for filename in files:
            try:
                newest = max(newest, os.stat(os.path.join(root, filename)).st_mtime_ns)
            except OSError:
                continue
    return str(newest)


def render(request: Request, name: str):
    """Render a Jinja template with the request context."""
    return templates.TemplateResponse(
        request=request,
        name=name,
        context={"settings": settings, "asset_version": _asset_version()},
    )


# --- Page Routes ---

@app.get("/")
async def index(request: Request):
    """Main dashboard page."""
    return render(request, "index.html")


@app.get("/models")
async def models_page(request: Request):
    """Models management page."""
    return render(request, "models.html")


@app.get("/chat")
async def chat_page(request: Request):
    """Chat interface page."""
    return render(request, "chat.html")


@app.get("/system")
async def system_page(request: Request):
    """System information page."""
    return render(request, "system.html")


@app.get("/images")
async def images_page(request: Request):
    """Image generation page (stable-diffusion.cpp / Vulkan backend)."""
    return render(request, "images.html")


@app.get("/videos")
async def videos_page(request: Request):
    """Video generation page (stable-diffusion.cpp vid_gen async jobs)."""
    return render(request, "videos.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.server_host,
        port=settings.server_port,
        reload=True,
    )
