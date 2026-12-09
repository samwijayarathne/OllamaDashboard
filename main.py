"""Ollama Dashboard - FastAPI Application Entry Point."""

import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config import settings
from ollama_api.routes import router as api_router

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = FastAPI(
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


def render(request: Request, name: str):
    """Render a Jinja template with the request context."""
    return templates.TemplateResponse(request=request, name=name, context={"settings": settings})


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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.server_host,
        port=settings.server_port,
        reload=True,
    )
