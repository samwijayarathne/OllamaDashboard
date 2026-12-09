import os
from dataclasses import dataclass, field

# Single source of truth for the dashboard version.
APP_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------
# The sidebar footer credit is the project's own identity: it is a constant and
# is deliberately NOT configurable, so a fork cannot hide who built the
# dashboard. Every other placement (sidebar lockup, welcome banner, System page,
# OpenAPI metadata) uses the editable `dashboard_author*` settings below, which
# simply default to these values.
AUTHOR_NAME = "SamWijayarathne"
AUTHOR_HANDLE = "samwijayarathne"
AUTHOR_GITHUB_URL = f"https://github.com/{AUTHOR_HANDLE}"
PROJECT_REPO_URL = f"{AUTHOR_GITHUB_URL}/OllamaDashboard"

# The UI is always served same-origin, so CORS only matters for external API
# clients. Keep it on loopback by default: /api/system reports machine telemetry
# and must not be readable from arbitrary websites.
DEFAULT_CORS_ORIGINS = [
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://[::1]:8080",
]


def _env_list(name: str, default: list) -> list:
    """Parse a comma-separated environment variable into a list of strings."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class Settings:
    """Application settings.

    Every field can be overridden through the environment. The sidebar footer
    credit is not a field: it is exposed as a read-only property below, so it
    cannot be changed by configuration.
    """
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    ollama_timeout: float = float(os.getenv("OLLAMA_TIMEOUT", "120"))
    # Loopback by default: the dashboard exposes host telemetry, so it must not
    # be reachable from the network unless the operator explicitly opts in.
    server_host: str = os.getenv("SERVER_HOST", "127.0.0.1")
    server_port: int = int(os.getenv("SERVER_PORT", "8080"))
    dashboard_version: str = os.getenv("DASHBOARD_VERSION", APP_VERSION)
    # Editable branding, used everywhere except the sidebar footer: sidebar
    # lockup, welcome banner, System page and the OpenAPI metadata.
    dashboard_author: str = os.getenv("DASHBOARD_AUTHOR", AUTHOR_NAME)
    dashboard_author_url: str = os.getenv("DASHBOARD_AUTHOR_URL", AUTHOR_GITHUB_URL)
    dashboard_repo_url: str = os.getenv("DASHBOARD_REPO_URL", PROJECT_REPO_URL)
    cors_origins: list = field(
        default_factory=lambda: _env_list("CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    )

    def __post_init__(self):
        if not self.cors_origins:
            self.cors_origins = list(DEFAULT_CORS_ORIGINS)
        # An empty string would render an empty credit, so fall back to the
        # original author instead.
        for name in ("dashboard_author", "dashboard_author_url", "dashboard_repo_url"):
            if not getattr(self, name).strip():
                setattr(self, name, {
                    "dashboard_author": AUTHOR_NAME,
                    "dashboard_author_url": AUTHOR_GITHUB_URL,
                    "dashboard_repo_url": PROJECT_REPO_URL,
                }[name])

    # --- Fixed sidebar footer credit (no setter, no env var) --------------

    @property
    def credit_author(self) -> str:
        """Author shown in the sidebar footer. Not configurable."""
        return AUTHOR_NAME

    @property
    def credit_author_url(self) -> str:
        """Author's public GitHub profile, used by the sidebar footer."""
        return AUTHOR_GITHUB_URL

    @property
    def credit_repo_url(self) -> str:
        """Project repository, used by the sidebar footer link."""
        return PROJECT_REPO_URL


settings = Settings()
