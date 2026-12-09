import os
from dataclasses import dataclass

# Single source of truth for the dashboard version.
APP_VERSION = "1.0.0"


@dataclass
class Settings:
    """Application settings."""
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    ollama_timeout: float = float(os.getenv("OLLAMA_TIMEOUT", "120"))
    server_host: str = os.getenv("SERVER_HOST", "0.0.0.0")
    server_port: int = int(os.getenv("SERVER_PORT", "8080"))
    dashboard_version: str = os.getenv("DASHBOARD_VERSION", APP_VERSION)
    # Branding: author credit shown in the UI (anyone can rebrand their fork).
    dashboard_author: str = os.getenv("DASHBOARD_AUTHOR", "SamWijayarathne")
    # Optional link to the project repo; the credit becomes a link when set.
    dashboard_repo_url: str = os.getenv("DASHBOARD_REPO_URL", "")
    cors_origins: list = None  # type: ignore

    def __post_init__(self):
        if self.cors_origins is None:
            self.cors_origins = ["*"]


settings = Settings()
