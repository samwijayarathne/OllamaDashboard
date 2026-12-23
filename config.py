import os
import shlex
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


def _env_bool(name: str, default: bool) -> bool:
    """Parse a boolean environment variable (1/true/yes/on)."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_args(name: str, default: list) -> list:
    """Parse a shell-style argument list (supports quoted arguments)."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return list(default)
    try:
        return shlex.split(raw)
    except ValueError:
        return raw.split()


# Ollama image models that are published as Apple MLX checkpoints only. Pulling
# them on Linux/AMD fails because Ollama needs the MLX runtime; the dashboard
# intercepts them and points the user at the stable-diffusion.cpp backend
# instead. Override with SD_MLX_ONLY_MODELS="x/flux2-klein,x/z-image-turbo".
DEFAULT_MLX_ONLY_MODELS = [
    "x/z-image-turbo",
    "x/flux2-klein",
]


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

    # --- Image generation (stable-diffusion.cpp / Vulkan) -----------------
    # Used for GGUF text-to-image models (Z-Image Turbo, FLUX.2 Klein, ...)
    # because Ollama's image models are MLX-only and cannot run on Linux/AMD.
    # Every path is optional: an empty value means auto-discovery.
    sd_server_url: str = os.getenv("SD_SERVER_URL", "http://127.0.0.1:1234")
    sd_server_bin: str = os.getenv("SD_SERVER_BIN", "")
    sd_model_dir: str = os.getenv("SD_MODEL_DIR", "")
    sd_diffusion_model: str = os.getenv("SD_DIFFUSION_MODEL", "")
    sd_llm: str = os.getenv("SD_LLM", "")
    sd_vae: str = os.getenv("SD_VAE", "")
    sd_extra_args: list = field(
        default_factory=lambda: _env_args(
            "SD_EXTRA_ARGS", ["--attn-type", "diffusion=flash"]
        )
    )
    sd_timeout: float = float(os.getenv("SD_TIMEOUT", "600"))
    sd_autostart: bool = _env_bool("SD_AUTOSTART", True)
    # Where generated PNGs are written; empty means <repo>/data/generated.
    sd_output_dir: str = os.getenv("SD_OUTPUT_DIR", "")
    sd_mlx_only_models: list = field(
        default_factory=lambda: _env_list("SD_MLX_ONLY_MODELS", DEFAULT_MLX_ONLY_MODELS)
    )

    # --- Video generation (stable-diffusion.cpp native vid_gen) ------------
    # Video models (Wan 2.x, LTX-2, HunyuanVideo, ...) share the sd-server
    # binary and SD_SERVER_URL with image generation but use their own weights.
    # Every path is optional: an empty value means auto-discovery of
    # video-looking model folders under ~/models (or SD_MODEL_DIR when set).
    sd_video_model_dir: str = os.getenv("SD_VIDEO_MODEL_DIR", "")
    sd_video_diffusion_model: str = os.getenv("SD_VIDEO_DIFFUSION_MODEL", "")
    sd_video_t5xxl: str = os.getenv("SD_VIDEO_T5XXL", "")
    sd_video_llm: str = os.getenv("SD_VIDEO_LLM", "")
    sd_video_vae: str = os.getenv("SD_VIDEO_VAE", "")
    sd_video_high_noise_model: str = os.getenv("SD_VIDEO_HIGH_NOISE_MODEL", "")
    sd_video_embeddings_connectors: str = os.getenv(
        "SD_VIDEO_EMBEDDINGS_CONNECTORS", ""
    )
    sd_video_audio_vae: str = os.getenv("SD_VIDEO_AUDIO_VAE", "")
    # Empty means SD_EXTRA_ARGS is reused for video as well.
    sd_video_extra_args: list = field(
        default_factory=lambda: _env_args("SD_VIDEO_EXTRA_ARGS", [])
    )
    sd_video_timeout: float = float(os.getenv("SD_VIDEO_TIMEOUT", "1800"))
    # Where generated videos are written; empty means <repo>/data/generated/videos.
    sd_video_output_dir: str = os.getenv("SD_VIDEO_OUTPUT_DIR", "")
    # Where the Videos page saves weights downloaded from the dashboard. Empty
    # writes to SD_VIDEO_MODEL_DIR / SD_MODEL_DIR when set, otherwise ~/models.
    sd_download_dir: str = os.getenv("SD_DOWNLOAD_DIR", "")
    # Downloads only start on an explicit click; false hides and blocks them.
    sd_allow_downloads: bool = _env_bool("SD_ALLOW_DOWNLOADS", True)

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
