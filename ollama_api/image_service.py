"""stable-diffusion.cpp (Vulkan/CPU) image and video backend.

Ollama's image models (``x/z-image-turbo``, ``x/flux2-klein``, ...) are
published as Apple MLX checkpoints and cannot run on Linux/AMD hosts. This
module drives a local stable-diffusion.cpp server with GGUF weights instead,
so the dashboard can generate images on any Vulkan or CPU machine.

The same ``sd-server`` binary also exposes native video generation
(``POST /sdcpp/v1/vid_gen``) for Wan, LTX, HunyuanVideo and similar models.
Video jobs are asynchronous on the server: the dashboard submits a job, polls
its progress, and saves the encoded container locally.

The server is managed automatically: the first generation starts
``sd-server`` with the discovered weight files, waits until it is listening,
and reuses it for every following request. Because image and video weights
differ, a managed server is restarted when the other kind of model is needed.
An already-running server can be reused by pointing ``SD_SERVER_URL`` at it
(even with ``SD_AUTOSTART=false``). Every path can be overridden through the
``SD_*`` settings in ``config.py``.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import shutil
import signal
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator, Optional
from urllib.parse import urlparse

import httpx

from config import settings

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LOG_PATH = DATA_DIR / "logs" / "sd-server.log"
# The previous run's output is kept aside whenever a new server starts, so the
# tail of a crash survives the restart that follows it.
PREV_LOG_PATH = LOG_PATH.with_name("sd-server.previous.log")

WEIGHT_SUFFIXES = {".gguf", ".safetensors", ".sft", ".ckpt", ".pt", ".pth"}
# Text encoders (--llm) are recognisable by name; everything else is either a
# VAE or the diffusion model. These are heuristics only - SD_* env vars win.
_LLM_HINT = re.compile(r"(qwen|llm|t5|umt5|mistral|clip|text[_-]?encoder)", re.I)
_VAE_HINT = re.compile(r"(^|[._-])(vae|ae)([._-]|$)", re.I)
_PNG_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.png$")
_VIDEO_FILENAME = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*\.(webm|mp4|avi|webp)$", re.I
)
VIDEO_MIME_TYPES = {
    ".webm": "video/webm",
    ".mp4": "video/mp4",
    ".avi": "video/x-msvideo",
    ".webp": "image/webp",
}
VIDEO_FORMATS = {"webm", "mp4", "avi", "webp"}
# Image-to-image strength used when an edited source photo is supplied without
# an explicit denoising_strength. 0.65 keeps the photo's composition while
# letting the prompt change its details; sd-server accepts 0.0..1.0.
DEFAULT_EDIT_STRENGTH = 0.65

IMAGE_SLOTS = ("diffusion", "llm", "vae")
VIDEO_SLOTS = (
    "diffusion",
    "t5xxl",
    "llm",
    "vae",
    "high_noise",
    "connectors",
    "audio_vae",
)
_IMAGE_SLOT_FLAGS = {
    "diffusion": "--diffusion-model",
    "llm": "--llm",
    "vae": "--vae",
}
_VIDEO_SLOT_FLAGS = {
    "diffusion": "--diffusion-model",
    "t5xxl": "--t5xxl",
    "llm": "--llm",
    "vae": "--vae",
    "high_noise": "--high-noise-diffusion-model",
    "connectors": "--embeddings-connectors",
    "audio_vae": "--audio-vae",
}
SLOT_LABELS = {
    "diffusion": "diffusion model (--diffusion-model)",
    "llm": "text encoder (--llm)",
    "t5xxl": "T5/UMT5 text encoder (--t5xxl)",
    "vae": "VAE (--vae)",
    "high_noise": "high-noise diffusion model (--high-noise-diffusion-model)",
    "connectors": "embeddings connectors (--embeddings-connectors)",
    "audio_vae": "audio VAE (--audio-vae)",
}

# Video component filename hints. Wan's text encoder is UMT5, which must be
# passed via --t5xxl (not --llm); LTX uses --llm and --embeddings-connectors.
_T5_HINT = re.compile(r"(t5xxl|umt5|byt5|(^|[._-])t5([._-]|$))", re.I)
_VIDEO_LLM_HINT = re.compile(
    r"(qwen|gemma|llm|mistral|clip|text[_-]?encoder)", re.I
)
_AUDIO_VAE_HINT = re.compile(r"audio[_-]?vae", re.I)
_CONNECTORS_HINT = re.compile(r"(connector|embedding)", re.I)
_HIGH_NOISE_HINT = re.compile(r"high[_-]?noise", re.I)
_VIDEO_HINT = re.compile(
    r"(wan[0-9._-]|wan[_-]?2|ltx|hunyuan[_-]?video|minimax|lingbot|"
    r"cogvideo|mochi|animatediff|video|(^|[._-])(t2v|i2v|ti2v|flf2v|vace|s2v)([._-]|$))",
    re.I,
)

# Video model profiles mirror the sd-server recipe defaults
# (examples/server/recipes/*.json). They only seed the generation form; the
# serving model's own capabilities/defaults take over once it is reachable.
VIDEO_PROFILES = (
    {
        "id": "wan21-t2v-13b",
        "name": "Wan 2.1 T2V 1.3B (low VRAM)",
        "description": (
            "Text-to-video with the Wan 2.1 T2V 1.3B model (UMT5 text encoder "
            "via --t5xxl). Defaults target the downloadable 1.3B pack: "
            "832 × 480, 33 frames, 20 steps."
        ),
        "model_url": "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B",
        "defaults": {
            "width": 832,
            "height": 480,
            "video_frames": 33,
            "fps": 16,
            "steps": 20,
            "cfg_scale": 6.0,
            "flow_shift": 3.0,
            "sampling_method": "euler",
        },
        "constraints": {
            "size_multiple": 16,
            "frame_step": 4,
            "frame_offset": 1,
            "min_frames": 1,
        },
        "features": ["flow_shift"],
        "match": r"(wan[._-]?2[._-]?1.*1[._-]?3b|wan21.*13b)",
    },
    {
        "id": "wan21-t2v",
        "name": "Wan 2.1 T2V",
        "description": (
            "Text-to-video with Wan 2.1 (UMT5 text encoder via --t5xxl). "
            "Defaults target the 14B T2V model."
        ),
        "model_url": "https://huggingface.co/Wan-AI/Wan2.1-T2V-14B",
        "defaults": {
            "width": 1280,
            "height": 720,
            "video_frames": 33,
            "fps": 16,
            "steps": 20,
            "cfg_scale": 5.0,
            "flow_shift": 5.0,
            "sampling_method": "euler",
        },
        "constraints": {
            "size_multiple": 16,
            "frame_step": 4,
            "frame_offset": 1,
            "min_frames": 1,
        },
        "features": ["flow_shift"],
        "match": r"(wan[._-]?2[._-]?1|wan21)",
    },
    {
        "id": "wan22-ti2v-5b",
        "name": "Wan 2.2 TI2V 5B",
        "description": (
            "Wan 2.2 TI2V 5B supports text, start-image and start/end-image "
            "conditioning and needs the Wan 2.2 VAE."
        ),
        "model_url": "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B",
        "defaults": {
            "width": 1280,
            "height": 704,
            "video_frames": 33,
            "fps": 16,
            "steps": 20,
            "cfg_scale": 5.0,
            "flow_shift": 5.0,
            "sampling_method": "euler",
        },
        "constraints": {
            "size_multiple": 32,
            "frame_step": 4,
            "frame_offset": 1,
            "min_frames": 1,
        },
        "features": ["flow_shift", "init_image", "end_image"],
        "match": r"(wan[._-]?2[._-]?2.*(ti2v|5b)|wan22.*5b|ti2v)",
    },
    {
        "id": "ltx23-dev",
        "name": "LTX 2.3 dev",
        "description": (
            "LTX 2.3 uses the Gemma 3 text encoder (--llm) plus embeddings "
            "connectors (--embeddings-connectors). Optional audio VAE."
        ),
        "model_url": "https://huggingface.co/Lightricks/LTX-2.3",
        "defaults": {
            "width": 768,
            "height": 512,
            "video_frames": 33,
            "fps": 24,
            "steps": 20,
            "cfg_scale": 3.0,
            "flow_shift": None,
            "sampling_method": "euler",
        },
        "constraints": {
            "size_multiple": 32,
            "frame_step": 8,
            "frame_offset": 1,
            "min_frames": 1,
        },
        "features": ["flow_shift", "init_image", "end_image", "audio"],
        "match": r"(ltx|lightricks)",
    },
    {
        "id": "hunyuan-video-15-t2v",
        "name": "HunyuanVideo 1.5 T2V",
        "description": (
            "HunyuanVideo 1.5 T2V weights. Needs the Qwen text encoder (--llm) "
            "and the ByT5 glyph encoder (--t5xxl)."
        ),
        "model_url": "https://huggingface.co/tencent/HunyuanVideo-1.5",
        "defaults": {
            "width": 1280,
            "height": 720,
            "video_frames": 33,
            "fps": 24,
            "steps": 20,
            "cfg_scale": 6.0,
            "flow_shift": 9.0,
            "sampling_method": "euler",
        },
        "constraints": {
            "size_multiple": 16,
            "frame_step": 4,
            "frame_offset": 1,
            "min_frames": 1,
        },
        "features": ["flow_shift"],
        "match": r"(hunyuan.*video|hunyuanvideo|hyvideo)",
    },
)
_VIDEO_PROFILE_IDS = {profile["id"] for profile in VIDEO_PROFILES}


def _video_profile(profile_id: Optional[str]) -> Optional[dict]:
    """Look up a video profile by id (unknown/empty ids fall back to None)."""
    if not profile_id:
        return None
    for profile in VIDEO_PROFILES:
        if profile["id"] == profile_id:
            return profile
    return None


# Curated model packs the Videos page can download on request. Sizes are exact
# byte counts and sha256 values come from the repositories' SHA256SUMS files.
# Only HTTPS URLs under the hosts in DOWNLOAD_ALLOWED_HOSTS are accepted, so a
# pack entry can never point the downloader at an arbitrary URL.
DOWNLOAD_ALLOWED_HOSTS = {"huggingface.co"}
DOWNLOAD_PART_SUFFIX = ".part"
_DOWNLOAD_CHUNK = 1 << 20  # 1 MiB
_DOWNLOAD_ATTEMPTS = 3
_DOWNLOAD_USER_AGENT = "OllamaDashboard/1.0 (+local model downloader)"
_DOWNLOAD_ROLE_LABELS = {
    "diffusion": "Diffusion model",
    "t5xxl": "Text encoder (UMT5)",
    "llm": "Text encoder (LLM)",
    "vae": "VAE",
}
MODEL_DOWNLOAD_PACKS = (
    {
        "id": "wan21-t2v-13b",
        "name": "Wan 2.1 T2V 1.3B",
        "kind": "video",
        "folder": "wan21-t2v",
        "description": (
            "Low-VRAM text-to-video pack: Wan 2.1 T2V 1.3B (Q8_0), the "
            "UMT5-XXL Q4_K_M text encoder and the Wan 2.1 VAE."
        ),
        "source": "https://huggingface.co/off-grid-ai",
        "license": "Apache-2.0",
        "files": (
            {
                "name": "wan_2.1_vae.safetensors",
                "role": "vae",
                "size": 253815318,
                "sha256": "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b",
                "url": (
                    "https://huggingface.co/off-grid-ai/Video-Companions-GGUF/"
                    "resolve/main/wan_2.1_vae.safetensors"
                ),
            },
            {
                "name": "Wan2.1-T2V-1.3B-Q8_0.gguf",
                "role": "diffusion",
                "size": 1519435360,
                "sha256": "de0eb6b6b75abe801b59d7b2004ecc0ca424d4ed0eeb9eed34f0d8aaf321f888",
                "url": (
                    "https://huggingface.co/off-grid-ai/Wan2.1-T2V-1.3B-GGUF/"
                    "resolve/main/Wan2.1-T2V-1.3B-Q8_0.gguf"
                ),
            },
            {
                "name": "umt5-xxl-encoder-Q4_K_M.gguf",
                "role": "t5xxl",
                "size": 3655145312,
                "sha256": "17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40",
                "url": (
                    "https://huggingface.co/off-grid-ai/Video-Companions-GGUF/"
                    "resolve/main/umt5-xxl-encoder-Q4_K_M.gguf"
                ),
            },
        ),
    },
)
# Exact byte sizes of catalog files, used to spot interrupted downloads that
# still sit at their final filename.
_DOWNLOAD_FILE_SIZES = {
    spec["name"]: int(spec["size"])
    for pack in MODEL_DOWNLOAD_PACKS
    for spec in pack["files"]
    if spec.get("size")
}


def _download_pack(pack_id: Optional[str]) -> Optional[dict]:
    """Look up a downloadable model pack by id."""
    if not pack_id:
        return None
    for pack in MODEL_DOWNLOAD_PACKS:
        if pack["id"] == pack_id:
            return pack
    return None


def _download_url_allowed(url: str) -> bool:
    """Only allow HTTPS downloads from the curated host allowlist."""
    parsed = urlparse(url or "")
    return parsed.scheme == "https" and parsed.hostname in DOWNLOAD_ALLOWED_HOSTS


class _DownloadCancelled(Exception):
    """Raised inside a download worker when the user cancels the job."""


class _RetryableDownloadError(Exception):
    """Transient transfer failure; the worker retries from the .part offset."""


def _hash_existing(path: Path, hasher) -> None:
    """Feed an existing .part file into a hasher so a resume is verifiable."""
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_DOWNLOAD_CHUNK)
            if not chunk:
                break
            hasher.update(chunk)


def _content_range_start(value: Optional[str]) -> Optional[int]:
    """Parse the first byte offset from a Content-Range header."""
    if not value:
        return None
    match = re.match(r"\s*bytes\s+(\d+)-", value, re.I)
    return int(match.group(1)) if match else None


def _guess_video_profile(model_name: str) -> Optional[str]:
    """Pick the profile whose pattern matches a loaded diffusion model name."""
    name = (model_name or "").strip().lower()
    if not name:
        return None
    for profile in VIDEO_PROFILES:
        if re.search(profile["match"], name, re.I):
            return profile["id"]
    return None


class ImageBackendError(RuntimeError):
    """Raised when the image backend cannot be reached or a request fails."""

    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.status_code = status_code


def _resolve_binary(name: str = "sd-server") -> Optional[Path]:
    """Locate the stable-diffusion.cpp server binary."""
    configured = settings.sd_server_bin.strip()
    if configured:
        candidate = Path(configured).expanduser()
        return candidate if candidate.is_file() else None

    found = shutil.which(name)
    if found:
        return Path(found)

    home = Path.home()
    candidates = [
        home / "stable-diffusion.cpp" / "build" / "bin" / name,
        home / "Projects" / "stable-diffusion.cpp" / "build" / "bin" / name,
        home / "stable-diffusion.cpp" / "bin" / name,
        BASE_DIR / "stable-diffusion.cpp" / "build" / "bin" / name,
        BASE_DIR / "bin" / name,
        Path("/opt/stable-diffusion.cpp/build/bin") / name,
    ]
    for candidate in candidates:
        if candidate.is_file() and shutil.which(str(candidate)) is not None:
            return candidate
    return None


def _base_model_dirs() -> list[Path]:
    """Directories searched for weights when no explicit model dir is set."""
    candidates: list[Path] = []
    home_models = Path.home() / "models"
    if home_models.is_dir():
        try:
            # Prefer a per-model subfolder (e.g. ~/models/z-image-turbo).
            candidates.extend(sorted(p for p in home_models.iterdir() if p.is_dir()))
        except OSError:
            pass
        candidates.append(home_models)
    candidates.extend([BASE_DIR / "models", Path.cwd() / "models"])
    return candidates


def _model_dir_candidates() -> list[Path]:
    """Candidate directories searched for image weights, in priority order."""
    configured = settings.sd_model_dir.strip()
    if configured:
        return [Path(configured).expanduser()]
    return _base_model_dirs()


def _video_model_dir_candidates() -> list[Path]:
    """Candidate directories searched for video weights, in priority order."""
    configured = settings.sd_video_model_dir.strip()
    if configured:
        return [Path(configured).expanduser()]
    candidates = _base_model_dirs()
    sd_model_dir = settings.sd_model_dir.strip()
    if sd_model_dir:
        configured_path = Path(sd_model_dir).expanduser()
        if configured_path not in candidates:
            candidates.insert(0, configured_path)
    return candidates


def _scan_weights(directory: Path, kind: str = "image") -> dict[str, list[Path]]:
    """Classify weight files in a directory into component slots."""
    video = kind == "video"
    keys = VIDEO_SLOTS if video else IMAGE_SLOTS
    slots: dict[str, list[Path]] = {key: [] for key in keys}
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return slots

    for entry in entries:
        if not entry.is_file() or entry.suffix.lower() not in WEIGHT_SUFFIXES:
            continue
        expected_size = _DOWNLOAD_FILE_SIZES.get(entry.name)
        if expected_size and _safe_size(entry) != expected_size:
            # Incomplete download (e.g. an interrupted transfer); ignore it.
            continue
        name = entry.name.lower()
        if video:
            if _AUDIO_VAE_HINT.search(name):
                slot = "audio_vae"
            elif _CONNECTORS_HINT.search(name):
                slot = "connectors"
            elif _HIGH_NOISE_HINT.search(name):
                slot = "high_noise"
            elif _VAE_HINT.search(name):
                slot = "vae"
            elif _T5_HINT.search(name):
                slot = "t5xxl"
            elif _VIDEO_LLM_HINT.search(name):
                slot = "llm"
            else:
                slot = "diffusion"
        else:
            if _VAE_HINT.search(name):
                slot = "vae"
            elif _LLM_HINT.search(name):
                slot = "llm"
            else:
                slot = "diffusion"
        slots[slot].append(entry)

    for key in slots:
        slots[key].sort(key=_safe_size, reverse=True)
    return slots


def _safe_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _looks_like_video(dir_name: str, slots: dict[str, list[Path]]) -> bool:
    """Heuristic: is this directory a video model rather than an image model?"""
    if _VIDEO_HINT.search(dir_name or ""):
        return True
    return any(
        _VIDEO_HINT.search(path.name)
        for path in slots.get("diffusion", []) + slots.get("high_noise", [])
    )


def _same_file(first: Optional[Path], second: Optional[Path]) -> bool:
    """Compare two paths even when one is relative or uses symlinks."""
    if first is None or second is None:
        return False
    try:
        return first.resolve() == second.resolve()
    except OSError:
        return first == second


def _image_model_options() -> list[dict]:
    """Discover every selectable image model in the configured model folders.

    Each diffusion file becomes one option, paired with the text encoder
    (--llm) and VAE (--vae) found in the same folder. Explicit
    SD_DIFFUSION_MODEL / SD_LLM / SD_VAE values fill any slot the folder does
    not provide. The order matches the auto-discovery priority.
    """
    configured_dir = settings.sd_model_dir.strip()
    explicit = {
        "diffusion": settings.sd_diffusion_model.strip(),
        "llm": settings.sd_llm.strip(),
        "vae": settings.sd_vae.strip(),
    }
    explicit_paths: dict[str, Optional[Path]] = {}
    for slot, value in explicit.items():
        path = Path(value).expanduser() if value else None
        explicit_paths[slot] = path if path is not None and path.is_file() else None

    options: list[dict] = []
    seen_ids: set[str] = set()
    listed: list[Path] = []

    def add_option(
        directory: Path,
        diffusion: Path,
        llm: Optional[Path],
        vae: Optional[Path],
    ) -> None:
        model_id = f"{directory.name}/{diffusion.name}"
        candidate_id = model_id
        suffix = 2
        while candidate_id in seen_ids:
            candidate_id = f"{model_id}-{suffix}"
            suffix += 1
        seen_ids.add(candidate_id)
        files = {
            "diffusion": diffusion,
            "llm": llm or explicit_paths.get("llm"),
            "vae": vae or explicit_paths.get("vae"),
        }
        missing = [
            SLOT_LABELS[slot] for slot in IMAGE_SLOTS if files.get(slot) is None
        ]
        options.append(
            {
                "id": candidate_id,
                "name": diffusion.stem,
                "folder": directory.name,
                "dir": str(directory),
                "files": {
                    slot: str(path) if path else None for slot, path in files.items()
                },
                "size_bytes": sum(_safe_size(path) for path in files.values() if path),
                "complete": not missing,
                "missing": missing,
            }
        )
        listed.extend(path for path in files.values() if path)

    for candidate in _model_dir_candidates():
        if not candidate.is_dir():
            continue
        slots = _scan_weights(candidate, "image")
        if not configured_dir and _looks_like_video(candidate.name, slots):
            continue
        llm = (slots.get("llm") or [None])[0]
        vae = (slots.get("vae") or [None])[0]
        for diffusion in slots.get("diffusion") or []:
            add_option(candidate, diffusion, llm, vae)

    explicit_diffusion = explicit_paths.get("diffusion")
    if explicit_diffusion is not None and not any(
        _same_file(explicit_diffusion, path) for path in listed
    ):
        # The configured diffusion model lives outside the scanned folders.
        add_option(
            explicit_diffusion.parent,
            explicit_diffusion,
            explicit_paths.get("llm"),
            explicit_paths.get("vae"),
        )
    return options


def _default_image_option(options: Optional[list[dict]] = None) -> Optional[dict]:
    """The model used when an image request does not choose one."""
    options = _image_model_options() if options is None else options
    for option in options:
        if option["complete"]:
            return option
    return options[0] if options else None


def _find_image_option(model_id: Optional[str]) -> Optional[dict]:
    """Look up a discovered image model by id."""
    wanted = (model_id or "").strip()
    if not wanted:
        return None
    for option in _image_model_options():
        if option["id"] == wanted:
            return option
    return None


def _image_option_for_summary(
    summary: dict, options: Optional[list[dict]] = None
) -> Optional[dict]:
    """Match a capabilities summary's loaded model to a discovered option."""
    if not isinstance(summary, dict) or not summary:
        return None
    options = _image_model_options() if options is None else options
    raw_path = summary.get("path")
    summary_path = Path(raw_path) if raw_path else None
    names = {
        str(summary.get(key) or "").lower() for key in ("stem", "name")
    } - {""}
    for option in options:
        diffusion_value = option["files"].get("diffusion")
        if not diffusion_value:
            continue
        diffusion = Path(diffusion_value)
        if _same_file(diffusion, summary_path):
            return option
        if diffusion.name.lower() in names or diffusion.stem.lower() in names:
            return option
    return None


def _resolve_models(kind: str = "image", selection: Optional[dict] = None) -> dict:
    """Resolve component files for image or video (explicit overrides win).

    ``selection`` is an option from :func:`_image_model_options`; when given,
    its files are used instead of auto-discovering the default folder.
    """
    is_video = kind == "video"
    if is_video:
        explicit = {
            "diffusion": settings.sd_video_diffusion_model.strip(),
            "t5xxl": settings.sd_video_t5xxl.strip(),
            "llm": settings.sd_video_llm.strip(),
            "vae": settings.sd_video_vae.strip(),
            "high_noise": settings.sd_video_high_noise_model.strip(),
            "connectors": settings.sd_video_embeddings_connectors.strip(),
            "audio_vae": settings.sd_video_audio_vae.strip(),
        }
        slot_keys = VIDEO_SLOTS
    else:
        explicit = {
            "diffusion": settings.sd_diffusion_model.strip(),
            "llm": settings.sd_llm.strip(),
            "vae": settings.sd_vae.strip(),
        }
        slot_keys = IMAGE_SLOTS

    if not is_video and selection is not None:
        chosen: dict[str, Optional[Path]] = {}
        for slot in slot_keys:
            value = selection["files"].get(slot)
            path = Path(value).expanduser() if value else None
            if path is None and explicit.get(slot):
                explicit_path = Path(explicit[slot]).expanduser()
                path = explicit_path if explicit_path.is_file() else None
            chosen[slot] = path
        chosen_missing = [
            SLOT_LABELS[slot] for slot in slot_keys if chosen.get(slot) is None
        ]
        return {
            "model_dir": Path(selection["dir"]),
            "resolved": chosen,
            "missing": chosen_missing,
            "available_weights": sorted(
                {str(path) for path in chosen.values() if path}, key=str.lower
            ),
            "model_name": (
                chosen["diffusion"].stem if chosen.get("diffusion") else ""
            ),
            "model_id": selection["id"],
        }

    configured_dir = (
        settings.sd_video_model_dir.strip()
        if is_video
        else settings.sd_model_dir.strip()
    )
    candidates = (
        _video_model_dir_candidates() if is_video else _model_dir_candidates()
    )

    selected_dir: Optional[Path] = None
    scanned: dict[str, list[Path]] = {key: [] for key in slot_keys}
    best_partial: tuple[int, Optional[Path], dict[str, list[Path]]] = (0, None, scanned)

    for candidate in candidates:
        if not candidate.is_dir():
            continue
        # Classify with the target kind so a video folder is not mistaken for an
        # image model during auto-discovery (and vice versa).
        slots = _scan_weights(candidate, kind)
        if not configured_dir:
            if is_video != _looks_like_video(candidate.name, slots):
                continue
        score = sum(1 for key in ("diffusion", "vae") if slots.get(key))
        if is_video:
            if slots.get("t5xxl") or slots.get("llm"):
                score += 1
        elif slots.get("llm"):
            score += 1
        if score == 3:
            selected_dir, scanned = candidate, slots
            break
        if score > best_partial[0]:
            best_partial = (score, candidate, slots)
    else:
        if best_partial[1] is not None:
            _, selected_dir, scanned = best_partial

    resolved: dict[str, Optional[Path]] = {}
    missing: list[str] = []
    for slot in slot_keys:
        if explicit.get(slot):
            path = Path(explicit[slot]).expanduser()
            resolved[slot] = path if path.is_file() else None
        else:
            files = scanned.get(slot) or []
            resolved[slot] = files[0] if files else None
        if not is_video and resolved[slot] is None:
            missing.append(SLOT_LABELS[slot])

    if is_video:
        for slot in ("diffusion", "vae"):
            if resolved.get(slot) is None:
                missing.append(SLOT_LABELS[slot])
        if resolved.get("t5xxl") is None and resolved.get("llm") is None:
            missing.append("text encoder (--t5xxl or --llm)")
        # An explicitly configured optional component that does not exist is
        # reported instead of silently ignored.
        for slot in ("t5xxl", "llm", "high_noise", "connectors", "audio_vae"):
            if explicit.get(slot) and resolved.get(slot) is None:
                missing.append(SLOT_LABELS[slot])

    available = sorted(
        {str(p) for files in scanned.values() for p in files}, key=str.lower
    )
    diffusion_name = resolved["diffusion"].stem if resolved.get("diffusion") else ""

    model_id = None
    if not is_video and resolved.get("diffusion") is not None:
        for option in _image_model_options():
            option_diffusion = option["files"].get("diffusion")
            if option_diffusion and _same_file(
                Path(option_diffusion), resolved["diffusion"]
            ):
                model_id = option["id"]
                break

    return {
        "model_dir": selected_dir,
        "resolved": resolved,
        "missing": missing,
        "available_weights": available,
        "model_name": diffusion_name,
        "model_id": model_id,
    }


def _decode_image_payload(item: str) -> bytes:
    """Decode an A1111-style base64 image (optionally with a data URI prefix)."""
    if not isinstance(item, str):
        return b""
    payload = item.strip()
    if "," in payload and payload.lower().startswith("data:"):
        payload = payload.split(",", 1)[1]
    try:
        return base64.b64decode(payload, validate=False)
    except (ValueError, TypeError):
        return b""


def _error_from_response(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return (response.text or response.reason_phrase or "unknown error").strip()[:1000]
    if isinstance(body, dict):
        parts = [body.get("message"), body.get("error"), body.get("detail")]
        text = "; ".join(str(p) for p in parts if p)
        return text[:1000] or f"HTTP {response.status_code}"
    return str(body)[:1000]


# How the signals a dying sd-server can raise usually happen. SIGABRT is how
# stable-diffusion.cpp reports a thrown backend error (e.g. a Vulkan allocation
# failure); SIGKILL usually comes from the kernel OOM killer.
_EXIT_SIGNAL_HINTS = {
    6: "aborted after a fatal backend error, typically a GPU/host out of memory",
    7: "bus error",
    9: "killed, usually by the OOM killer or an external kill -9",
    11: "segmentation fault, a crash inside the backend or a GPU driver",
    15: "terminated",
}
_CRASH_LOG_HINTS = (
    (
        re.compile(
            r"out of memory|outofdevicememory|failed to allocate|allocat", re.I
        ),
        "the GPU or host ran out of memory - a smaller resolution or fewer "
        "frames needs less memory",
    ),
    (
        re.compile(r"device lost|device_lost|gpu reset|ring gfx|hung", re.I),
        "the GPU context was lost (driver reset) - a smaller resolution or "
        "fewer frames is more likely to finish",
    ),
)
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _describe_exit_status(returncode: Optional[int]) -> str:
    """Human-readable description of a dying subprocess' return code."""
    if returncode is None:
        return ""
    if returncode >= 0:
        return f"exit code {returncode}"
    number = -returncode
    try:
        name = signal.Signals(number).name
    except ValueError:
        name = f"signal {number}"
    hint = _EXIT_SIGNAL_HINTS.get(number)
    return f"{name} ({hint})" if hint else name


def _clean_log_line(line: str) -> str:
    """Last redraw of a server log line, with ANSI escapes removed."""
    last = line.replace("\r", "\n").splitlines()[-1] if line else ""
    return _ANSI_ESCAPE.sub("", last).strip()


def _crash_hint(log_tail: str) -> str:
    """Explain a crash from what the server printed before it died."""
    for pattern, hint in _CRASH_LOG_HINTS:
        if pattern.search(log_tail):
            return hint
    return ""


def _capabilities_summary(caps: dict) -> dict:
    """Trim the sd-server capabilities payload down to useful status fields."""
    if not isinstance(caps, dict):
        return {}
    model = caps.get("model") if isinstance(caps.get("model"), dict) else {}

    def _as_dict(value) -> dict:
        return value if isinstance(value, dict) else {}

    def _as_list(value) -> list:
        return value if isinstance(value, list) else []

    modes = caps.get("supported_modes")
    defaults = caps.get("defaults")
    modes = modes if isinstance(modes, list) else []
    current_mode = caps.get("current_mode") or ""
    output_formats = caps.get("output_formats")
    defaults_by_mode = _as_dict(caps.get("defaults_by_mode"))
    output_formats_by_mode = _as_dict(caps.get("output_formats_by_mode"))
    features_by_mode = _as_dict(caps.get("features_by_mode"))
    if not current_mode and len(modes) == 1:
        current_mode = modes[0]

    return {
        "name": model.get("name") or model.get("stem") or "",
        "stem": model.get("stem") or "",
        "path": model.get("path") or "",
        "current_mode": current_mode,
        "supported_modes": modes,
        "defaults": defaults if isinstance(defaults, dict) else {},
        "output_formats": _as_list(output_formats),
        "defaults_by_mode": defaults_by_mode,
        "output_formats_by_mode": output_formats_by_mode,
        "features_by_mode": features_by_mode,
        "samplers": _as_list(caps.get("samplers")),
        "schedulers": _as_list(caps.get("schedulers")),
        "preview_modes": _as_list(caps.get("preview_modes")),
        "limits": _as_dict(caps.get("limits")),
    }


class ImageService:
    """Lifecycle manager and client for the stable-diffusion.cpp server."""

    def __init__(self) -> None:
        self._process: Optional[asyncio.subprocess.Process] = None
        self._start_lock = asyncio.Lock()
        # The backend serves one model at a time, so image generations are
        # serialized: a model switch must not restart sd-server mid-request.
        self._image_lock = asyncio.Lock()
        # Which weights the managed server was started with ("image"/"video")
        # and, for image weights, the selected model id.
        self._active_mode: Optional[str] = None
        self._active_model_id: Optional[str] = None
        # Bumped whenever the managed sd-server process is started or stopped,
        # so jobs can tell that the server process they ran on is gone.
        self._server_epoch: int = 0
        # Why the managed sd-server last died on its own: its return code and
        # the tail of its log, captured before a restart rotates the log away.
        self._last_exit: Optional[dict] = None
        # Dashboard-side view of every video job submitted in this process.
        self._video_jobs: dict[str, dict] = {}
        # Model-weight downloads started from the Videos page (in-memory).
        self._downloads: dict[str, dict] = {}
        self._download_task: Optional[asyncio.Task] = None

    # ── Configuration helpers ────────────────────────────────────────────

    @property
    def base_url(self) -> str:
        return settings.sd_server_url.rstrip("/")

    def output_dir(self) -> Path:
        configured = settings.sd_output_dir.strip()
        if configured:
            return Path(configured).expanduser()
        return DATA_DIR / "generated"

    def video_output_dir(self) -> Path:
        configured = settings.sd_video_output_dir.strip()
        if configured:
            return Path(configured).expanduser()
        return DATA_DIR / "generated" / "videos"

    def download_root(self, kind: str = "video") -> Path:
        """Base folder for dashboard-downloaded weights (pack folder aside)."""
        configured = settings.sd_download_dir.strip()
        if configured:
            return Path(configured).expanduser()
        model_dir = (
            settings.sd_video_model_dir if kind == "video" else settings.sd_model_dir
        ).strip()
        if model_dir:
            return Path(model_dir).expanduser()
        return Path.home() / "models"

    def _pack_target_dir(self, pack: dict) -> Path:
        """Folder a pack's files are written to.

        A configured SD_DOWNLOAD_DIR is a root that gets the pack's folder
        appended, while an explicit model dir is scanned as one flat model
        folder (no subfolders), so the pack files go directly into it.
        """
        root = self.download_root(pack.get("kind") or "video")
        if settings.sd_download_dir.strip():
            return root / pack["folder"]
        explicit_model_dir = (
            settings.sd_video_model_dir
            if (pack.get("kind") or "video") == "video"
            else settings.sd_model_dir
        ).strip()
        if explicit_model_dir:
            return root
        return root / pack["folder"]

    def is_managed(self) -> bool:
        return self._process is not None and self._process.returncode is None

    def is_mlx_only_model(self, name: str) -> bool:
        """True for Ollama image models that only ship as Apple MLX."""
        target = (name or "").strip().lower().split(":")[0]
        for entry in settings.sd_mlx_only_models:
            pattern = (entry or "").strip().lower().split(":")[0]
            if not pattern:
                continue
            if pattern.endswith("*") and target.startswith(pattern[:-1]):
                return True
            if target == pattern:
                return True
        return False

    def mlx_model_message(self, name: str) -> str:
        return (
            f"'{name}' is an image-generation model published as Apple MLX only, "
            "so Ollama cannot run it on this host. Use a GGUF build with "
            "stable-diffusion.cpp (Vulkan or CPU) through the Images page instead: /images"
        )

    # ── Backend probing / process management ─────────────────────────────

    async def _probe_server(self) -> dict:
        """Check whether an sd-server is listening and fetch its capabilities."""
        base = self.base_url
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                caps_response = await client.get(f"{base}/sdcpp/v1/capabilities")
                if caps_response.status_code == 200:
                    try:
                        caps = caps_response.json()
                    except ValueError:
                        caps = {}
                    return {
                        "reachable": True,
                        "http_status": 200,
                        "summary": _capabilities_summary(caps),
                    }
                # Older builds may not expose /sdcpp/v1; any HTTP reply still
                # confirms that something is listening on the port.
                fallback = await client.get(f"{base}/sdapi/v1/sd-models")
                return {
                    "reachable": True,
                    "http_status": fallback.status_code,
                    "summary": {},
                }
        except (httpx.HTTPError, OSError):
            return {"reachable": False, "http_status": None, "summary": {}}

    def _log_tail(self, lines: int = 12) -> str:
        try:
            if not LOG_PATH.is_file():
                return ""
            content = LOG_PATH.read_text(errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(content[-lines:]).strip()

    def _observe_managed_exit(self) -> Optional[dict]:
        """Snapshot why the managed server died, while its log is intact.

        sd-server keeps its job queue in memory, so a dead process is the only
        trace a queued video job has nowhere left to run. The return code and
        log tail are captured the first time the death is noticed: starting a
        new server both rotates the log and drops the process handle.
        """
        process = self._process
        if process is None or process.returncode is None:
            return self._last_exit
        if (
            self._last_exit is None
            or self._last_exit.get("epoch") != self._server_epoch
        ):
            self._last_exit = {
                "epoch": self._server_epoch,
                "returncode": process.returncode,
                "log_tail": self._log_tail(8),
                "log_path": str(LOG_PATH),
            }
        return self._last_exit

    def _rotate_server_log(self) -> None:
        """Keep the previous run's log so a crash tail survives the restart."""
        if not LOG_PATH.is_file():
            return
        try:
            LOG_PATH.replace(PREV_LOG_PATH)
        except OSError:
            return
        if self._last_exit is not None:
            self._last_exit["log_path"] = str(PREV_LOG_PATH)
        # Jobs that already reported a crash pointed at the live log; it has
        # just been rotated, so keep their message pointing at the real file.
        for job in self._video_jobs.values():
            error = job.get("error")
            message = error.get("message") if isinstance(error, dict) else None
            if isinstance(message, str) and f"{LOG_PATH}." in message:
                error["message"] = message.replace(
                    f"{LOG_PATH}.", f"{PREV_LOG_PATH}."
                )

    def _server_command(
        self, binary: Path, models: dict, host: str, port: int, kind: str = "image"
    ) -> list[str]:
        files = models["resolved"]
        flags = _VIDEO_SLOT_FLAGS if kind == "video" else _IMAGE_SLOT_FLAGS
        command = [
            str(binary),
            "--listen-ip",
            host,
            "--listen-port",
            str(port),
        ]
        for slot, flag in flags.items():
            path = files.get(slot)
            if path:
                command.extend([flag, str(path)])
        extra_args = list(settings.sd_extra_args)
        if kind == "video" and settings.sd_video_extra_args:
            extra_args = list(settings.sd_video_extra_args)
        command.extend(extra_args)
        return command

    @staticmethod
    def _summary_supports(summary: dict, kind: str) -> bool:
        """True when a capabilities summary advertises the requested mode."""
        modes = (summary or {}).get("supported_modes") or []
        if not modes:
            # Legacy server without /sdcpp/v1: only image generation is known.
            return kind == "image"
        return ("vid_gen" if kind == "video" else "img_gen") in modes

    def _server_usable(self, probe: dict, kind: str) -> bool:
        summary = probe.get("summary") or {}
        if not summary:
            return kind == "image"
        return self._summary_supports(summary, kind)

    def _current_kind(self, summary: Optional[dict] = None) -> Optional[str]:
        """Best guess at which generation mode the running server serves."""
        summary = summary or {}
        modes = summary.get("supported_modes") or []
        if summary:
            if "vid_gen" in modes and "img_gen" not in modes:
                return "video"
            if "img_gen" in modes and "vid_gen" not in modes:
                return "image"
        return self._active_mode

    async def _wait_until_ready(
        self, process: asyncio.subprocess.Process, timeout: float = 180.0
    ) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.returncode is not None:
                tail = self._log_tail()
                detail = f"\n{tail}" if tail else ""
                raise ImageBackendError(
                    "stable-diffusion.cpp server exited during startup."
                    f"{detail}",
                    status_code=502,
                )
            if (await self._probe_server())["reachable"]:
                return
            await asyncio.sleep(0.5)
        await self._terminate(process)
        tail = self._log_tail()
        detail = f"\n{tail}" if tail else ""
        raise ImageBackendError(
            f"stable-diffusion.cpp server did not become ready within "
            f"{int(timeout)}s.{detail}",
            status_code=504,
        )

    async def _terminate(self, process: asyncio.subprocess.Process) -> None:
        if process.returncode is not None:
            return
        try:
            process.terminate()
            await asyncio.wait_for(process.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            try:
                process.kill()
                await process.wait()
            except (ProcessLookupError, OSError):
                pass
        except (ProcessLookupError, OSError):
            pass

    async def stop_server(self) -> bool:
        """Stop the server this process started (external servers are untouched)."""
        process = self._process
        self._process = None
        self._active_mode = None
        self._active_model_id = None
        if process is not None:
            self._server_epoch += 1
        if process is None or process.returncode is not None:
            return False
        await self._terminate(process)
        return True

    async def shutdown(self) -> None:
        """FastAPI shutdown hook: release the managed sd-server process."""
        try:
            await self._stop_download_task()
        except Exception:  # noqa: BLE001 - shutdown must never raise
            pass
        try:
            await self.stop_server()
        except Exception:  # noqa: BLE001 - shutdown must never raise
            pass

    async def _reset_after_failure(self) -> None:
        """Stop a managed server so the next attempt starts with fresh GPU state."""
        if not self.is_managed():
            return
        try:
            await self.stop_server()
        except Exception:  # noqa: BLE001 - recovery must not mask the real error
            pass

    @staticmethod
    def _summary_matches_model(summary: dict, selection: dict) -> bool:
        """True when a capabilities summary reports the selected diffusion file."""
        if not isinstance(summary, dict) or not summary:
            return False
        wanted_value = selection["files"].get("diffusion")
        if not wanted_value:
            return False
        wanted = Path(wanted_value)
        raw_path = summary.get("path")
        if raw_path and _same_file(wanted, Path(raw_path)):
            return True
        names = {
            str(summary.get(key) or "").lower() for key in ("stem", "name")
        } - {""}
        return wanted.name.lower() in names or wanted.stem.lower() in names

    def _check_reachable_server(
        self, probe: dict, kind: str, selection: Optional[dict]
    ) -> str:
        """Decide whether a reachable sd-server can serve the request.

        Returns "reuse" when it can, "restart" when a managed server must be
        replaced (other mode or other image weights), and raises
        ImageBackendError for an external server that cannot serve it.
        """
        summary = probe.get("summary") or {}
        usable = self._server_usable(probe, kind)
        if usable and (
            selection is None or self._summary_matches_model(summary, selection)
        ):
            self._active_mode = kind
            if selection is not None:
                self._active_model_id = selection["id"]
            elif kind == "image":
                option = _image_option_for_summary(summary)
                self._active_model_id = option["id"] if option else None
            else:
                self._active_model_id = None
            return "reuse"

        if self.is_managed():
            return "restart"

        loaded = summary.get("stem") or summary.get("name") or "unknown"
        if usable and selection is not None:
            raise ImageBackendError(
                f"The external sd-server at {self.base_url} is running '{loaded}', "
                f"not the selected image model '{selection['name']}'. Restart it "
                "with that model's weights, or let the dashboard manage sd-server "
                "(SD_AUTOSTART=true) so it can switch models for you.",
                status_code=503,
            )
        mode_label = "image (img_gen)" if kind == "image" else "video (vid_gen)"
        if not summary:
            detail = (
                "It does not expose the /sdcpp/v1 API this feature needs; update "
                "stable-diffusion.cpp / sd-server."
            )
        else:
            detail = (
                f"It is running '{loaded}', which does not support "
                f"{mode_label} generation."
            )
        raise ImageBackendError(
            f"The sd-server at {self.base_url} cannot handle this request. "
            f"{detail} Stop the external server and let the dashboard "
            "manage it (SD_AUTOSTART=true), or point SD_SERVER_URL at a "
            "server loaded with the right model.",
            status_code=503,
        )

    @staticmethod
    def _video_job_conflict() -> ImageBackendError:
        return ImageBackendError(
            "A video generation job is still running on the managed "
            "sd-server. Wait for it to finish or cancel it before "
            "generating images.",
            status_code=409,
        )

    async def ensure_server(
        self, kind: str = "image", model_id: Optional[str] = None
    ) -> str:
        """Return a reachable sd-server URL serving ``kind`` and the chosen model.

        ``model_id`` selects one of the image models from
        :func:`_image_model_options`; when omitted the default folder is used.
        A managed server started for the other kind of model - or with another
        image model than the selection - is restarted with the matching
        weights. An external server is reused only when its capabilities
        advertise the requested generation mode and, when selected, model.
        """
        # Record a dead server's exit status before anything can stop or
        # replace the process handle.
        self._observe_managed_exit()

        selection: Optional[dict] = None
        if kind == "image":
            wanted = (model_id or "").strip()
            if wanted:
                selection = _find_image_option(wanted)
                if selection is None:
                    raise ImageBackendError(
                        f"Unknown image model '{wanted}'. Use one of the models "
                        "listed by GET /api/image/models, or omit the model to "
                        "use the default.",
                        status_code=400,
                    )
                if selection["missing"]:
                    raise ImageBackendError(
                        f"Image model '{selection['name']}' is incomplete - "
                        "missing: "
                        + ", ".join(selection["missing"])
                        + ". Add the missing files to its folder or choose "
                        "another model.",
                        status_code=503,
                    )

        probe = await self._probe_server()
        if probe["reachable"] and self._check_reachable_server(
            probe, kind, selection
        ) == "reuse":
            return self.base_url

        async with self._start_lock:
            probe = await self._probe_server()
            if probe["reachable"]:
                if self._check_reachable_server(probe, kind, selection) == "reuse":
                    return self.base_url
                # _check_reachable_server only returns a non-"reuse" verdict for
                # a managed server; an external one raises with an explanation.
                if self._active_mode == "video" and self._has_active_video_jobs():
                    raise self._video_job_conflict()
                await self.stop_server()

            if self._process is not None and self._process.returncode is None:
                same_model = (
                    selection is None or self._active_model_id == selection["id"]
                )
                if self._active_mode in (None, kind) and same_model:
                    await self._wait_until_ready(self._process)
                    self._active_mode = kind
                    if selection is not None:
                        self._active_model_id = selection["id"]
                    return self.base_url
                if self._active_mode == "video" and self._has_active_video_jobs():
                    raise self._video_job_conflict()
                await self.stop_server()

            if not settings.sd_autostart:
                raise ImageBackendError(
                    f"No stable-diffusion.cpp server is listening at {self.base_url} "
                    "and SD_AUTOSTART is disabled. Start sd-server manually or set "
                    "SD_AUTOSTART=true.",
                    status_code=503,
                )

            binary = _resolve_binary()
            if binary is None:
                configured = settings.sd_server_bin.strip()
                detail = (
                    f"Configured SD_SERVER_BIN '{configured}' does not exist."
                    if configured
                    else "sd-server was not found on PATH, in ~/stable-diffusion.cpp/"
                    "build/bin or in ~/Projects/stable-diffusion.cpp/build/bin."
                )
                raise ImageBackendError(
                    f"stable-diffusion.cpp server is not available. {detail} "
                    "Build it with -DSD_VULKAN=ON (or -DSD_CPU=ON) or set SD_SERVER_BIN.",
                    status_code=503,
                )

            models = _resolve_models(kind, selection)
            if models["missing"]:
                if kind == "video":
                    raise ImageBackendError(
                        "Video model weights are incomplete - missing: "
                        + ", ".join(models["missing"])
                        + ". Put a video diffusion model, its text encoder (Wan uses "
                        "UMT5/T5 via SD_VIDEO_T5XXL, LTX uses --llm via SD_VIDEO_LLM) "
                        "and VAE in SD_VIDEO_MODEL_DIR (or set SD_VIDEO_DIFFUSION_MODEL / "
                        "SD_VIDEO_VAE). LTX also needs SD_VIDEO_EMBEDDINGS_CONNECTORS; "
                        "Wan 2.2 two-stage models need SD_VIDEO_HIGH_NOISE_MODEL.",
                        status_code=503,
                    )
                raise ImageBackendError(
                    "Image model weights are incomplete - missing: "
                    + ", ".join(models["missing"])
                    + ". Put a diffusion GGUF, an --llm text-encoder GGUF and a "
                    "VAE in SD_MODEL_DIR (or set SD_DIFFUSION_MODEL / SD_LLM / SD_VAE).",
                    status_code=503,
                )

            parsed = urlparse(self.base_url)
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or 1234

            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            self._rotate_server_log()
            with open(LOG_PATH, "wb") as log_file:
                try:
                    process = await asyncio.create_subprocess_exec(
                        *self._server_command(binary, models, host, port, kind),
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=log_file,
                        stderr=asyncio.subprocess.STDOUT,
                        cwd=str(BASE_DIR),
                    )
                except OSError as exc:
                    raise ImageBackendError(
                        f"Could not start stable-diffusion.cpp server: {exc}",
                        status_code=502,
                    ) from exc

            self._process = process
            self._server_epoch += 1
            await self._wait_until_ready(process)
            self._active_mode = kind
            if kind == "image":
                self._active_model_id = (
                    selection["id"] if selection is not None else models.get("model_id")
                )
            else:
                self._active_model_id = None
            return self.base_url

    # ── Status ───────────────────────────────────────────────────────────

    async def status(self) -> dict:
        """Report backend availability, discovered files and setup hints."""
        binary = _resolve_binary()
        models = _resolve_models()
        probe = await self._probe_server()
        reachable = bool(probe["reachable"])
        missing = models["missing"]
        configured_bin = settings.sd_server_bin.strip()

        hints: list[str] = []
        if not reachable:
            if binary is None:
                if configured_bin:
                    hints.append(
                        f"SD_SERVER_BIN points to '{configured_bin}', but that file "
                        "does not exist."
                    )
                else:
                    hints.append(
                        "stable-diffusion.cpp sd-server was not found. Build it with "
                        "-DSD_VULKAN=ON (or -DSD_CPU=ON) and set SD_SERVER_BIN, or put "
                        "it on PATH."
                    )
            if missing:
                hints.append(
                    "Missing model components: "
                    + ", ".join(missing)
                    + ". Place the diffusion GGUF, text-encoder GGUF and VAE in "
                    "SD_MODEL_DIR, or set SD_DIFFUSION_MODEL / SD_LLM / SD_VAE."
                )
            if not settings.sd_autostart:
                hints.append(
                    "SD_AUTOSTART is disabled, so start sd-server yourself at "
                    f"{self.base_url} or set SD_AUTOSTART=true."
                )
            if not hints:
                hints.append(
                    "sd-server is not running yet; it will be started automatically "
                    "on the first generation."
                )

        available = reachable or (
            settings.sd_autostart and binary is not None and not missing
        )

        capabilities = probe.get("summary") or {}
        model_name = (
            capabilities.get("stem")
            or capabilities.get("name")
            or models["model_name"]
            or ""
        )

        options = _image_model_options()
        default_option = _default_image_option(options)
        loaded_option = (
            _image_option_for_summary(capabilities, options) if reachable else None
        )
        active_model_id = (
            loaded_option["id"]
            if loaded_option is not None
            else (self._active_model_id if reachable else None)
        )

        return {
            "available": available,
            "reachable": reachable,
            "managed": self.is_managed(),
            "server_url": self.base_url,
            "binary": str(binary) if binary else None,
            "binary_configured": configured_bin or None,
            "model_dir": str(models["model_dir"]) if models["model_dir"] else None,
            "files": {
                slot: str(path) if path else None
                for slot, path in models["resolved"].items()
            },
            "missing": missing,
            "available_weights": models["available_weights"],
            "model_name": model_name,
            "model_id": models.get("model_id"),
            "models": options,
            "default_model": default_option["id"] if default_option else None,
            "active_model": active_model_id,
            "capabilities": capabilities or None,
            "autostart": settings.sd_autostart,
            "timeout": settings.sd_timeout,
            "extra_args": list(settings.sd_extra_args),
            "mlx_only_models": list(settings.sd_mlx_only_models),
            "output_dir": str(self.output_dir()),
            "hints": hints,
        }

    async def image_models(self) -> dict:
        """Expose the discoverable image models and what the server runs."""
        probe = await self._probe_server()
        reachable = bool(probe["reachable"])
        summary = probe.get("summary") or {}
        options = _image_model_options()
        default_option = _default_image_option(options)
        loaded_option = (
            _image_option_for_summary(summary, options) if reachable else None
        )
        active_id = (
            (loaded_option["id"] if loaded_option else self._active_model_id)
            if reachable
            else None
        )
        return {
            "models": options,
            "default": default_option["id"] if default_option else None,
            "active": active_id,
            "loaded_model": (
                (summary.get("stem") or summary.get("name") or "")
                if reachable
                else ""
            ),
            "supported_modes": (summary.get("supported_modes") or []) if reachable else [],
            "reachable": reachable,
            "managed": self.is_managed(),
        }

    # ── Generation ───────────────────────────────────────────────────────

    async def generate(self, request: dict) -> dict:
        """Run txt2img or img2img through sd-server and save the PNGs locally."""
        # The backend serves one model at a time, so serialize generations: a
        # model switch must not restart sd-server under another request.
        async with self._image_lock:
            return await self._generate(request)

    async def _generate(self, request: dict) -> dict:
        base_url = await self.ensure_server("image", request.get("model"))
        used_option = (
            _find_image_option(self._active_model_id)
            if self._active_model_id
            else None
        )
        model_name = used_option["name"] if used_option else ""
        model_id = used_option["id"] if used_option else self._active_model_id
        init_image = str(request.get("init_image") or "").strip()
        editing = bool(init_image)
        strength: Optional[float] = None
        if editing:
            raw_strength = request.get("denoising_strength")
            if raw_strength is None:
                strength = DEFAULT_EDIT_STRENGTH
            else:
                strength = max(0.0, min(1.0, float(raw_strength)))
        endpoint = "img2img" if editing else "txt2img"
        payload = {
            "prompt": request["prompt"],
            "negative_prompt": request.get("negative_prompt") or "",
            "width": request["width"],
            "height": request["height"],
            "steps": request["steps"],
            "cfg_scale": request["cfg_scale"],
            "batch_size": request.get("batch", 1),
        }
        if request.get("seed") is not None:
            payload["seed"] = request["seed"]
        if request.get("sampler"):
            payload["sampler_name"] = request["sampler"]
        if editing:
            payload["init_images"] = [init_image]
            payload["denoising_strength"] = strength

        started = time.monotonic()
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(settings.sd_timeout, connect=10.0)
            ) as client:
                response = await client.post(
                    f"{base_url}/sdapi/v1/{endpoint}", json=payload
                )
        except httpx.TimeoutException as exc:
            await self._reset_after_failure()
            raise ImageBackendError(
                f"Image generation timed out after {int(settings.sd_timeout)}s. "
                "Increase SD_TIMEOUT or use a smaller size / fewer steps.",
                status_code=504,
            ) from exc
        except (httpx.HTTPError, OSError) as exc:
            await self._reset_after_failure()
            raise ImageBackendError(
                f"Could not reach stable-diffusion.cpp at {base_url}: {exc}",
                status_code=503,
            ) from exc

        elapsed_ms = int((time.monotonic() - started) * 1000)
        if response.status_code >= 400:
            detail = _error_from_response(response)
            if response.status_code >= 500:
                await self._reset_after_failure()
                tail = self._log_tail(6).lower()
                if "device lost" in tail or "out of memory" in tail:
                    detail += (
                        ". The GPU context was lost; the image server will be "
                        "restarted on the next attempt. Try a smaller size such as "
                        "512 × 512."
                    )
            raise ImageBackendError(
                "stable-diffusion.cpp rejected the request "
                f"({response.status_code}): {detail}",
                status_code=502,
            )

        try:
            body = response.json()
        except ValueError as exc:
            await self._reset_after_failure()
            raise ImageBackendError(
                "stable-diffusion.cpp returned an invalid response.",
                status_code=502,
            ) from exc

        encoded_images = body.get("images") if isinstance(body, dict) else None
        if not isinstance(encoded_images, list) or not encoded_images:
            await self._reset_after_failure()
            raise ImageBackendError(
                "stable-diffusion.cpp returned no images.",
                status_code=502,
            )

        info = body.get("info")
        if isinstance(info, str):
            try:
                info = json.loads(info)
            except ValueError:
                info = {}
        if not isinstance(info, dict):
            info = {}
        seeds = info.get("all_seeds") if isinstance(info.get("all_seeds"), list) else []

        output_dir = self.output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        saved: list[dict] = []
        for index, encoded in enumerate(encoded_images):
            raw = _decode_image_payload(encoded)
            if not raw:
                continue
            filename = f"{stamp}-{uuid.uuid4().hex[:8]}.png"
            path = output_dir / filename
            try:
                path.write_bytes(raw)
            except OSError as exc:
                raise ImageBackendError(
                    f"Could not save generated image to {output_dir}: {exc}",
                    status_code=500,
                ) from exc
            seed = seeds[index] if index < len(seeds) else request.get("seed")
            saved.append(
                {
                    "filename": filename,
                    "url": f"/api/image/outputs/{filename}",
                    "size": len(raw),
                    "seed": seed,
                }
            )

        if not saved:
            await self._reset_after_failure()
            raise ImageBackendError(
                "stable-diffusion.cpp returned no decodable images.",
                status_code=502,
            )

        # Never echo the uploaded image back in the response: it is megabytes of
        # base64 and the UI only needs to know that img2img was used.
        response_parameters = {
            key: value for key, value in payload.items() if key != "init_images"
        }
        response_parameters["mode"] = endpoint
        response_parameters["has_init_image"] = editing
        if editing:
            response_parameters["denoising_strength"] = strength
        if model_name:
            response_parameters["model"] = model_name
        return {
            "images": saved,
            "parameters": response_parameters,
            "seed": saved[0].get("seed"),
            "elapsed_ms": elapsed_ms,
            "mode": endpoint,
            "model": model_id,
            "model_name": model_name or None,
        }

    # ── Video (sd-server native vid_gen jobs) ─────────────────────────────

    def _server_stopped_message(self, job: dict) -> str:
        """Explain why the managed server disappeared under a video job."""
        exit_info = self._last_exit
        if not exit_info or exit_info.get("epoch") != job.get("_server_epoch"):
            return (
                "The managed sd-server stopped while this video job was "
                "running (it may have crashed, run out of memory or been "
                "restarted), so the job did not finish. Try again with a "
                "smaller resolution or fewer frames."
            )
        parts = [
            "The managed sd-server stopped while this video job was running, "
            "so the job did not finish."
        ]
        description = _describe_exit_status(exit_info.get("returncode"))
        if description:
            parts.append(f"It exited with {description}.")
        tail = exit_info.get("log_tail") or ""
        hint = _crash_hint(tail)
        if hint:
            parts.append(f"The server log suggests {hint}.")
        last_line = _clean_log_line(tail.splitlines()[-1]) if tail.strip() else ""
        if last_line:
            parts.append(f'Last server output: "{last_line[:200]}".')
        log_path = exit_info.get("log_path")
        if log_path:
            parts.append(f"Crash log: {log_path}.")
        parts.append("Try again with a smaller resolution or fewer frames.")
        return " ".join(parts)

    def _reconcile_video_jobs(self) -> None:
        """Finalize managed jobs whose sd-server process is gone.

        sd-server keeps queued/running jobs in memory, so a job on a managed
        server that crashed or was restarted can never finish. Marking it
        failed here keeps a dead job from blocking new submissions forever.
        """
        if not self._video_jobs:
            return
        # Capture the exit status while the dead server's log is still current.
        self._observe_managed_exit()
        managed_alive = self.is_managed()
        for job in self._video_jobs.values():
            if job.get("status") not in ("queued", "generating"):
                continue
            if not job.get("_managed"):
                continue
            if managed_alive and job.get("_server_epoch") == self._server_epoch:
                continue
            job["status"] = "failed"
            job["result"] = None
            job["error"] = {
                "code": "server_stopped",
                "message": self._server_stopped_message(job),
            }
            job["_finalized"] = True

    def _has_active_video_jobs(self) -> bool:
        self._reconcile_video_jobs()
        return any(
            job.get("status") in ("queued", "generating")
            for job in self._video_jobs.values()
        )

    async def video_models(self) -> dict:
        """Expose the static video profiles plus live server capabilities."""
        probe = await self._probe_server()
        summary = probe.get("summary") or {}
        model_name = (
            summary.get("stem") or summary.get("name") or ""
        ) or _resolve_models("video")["model_name"] or ""
        return {
            "profiles": [
                {key: value for key, value in profile.items() if key != "match"}
                for profile in VIDEO_PROFILES
            ],
            "suggested_profile": _guess_video_profile(model_name),
            "model_name": model_name,
            "supported_modes": summary.get("supported_modes") or [],
            "output_formats": summary.get("output_formats_by_mode", {}).get("vid_gen")
            or summary.get("output_formats")
            or [],
            "features": summary.get("features_by_mode", {}).get("vid_gen") or {},
            "defaults": summary.get("defaults_by_mode", {}).get("vid_gen") or {},
            "samplers": summary.get("samplers") or [],
            "schedulers": summary.get("schedulers") or [],
            "limits": summary.get("limits") or {},
        }

    async def video_status(self) -> dict:
        """Report whether the backend can serve video generation right now."""
        binary = _resolve_binary()
        models = _resolve_models("video")
        probe = await self._probe_server()
        reachable = bool(probe["reachable"])
        summary = probe.get("summary") or {}
        supports_video = (
            self._summary_supports(summary, "video") if summary else False
        )
        server_mode = self._current_kind(summary) if reachable else None
        missing = models["missing"]
        configured_bin = settings.sd_server_bin.strip()

        hints: list[str] = []
        if reachable and not supports_video:
            if self.is_managed():
                hints.append(
                    "The managed sd-server is currently loaded with image weights. "
                    "It will be restarted with the video model on the first "
                    "generation."
                )
            else:
                loaded = summary.get("stem") or summary.get("name") or "unknown"
                hints.append(
                    f"The external sd-server at {self.base_url} is running "
                    f"'{loaded}', which does not advertise vid_gen. Stop it and let "
                    "the dashboard manage the server, or point SD_SERVER_URL at a "
                    "video-capable server."
                )
        if not reachable:
            if binary is None:
                if configured_bin:
                    hints.append(
                        f"SD_SERVER_BIN points to '{configured_bin}', but that file "
                        "does not exist."
                    )
                else:
                    hints.append(
                        "stable-diffusion.cpp sd-server was not found. Build it with "
                        "-DSD_VULKAN=ON (or -DSD_CPU=ON) and set SD_SERVER_BIN, or put "
                        "it on PATH."
                    )
            if missing:
                hints.append(
                    "Missing video model components: "
                    + ", ".join(missing)
                    + ". Put a video diffusion model, its text encoder and VAE in "
                    "SD_VIDEO_MODEL_DIR, or set SD_VIDEO_DIFFUSION_MODEL / "
                    "SD_VIDEO_T5XXL (Wan) / SD_VIDEO_LLM (LTX, Hunyuan) / SD_VIDEO_VAE."
                )
            if not settings.sd_autostart:
                hints.append(
                    "SD_AUTOSTART is disabled, so start sd-server yourself at "
                    f"{self.base_url} or set SD_AUTOSTART=true."
                )
            if not hints:
                hints.append(
                    "sd-server is not running yet; it will be started with the "
                    "video weights on the first generation."
                )

        if reachable and supports_video:
            available = True
        elif reachable and self.is_managed():
            available = settings.sd_autostart and binary is not None and not missing
        elif reachable:
            available = False
        else:
            available = settings.sd_autostart and binary is not None and not missing

        model_name = (
            summary.get("stem") or summary.get("name") or models["model_name"] or ""
        )
        extra_args = (
            list(settings.sd_video_extra_args)
            if settings.sd_video_extra_args
            else list(settings.sd_extra_args)
        )

        return {
            "available": available,
            "reachable": reachable,
            "supports_video": supports_video,
            "server_mode": server_mode,
            "managed": self.is_managed(),
            "server_url": self.base_url,
            "binary": str(binary) if binary else None,
            "binary_configured": configured_bin or None,
            "model_dir": (
                str(models["model_dir"]) if models["model_dir"] else None
            ),
            "files": {
                slot: str(path) if path else None
                for slot, path in models["resolved"].items()
            },
            "missing": missing,
            "available_weights": models["available_weights"],
            "model_name": model_name,
            "capabilities": summary or None,
            "autostart": settings.sd_autostart,
            "timeout": settings.sd_video_timeout,
            "extra_args": extra_args,
            "output_dir": str(self.video_output_dir()),
            "hints": hints,
        }

    def _build_video_request(self, request: dict) -> dict:
        """Translate a dashboard video request into the vid_gen payload."""
        profile_id = request.get("profile") or None
        profile = _video_profile(profile_id)
        if profile_id and profile is None:
            raise ImageBackendError(
                f"Unknown video model profile '{profile_id}'.", status_code=400
            )
        defaults = dict((profile or {}).get("defaults") or {})

        def pick(key: str, fallback):
            value = request.get(key)
            if value is None:
                value = defaults.get(key)
            return fallback if value is None else value

        width = int(pick("width", 512))
        height = int(pick("height", 512))
        frames = int(pick("video_frames", 33))
        fps = int(pick("fps", 16))
        steps = int(pick("steps", 20))
        cfg_scale = float(pick("cfg_scale", 5.0))
        flow_shift = request.get("flow_shift")
        if flow_shift is None:
            flow_shift = defaults.get("flow_shift")
        sampler = (
            request.get("sampler") or defaults.get("sampling_method") or "euler"
        )
        seed = request.get("seed")
        if seed is None:
            seed = -1
        output_format = str(request.get("output_format") or "webm").lower()
        if output_format not in VIDEO_FORMATS:
            raise ImageBackendError(
                "Unsupported video output format '"
                f"{output_format}'. Choose one of: "
                + ", ".join(sorted(VIDEO_FORMATS)),
                status_code=400,
            )

        sample_params: dict = {
            "sample_method": sampler,
            "sample_steps": steps,
            "guidance": {"txt_cfg": cfg_scale},
        }
        if flow_shift is not None:
            sample_params["flow_shift"] = float(flow_shift)

        payload: dict = {
            "prompt": request["prompt"],
            "negative_prompt": request.get("negative_prompt") or "",
            "width": width,
            "height": height,
            "seed": int(seed),
            "video_frames": frames,
            "fps": fps,
            "sample_params": sample_params,
            "output_format": output_format,
            "output_compression": 100,
        }
        if request.get("init_image"):
            payload["init_image"] = request["init_image"]

        parameters = {
            "prompt": payload["prompt"],
            "negative_prompt": payload["negative_prompt"],
            "width": width,
            "height": height,
            "video_frames": frames,
            "fps": fps,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "flow_shift": flow_shift,
            "sampler": sampler,
            "seed": int(seed),
            "profile": profile["id"] if profile else None,
            "output_format": output_format,
            "has_init_image": bool(request.get("init_image")),
        }
        return {"payload": payload, "parameters": parameters}

    # ── Video jobs ────────────────────────────────────────────────────────

    _TERMINAL_JOB_STATES = ("completed", "failed", "cancelled")

    def _prune_video_jobs(self) -> None:
        """Keep the registry bounded; active jobs are never evicted."""
        if len(self._video_jobs) <= 50:
            return
        removable = [
            job
            for job in self._video_jobs.values()
            if job.get("status") in self._TERMINAL_JOB_STATES
        ]
        removable.sort(key=lambda job: job.get("created") or 0)
        for job in removable[: max(0, len(self._video_jobs) - 50)]:
            self._video_jobs.pop(job["id"], None)

    @staticmethod
    def _public_job(job: dict) -> dict:
        """Copy of a job without internal-only keys."""
        return {key: value for key, value in job.items() if not key.startswith("_")}

    @staticmethod
    def _progress_snapshot(body: dict) -> dict:
        progress = body.get("progress") if isinstance(body.get("progress"), dict) else {}
        return {
            "stage": progress.get("stage") or "",
            "detail": progress.get("detail") or "",
            "pass": progress.get("pass") or 0,
            "completed": progress.get("completed"),
            "total": progress.get("total"),
            "unit": progress.get("unit"),
            "stage_elapsed_ms": progress.get("stage_elapsed_ms") or 0,
            "elapsed_ms": progress.get("elapsed_ms") or 0,
        }

    async def submit_video_job(self, request: dict) -> dict:
        """Submit a vid_gen job to sd-server and register it locally."""
        if self._has_active_video_jobs():
            raise ImageBackendError(
                "A video generation job is already running. Wait for it to finish "
                "or cancel it first.",
                status_code=409,
            )
        built = self._build_video_request(request)
        payload = built["payload"]
        base_url = await self.ensure_server("video")

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=10.0)
            ) as client:
                response = await client.post(
                    f"{base_url}/sdcpp/v1/vid_gen", json=payload
                )
        except httpx.HTTPError as exc:
            await self._reset_after_failure()
            raise ImageBackendError(
                f"Could not reach stable-diffusion.cpp at {base_url}: {exc}",
                status_code=503,
            ) from exc

        if response.status_code >= 400:
            detail = _error_from_response(response)
            if response.status_code >= 500:
                await self._reset_after_failure()
            if response.status_code in (429, 503):
                status_code = 503
            elif response.status_code < 500:
                status_code = 400
            else:
                status_code = 502
            raise ImageBackendError(
                "stable-diffusion.cpp rejected the video request "
                f"({response.status_code}): {detail}",
                status_code=status_code,
            )

        try:
            body = response.json()
        except ValueError as exc:
            await self._reset_after_failure()
            raise ImageBackendError(
                "stable-diffusion.cpp returned an invalid job response.",
                status_code=502,
            ) from exc

        job_id = body.get("id") if isinstance(body, dict) else None
        if not job_id:
            raise ImageBackendError(
                "stable-diffusion.cpp did not return a video job id.",
                status_code=502,
            )

        job = {
            "id": str(job_id),
            "kind": body.get("kind") or "vid_gen",
            "status": body.get("status") or "queued",
            "created": int(body.get("created") or time.time() * 1000),
            "started": None,
            "completed": None,
            "queue_position": body.get("queue_position"),
            "progress": self._progress_snapshot(body),
            "result": None,
            "error": None,
            "parameters": built["parameters"],
            "output_format": built["parameters"]["output_format"],
            "_base_url": base_url,
            "_managed": self.is_managed(),
            "_server_epoch": self._server_epoch,
        }
        self._video_jobs[job["id"]] = job
        self._prune_video_jobs()
        return self._public_job(job)

    def get_video_job(self, job_id: str) -> dict:
        job = self._video_jobs.get(job_id)
        if job is None:
            raise ImageBackendError(
                "Video job not found (it may have expired).", status_code=404
            )
        self._reconcile_video_jobs()
        return self._public_job(job)

    def list_video_jobs(self) -> list[dict]:
        self._reconcile_video_jobs()
        jobs = sorted(
            self._video_jobs.values(),
            key=lambda job: job.get("created") or 0,
            reverse=True,
        )
        return [self._public_job(job) for job in jobs]

    def _save_video_result(self, job: dict, result: dict) -> dict:
        """Decode a completed vid_gen result and store it in the media dir."""
        raw = _decode_image_payload(result.get("b64_json"))
        if not raw:
            raise ImageBackendError(
                "stable-diffusion.cpp returned no decodable video.",
                status_code=502,
            )
        fmt = str(
            result.get("output_format") or job.get("output_format") or "webm"
        ).lower().lstrip(".")
        if fmt not in VIDEO_FORMATS:
            mime = str(result.get("mime_type") or "").lower()
            fmt = next(
                (
                    ext.lstrip(".")
                    for ext, value in VIDEO_MIME_TYPES.items()
                    if value == mime
                ),
                "webm",
            )
        directory = self.video_output_dir()
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ImageBackendError(
                f"Could not create video output directory {directory}: {exc}",
                status_code=500,
            ) from exc
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        filename = f"{stamp}-{uuid.uuid4().hex[:8]}.{fmt}"
        try:
            (directory / filename).write_bytes(raw)
        except OSError as exc:
            raise ImageBackendError(
                f"Could not save generated video to {directory}: {exc}",
                status_code=500,
            ) from exc

        params = job.get("parameters") or {}
        info = result.get("generation_info")
        if isinstance(info, str):
            try:
                info = json.loads(info)
            except ValueError:
                info = {}
        if not isinstance(info, dict):
            info = {}
        seed = params.get("seed")
        if info.get("seed") is not None:
            seed = info.get("seed")
        return {
            "filename": filename,
            "url": f"/api/video/outputs/{filename}",
            "size": len(raw),
            "output_format": fmt,
            "mime_type": VIDEO_MIME_TYPES.get(f".{fmt}", "video/webm"),
            "fps": result.get("fps") or params.get("fps"),
            "frame_count": result.get("frame_count") or params.get("video_frames"),
            "width": params.get("width"),
            "height": params.get("height"),
            "seed": seed,
        }

    def _apply_upstream_job(self, job: dict, body: dict) -> None:
        """Merge an sd-server job status payload into the local job record."""
        status = body.get("status")
        if status:
            job["status"] = status
        for key in ("started", "completed"):
            if body.get(key) is not None:
                job[key] = body.get(key)
        if body.get("queue_position") is not None:
            job["queue_position"] = body.get("queue_position")
        if "cancel_requested" in body:
            job["cancel_requested"] = bool(body.get("cancel_requested"))
        job["progress"] = self._progress_snapshot(body)

        status = job["status"]
        if status == "completed":
            result = body.get("result") if isinstance(body.get("result"), dict) else {}
            job["result"] = self._save_video_result(job, result)
            job["error"] = None
            job["_finalized"] = True
        elif status in ("failed", "cancelled"):
            error = body.get("error") if isinstance(body.get("error"), dict) else {}
            job["result"] = None
            job["error"] = {
                "code": error.get("code") or status,
                "message": error.get("message") or f"Video job {status}.",
            }
            job["_finalized"] = True

    async def poll_video_job(self, job_id: str) -> dict:
        """Refresh a video job from sd-server, saving the file on completion."""
        job = self._video_jobs.get(job_id)
        if job is None:
            raise ImageBackendError(
                "Video job not found (it may have expired).", status_code=404
            )
        self._reconcile_video_jobs()
        if job.get("_finalized"):
            return self._public_job(job)
        base_url = job.get("_base_url") or self.base_url
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(20.0, connect=5.0)
            ) as client:
                response = await client.get(f"{base_url}/sdcpp/v1/jobs/{job_id}")
        except httpx.HTTPError as exc:
            raise ImageBackendError(
                f"Could not reach stable-diffusion.cpp at {base_url}: {exc}",
                status_code=503,
            ) from exc

        if response.status_code in (404, 410):
            job["status"] = "failed"
            job["error"] = {
                "code": "expired",
                "message": (
                    "sd-server no longer knows this video job. It may have expired "
                    "or the server was restarted."
                ),
            }
            job["_finalized"] = True
            return self._public_job(job)
        if response.status_code >= 400:
            detail = _error_from_response(response)
            raise ImageBackendError(
                "stable-diffusion.cpp rejected the job status request "
                f"({response.status_code}): {detail}",
                status_code=502,
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise ImageBackendError(
                "stable-diffusion.cpp returned an invalid job status.",
                status_code=502,
            ) from exc
        if not isinstance(body, dict):
            raise ImageBackendError(
                "stable-diffusion.cpp returned an invalid job status.",
                status_code=502,
            )
        try:
            self._apply_upstream_job(job, body)
        except ImageBackendError as exc:
            job["status"] = "failed"
            job["result"] = None
            job["error"] = {"code": "save_failed", "message": str(exc)}
            job["_finalized"] = True
            raise
        return self._public_job(job)

    async def cancel_video_job(self, job_id: str) -> dict:
        """Ask sd-server to cancel a queued/running video job."""
        job = self._video_jobs.get(job_id)
        if job is None:
            raise ImageBackendError(
                "Video job not found (it may have expired).", status_code=404
            )
        self._reconcile_video_jobs()
        if job.get("_finalized") or job.get("status") in self._TERMINAL_JOB_STATES:
            return self._public_job(job)
        base_url = job.get("_base_url") or self.base_url
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(20.0, connect=5.0)
            ) as client:
                response = await client.post(
                    f"{base_url}/sdcpp/v1/jobs/{job_id}/cancel"
                )
        except httpx.HTTPError as exc:
            # sd-server is unreachable, so the job cannot be running there any
            # more. Clear it locally instead of trapping the user behind a 409.
            job["cancel_requested"] = True
            job["status"] = "cancelled"
            job["result"] = None
            job["error"] = {
                "code": "cancelled",
                "message": (
                    "Video job cancelled. stable-diffusion.cpp was not reachable "
                    f"({exc}), so the job was cleared locally."
                ),
            }
            job["_finalized"] = True
            return self._public_job(job)

        if response.status_code in (404, 410):
            job["status"] = "failed"
            job["error"] = {
                "code": "expired",
                "message": (
                    "sd-server no longer knows this video job. It may have expired "
                    "or the server was restarted."
                ),
            }
            job["_finalized"] = True
            return self._public_job(job)
        if response.status_code >= 400:
            detail = _error_from_response(response)
            raise ImageBackendError(
                "stable-diffusion.cpp rejected the cancel request "
                f"({response.status_code}): {detail}",
                status_code=502,
            )
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            job["cancel_requested"] = True
            status = body.get("status")
            if status:
                job["status"] = status
            job["progress"] = self._progress_snapshot(body)
            if status in ("failed", "cancelled"):
                error = body.get("error") if isinstance(body.get("error"), dict) else {}
                job["result"] = None
                job["error"] = {
                    "code": error.get("code") or status,
                    "message": error.get("message") or f"Video job {status}.",
                }
                job["_finalized"] = True
        return self._public_job(job)

    # ── Saved outputs ────────────────────────────────────────────────────

    def list_outputs(self, limit: int = 100) -> list[dict]:
        directory = self.output_dir()
        if not directory.is_dir():
            return []
        items: list[dict] = []
        try:
            entries = list(directory.iterdir())
        except OSError:
            return []
        for entry in entries:
            if not entry.is_file() or not _PNG_FILENAME.match(entry.name):
                continue
            try:
                stat = entry.stat()
            except OSError:
                continue
            items.append(
                {
                    "filename": entry.name,
                    "url": f"/api/image/outputs/{entry.name}",
                    "size": stat.st_size,
                    "created_at": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(),
                }
            )
        items.sort(key=lambda item: item["created_at"], reverse=True)
        return items[:limit]

    def resolve_output(self, filename: str) -> Path:
        """Return the path for a generated image, rejecting traversal attempts."""
        if not filename or not _PNG_FILENAME.match(filename):
            raise ValueError("Invalid image filename")
        directory = self.output_dir().resolve()
        path = (directory / filename).resolve()
        if path.parent != directory or not path.is_file():
            raise FileNotFoundError(filename)
        return path

    def delete_output(self, filename: str) -> None:
        path = self.resolve_output(filename)
        path.unlink()

    # ── Saved video outputs ───────────────────────────────────────────────

    def list_video_outputs(self, limit: int = 100) -> list[dict]:
        directory = self.video_output_dir()
        if not directory.is_dir():
            return []
        try:
            entries = list(directory.iterdir())
        except OSError:
            return []
        items: list[dict] = []
        for entry in entries:
            if not entry.is_file() or not _VIDEO_FILENAME.match(entry.name):
                continue
            try:
                stat = entry.stat()
            except OSError:
                continue
            ext = entry.suffix.lower()
            items.append(
                {
                    "filename": entry.name,
                    "url": f"/api/video/outputs/{entry.name}",
                    "size": stat.st_size,
                    "output_format": ext.lstrip("."),
                    "mime_type": VIDEO_MIME_TYPES.get(ext, "application/octet-stream"),
                    "created_at": datetime.fromtimestamp(
                        stat.st_mtime, tz=timezone.utc
                    ).isoformat(),
                }
            )
        items.sort(key=lambda item: item["created_at"], reverse=True)
        return items[:limit]

    def resolve_video_output(self, filename: str) -> Path:
        """Return the path for a generated video, rejecting traversal attempts."""
        if not filename or not _VIDEO_FILENAME.match(filename):
            raise ValueError("Invalid video filename")
        directory = self.video_output_dir().resolve()
        path = (directory / filename).resolve()
        if path.parent != directory or not path.is_file():
            raise FileNotFoundError(filename)
        return path

    def delete_video_output(self, filename: str) -> None:
        path = self.resolve_video_output(filename)
        path.unlink()


    # ── Model weight downloads ───────────────────────────────────────────

    _TERMINAL_DOWNLOAD_STATES = ("completed", "failed", "cancelled")

    def _has_active_download(self) -> bool:
        return any(
            job.get("status") == "downloading" for job in self._downloads.values()
        )

    def _prune_downloads(self) -> None:
        """Keep the download registry bounded; an active job is never evicted."""
        if len(self._downloads) <= 20:
            return
        removable = [
            job
            for job in self._downloads.values()
            if job.get("status") in self._TERMINAL_DOWNLOAD_STATES
        ]
        removable.sort(key=lambda job: job.get("started") or 0)
        for job in removable[: max(0, len(self._downloads) - 20)]:
            self._downloads.pop(job["id"], None)

    @staticmethod
    def _public_download(job: dict) -> dict:
        """Snapshot of a download job with computed progress fields."""
        files = [
            {key: value for key, value in file_state.items() if not key.startswith("_")}
            for file_state in job.get("files") or []
        ]
        data = {key: value for key, value in job.items() if not key.startswith("_")}
        data["files"] = files
        total = int(job.get("total_bytes") or 0)
        done = sum(int(item.get("downloaded") or 0) for item in files)
        data["downloaded_bytes"] = done
        data["percent"] = round(min(100.0, done * 100.0 / total), 1) if total else 0.0
        speed = int(job.get("speed_bps") or 0)
        data["speed_bps"] = speed
        data["eta_seconds"] = (
            int((total - done) / speed) if speed > 0 and total > done else None
        )
        return data

    def _pack_state(self, pack: dict) -> dict:
        """Disk state of one catalog pack (installed, partial or missing)."""
        directory = self._pack_target_dir(pack)
        files: list[dict] = []
        total = 0
        resumable = 0
        installed = True
        for spec in pack["files"]:
            target = directory / spec["name"]
            part = directory / (spec["name"] + DOWNLOAD_PART_SUFFIX)
            expected = int(spec.get("size") or 0)
            total += expected
            local = _safe_size(target) if target.is_file() else 0
            present = target.is_file() and (not expected or local == expected)
            part_size = _safe_size(part) if part.is_file() else 0
            if not present:
                installed = False
                resumable += part_size
                # A file left at the final name with the wrong size is an
                # interrupted transfer; the downloader resumes from it too.
                if target.is_file() and local and (not expected or local < expected):
                    resumable += local
            files.append(
                {
                    "name": spec["name"],
                    "role": spec.get("role") or "",
                    "role_label": _DOWNLOAD_ROLE_LABELS.get(
                        spec.get("role") or "", "File"
                    ),
                    "size": expected,
                    "url": spec["url"],
                    "present": present,
                    "local_size": local,
                    "part_size": part_size,
                }
            )
        return {
            "id": pack["id"],
            "name": pack["name"],
            "kind": pack.get("kind") or "video",
            "description": pack.get("description") or "",
            "source": pack.get("source") or "",
            "license": pack.get("license") or "",
            "folder": pack["folder"],
            "target_dir": str(directory),
            "total_size": total,
            "installed": installed,
            "resumable_bytes": resumable,
            "files": files,
        }

    def video_download_catalog(self) -> dict:
        """Downloadable video packs, their disk state and recent jobs."""
        packs = [
            self._pack_state(pack)
            for pack in MODEL_DOWNLOAD_PACKS
            if (pack.get("kind") or "video") == "video"
        ]
        jobs = sorted(
            self._downloads.values(),
            key=lambda job: job.get("started") or 0,
            reverse=True,
        )
        public_jobs = [self._public_download(job) for job in jobs[:20]]
        active = next(
            (job for job in public_jobs if job.get("status") == "downloading"), None
        )
        return {
            "enabled": bool(settings.sd_allow_downloads),
            "download_dir": str(self.download_root("video")),
            "packs": packs,
            "jobs": public_jobs,
            "active_job": active,
        }


    async def start_video_download(self, pack_id: str) -> dict:
        """Start downloading a catalog pack into the model folder."""
        if not settings.sd_allow_downloads:
            raise ImageBackendError(
                "Model downloads are disabled on this dashboard "
                "(set SD_ALLOW_DOWNLOADS=true to enable them).",
                status_code=503,
            )
        pack = _download_pack(pack_id)
        if pack is None:
            raise ImageBackendError(f"Unknown model pack '{pack_id}'.", status_code=400)
        for spec in pack["files"]:
            if not _download_url_allowed(spec.get("url") or ""):
                raise ImageBackendError(
                    f"Refusing to download '{spec['name']}' from an untrusted URL.",
                    status_code=400,
                )
        if self._has_active_download():
            raise ImageBackendError(
                "A model download is already running. Wait for it to finish or "
                "cancel it first.",
                status_code=409,
            )
        directory = self._pack_target_dir(pack)
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ImageBackendError(
                f"Could not create the model folder {directory}: {exc}",
                status_code=500,
            ) from exc

        files = []
        total = 0
        for spec in pack["files"]:
            size = int(spec.get("size") or 0)
            total += size
            files.append(
                {
                    "name": spec["name"],
                    "role": spec.get("role") or "",
                    "role_label": _DOWNLOAD_ROLE_LABELS.get(
                        spec.get("role") or "", "File"
                    ),
                    "size": size,
                    "sha256": spec.get("sha256") or "",
                    "url": spec["url"],
                    "status": "pending",
                    "downloaded": 0,
                }
            )
        now = int(time.time() * 1000)
        job = {
            "id": uuid.uuid4().hex[:12],
            "pack_id": pack["id"],
            "pack_name": pack["name"],
            "kind": pack.get("kind") or "video",
            "status": "downloading",
            "target_dir": str(directory),
            "files": files,
            "current_file": None,
            "total_bytes": total,
            "speed_bps": 0,
            "cancel_requested": False,
            "started": now,
            "updated": now,
            "completed": None,
            "error": None,
            "_cancel_event": asyncio.Event(),
            "_speed_ts": None,
            "_speed_bytes": 0,
            "_pack": pack,
        }
        self._downloads[job["id"]] = job
        self._prune_downloads()
        self._download_task = asyncio.create_task(self._run_pack_download(job["id"]))
        return self._public_download(job)

    def get_download(self, job_id: str) -> dict:
        job = self._downloads.get(job_id)
        if job is None:
            raise ImageBackendError(
                "Model download not found (it may have expired).", status_code=404
            )
        return self._public_download(job)

    async def cancel_download(self, job_id: str) -> dict:
        """Cancel a running model download; partial files stay for resume."""
        job = self._downloads.get(job_id)
        if job is None:
            raise ImageBackendError(
                "Model download not found (it may have expired).", status_code=404
            )
        if job.get("status") in self._TERMINAL_DOWNLOAD_STATES:
            return self._public_download(job)
        job["cancel_requested"] = True
        job["_cancel_event"].set()
        task = self._download_task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
            except Exception:  # noqa: BLE001 - the worker will finish on its own
                pass
        return self._public_download(job)

    async def _stop_download_task(self) -> None:
        """Ask the running download worker to stop (used on shutdown)."""
        for job in self._downloads.values():
            if job.get("status") == "downloading":
                job["cancel_requested"] = True
                job["_cancel_event"].set()
        task = self._download_task
        if task is None or task.done():
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
        except Exception:  # noqa: BLE001 - shutdown must never raise
            task.cancel()

    def _update_download_speed(self, job: dict) -> None:
        """Sample transfer speed about once per second."""
        done = sum(int(item.get("downloaded") or 0) for item in job["files"])
        now = time.monotonic()
        job["updated"] = int(time.time() * 1000)
        last = job.get("_speed_ts")
        if last is None:
            job["_speed_ts"] = now
            job["_speed_bytes"] = done
            return
        elapsed = now - last
        if elapsed < 1.0:
            return
        job["speed_bps"] = max(0, int((done - job["_speed_bytes"]) / elapsed))
        job["_speed_ts"] = now
        job["_speed_bytes"] = done

    def _finish_download(
        self, job: dict, status: str, error: Optional[dict] = None
    ) -> None:
        job["status"] = status
        job["speed_bps"] = 0
        job["current_file"] = None
        job["completed"] = int(time.time() * 1000)
        if error is not None:
            job["error"] = error
        if status != "completed":
            for file_state in job["files"]:
                if file_state.get("status") == "downloading":
                    file_state["status"] = "pending"


    async def _stream_file_into_part(
        self,
        job: dict,
        file_state: dict,
        client: httpx.AsyncClient,
        part: Path,
        offset: int,
        hasher,
    ):
        """Fetch one file from ``offset`` into ``part``; returns (offset, hasher)."""
        name = file_state["name"]
        headers = {"User-Agent": _DOWNLOAD_USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        cancel_event = job["_cancel_event"]
        try:
            async with client.stream(
                "GET", file_state["url"], headers=headers
            ) as response:
                status = response.status_code
                if status == 416 and offset:
                    try:
                        part.unlink()
                    except OSError:
                        pass
                    raise _RetryableDownloadError(
                        f"Server rejected the resume point for {name}."
                    )
                if status >= 500 or status in (408, 429):
                    raise _RetryableDownloadError(
                        f"HTTP {status} while downloading {name}."
                    )
                if status >= 400:
                    raise ImageBackendError(
                        f"Could not download {name}: HTTP {status}.",
                        status_code=502,
                    )
                if status == 206 and offset:
                    start = _content_range_start(response.headers.get("content-range"))
                    if start is not None and start != offset:
                        offset = 0
                if status == 200 and offset:
                    # The server ignored the Range header; start over.
                    offset = 0
                if offset == 0 and hasher is not None:
                    hasher = hashlib.sha256()
                mode = "ab" if offset else "wb"
                with open(part, mode) as handle:
                    try:
                        async for chunk in response.aiter_bytes(_DOWNLOAD_CHUNK):
                            if cancel_event.is_set():
                                raise _DownloadCancelled()
                            if not chunk:
                                continue
                            handle.write(chunk)
                            if hasher is not None:
                                hasher.update(chunk)
                            offset += len(chunk)
                            file_state["downloaded"] = offset
                            self._update_download_speed(job)
                    except httpx.HTTPError as exc:
                        raise _RetryableDownloadError(
                            f"Network error while downloading {name}: {exc}"
                        ) from exc
        except httpx.HTTPError as exc:
            raise _RetryableDownloadError(
                f"Network error while downloading {name}: {exc}"
            ) from exc
        return offset, hasher


    async def _download_file(
        self, job: dict, file_state: dict, client: httpx.AsyncClient
    ) -> None:
        """Download (or resume) one file, verify it and move it into place."""
        directory = Path(job["target_dir"])
        name = file_state["name"]
        target = directory / name
        part = directory / (name + DOWNLOAD_PART_SUFFIX)
        expected = int(file_state.get("size") or 0)
        sha = file_state.get("sha256") or ""

        if target.is_file():
            existing = _safe_size(target)
            if not expected or existing == expected:
                file_state["downloaded"] = existing or expected
                file_state["status"] = "completed"
                return
            # A file at its final name with the wrong size is an interrupted
            # download; keep it so the transfer resumes instead of restarting.
            try:
                target.replace(part)
            except OSError:
                pass

        last_error: Optional[str] = None
        for attempt in range(_DOWNLOAD_ATTEMPTS):
            if job["_cancel_event"].is_set():
                raise _DownloadCancelled()
            file_state["status"] = "downloading"
            offset = _safe_size(part) if part.is_file() else 0
            if expected and offset > expected:
                try:
                    part.unlink()
                except OSError:
                    pass
                offset = 0
            hasher = hashlib.sha256() if sha else None
            file_state["downloaded"] = offset
            try:
                if hasher is not None and offset:
                    await asyncio.to_thread(_hash_existing, part, hasher)
                if not (expected and offset == expected):
                    offset, hasher = await self._stream_file_into_part(
                        job, file_state, client, part, offset, hasher
                    )
                actual = _safe_size(part) if part.is_file() else 0
                if expected and actual != expected:
                    raise _RetryableDownloadError(
                        f"{name} ended at {actual} of {expected} bytes."
                    )
                if hasher is not None and hasher.hexdigest() != sha:
                    try:
                        part.unlink()
                    except OSError:
                        pass
                    raise ImageBackendError(
                        f"Checksum mismatch for {name}. The partial file was "
                        "deleted; start the download again.",
                        status_code=502,
                    )
                try:
                    part.replace(target)
                except OSError as exc:
                    raise ImageBackendError(
                        f"Could not save {name} to {directory}: {exc}",
                        status_code=500,
                    ) from exc
                file_state["downloaded"] = actual
                file_state["status"] = "completed"
                return
            except _RetryableDownloadError as exc:
                last_error = str(exc)
                if job["_cancel_event"].is_set():
                    raise _DownloadCancelled() from exc
                if attempt < _DOWNLOAD_ATTEMPTS - 1:
                    await asyncio.sleep(1.0 + attempt)
                    continue
        raise ImageBackendError(
            f"Could not finish downloading {name}: {last_error or 'unknown error'}",
            status_code=502,
        )


    async def _download_pack_files(self, job: dict) -> None:
        """Download every file of a pack in order, stopping on cancel."""
        pack = job.get("_pack") or {}
        timeout = httpx.Timeout(60.0, connect=20.0, read=60.0, write=30.0, pool=20.0)
        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=timeout,
            headers={"User-Agent": _DOWNLOAD_USER_AGENT},
        ) as client:
            for spec, file_state in zip(pack.get("files") or (), job["files"]):
                if job["_cancel_event"].is_set():
                    raise _DownloadCancelled()
                if file_state.get("status") == "completed":
                    continue
                job["current_file"] = spec["name"]
                job["updated"] = int(time.time() * 1000)
                await self._download_file(job, file_state, client)
                job["current_file"] = None

    async def _run_pack_download(self, job_id: str) -> None:
        """Background worker for one pack download."""
        job = self._downloads.get(job_id)
        if job is None:
            return
        try:
            await self._download_pack_files(job)
            self._finish_download(job, "completed")
        except _DownloadCancelled:
            self._finish_download(job, "cancelled")
        except asyncio.CancelledError:
            self._finish_download(job, "cancelled")
            raise
        except ImageBackendError as exc:
            self._finish_download(
                job, "failed", {"code": "download_failed", "message": str(exc)}
            )
        except Exception as exc:  # noqa: BLE001 - surface any failure to the UI
            self._finish_download(
                job,
                "failed",
                {"code": "download_failed", "message": f"{type(exc).__name__}: {exc}"},
            )


image_service = ImageService()
