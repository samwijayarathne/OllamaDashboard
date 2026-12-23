"""FastAPI routes for Ollama Dashboard."""

import json
from typing import Optional, Union

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from config import settings
from .image_service import VIDEO_MIME_TYPES, ImageBackendError, image_service
from .services import ollama_service

router = APIRouter()

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


# --- Request/Response Models ---

class ModelPullRequest(BaseModel):
    name: str


class ModelDeleteRequest(BaseModel):
    name: str


class ModelCopyRequest(BaseModel):
    source: str
    destination: str


class ModelCreateRequest(BaseModel):
    name: str
    modelfile: str


class ChatRequest(BaseModel):
    model: str
    messages: list
    stream: Optional[bool] = True
    options: Optional[dict] = None
    think: Optional[bool] = None


class GenerateRequest(BaseModel):
    model: str
    prompt: str
    system: Optional[str] = None
    template: Optional[str] = None
    context: Optional[list] = None
    stream: Optional[bool] = True
    options: Optional[dict] = None
    think: Optional[bool] = None


class EmbedRequest(BaseModel):
    model: str
    input: str


class ModelLoadRequest(BaseModel):
    name: str
    keep_alive: Optional[Union[str, int]] = None


class ModelUnloadRequest(BaseModel):
    name: str


class ImageGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: Optional[str] = Field("", max_length=4000)
    width: int = Field(512, ge=64, le=2048)
    height: int = Field(512, ge=64, le=2048)
    steps: int = Field(8, ge=1, le=100)
    cfg_scale: float = Field(1.0, ge=0.0, le=20.0)
    seed: Optional[int] = Field(None, ge=-1, le=2147483647)
    batch: int = Field(1, ge=1, le=4)
    sampler: Optional[str] = Field(None, max_length=64)
    model: Optional[str] = Field(None, max_length=256)
    # 15 MB image encoded as a base64 data URI is ~20.97M chars; keep the cap
    # slightly above that so the UI's 15 MB limit is the effective one.
    init_image: Optional[str] = Field(None, max_length=21_000_000)
    denoising_strength: Optional[float] = Field(None, ge=0.0, le=1.0)

    @field_validator("prompt")
    @classmethod
    def _non_blank_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be blank")
        return value

    @field_validator("width", "height")
    @classmethod
    def _multiple_of_eight(cls, value: int) -> int:
        if value % 8 != 0:
            raise ValueError("must be a multiple of 8")
        return value


class VideoGenerateRequest(BaseModel):
    """Text/image-to-video request. Unset values fall back to the profile."""

    prompt: str = Field(..., min_length=1, max_length=4000)
    negative_prompt: Optional[str] = Field("", max_length=4000)
    width: Optional[int] = Field(None, ge=64, le=2048)
    height: Optional[int] = Field(None, ge=64, le=2048)
    video_frames: Optional[int] = Field(None, ge=1, le=1024)
    fps: Optional[int] = Field(None, ge=1, le=120)
    steps: Optional[int] = Field(None, ge=1, le=100)
    cfg_scale: Optional[float] = Field(None, ge=0.0, le=20.0)
    flow_shift: Optional[float] = Field(None, ge=0.0, le=100.0)
    seed: Optional[int] = Field(None, ge=-1, le=2147483647)
    sampler: Optional[str] = Field(None, max_length=64)
    profile: Optional[str] = Field(None, max_length=64)
    output_format: Optional[str] = Field(None, max_length=8)
    # 15 MB image encoded as a base64 data URI is ~20.97M chars; keep the cap
    # slightly above that so the UI's 15 MB limit is the effective one.
    init_image: Optional[str] = Field(None, max_length=21_000_000)

    @field_validator("prompt")
    @classmethod
    def _non_blank_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("prompt must not be blank")
        return value

    @field_validator("width", "height")
    @classmethod
    def _multiple_of_eight(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and value % 8 != 0:
            raise ValueError("must be a multiple of 8")
        return value


# How long a model started from the dashboard stays in memory.
DEFAULT_KEEP_ALIVE = "30m"


class ModelDownloadRequest(BaseModel):
    """Start downloading one curated model pack into the model folder."""

    pack_id: str = Field(..., min_length=1, max_length=64)


# --- Health ---

@router.get("/api/health")
async def health():
    """Return Ollama reachability, version and model count."""
    return await ollama_service.check_health()


@router.get("/api/version")
async def ollama_version():
    """Return just the Ollama server version (null when unreachable)."""
    return {"version": await ollama_service.version()}


# --- Models ---

@router.get("/api/models")
async def get_models():
    """List downloaded models (normalized payload for the dashboard)."""
    try:
        models = await ollama_service.list_models()
        return {"models": models, "count": len(models)}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/api/tags")
async def get_tags():
    """Ollama-compatible tags endpoint."""
    try:
        models = await ollama_service.list_models()
        return {"models": models}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/api/models/{name:path}")
async def get_model_info(name: str):
    """Show detailed information for a single model."""
    try:
        return await ollama_service.show_info(name)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/api/models/pull")
async def pull_model(req: ModelPullRequest):
    """Pull a model, streaming progress as Server-Sent Events."""
    if image_service.is_mlx_only_model(req.name):
        raise HTTPException(status_code=400, detail=image_service.mlx_model_message(req.name))

    async def event_stream():
        try:
            async for chunk in ollama_service.pull_model(req.name):
                if (
                    isinstance(chunk, dict)
                    and chunk.get("error")
                    and "mlx" in str(chunk["error"]).lower()
                ):
                    chunk = {
                        **chunk,
                        "error": f"{chunk['error']} — image models from this family "
                        "need Apple's MLX runtime. Use the Images page with "
                        "stable-diffusion.cpp instead: /images",
                    }
                yield f"data: {json.dumps(chunk)}\n\n"
            yield 'data: {"status": "done", "done": true}\n\n'
        except Exception as exc:  # noqa: BLE001
            message = str(exc)
            if "mlx" in message.lower():
                message += (
                    " — image models from this family need Apple's MLX runtime. "
                    "Use the Images page with stable-diffusion.cpp instead: /images"
                )
            yield f"data: {json.dumps({'error': message})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.delete("/api/models/{name:path}")
async def delete_model_by_path(name: str):
    """Delete a model addressed by its name in the URL path."""
    try:
        success = await ollama_service.delete_model(name)
        if not success:
            raise HTTPException(status_code=404, detail=f"Model '{name}' not found")
        return {"success": True, "deleted": name}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.delete("/api/models")
async def delete_model(
    req: Optional[ModelDeleteRequest] = Body(default=None),
    name: Optional[str] = Query(default=None),
    model: Optional[str] = Query(default=None),
):
    """Delete a model (name accepted from body or query string)."""
    target = (req.name if req else None) or name or model
    if not target:
        raise HTTPException(status_code=422, detail="A model name is required")
    try:
        success = await ollama_service.delete_model(target)
        if not success:
            raise HTTPException(status_code=404, detail=f"Model '{target}' not found")
        return {"success": True, "deleted": target}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
@router.post("/api/models/copy")
async def copy_model(req: ModelCopyRequest):
    """Duplicate a model under a new name."""
    try:
        success = await ollama_service.duplicate_model(req.source, req.destination)
        return {"success": success}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/api/models/create")
async def create_model(req: ModelCreateRequest):
    """Create a model from a Modelfile."""
    try:
        success = await ollama_service.create_model(req.name, req.modelfile)
        return {"success": success, "name": req.name}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/api/models/load")
async def load_model(req: ModelLoadRequest):
    """Start (preload) a model into memory, keeping it resident for `keep_alive`."""
    keep_alive = req.keep_alive if req.keep_alive is not None else DEFAULT_KEEP_ALIVE
    try:
        result = await ollama_service.load_model(req.name, keep_alive=keep_alive)
    except RuntimeError as exc:
        message = str(exc)
        status = 404 if "not found" in message.lower() else 502
        raise HTTPException(status_code=status, detail=message) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "success": True,
        "name": req.name,
        "keep_alive": keep_alive,
        "done_reason": result.get("done_reason"),
        "endpoint": result.get("endpoint"),
        "models": await ollama_service.running_models(),
    }


@router.post("/api/models/unload")
async def unload_model(req: ModelUnloadRequest):
    """Stop a running model by unloading it from memory."""
    try:
        result = await ollama_service.unload_model(req.name)
    except RuntimeError as exc:
        message = str(exc)
        status = 404 if "not found" in message.lower() else 502
        raise HTTPException(status_code=status, detail=message) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "success": True,
        "name": req.name,
        "done_reason": result.get("done_reason"),
        "models": await ollama_service.running_models(),
    }


# --- Chat ---

@router.post("/api/chat")
async def chat(req: ChatRequest):
    """Chat completion. Streams SSE when `stream` is true."""
    if not req.stream:
        try:
            return await ollama_service.chat_non_streaming(
                req.model, req.messages, req.options, think=req.think
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    async def event_stream():
        try:
            async for chunk in ollama_service.chat(
                req.model,
                req.messages,
                stream=True,
                options=req.options,
                think=req.think,
            ):
                yield f"data: {json.dumps(chunk)}\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


# --- Generate ---

@router.post("/api/generate")
async def generate(req: GenerateRequest):
    """Text generation. Streams SSE when `stream` is true."""
    if not req.stream:
        try:
            parts = []
            thinking_parts = []
            async for chunk in ollama_service.generate(
                req.model,
                req.prompt,
                system=req.system,
                template=req.template,
                context=req.context,
                stream=False,
                options=req.options,
                think=req.think,
            ):
                parts.append(chunk.get("response", ""))
                if chunk.get("thinking"):
                    thinking_parts.append(chunk["thinking"])
            result = {"response": "".join(parts)}
            if thinking_parts:
                result["thinking"] = "".join(thinking_parts)
            return result
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    async def event_stream():
        try:
            async for chunk in ollama_service.generate(
                req.model,
                req.prompt,
                system=req.system,
                template=req.template,
                context=req.context,
                stream=True,
                options=req.options,
                think=req.think,
            ):
                yield f"data: {json.dumps(chunk)}\n\n"
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


# --- Embeddings ---

@router.post("/api/embed")
async def embed(req: EmbedRequest):
    """Generate embeddings for a text."""
    try:
        return await ollama_service.embeddings(req.model, req.input)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


# --- Images (stable-diffusion.cpp backend) ---

@router.get("/api/image/status")
async def image_status():
    """Report the image backend status, discovered weights and setup hints."""
    return await image_service.status()


@router.get("/api/image/models")
async def image_models():
    """List discoverable image models and the model the server currently runs."""
    return await image_service.image_models()


@router.post("/api/image/generate")
async def image_generate(req: ImageGenerateRequest):
    """Generate images via stable-diffusion.cpp (txt2img or img2img with a source photo)."""
    try:
        return await image_service.generate(req.model_dump())
    except ImageBackendError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.get("/api/image/outputs")
async def image_outputs():
    """List generated images saved on disk (newest first)."""
    images = image_service.list_outputs()
    return {"images": images, "count": len(images)}


@router.get("/api/image/outputs/{filename}")
async def image_output_file(filename: str):
    """Serve one generated PNG."""
    try:
        path = image_service.resolve_output(filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Image not found") from exc
    return FileResponse(path, media_type="image/png", filename=path.name)


@router.delete("/api/image/outputs/{filename}")
async def image_output_delete(filename: str):
    """Delete one generated PNG from disk."""
    try:
        image_service.delete_output(filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Image not found") from exc
    return {"success": True, "deleted": filename}


@router.post("/api/image/server/stop")
async def image_server_stop():
    """Stop the sd-server process started by the dashboard (if any)."""
    stopped = await image_service.stop_server()
    status = await image_service.status()
    return {"success": True, "stopped": stopped, "status": status}


# --- Videos (stable-diffusion.cpp vid_gen async jobs) ---

@router.get("/api/video/status")
async def video_status():
    """Report the video backend status, discovered weights and setup hints."""
    return await image_service.video_status()


@router.get("/api/video/models")
async def video_models():
    """Return the video model profiles and live server capabilities."""
    return await image_service.video_models()


@router.post("/api/video/generate")
async def video_generate(req: VideoGenerateRequest):
    """Queue a vid_gen job on sd-server and return the job handle."""
    try:
        return await image_service.submit_video_job(req.model_dump())
    except ImageBackendError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.get("/api/video/jobs")
async def video_jobs():
    """List video jobs submitted in this dashboard process (newest first)."""
    jobs = image_service.list_video_jobs()
    return {"jobs": jobs, "count": len(jobs)}


@router.get("/api/video/jobs/{job_id}")
async def video_job_status(job_id: str):
    """Poll one video job; saves the finished container and returns its URL."""
    try:
        return await image_service.poll_video_job(job_id)
    except ImageBackendError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.post("/api/video/jobs/{job_id}/cancel")
async def video_job_cancel(job_id: str):
    """Request cancellation of a queued or running video job."""
    try:
        return await image_service.cancel_video_job(job_id)
    except ImageBackendError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.get("/api/video/outputs")
async def video_outputs():
    """List generated videos saved on disk (newest first)."""
    videos = image_service.list_video_outputs()
    return {"videos": videos, "count": len(videos)}


@router.get("/api/video/outputs/{filename}")
async def video_output_file(filename: str):
    """Serve one generated video (Range-capable for seeking)."""
    try:
        path = image_service.resolve_video_output(filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Video not found") from exc
    media_type = VIDEO_MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media_type)


@router.delete("/api/video/outputs/{filename}")
async def video_output_delete(filename: str):
    """Delete one generated video from disk."""
    try:
        image_service.delete_video_output(filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Video not found") from exc
    return {"success": True, "deleted": filename}


@router.post("/api/video/server/stop")
async def video_server_stop():
    """Stop the managed sd-server so another mode can take over."""
    stopped = await image_service.stop_server()
    status = await image_service.video_status()
    return {"success": True, "stopped": stopped, "status": status}


@router.get("/api/video/downloads")
async def video_downloads():
    """List downloadable video model packs, disk state and download jobs."""
    return image_service.video_download_catalog()


@router.post("/api/video/downloads")
async def video_download_start(req: ModelDownloadRequest):
    """Start downloading one video model pack (runs in the background)."""
    try:
        return await image_service.start_video_download(req.pack_id)
    except ImageBackendError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.get("/api/video/downloads/{job_id}")
async def video_download_status(job_id: str):
    """Return one model download job with its progress."""
    try:
        return image_service.get_download(job_id)
    except ImageBackendError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.post("/api/video/downloads/{job_id}/cancel")
async def video_download_cancel(job_id: str):
    """Cancel a model download; partial files are kept for resuming."""
    try:
        return await image_service.cancel_download(job_id)
    except ImageBackendError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


# --- System ---

@router.get("/api/system")
async def system_info(request: Request):
    """Return host, version, memory, GPU and model information."""
    info = await ollama_service.system_info()
    # Report the port this request was actually served on (CLI --port may
    # differ from SERVER_PORT), so the UI never shows a stale value.
    info["dashboard_port"] = request.url.port or settings.server_port
    return info


@router.get("/api/info")
async def server_info(request: Request):
    """Lightweight server configuration summary."""
    health = await ollama_service.check_health()
    return {
        "status": health["status"],
        "healthy": health["healthy"],
        "ollama_host": settings.ollama_host,
        "ollama_version": health.get("version"),
        "model_count": health.get("model_count", 0),
        "timeout": settings.ollama_timeout,
        "dashboard_version": settings.dashboard_version,
        "dashboard_author": settings.dashboard_author,
        "dashboard_port": request.url.port or settings.server_port,
    }


@router.get("/api/ps")
async def running_models():
    """List models currently loaded in memory."""
    return {"models": await ollama_service.running_models()}
