"""FastAPI routes for Ollama Dashboard."""

import json
from typing import Optional, Union

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import settings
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


# How long a model started from the dashboard stays in memory.
DEFAULT_KEEP_ALIVE = "30m"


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

    async def event_stream():
        try:
            async for chunk in ollama_service.pull_model(req.name):
                yield f"data: {json.dumps(chunk)}\n\n"
            yield 'data: {"status": "done", "done": true}\n\n'
        except Exception as exc:  # noqa: BLE001
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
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
