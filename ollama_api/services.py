"""Business logic services for Ollama API interactions."""

import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from typing import AsyncGenerator, Optional

import httpx

from config import settings

# PCI vendor IDs -> readable vendor names (used for GPU detection on Linux).
_PCI_GPU_VENDORS = {
    "0x10de": "NVIDIA",
    "0x1002": "AMD",
    "0x8086": "Intel",
    "0x13b5": "ARM",
    "0x1af4": "Virtio",
}


def _mb_to_bytes(value: str) -> Optional[int]:
    """Convert an ``nvidia-smi`` mebibyte figure ('512', 'N/A') to bytes."""
    text = (value or "").strip()
    return int(text) * 1024**2 if text.isdigit() else None


class OllamaService:
    """Service class for interacting with the Ollama API."""

    def __init__(self):
        self.base_url = settings.ollama_host.rstrip("/")
        self.timeout = settings.ollama_timeout

    def _client(self, timeout: Optional[float] = None) -> httpx.AsyncClient:
        """Create a configured AsyncClient."""
        return httpx.AsyncClient(timeout=timeout if timeout is not None else self.timeout)

    # ------------------------------------------------------------------
    # Health / version
    # ------------------------------------------------------------------
    async def check_health(self) -> dict:
        """Check if Ollama is running and return a rich status payload."""
        result = {
            "healthy": False,
            "status": "unhealthy",
            "message": "",
            "version": None,
            "model_count": 0,
        }
        try:
            async with self._client() as client:
                response = await client.get(f"{self.base_url}/api/tags")
                if response.status_code != 200:
                    result["message"] = f"Unexpected status: {response.status_code}"
                    return result

                models = response.json().get("models", [])
                version_resp = await client.get(f"{self.base_url}/api/version")

            result.update(
                healthy=True,
                status="healthy",
                message="Ollama is running",
                model_count=len(models),
            )
            if version_resp.status_code == 200:
                result["version"] = version_resp.json().get("version")
            return result
        except httpx.ConnectError:
            result["message"] = "Cannot connect to Ollama. Is it running?"
        except httpx.TimeoutException:
            result["message"] = "Connection to Ollama timed out"
        except Exception as exc:  # noqa: BLE001 - surface any transport issue
            result["message"] = str(exc)
        return result

    async def version(self) -> Optional[str]:
        """Return the Ollama server version, if reachable."""
        try:
            async with self._client(timeout=10) as client:
                response = await client.get(f"{self.base_url}/api/version")
                response.raise_for_status()
                return response.json().get("version")
        except Exception:  # noqa: BLE001
            return None

    # ------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------
    async def list_models(self) -> list:
        """List all available (downloaded) models."""
        async with self._client() as client:
            response = await client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            return response.json().get("models", [])

    async def running_models(self) -> list:
        """List models currently loaded in memory."""
        try:
            async with self._client(timeout=10) as client:
                response = await client.get(f"{self.base_url}/api/ps")
                response.raise_for_status()
                return response.json().get("models", [])
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _error_message(response: httpx.Response) -> str:
        """Extract the Ollama error text from a failed response."""
        try:
            detail = response.json().get("error")
        except Exception:  # noqa: BLE001 - body may not be JSON
            detail = None
        return detail or f"Ollama returned HTTP {response.status_code}"

    async def load_model(self, name: str, keep_alive: str | int = "30m") -> dict:
        """Preload a model into memory so the first real request is instant.

        Ollama has no dedicated load endpoint: an empty-prompt ``/api/generate``
        materialises the weights and keeps them resident for ``keep_alive``.
        Embedding-only models reject generate, so they are warmed through
        ``/api/embed`` instead.
        """
        # Loading large weights off disk can take minutes.
        async with self._client(timeout=max(self.timeout, 600)) as client:
            response = await client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": name,
                    "prompt": "",
                    "stream": False,
                    "keep_alive": keep_alive,
                },
            )
            if response.status_code == 200:
                payload = response.json()
                return {
                    "done_reason": payload.get("done_reason"),
                    "endpoint": "/api/generate",
                }

            message = self._error_message(response)
            if "does not support" not in message.lower():
                raise RuntimeError(message)

            embed = await client.post(
                f"{self.base_url}/api/embed",
                json={"model": name, "input": "warmup", "keep_alive": keep_alive},
            )
            if embed.status_code == 200:
                return {"done_reason": "load", "endpoint": "/api/embed"}
            raise RuntimeError(self._error_message(embed))

    async def unload_model(self, name: str) -> dict:
        """Unload a model from memory (equivalent to ``ollama stop``)."""
        async with self._client(timeout=60) as client:
            response = await client.post(
                f"{self.base_url}/api/generate",
                json={"model": name, "keep_alive": 0, "stream": False},
            )
            if response.status_code != 200:
                raise RuntimeError(self._error_message(response))
            return {"done_reason": response.json().get("done_reason")}

    async def get_model_details(self, name: str) -> Optional[dict]:
        """Get details for a specific model from the local tags list."""
        models = await self.list_models()
        for model in models:
            model_name = model.get("name", "")
            if model_name == name or model_name.startswith(f"{name}:") or name in model_name:
                return model
        return None

    async def pull_model(self, name: str) -> AsyncGenerator[dict, None]:
        """Pull a model from the library, yielding parsed progress objects."""
        async with self._client() as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/pull",
                json={"name": name, "stream": True},
                follow_redirects=True,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        yield json.loads(line)
                    except ValueError:
                        yield {"status": line}
    async def delete_model(self, name: str) -> bool:
        """Delete a model."""
        async with self._client() as client:
            response = await client.request(
                "DELETE", f"{self.base_url}/api/delete", json={"name": name}
            )
            return response.status_code == 200

    async def duplicate_model(self, source: str, destination: str) -> bool:
        """Duplicate a model (copy locally)."""
        async with self._client() as client:
            response = await client.post(
                f"{self.base_url}/api/copy",
                json={"source": source, "destination": destination},
            )
            return response.status_code in (200, 201)

    async def show_info(self, name: str) -> dict:
        """Show detailed model information."""
        async with self._client() as client:
            response = await client.post(f"{self.base_url}/api/show", json={"name": name})
            response.raise_for_status()
            return response.json()

    async def create_model(self, name: str, modelfile: str) -> bool:
        """Create a model from a Modelfile.

        Ollama streams NDJSON for /api/create, so the body must be consumed
        as a stream rather than parsed as a single JSON document.
        """
        async with self._client() as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/create",
                json={"name": name, "modelfile": modelfile, "stream": True},
                follow_redirects=True,
            ) as response:
                if response.status_code not in (200, 201):
                    return False
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        payload = json.loads(line)
                    except ValueError:
                        continue
                    if payload.get("error"):
                        raise RuntimeError(payload["error"])
                return True

    # ------------------------------------------------------------------
    # Chat / generate / embeddings
    # ------------------------------------------------------------------
    async def chat(
        self,
        model: str,
        messages: list,
        stream: bool = True,
        options: Optional[dict] = None,
        think: Optional[bool] = None,
    ) -> AsyncGenerator[dict, None]:
        """Chat with a model, yielding parsed streamed response objects."""
        payload = {"model": model, "messages": messages, "stream": stream}
        if options:
            payload["options"] = options
        if think is not None:
            payload["think"] = think

        async with self._client() as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
                follow_redirects=True,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        yield json.loads(line)
                    except ValueError:
                        continue

    async def chat_non_streaming(
        self,
        model: str,
        messages: list,
        options: Optional[dict] = None,
        think: Optional[bool] = None,
    ) -> dict:
        """Chat with a model without streaming."""
        payload = {"model": model, "messages": messages, "stream": False}
        if options:
            payload["options"] = options
        if think is not None:
            payload["think"] = think

        async with self._client() as client:
            response = await client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            return response.json()

    async def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        template: Optional[str] = None,
        context: Optional[list] = None,
        stream: bool = True,
        options: Optional[dict] = None,
        think: Optional[bool] = None,
    ) -> AsyncGenerator[dict, None]:
        """Generate text using a model, yielding parsed streamed objects."""
        payload = {"model": model, "prompt": prompt, "stream": stream}
        if system:
            payload["system"] = system
        if template:
            payload["template"] = template
        if context is not None:
            payload["context"] = context
        if options:
            payload["options"] = options
        if think is not None:
            payload["think"] = think

        async with self._client() as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/generate",
                json=payload,
                follow_redirects=True,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        yield json.loads(line)
                    except ValueError:
                        continue

    async def embeddings(self, model: str, text: str) -> dict:
        """Generate embeddings for a text."""
        async with self._client() as client:
            response = await client.post(
                f"{self.base_url}/api/embed", json={"model": model, "input": text}
            )
            response.raise_for_status()
            return response.json()

    # ------------------------------------------------------------------
    # System information
    # ------------------------------------------------------------------
    @staticmethod
    def _memory_info() -> dict:
        """Best-effort memory usage probe without extra dependencies."""
        info = {"memory_total": 0, "memory_used": 0, "memory_available": 0}
        try:
            if os.path.exists("/proc/meminfo"):
                values = {}
                with open("/proc/meminfo", "r", encoding="utf-8") as handle:
                    for line in handle:
                        key, _, rest = line.partition(":")
                        values[key.strip()] = int(rest.strip().split()[0]) * 1024
                total = values.get("MemTotal", 0)
                available = values.get("MemAvailable", values.get("MemFree", 0))
                info.update(
                    memory_total=total,
                    memory_available=available,
                    memory_used=max(total - available, 0),
                )
            else:  # pragma: no cover - non-Linux fallback
                page_size = os.sysconf("SC_PAGE_SIZE")
                total = os.sysconf("SC_PHYS_PAGES") * page_size
                info.update(memory_total=total, memory_available=0, memory_used=0)
        except Exception:  # noqa: BLE001
            pass
        return info

    @staticmethod
    def _pci_gpu_name(slot: Optional[str], vendor: str, card: str) -> str:
        """Resolve a friendly PCI GPU name via lspci, falling back to a generic label."""
        if slot and shutil.which("lspci"):
            try:
                output = subprocess.run(
                    ["lspci", "-mm", "-s", slot],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                line = output.stdout.strip().splitlines()[0] if output.stdout.strip() else ""
                if line:
                    fields = shlex.split(line)
                    # lspci -mm: slot, class, vendor, device, svendor, sdevice, ...
                    if len(fields) >= 4 and fields[2] and fields[3]:
                        vendor_label = fields[2]
                        if "Advanced Micro Devices" in vendor_label:
                            vendor_label = "AMD"
                        elif "NVIDIA" in vendor_label:
                            vendor_label = "NVIDIA"
                        elif "Intel" in vendor_label:
                            vendor_label = "Intel"
                        return f"{vendor_label} {fields[3]}".strip()
            except Exception:  # noqa: BLE001
                pass
        return f"{vendor} GPU ({card})"

    @staticmethod
    def _read_sysfs_int(path: str) -> Optional[int]:
        """Read an integer sysfs attribute, or None when it is unavailable."""
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return int(handle.read().strip())
        except (OSError, ValueError):
            return None

    @classmethod
    def _linux_drm_gpus(cls) -> list:
        """Detect GPUs through /sys/class/drm (AMD, Intel and other DRM drivers)."""
        gpus: list = []
        drm_root = "/sys/class/drm"
        if not os.path.isdir(drm_root):
            return gpus

        for card in sorted(os.listdir(drm_root)):
            if not re.fullmatch(r"card\d+", card):
                continue
            device_dir = os.path.join(drm_root, card, "device")
            try:
                with open(os.path.join(device_dir, "vendor"), "r", encoding="utf-8") as handle:
                    vendor_id = handle.read().strip().lower()
            except OSError:
                continue

            vendor = _PCI_GPU_VENDORS.get(vendor_id)
            if not vendor:
                continue

            slot = None
            try:
                with open(os.path.join(device_dir, "uevent"), "r", encoding="utf-8") as handle:
                    for line in handle:
                        if line.startswith("PCI_SLOT_NAME="):
                            slot = line.split("=", 1)[1].strip()
                            break
            except OSError:
                pass

            driver = None
            driver_link = os.path.join(device_dir, "driver")
            if os.path.exists(driver_link):
                driver = os.path.basename(os.path.realpath(driver_link)) or None

            vram_total = cls._read_sysfs_int(os.path.join(device_dir, "mem_info_vram_total"))
            vram_used = cls._read_sysfs_int(os.path.join(device_dir, "mem_info_vram_used"))
            gtt_total = cls._read_sysfs_int(os.path.join(device_dir, "mem_info_gtt_total"))
            gtt_used = cls._read_sysfs_int(os.path.join(device_dir, "mem_info_gtt_used"))

            # APUs expose a small VRAM carve-out and list the CPU cores they share.
            integrated = os.path.exists(os.path.join(device_dir, "local_cpulist")) or (
                vram_total is not None and 0 < vram_total < 1024**3
            )
            # On integrated GPUs the GTT pool is the RAM the kernel hands to the
            # GPU (amdgpu.gttsize / UMA frame buffer). That pool - not the tiny
            # VRAM carve-out - is what Ollama and other ROCm workloads fill up.
            unified = bool(integrated and gtt_total)
            if unified:
                memory_total, memory_used = gtt_total, gtt_used or 0
            else:
                memory_total, memory_used = vram_total, vram_used or 0

            gpus.append(
                {
                    "name": cls._pci_gpu_name(slot, vendor, card),
                    "vendor": vendor,
                    "driver": driver,
                    "pci_slot": slot,
                    "integrated": integrated,
                    "unified_memory": unified,
                    "memory_total_mb": round(vram_total / 1024**2) if vram_total else None,
                    "memory_total": memory_total,
                    "memory_used": memory_used,
                    "memory_free": max(memory_total - memory_used, 0)
                    if memory_total is not None
                    else None,
                    "vram_total": vram_total,
                    "vram_used": vram_used,
                    "gtt_total": gtt_total,
                    "gtt_used": gtt_used,
                }
            )
        return gpus

    @staticmethod
    def _gpu_memory_summary(gpus: list) -> dict:
        """Roll per-device GPU memory up into one summary for the UI."""
        total = sum((gpu.get("memory_total") or 0) for gpu in gpus)
        used = sum((gpu.get("memory_used") or 0) for gpu in gpus)
        shared = sum((gpu.get("gtt_total") or 0) for gpu in gpus)
        dedicated = sum((gpu.get("vram_total") or 0) for gpu in gpus)
        return {
            "total": total or None,
            "used": used or None,
            "free": max(total - used, 0) or None,
            "unified": any(gpu.get("unified_memory") for gpu in gpus),
            "shared_total": shared or None,
            "dedicated_total": dedicated or None,
        }

    @classmethod
    def _gpu_info(cls) -> Optional[dict]:
        """Detect NVIDIA, Apple Silicon or Linux DRM (AMD/Intel) GPUs."""
        if shutil.which("nvidia-smi"):
            try:
                output = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,memory.total,memory.used,memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                gpus = []
                for line in output.stdout.strip().splitlines():
                    if not line.strip():
                        continue
                    parts = [part.strip() for part in line.split(",")]
                    total = _mb_to_bytes(parts[1]) if len(parts) > 1 else None
                    used = _mb_to_bytes(parts[2]) if len(parts) > 2 else None
                    free = _mb_to_bytes(parts[3]) if len(parts) > 3 else None
                    gpus.append(
                        {
                            "name": parts[0],
                            "vendor": "NVIDIA",
                            "driver": "nvidia",
                            "memory_total_mb": round(total / 1024**2) if total else None,
                            "memory_total": total,
                            "memory_used": used,
                            "memory_free": free,
                            "vram_total": total,
                            "vram_used": used,
                            "integrated": False,
                            "unified_memory": False,
                        }
                    )
                if gpus:
                    return {
                        "count": len(gpus),
                        "devices": gpus,
                        "memory": cls._gpu_memory_summary(gpus),
                    }
            except Exception:  # noqa: BLE001
                pass

        if sys.platform == "darwin" and platform.machine() in ("arm64", "aarch64"):
            # Apple silicon uses unified memory: the GPU borrows system RAM.
            gpus = [
                {
                    "name": "Apple Silicon GPU",
                    "vendor": "Apple",
                    "driver": "metal",
                    "memory_total_mb": None,
                    "memory_total": None,
                    "memory_used": None,
                    "memory_free": None,
                    "integrated": True,
                    "unified_memory": True,
                }
            ]
            return {
                "count": 1,
                "devices": gpus,
                "memory": cls._gpu_memory_summary(gpus),
            }

        gpus = cls._linux_drm_gpus()
        if gpus:
            return {
                "count": len(gpus),
                "devices": gpus,
                "memory": cls._gpu_memory_summary(gpus),
            }
        return None

    async def system_info(self) -> dict:
        """Aggregate dashboard system information."""
        health = await self.check_health()
        models = await self.list_models() if health["healthy"] else []
        running = await self.running_models() if health["healthy"] else []
        disk = {}
        try:
            usage = shutil.disk_usage(os.path.expanduser("~"))
            disk = {"total": usage.total, "used": usage.used, "free": usage.free}
        except Exception:  # noqa: BLE001
            pass

        gpu_info = self._gpu_info()
        # Ollama reports size_vram per running model; it is the share of GPU
        # memory (VRAM or, on APUs, the shared GTT pool) the models occupy.
        if gpu_info and running:
            used_by_ollama = sum(int(model.get("size_vram") or 0) for model in running)
            gpu_info["ollama"] = {
                "models": len(running),
                "memory_used": used_by_ollama or None,
            }

        payload = {
            "status": health["status"],
            "healthy": health["healthy"],
            "message": health["message"],
            "ollama_host": self.base_url,
            "ollama_version": health.get("version"),
            "model_count": len(models),
            "running_models": running,
            "gpuInfo": gpu_info,
            "disk": disk,
            # Dashboard configuration so the UI can render without a second call.
            "dashboard_version": settings.dashboard_version,
            "dashboard_author": settings.dashboard_author,
            "dashboard_port": settings.server_port,
            "timeout": self.timeout,
        }
        payload.update(self._memory_info())
        return payload


ollama_service = OllamaService()
