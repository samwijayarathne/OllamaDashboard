/**
 * app.js — Shared application layer.
 *
 * Defines the `ollamaClient` façade used by every page controller, plus the
 * shell wiring (sidebar, refresh button, host label, connection indicator).
 * Loaded on every page right after utils.js.
 */

(function () {
  "use strict";

  const BASE = "/api";

  // ─────────────── Low level helpers ───────────────

  async function request(path, options) {
    const response = await fetch(BASE + path, options);
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = await response.json();
        detail = body.detail || body.error || detail;
      } catch (_) {
        /* non-JSON error body */
      }
      const error = new Error(detail || "Request failed");
      error.status = response.status;
      throw error;
    }
    if (response.status === 204) return null;
    return response.json();
  }

  function jsonInit(method, body) {
    return {
      method,
      headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    };
  }

  /**
   * POST that consumes an SSE response, dispatching each JSON event.
   * Calls onEvent(payload) per event and onEvent(null) on the [DONE] marker.
   */
  async function streamSse(path, body, onEvent, signal) {
    const response = await fetch(BASE + path, { ...jsonInit("POST", body), signal });

    if (!response.ok) {
      let detail = response.statusText;
      try {
        const errBody = await response.json();
        detail = errBody.detail || errBody.error || detail;
      } catch (_) {
        /* ignore */
      }
      throw new Error(detail || "Streaming request failed");
    }
    if (!response.body) throw new Error("Streaming is not supported by this browser");

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const line = frame.trim();
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload) continue;
        if (payload === "[DONE]") {
          onEvent(null);
          continue;
        }
        try {
          onEvent(JSON.parse(payload));
        } catch (_) {
          /* ignore malformed frame */
        }
      }
    }
  }
  // ─────────────── Model normalisation ───────────────

  function normaliseModel(raw) {
    const details = raw.details || {};
    const tags = [details.family, details.parameter_size, details.quantization_level]
      .filter(Boolean)
      .map(String);
    return {
      name: raw.name || raw.model || "unknown",
      id: raw.digest || raw.id || "",
      size: raw.size || 0,
      modified_at: raw.modified_at || null,
      tags,
      details,
      capabilities: raw.capabilities || [],
      raw,
    };
  }

  function describePull(payload) {
    if (payload.status && payload.total && payload.completed !== undefined) {
      const pct = Math.min(100, Math.round((payload.completed / payload.total) * 100));
      return payload.status + " — " + pct + "%";
    }
    return payload.status || "working...";
  }

  /** Treat both `{healthy: true}` and `{status: "healthy"}` payloads as reachable. */
  function isHealthy(payload) {
    if (!payload) return false;
    if (payload.healthy === true) return true;
    return String(payload.status || "").toLowerCase() === "healthy";
  }

  // ─────────────── API façade ───────────────

  const ollamaClient = {
    async health() {
      try {
        const data = await request("/health");
        return {
          healthy: isHealthy(data),
          status: data.status || (isHealthy(data) ? "healthy" : "unhealthy"),
          message: data.message || "",
          version: data.version || null,
          model_count: data.model_count || 0,
        };
      } catch (error) {
        return { healthy: false, status: "offline", message: error.message, version: null };
      }
    },

    async models() {
      const data = await request("/models");
      const list = Array.isArray(data) ? data : data.models || [];
      return list.map(normaliseModel);
    },

    async modelInfo(name) {
      return request("/models/" + encodeURIComponent(name));
    },

    async running() {
      const data = await request("/ps");
      return data.models || [];
    },

    async unloadModel(name) {
      return request("/models/unload", jsonInit("POST", { name }));
    },

    async loadModel(name, keepAlive) {
      return request(
        "/models/load",
        jsonInit("POST", { name, keep_alive: keepAlive === undefined ? null : keepAlive })
      );
    },

    async system() {
      return request("/system");
    },

    async version() {
      return request("/version");
    },

    async info() {
      return request("/info");
    },

    // ─────────────── Image generation (stable-diffusion.cpp) ───────────────

    async imageStatus() {
      return request("/image/status");
    },

    async imageGenerate(payload) {
      return request("/image/generate", jsonInit("POST", payload));
    },

    async imageOutputs() {
      const data = await request("/image/outputs");
      return data.images || [];
    },

    async deleteImageOutput(filename) {
      return request("/image/outputs/" + encodeURIComponent(filename), {
        method: "DELETE",
      });
    },

    async stopImageServer() {
      return request("/image/server/stop", jsonInit("POST", {}));
    },

    // ─────────────── Video generation (stable-diffusion.cpp vid_gen) ───────────────

    async videoStatus() {
      return request("/video/status");
    },

    async videoModels() {
      return request("/video/models");
    },

    async videoGenerate(payload) {
      return request("/video/generate", jsonInit("POST", payload));
    },

    async videoJobs() {
      const data = await request("/video/jobs");
      return data.jobs || [];
    },

    async videoJob(jobId) {
      return request("/video/jobs/" + encodeURIComponent(jobId));
    },

    async cancelVideoJob(jobId) {
      return request("/video/jobs/" + encodeURIComponent(jobId) + "/cancel", jsonInit("POST", {}));
    },

    async videoOutputs() {
      const data = await request("/video/outputs");
      return data.videos || [];
    },

    async deleteVideoOutput(filename) {
      return request("/video/outputs/" + encodeURIComponent(filename), {
        method: "DELETE",
      });
    },

    async stopVideoServer() {
      return request("/video/server/stop", jsonInit("POST", {}));
    },

    async videoDownloads() {
      return request("/video/downloads");
    },

    async startVideoDownload(packId) {
      return request("/video/downloads", jsonInit("POST", { pack_id: packId }));
    },

    async cancelVideoDownload(jobId) {
      return request(
        "/video/downloads/" + encodeURIComponent(jobId) + "/cancel",
        jsonInit("POST", {})
      );
    },

    /** Pull a model, calling onStatus(text, payload) for each progress event. */
    async pull(name, onStatus) {
      await streamSse("/models/pull", { name }, (payload) => {
        if (!payload) return;
        if (payload.error) throw new Error(payload.error);
        if (onStatus) onStatus(describePull(payload), payload);
      });
    },

    async deleteModel(name) {
      return request("/models/" + encodeURIComponent(name), { method: "DELETE" });
    },

    async copyModel(source, destination) {
      return request("/models/copy", jsonInit("POST", { source, destination }));
    },

    async createModel(name, modelfile, onStatus) {
      if (onStatus) onStatus("Creating model...");
      const result = await request("/models/create", jsonInit("POST", { name, modelfile }));
      if (onStatus) onStatus("Model created");
      return result;
    },

    /** Stream a chat completion using callbacks + an optional AbortSignal. */
    chat({ model, messages, options, onChunk, onThinking, onDone, onError, signal }) {
      streamSse("/chat", { model, messages, options, stream: true }, (payload) => {
        if (payload === null) {
          if (onDone) onDone();
          return;
        }
        if (payload.error) {
          if (onError) onError(new Error(payload.error));
          return;
        }
        const message = payload.message || {};
        if (message.thinking && onThinking) onThinking(message.thinking, payload);
        if (message.content && onChunk) onChunk(message.content, payload);
        if (payload.done && onDone) onDone(payload);
      }, signal).catch((error) => {
        if (error.name !== "AbortError" && onError) onError(error);
      });
    },
  };

  // ─────────────── Shell wiring ───────────────

  function initShell() {
    const sidebar = document.getElementById("sidebar");
    const menuBtn = document.getElementById("mobileMenuBtn");
    const sidebarToggle = document.getElementById("sidebarToggle");

    function toggleSidebar() {
      if (sidebar) sidebar.classList.toggle("open");
    }
    if (menuBtn) menuBtn.addEventListener("click", toggleSidebar);
    if (sidebarToggle) sidebarToggle.addEventListener("click", toggleSidebar);

    // Close the mobile sidebar when tapping outside of it.
    document.addEventListener("click", (event) => {
      if (!sidebar || !sidebar.classList.contains("open")) return;
      if (sidebar.contains(event.target)) return;
      if (menuBtn && menuBtn.contains(event.target)) return;
      sidebar.classList.remove("open");
    });

    // Global refresh button — only refresh the page currently on screen.
    const refreshBtn = document.getElementById("refreshBtn");
    if (refreshBtn) {
      refreshBtn.addEventListener("click", () => {
        document.dispatchEvent(new CustomEvent("app:refresh"));
        const active =
          (window.appRouter && window.appRouter.current()) || location.pathname;
        if (active === "/" && typeof window.refreshDashboard === "function") {
          window.refreshDashboard();
        } else if (active === "/models" && typeof window.loadModels === "function") {
          window.loadModels();
        } else if (active === "/images" && typeof window.refreshImages === "function") {
          window.refreshImages();
        } else if (active === "/videos" && typeof window.refreshVideos === "function") {
          window.refreshVideos();
        } else if (active === "/system" && typeof window.refreshSystem === "function") {
          window.refreshSystem();
        }
      });
    }

    enhanceModalDismissal();
    refreshConnectionStatus();
    setInterval(refreshConnectionStatus, 30000);
  }

  /** Close any `.modal-overlay` when its backdrop or a `.modal-close` is clicked. */
  function enhanceModalDismissal() {
    document.querySelectorAll(".modal-overlay").forEach((overlay) => {
      overlay.addEventListener("click", (event) => {
        if (event.target === overlay) overlay.classList.remove("active");
      });
      overlay.querySelectorAll(".modal-close").forEach((button) => {
        button.addEventListener("click", () => overlay.classList.remove("active"));
      });
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        document.querySelectorAll(".modal-overlay.active").forEach((overlay) => {
          overlay.classList.remove("active");
        });
      }
    });
  }

  /** Update the sidebar dot and host label from live server data. */
  async function refreshConnectionStatus() {
    const status = document.getElementById("connectionStatus");
    const dot = status && status.querySelector(".status-dot");
    const text = status && status.querySelector(".status-text");

    try {
      const info = await ollamaClient.system();
      const healthy = isHealthy(info);

      if (dot) {
        dot.classList.toggle("connected", healthy);
        dot.classList.toggle("disconnected", !healthy);
      }
      if (text) {
        text.textContent = healthy
          ? "Connected" + (info.ollama_version ? " · v" + info.ollama_version : "")
          : "Disconnected";
      }

      const host = document.getElementById("ollamaHost");
      if (host && info.ollama_host) {
        const label = host.querySelector("span");
        if (label) label.textContent = info.ollama_host.replace(/^https?:\/\//, "");
      }
    } catch (_) {
      if (dot) {
        dot.classList.remove("connected");
        dot.classList.add("disconnected");
      }
      if (text) text.textContent = "Disconnected";
    }
  }

  // ─────────────── Bootstrap ───────────────

  window.ollamaClient = ollamaClient;
  window.ollamaStreamSse = streamSse;
  window.refreshConnectionStatus = refreshConnectionStatus;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initShell);
  } else {
    initShell();
  }
})();


