/**
 * Dashboard Page Controller
 * Handles health polling, model stats, and recent models rendering.
 */

(function () {
  "use strict";

  // ---- DOM References ----
  const healthStatusEl = document.getElementById("healthStatus");
  const modelCountEl = document.getElementById("modelCount");
  const gpuStatusEl = document.getElementById("gpuStatus");
  const gpuDetailEl = document.getElementById("gpuDetail");
  const ramUsageEl = document.getElementById("ramUsage");
  const recentModelsEl = document.getElementById("recentModels");
  const connectionStatusEl = document.getElementById("connectionStatus");
  const statusDotEl = connectionStatusEl?.querySelector(".status-dot");
  const statusTextEl = connectionStatusEl?.querySelector(".status-text");

  // ---- State ----
  let healthInterval = null;
  let isHealthy = false;

  // ---- Helpers ----
  function updateConnectionStatus(healthy) {
    if (!connectionStatusEl || !statusDotEl || !statusTextEl) return;
    isHealthy = healthy;
    statusDotEl.classList.toggle("connected", healthy);
    statusDotEl.classList.toggle("disconnected", !healthy);
    statusTextEl.textContent = healthy ? "Connected" : "Disconnected";
  }

  function renderRecentModels(models) {
    if (!recentModelsEl) return;
    if (!models || models.length === 0) {
      recentModelsEl.innerHTML =
        '<p class="text-muted" style="text-align:center;padding:2rem;">No models installed. <a href="/models">Pull a model</a> to get started.</p>';
      return;
    }
    const display = models.slice(0, 4);
    recentModelsEl.innerHTML = display
      .map(
        (m) => `
      <div class="model-card" onclick="appNavigate('/models')">
        <div class="model-card-header">
          <div>
            <h3>${utils.escapeHtml(m.name)}</h3>
            <p class="model-id">${m.id?.substring(0, 12)}...</p>
          </div>
          <span class="model-size">${utils.formatFileSize(m.size)}</span>
        </div>
        <div class="model-card-footer">
          <span class="model-tags">
            ${m.tags?.map((t) => `<span class="model-tag">${utils.escapeHtml(t)}</span>`).join("") || ""}
          </span>
        </div>
      </div>
    `
      )
      .join("");
  }

  // ---- API Calls ----
  async function checkHealth() {
    if (!healthStatusEl) return;
    healthStatusEl.innerHTML =
      '<div class="spinner" style="width:16px;height:16px;"></div>';
    try {
      const res = await ollamaClient.health();
      if (res.healthy) {
        healthStatusEl.textContent = "Healthy";
        healthStatusEl.style.color = "var(--color-success)";
        updateConnectionStatus(true);
      } else {
        healthStatusEl.textContent = "Unhealthy";
        healthStatusEl.style.color = "var(--color-warning)";
        updateConnectionStatus(false);
      }
    } catch (err) {
      healthStatusEl.textContent = "Offline";
      healthStatusEl.style.color = "var(--color-danger)";
      updateConnectionStatus(false);
      utils.toast("Ollama is offline. Please check your connection.", "error");
    }
  }

  async function loadModelCount() {
    if (!modelCountEl) return;
    try {
      const models = await ollamaClient.models();
      modelCountEl.textContent = models?.length ?? 0;
    } catch {
      modelCountEl.textContent = "-";
    }
  }

  async function loadSystemInfo() {
    if (!gpuStatusEl || !ramUsageEl) return;
    try {
      const info = await ollamaClient.system();
      if (info) {
        // GPU
        if (info.gpuInfo) {
          if (info.gpuInfo.count > 0) {
            gpuStatusEl.textContent = "Available";
            gpuStatusEl.style.color = "var(--color-success)";
          } else {
            gpuStatusEl.textContent = "CPU Only";
            gpuStatusEl.style.color = "var(--color-warning)";
          }
          const devices = (info.gpuInfo.devices || []).map((d) => d.name).filter(Boolean);
          if (devices.length) gpuStatusEl.title = devices.join(", ");
          // GPU memory pool (VRAM, or the shared UMA pool on integrated GPUs).
          const gpuMemory = info.gpuInfo.memory;
          if (gpuDetailEl) {
            if (gpuMemory && gpuMemory.total) {
              gpuDetailEl.textContent =
                (gpuMemory.unified ? "Shared " : "") +
                utils.formatFileSize(gpuMemory.total) +
                " · " +
                utils.formatFileSize(gpuMemory.used || 0) +
                " used";
              gpuDetailEl.title =
                "GPU memory: " + utils.formatFileSize(gpuMemory.used || 0) + " of " +
                utils.formatFileSize(gpuMemory.total) + " in use";
            } else {
              gpuDetailEl.textContent = "Auto-detected";
            }
          }
        } else {
          gpuStatusEl.textContent = "Unknown";
          gpuStatusEl.style.color = "var(--color-muted)";
        }
        // RAM
        const used = info.memory_used ?? info.memoryUsage ?? 0;
        const total = info.memory_total ?? info.memoryTotal ?? 0;
        if (total > 0) {
          const pct = Math.round((used / total) * 100);
          ramUsageEl.textContent = `${utils.formatFileSize(used)} / ${utils.formatFileSize(total)}`;
          ramUsageEl.title = `${pct}% used`;
        } else {
          ramUsageEl.textContent = "-";
        }
      }
    } catch {
      gpuStatusEl.textContent = "-";
      ramUsageEl.textContent = "-";
    }
  }

  async function loadRecentModels() {
    try {
      const models = await ollamaClient.models();
      renderRecentModels(models);
    } catch {
      recentModelsEl.innerHTML =
        '<p class="text-muted" style="text-align:center;padding:2rem;">Failed to load models.</p>';
    }
  }

  // ---- Polling ----
  function startHealthPolling(intervalMs) {
    stopHealthPolling();
    checkHealth(); // initial
    healthInterval = setInterval(checkHealth, intervalMs || 30000);
  }

  function stopHealthPolling() {
    if (healthInterval) {
      clearInterval(healthInterval);
      healthInterval = null;
    }
  }

  // ---- Refresh ----
  async function refreshDashboard() {
    await Promise.allSettled([checkHealth(), loadModelCount(), loadSystemInfo(), loadRecentModels()]);
    startHealthPolling(30000);
  }

  // ---- Boot ----
  async function init() {
    await refreshDashboard();
  }

  // ---- Expose globals (called from template onclick) ----
  window.checkHealth = checkHealth;
  window.refreshDashboard = refreshDashboard;

  // ---- Kick off ----
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
