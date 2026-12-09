/**
 * System Page Controller
 * Renders health, connection, configuration and resource information.
 */

(function () {
  "use strict";

  const healthStatusEl = document.getElementById("healthStatus");
  const hostValueEl = document.getElementById("hostValue");
  const portValueEl = document.getElementById("portValue");
  const protocolValueEl = document.getElementById("protocolValue");
  const serverHostEl = document.getElementById("serverHost");
  const serverPortEl = document.getElementById("serverPort");
  const timeoutValueEl = document.getElementById("timeoutValue");
  const versionValueEl = document.getElementById("versionValue");
  const modelCountValueEl = document.getElementById("modelCountValue");
  const memoryValueEl = document.getElementById("memoryValue");
  const memoryBarEl = document.getElementById("memoryBar");
  const diskValueEl = document.getElementById("diskValue");
  const diskBarEl = document.getElementById("diskBar");
  const gpuValueEl = document.getElementById("gpuValue");
  const gpuMemoryEl = document.getElementById("gpuMemoryDetails");
  const runningModelsEl = document.getElementById("runningModels");

  function setText(el, value) {
    if (el) el.textContent = value;
  }

  /** Treat both `{healthy: true}` and `{status: "healthy"}` payloads as reachable. */
  function isHealthy(info) {
    if (!info) return false;
    if (info.healthy === true) return true;
    return String(info.status || "").toLowerCase() === "healthy";
  }

  /** Split an Ollama host URL into its port and protocol parts. */
  function parseHost(value) {
    if (!value) return {};
    try {
      const url = new URL(value);
      const defaultPort = url.protocol === "https:" ? "443" : "80";
      return {
        port: url.port || defaultPort,
        protocol: url.protocol.replace(":", "").toUpperCase(),
      };
    } catch (_) {
      return {};
    }
  }

  function renderHealth(info) {
    if (!healthStatusEl) return;
    const healthy = isHealthy(info);
    const detail =
      info.message || (healthy ? "Ollama is running" : "Cannot reach the Ollama server");
    healthStatusEl.innerHTML =
      '<span class="status-dot ' + (healthy ? "connected" : "disconnected") + '"></span>' +
      "<p><strong>" + (healthy ? "Healthy" : "Unhealthy") + "</strong> — " +
      utils.escapeHTML(detail) + "</p>";
    healthStatusEl.style.color = healthy ? "var(--success)" : "var(--error)";
  }

  function renderMemory(info) {
    const used = info.memory_used || 0;
    const total = info.memory_total || 0;
    if (!total) {
      setText(memoryValueEl, "-");
      return;
    }
    const pct = Math.min(100, Math.round((used / total) * 100));
    setText(memoryValueEl, utils.formatFileSize(used) + " / " + utils.formatFileSize(total) + " (" + pct + "%)");
    if (memoryBarEl) memoryBarEl.style.width = pct + "%";
  }

  function renderDisk(info) {
    const disk = info.disk || {};
    if (!disk.total) {
      setText(diskValueEl, "-");
      return;
    }
    const pct = Math.min(100, Math.round((disk.used / disk.total) * 100));
    setText(diskValueEl, utils.formatFileSize(disk.used) + " / " + utils.formatFileSize(disk.total) + " (" + pct + "%)");
    if (diskBarEl) diskBarEl.style.width = pct + "%";
  }

  function renderGpu(info) {
    const gpu = info.gpuInfo;
    if (!gpu || !gpu.count || !(gpu.devices || []).length) {
      setText(gpuValueEl, "Not detected (CPU only)");
      if (gpuMemoryEl) gpuMemoryEl.innerHTML = "";
      return;
    }
    const devices = gpu.devices
      .map((d) => {
        const name = d.name || d.vendor || "GPU";
        // Integrated GPUs share system RAM, so a dedicated VRAM figure is misleading.
        const vram =
          d.memory_total_mb && !d.integrated
            ? " · " + utils.formatFileSize(d.memory_total_mb * 1024 * 1024) + " VRAM"
            : "";
        const shared = d.integrated ? " (shared memory)" : "";
        return name + vram + shared;
      })
      .join(", ");
    setText(gpuValueEl, devices);
    renderGpuMemory(gpu, info.running_models);
  }

  /** Build a chip showing a headline figure plus what it measures. */
  function gpuChip(value, label) {
    return (
      '<span class="gpu-chip"><strong>' +
      utils.escapeHTML(value) +
      "</strong> " +
      utils.escapeHTML(label) +
      "</span>"
    );
  }

  /**
   * Render the GPU memory breakdown: pool size/allocation, dedicated VRAM,
   * free space and how much of it Ollama's loaded models occupy.
   * On integrated GPUs the pool is the RAM assigned to the GPU (UMA/GTT).
   */
  function renderGpuMemory(gpu, runningModels) {
    if (!gpuMemoryEl) return;
    const ollamaInfo = gpu.ollama || null;
    const loadedCount =
      (runningModels || []).length || (ollamaInfo ? ollamaInfo.models || 0 : 0);
    const ollamaUsed =
      (ollamaInfo && ollamaInfo.memory_used) ||
      (runningModels || []).reduce((sum, m) => sum + (m.size_vram || 0), 0);

    const blocks = (gpu.devices || []).map((d) => {
      const name = d.name || d.vendor || "GPU";
      const total = d.memory_total || 0;
      const used = d.memory_used || 0;
      const free = d.memory_free != null ? d.memory_free : Math.max(total - used, 0);
      const pct = total > 0 ? Math.min(100, Math.round((used / total) * 100)) : 0;

      const tags = [];
      if (d.unified_memory) tags.push("UMA · shared with CPU");
      else if (d.integrated) tags.push("integrated");
      else tags.push("dedicated");
      if (d.driver) tags.push(d.driver);

      let html =
        '<div class="gpu-device">' +
        '<div class="gpu-device-head">' +
        '<span class="gpu-device-name">' + utils.escapeHTML(name) + "</span>" +
        '<span class="gpu-device-tag">' + utils.escapeHTML(tags.join(" · ")) + "</span>" +
        "</div>";

      if (total > 0) {
        const label = d.unified_memory ? "GPU memory (UMA)" : "GPU memory";
        html +=
          '<div class="info-item gpu-device-row">' +
          '<span class="info-label">' + label + "</span>" +
          '<span class="info-value">' +
          utils.formatFileSize(used) + " / " + utils.formatFileSize(total) +
          " (" + pct + "%)</span>" +
          "</div>" +
          '<div class="meter"><div class="meter-fill" style="width:' + pct + '%"></div></div>';
      }

      const chips = [];
      if (d.unified_memory && d.gtt_total) {
        chips.push(gpuChip(utils.formatFileSize(d.gtt_total), "shared with CPU (UMA)"));
      }
      if (d.vram_total && (!d.unified_memory || d.vram_total < total)) {
        chips.push(gpuChip(utils.formatFileSize(d.vram_total), "dedicated VRAM"));
      }
      if (total > 0) {
        chips.push(gpuChip(utils.formatFileSize(free), "free"));
      }
      if (loadedCount > 0) {
        chips.push(
          gpuChip(
            utils.formatFileSize(ollamaUsed),
            "in " + loadedCount + (loadedCount === 1 ? " loaded model" : " loaded models")
          )
        );
      }
      if (chips.length) {
        html += '<div class="gpu-memory-chips">' + chips.join("") + "</div>";
      }
      if (d.unified_memory) {
        html +=
          '<p class="gpu-note">Shared pool size is the RAM the system assigns to the GPU' +
          " (amdgpu.gttsize / UMA frame buffer); models are loaded into this pool.</p>";
      }
      return html + "</div>";
    });

    gpuMemoryEl.innerHTML = blocks.join("");
  }

  function renderRunning(models) {
    if (!runningModelsEl) return;
    if (!models || models.length === 0) {
      runningModelsEl.innerHTML = '<p class="text-muted">No models currently loaded.</p>';
      return;
    }
    runningModelsEl.innerHTML = models
      .map((m) => {
        const name = m.name || m.model || "unknown";
        const safeName = utils.escapeHTML(name);
        const size = m.size ? utils.formatFileSize(m.size) : "";
        const vram = m.size_vram ? " · VRAM " + utils.formatFileSize(m.size_vram) : "";
        return (
          '<div class="running-model">' +
          '<div class="running-model-head">' +
          '<span class="running-model-name">' + safeName + "</span>" +
          '<button class="btn btn-sm btn-stop" type="button"' +
          ' onclick="window.stopRunningModel(this, \'' + safeName + '\')"' +
          ' aria-label="Stop ' + safeName + '"' +
          ' title="Stop ' + safeName + ' (unload from memory)">' +
          '<i class="fa-solid fa-stop"></i></button>' +
          "</div>" +
          '<span class="running-model-meta">' + size + vram + "</span>" +
          "</div>"
        );
      })
      .join("");
  }

  /** Stop (unload) a running model straight from the system overview. */
  async function stopRunningModel(button, name) {
    if (!name || (button && button.disabled)) return;
    if (button) {
      button.disabled = true;
      button.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i>';
    }
    try {
      await ollamaClient.unloadModel(name);
      utils.toast(`Model "${name}" stopped`, "success");
    } catch (err) {
      utils.toast(err.message || "Failed to stop the model", "error");
    } finally {
      await refreshSystem();
    }
  }

  async function refreshSystem() {
    let info = null;
    let health = null;

    try {
      info = await ollamaClient.system();
    } catch (err) {
      utils.toast(err.message || "Failed to load system information", "error");
    }
    // Only ask for health when /api/system could not answer, so a single
    // slow probe can never produce a contradictory "unhealthy" report.
    if (!info) {
      health = await ollamaClient.health();
    }

    const merged = { ...(health || {}), ...(info || {}) };
    const healthy = isHealthy(info) || isHealthy(health);
    const host = merged.ollama_host || "";
    const parsed = parseHost(host);

    renderHealth({ ...merged, healthy });
    setText(hostValueEl, host || "-");
    setText(portValueEl, parsed.port || "-");
    setText(protocolValueEl, parsed.protocol || "-");

    let version = merged.ollama_version || merged.version || null;
    if (!version) {
      try {
        const payload = await ollamaClient.version();
        version = payload && payload.version;
      } catch (_) {
        /* version endpoint unavailable */
      }
    }
    setText(versionValueEl, version || "unknown");

    let count = merged.model_count;
    if (count === undefined || count === null) {
      try {
        count = (await ollamaClient.models()).length;
      } catch (_) {
        /* leave as unknown */
      }
    }
    // Never report "0 models" when the server simply could not be asked.
    setText(
      modelCountValueEl,
      count === undefined || count === null ? "-" : String(count)
    );

    renderMemory(merged);
    renderDisk(merged);
    renderGpu(merged);
    renderRunning(merged.running_models);
    return merged;
  }

  async function refreshConfig(systemInfo) {
    let info = systemInfo || null;
    try {
      // /api/info is optional; /api/system already carries the same fields.
      const cfg = await ollamaClient.info();
      info = { ...(info || {}), ...cfg };
    } catch (_) {
      /* configuration panel is best-effort */
    }
    if (!info) info = {};

    setText(serverHostEl, info.ollama_host || "-");
    const port =
      location.port ||
      info.dashboard_port ||
      (location.protocol === "https:" ? "443" : "80");
    setText(serverPortEl, String(port));
    setText(
      timeoutValueEl,
      info.timeout !== undefined && info.timeout !== null ? info.timeout + "s" : "-"
    );
  }

  async function init() {
    const info = await refreshSystem();
    await refreshConfig(info);
  }

  window.refreshSystem = refreshSystem;
  window.stopRunningModel = stopRunningModel;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
