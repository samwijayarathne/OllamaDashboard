/**
 * Models Page Controller
 * Handles model listing, pulling, deletion, and creation.
 */

(function () {
  "use strict";

  // ---- DOM References ----
  const modelsGridEl = document.getElementById("modelsGrid");
  const searchInputEl = document.getElementById("searchInput");
  const showPullModalBtn = document.getElementById("showPullModal");
  const showCreateModalBtn = document.getElementById("showCreateModal");
  const pullModal = document.getElementById("pullModelModal");
  const createModal = document.getElementById("createModelModal");
  const pullModelNameInput = document.getElementById("pullModelName");
  const pullModelBtn = document.getElementById("pullModelBtn");
  const pullProgressEl = document.getElementById("pullProgress");
  const pullProgressTextEl = document.getElementById("pullProgressText");
  const pullProgressSpinnerEl = document.getElementById("pullProgressSpinner");
  const createTemplateNameInput = document.getElementById("createTemplateName");
  const createTemplateContentEl = document.getElementById("createTemplateContent");
  const createTemplateSystemEl = document.getElementById("createTemplateSystem");
  const createTemplateFormatEl = document.getElementById("createTemplateFormat");
  const createTemplateTemplateEl = document.getElementById("createTemplateTemplate");
  const createTemplateParamsEl = document.getElementById("createTemplateParams");
  const createTemplateLicenseEl = document.getElementById("createTemplateLicense");
  const createTemplateFromSelect = document.getElementById("createTemplateFrom");
  const createModelBtn = document.getElementById("createModelBtn");
  const createModelErrorEl = document.getElementById("createModelError");
  const createModelSuccessEl = document.getElementById("createModelSuccess");
  const createModelContentEl = document.getElementById("createModelContent");
  const loadingEl = document.getElementById("loading");
  const emptyStateEl = document.getElementById("emptyState");

  // ---- State ----
  let allModels = [];
  let pulling = false;
  let creating = false;
  /** Models Ollama currently holds in memory, keyed by name (from /api/ps). */
  let runningModels = new Map();
  /** Models with a start/stop request currently in flight. */
  const busyModels = new Set();

  // How long a model started from this page stays resident in memory.
  const LOAD_KEEP_ALIVE = "30m";

  // ---- Running-model helpers ----

  /** Look up the /api/ps entry for a model name (tolerating :latest). */
  function runningEntry(name) {
    if (!name) return null;
    return (
      runningModels.get(name) ||
      runningModels.get(`${name}:latest`) ||
      runningModels.get(name.replace(/:latest$/, "")) ||
      null
    );
  }

  function isRunning(name) {
    return !!runningEntry(name);
  }

  /** Replace the running set from a `/api/ps` style list. */
  function applyRunning(list) {
    if (!Array.isArray(list)) return false;
    runningModels = new Map(
      list
        .map((m) => [m.name || m.model, m])
        .filter(([name]) => Boolean(name))
    );
    return true;
  }

  /** Read the models Ollama currently holds in memory. */
  async function fetchRunning() {
    try {
      applyRunning(await ollamaClient.running());
    } catch (_) {
      runningModels = new Map();
    }
    return runningModels;
  }

  /** "until 14:32" hint for a loaded model's tooltip. */
  function describeRunning(entry) {
    if (!entry || !entry.expires_at) return "";
    const expires = new Date(entry.expires_at);
    if (Number.isNaN(expires.getTime())) return "";
    return "until " + expires.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  /** Re-render the grid while honouring the active search filter. */
  function rerender() {
    filterModels(searchInputEl ? searchInputEl.value : "");
  }

  /**
   * Warn when starting a model pushed other models out of memory.
   *
   * Ollama never refuses a load because of memory pressure: it evicts idle
   * runners instead, so on a server that keeps only one model resident the
   * previously loaded model disappears without any error.
   */
  function reportDisplacedModels(before, startedName) {
    if (!before || before.size === 0) return;
    const displaced = [...before].filter((n) => n !== startedName && !isRunning(n));
    if (displaced.length === 0) return;

    const list = displaced.map((n) => `"${n}"`).join(", ");
    const capacity =
      runningModels.size <= 1
        ? "this server holds one model in memory at a time"
        : `this server now holds ${runningModels.size} models`;
    utils.toast(`Ollama unloaded ${list} to free memory — ${capacity}.`, "warning", 7000);
  }

  // ---- Helpers ----
  function renderModels(models) {
    if (!modelsGridEl) return;
    const list = models || [];

    if (list.length === 0) {
      modelsGridEl.innerHTML = "";
      if (emptyStateEl) emptyStateEl.style.display = "flex";
      return;
    }
    if (emptyStateEl) emptyStateEl.style.display = "none";

    modelsGridEl.innerHTML = list
      .map((m) => {
        const name = utils.escapeHtml(m.name);
        const running = isRunning(m.name);
        const busy = busyModels.has(m.name);
        const expiry = describeRunning(runningEntry(m.name));
        const verb = running ? "Stop" : "Start";
        const action = running ? "unload from" : "load into";
        return `
      <div class="model-card${running ? " is-running" : ""}" data-model-name="${name}">
        <div class="model-card-header">
          <div>
            <h3>${name}</h3>
            ${
              running
                ? `<span class="model-badge model-badge-running" title="Loaded in memory${expiry ? " " + expiry : ""}">
                     <span class="model-badge-dot"></span>Running
                   </span>`
                : ""
            }
            <p class="model-id">${m.id?.substring(0, 12) || ""}...</p>
          </div>
          <span class="model-size">${utils.formatFileSize(m.size)}</span>
        </div>
        <div class="model-card-footer">
          <span class="model-tags">
            ${
              m.tags?.length
                ? m.tags.map((t) => `<span class="model-tag">${utils.escapeHtml(t)}</span>`).join("")
                : "<span class='model-tag'>untagged</span>"
            }
          </span>
          <div class="model-actions">
            <button class="btn btn-sm ${running ? "btn-stop" : "btn-start"}"
                    onclick="window.toggleModelRunning('${name}')"
                    ${busy ? "disabled" : ""}
                    aria-label="${verb} ${name}"
                    title="${verb} ${name} (${action} memory)">
              <i class="fa-solid ${busy ? "fa-circle-notch fa-spin" : running ? "fa-stop" : "fa-play"}"></i>
            </button>
            <button class="btn btn-secondary btn-sm" onclick="window.copyModelName('${name}')" title="Copy name">
              <i class="fas fa-copy"></i>
            </button>
            <button class="btn btn-danger btn-sm" onclick="window.deleteModel('${name}')" title="Delete model">
              <i class="fas fa-trash"></i>
            </button>
          </div>
        </div>
      </div>
    `;
      })
      .join("");
  }

  function filterModels(query) {
    if (!query) {
      renderModels(allModels);
      return;
    }
    const q = query.toLowerCase();
    const filtered = allModels.filter(
      (m) =>
        m.name.toLowerCase().includes(q) ||
        (m.id && m.id.includes(q)) ||
        (m.tags && m.tags.some((t) => t.toLowerCase().includes(q)))
    );
    renderModels(filtered);
  }

  function showPullProgress(show) {
    if (!pullProgressEl) return;
    pullProgressEl.classList.toggle("visible", show);
    if (pullProgressSpinnerEl) pullProgressSpinnerEl.style.display = show ? "block" : "none";
  }

  function updatePullStatus(text, type) {
    if (!pullProgressTextEl) return;
    pullProgressTextEl.textContent = text;
    pullProgressTextEl.className = `pull-status pull-status-${type}`;
  }

  // ---- Exported Controller Methods ----

  /** Fetch and render models, including which ones are loaded in memory */
  async function loadModels() {
    if (loadingEl) loadingEl.style.display = "flex";
    try {
      const [models] = await Promise.all([ollamaClient.models(), fetchRunning()]);
      allModels = models || [];
      rerender();
    } catch (err) {
      utils.toast(err.message || "Failed to load models", "error");
    } finally {
      if (loadingEl) loadingEl.style.display = "none";
    }
  }

  /** Start a model (load into memory) or stop it (unload), based on its state. */
  async function toggleModelRunning(name) {
    if (!name || busyModels.has(name)) return;
    const running = isRunning(name);
    const loadedBefore = new Set(runningModels.keys());

    busyModels.add(name);
    rerender();

    try {
      const result = running
        ? await ollamaClient.unloadModel(name)
        : await ollamaClient.loadModel(name, LOAD_KEEP_ALIVE);

      // The API replies with the fresh /api/ps list, so no extra round trip.
      if (!applyRunning(result && result.models)) await fetchRunning();

      utils.toast(
        running ? `Model "${name}" stopped` : `Model "${name}" started`,
        "success"
      );
      if (!running) reportDisplacedModels(loadedBefore, name);
    } catch (err) {
      utils.toast(
        err.message || (running ? "Failed to stop the model" : "Failed to start the model"),
        "error"
      );
      await fetchRunning();
    } finally {
      busyModels.delete(name);
      rerender();
    }
  }

  /** Pull a model with streaming progress */
  async function pullModel() {
    if (!pullModelNameInput || pulling) return;
    const modelName = pullModelNameInput.value.trim();
    if (!modelName) {
      utils.toast("Please enter a model name", "warning");
      return;
    }

    pulling = true;
    if (pullModelBtn) pullModelBtn.disabled = true;
    showPullProgress(true);
    updatePullStatus("Pulling model...", "info");

    try {
      await ollamaClient.pull(modelName, (status) => {
        const text = String(status || "");
        if (/success|complete/i.test(text)) {
          updatePullStatus("Pull complete!", "success");
          utils.toast(`Model "${modelName}" pulled`, "success");
        } else {
          updatePullStatus(text, "info");
        }
      });
      updatePullStatus("Pull complete!", "success");
      utils.toast(`Model "${modelName}" is ready`, "success");
      if (pullModal) hideModal(pullModal);
      if (pullModelNameInput) pullModelNameInput.value = "";
      await loadModels();
    } catch (err) {
      updatePullStatus("Pull failed: " + err.message, "error");
      utils.toast(err.message || "Failed to pull model", "error");
    } finally {
      showPullProgress(false);
      pulling = false;
      if (pullModelBtn) pullModelBtn.disabled = false;
    }
  }

  /** Delete a model */
  async function deleteModel(name) {
    if (!name) return;
    if (!confirm(`Are you sure you want to delete the model "${name}"?`)) return;

    try {
      await ollamaClient.deleteModel(name);
      utils.toast(`Model "${name}" deleted`, "success");
      loadModels();
    } catch (err) {
      utils.toast(err.message || "Failed to delete model", "error");
    }
  }

  /** Copy model name to clipboard */
  function copyModelName(name) {
    if (!name) return;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(name).then(
        () => utils.toast(`Copied "${name}"`, "success"),
        () => legacyCopy(name)
      );
      return;
    }
    legacyCopy(name);

    // Fallback for insecure contexts where the async clipboard API is blocked.
    function legacyCopy(text) {
      try {
        const area = document.createElement("textarea");
        area.value = text;
        area.setAttribute("readonly", "");
        area.style.position = "fixed";
        area.style.opacity = "0";
        document.body.appendChild(area);
        area.select();
        const ok = document.execCommand("copy");
        document.body.removeChild(area);
        utils.toast(ok ? `Copied "${text}"` : "Failed to copy", ok ? "success" : "error");
      } catch (_) {
        utils.toast("Failed to copy", "error");
      }
    }
  }

  /** Create a model from Modelfile */
  async function createModel() {
    if (creating) return;
    if (!createTemplateNameInput) return;

    const name = createTemplateNameInput.value.trim();
    if (!name) {
      createModelErrorEl.textContent = "Model name is required.";
      createModelErrorEl.style.display = "block";
      return;
    }

    const base = (createTemplateFromSelect && createTemplateFromSelect.value) || name;

    creating = true;
    createModelBtn.disabled = true;

    const progressEl = document.getElementById("createModelProgress");
    if (progressEl) progressEl.classList.add("visible");

    const content = createTemplateContentEl?.value || "";
    const system = createTemplateSystemEl?.value || "";
    const format = createTemplateFormatEl?.value || "";
    const template = createTemplateTemplateEl?.value || "";
    const params = createTemplateParamsEl?.value || "";
    const license = createTemplateLicenseEl?.value || "";

    const modelfile = [
      `FROM ${base}`,
      system ? `SYSTEM "${system.replace(/"/g, '\\"')}"` : "",
      format ? `PARAMETER format ${format}` : "",
      template ? `TEMPLATE "${template.replace(/"/g, '\\"')}"` : "",
      params ? `PARAMETER ${params}` : "",
      license ? `LICENSE "${license.replace(/"/g, '\\"')}"` : "",
    ]
      .filter(Boolean)
      .join("\n");

    createModelErrorEl.style.display = "none";
    createModelSuccessEl.style.display = "none";

    try {
      await ollamaClient.createModel(name, modelfile, (status) => {
        if (createModelContentEl) createModelContentEl.textContent = status;
      });
      createModelSuccessEl.textContent = "Model created successfully!";
      createModelSuccessEl.style.display = "block";
      createModelErrorEl.style.display = "none";
      utils.toast(`Model "${name}" created`, "success");
      if (createModal) hideModal(createModal);
      loadModels();
    } catch (err) {
      createModelErrorEl.textContent = err.message || "Failed to create model";
      createModelErrorEl.style.display = "block";
      createModelSuccessEl.style.display = "none";
    } finally {
      creating = false;
      createModelBtn.disabled = false;
      if (progressEl) progressEl.classList.remove("visible");
    }
  }

  // ---- Event Listeners ----
  function init() {
    // Load models on page load
    loadModels();

    // Search filtering
    if (searchInputEl) {
      searchInputEl.addEventListener("input", (e) => filterModels(e.target.value));
    }

    // Pull modal buttons
    if (showPullModalBtn) {
      showPullModalBtn.addEventListener("click", () => {
        if (pullModal) showModal(pullModal);
        pullModelBtn.disabled = false;
      });
    }
    if (pullModelBtn) {
      pullModelBtn.addEventListener("click", pullModel);
    }

    // Create modal buttons
    if (showCreateModalBtn) {
      showCreateModalBtn.addEventListener("click", () => {
        if (createModal) showModal(createModal);
        createModelErrorEl.style.display = "none";
        createModelSuccessEl.style.display = "none";
        createModelBtn.disabled = false;
      });
    }
    if (createModelBtn) {
      createModelBtn.addEventListener("click", createModel);
    }

    // Close modals on backdrop click / close button
    document.querySelectorAll(".modal-overlay").forEach((overlay) => {
      overlay.addEventListener("click", (event) => {
        if (event.target === overlay) overlay.classList.remove("active");
      });
      overlay.querySelectorAll(".modal-close").forEach((button) => {
        button.addEventListener("click", () => overlay.classList.remove("active"));
      });
    });

    // Populate the "create from" select with installed models
    populateBaseModels();
  }

  /** Fill the create-from <select> with the installed models. */
  async function populateBaseModels() {
    if (!createTemplateFromSelect) return;
    try {
      const models = await ollamaClient.models();
      const options = ['<option value="">Select a base model...</option>']
        .concat(models.map((m) => `<option value="${utils.escapeHtml(m.name)}">${utils.escapeHtml(m.name)}</option>`));
      createTemplateFromSelect.innerHTML = options.join("");
    } catch (_) {
      /* leave the placeholder option */
    }
  }

  // ---- Expose to window for HTML onclick bindings ----
  window.loadModels = loadModels;
  window.pullModel = pullModel;
  window.deleteModel = deleteModel;
  window.copyModelName = copyModelName;
  window.createModel = createModel;
  window.filterModels = filterModels;
  window.toggleModelRunning = toggleModelRunning;

  // Auto-init when DOM is ready
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

