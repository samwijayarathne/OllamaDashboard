/**
 * Videos Page Controller
 * Generates short videos through the stable-diffusion.cpp vid_gen async job
 * API and manages the locally saved clips.
 */

(function () {
  "use strict";

  // ---- DOM References ----
  const formEl = document.getElementById("videoForm");
  const promptEl = document.getElementById("videoPrompt");
  const negativeEl = document.getElementById("videoNegativePrompt");
  const profileEl = document.getElementById("videoProfile");
  const profileHintEl = document.getElementById("videoProfileHint");
  const widthEl = document.getElementById("videoWidth");
  const heightEl = document.getElementById("videoHeight");
  const framesEl = document.getElementById("videoFrames");
  const fpsEl = document.getElementById("videoFps");
  const stepsEl = document.getElementById("videoSteps");
  const cfgEl = document.getElementById("videoCfg");
  const flowShiftEl = document.getElementById("videoFlowShift");
  const flowShiftGroupEl = document.getElementById("videoFlowShiftGroup");
  const samplerEl = document.getElementById("videoSampler");
  const seedEl = document.getElementById("videoSeed");
  const formatEl = document.getElementById("videoFormat");
  const initGroupEl = document.getElementById("videoInitGroup");
  const initInputEl = document.getElementById("videoInitImage");
  const initPreviewEl = document.getElementById("videoInitPreview");
  const initThumbEl = document.getElementById("videoInitThumb");
  const initNameEl = document.getElementById("videoInitName");
  const initClearBtn = document.getElementById("videoInitClearBtn");
  const presetsEl = document.getElementById("videoSizePresets");
  const constraintHintEl = document.getElementById("videoConstraintHint");
  const errorEl = document.getElementById("videoError");
  const progressEl = document.getElementById("videoProgress");
  const progressTextEl = document.getElementById("videoProgressText");
  const progressFillEl = document.getElementById("videoProgressFill");
  const cancelBtnEl = document.getElementById("videoCancelBtn");
  const generateBtn = document.getElementById("videoGenerateBtn");
  const stopServerBtn = document.getElementById("videoStopServerBtn");
  const statusLoadingEl = document.getElementById("videoStatusLoading");
  const statusBodyEl = document.getElementById("videoStatusBody");
  const statusDotEl = document.getElementById("videoStatusDot");
  const statusTitleEl = document.getElementById("videoStatusTitle");
  const statusTagEl = document.getElementById("videoStatusTag");
  const statusDetailEl = document.getElementById("videoStatusDetail");
  const statusHintsEl = document.getElementById("videoStatusHints");
  const resultEmptyEl = document.getElementById("videoResultEmpty");
  const resultContentEl = document.getElementById("videoResultContent");
  const resultVideoEl = document.getElementById("videoResultVideo");
  const resultImageEl = document.getElementById("videoResultImage");
  const resultMetaEl = document.getElementById("videoResultMeta");
  const downloadLinkEl = document.getElementById("videoDownloadLink");
  const reusePromptBtn = document.getElementById("videoReusePromptBtn");
  const galleryEl = document.getElementById("videoGallery");
  const galleryLoadingEl = document.getElementById("videoGalleryLoading");
  const galleryEmptyEl = document.getElementById("videoGalleryEmpty");
  const downloadsSectionEl = document.getElementById("videoDownloadsSection");
  const downloadsHintEl = document.getElementById("videoDownloadsHint");
  const downloadsListEl = document.getElementById("videoDownloadsList");

  // ---- Constants / State ----
  const MAX_INIT_IMAGE_BYTES = 15 * 1024 * 1024;
  // Base64 of a 15 MB image is ~20.97M chars, so the payload cap matches the
  // backend limit (init_image max_length in routes.py) plus the data-URI prefix.
  const MAX_INIT_IMAGE_CHARS = 21000000;
  const FALLBACK_FORMATS = ["webm", "mp4", "avi"];
  const FALLBACK_SAMPLERS = ["euler", "euler_a", "heun", "dpm++2m", "dpm2"];

  let currentStatus = null;
  let currentModels = null;
  let profilesById = new Map();
  let activeProfileId = null;
  let busy = false;
  let activeJobId = null;
  let pollTimer = null;
  let lastRequest = null;
  let initImageData = null;
  let initImageName = "";
  let downloadsPollTimer = null;
  let lastDownloadJobSeen = null;

  function escapeHtml(value) {
    return utils.escapeHtml(value === undefined || value === null ? "" : String(value));
  }

  function formatElapsed(ms) {
    const seconds = (Number(ms) || 0) / 1000;
    if (seconds >= 3600) return `${(seconds / 3600).toFixed(1)}h`;
    return seconds >= 10 ? `${seconds.toFixed(0)}s` : `${seconds.toFixed(1)}s`;
  }

  function showError(message) {
    if (!errorEl) return;
    errorEl.textContent = message || "";
    errorEl.style.display = message ? "block" : "none";
  }

  function videoApiReady() {
    return (
      window.ollamaClient &&
      typeof ollamaClient.videoStatus === "function" &&
      typeof ollamaClient.videoModels === "function" &&
      typeof ollamaClient.videoGenerate === "function" &&
      typeof ollamaClient.videoJobs === "function" &&
      typeof ollamaClient.videoJob === "function" &&
      typeof ollamaClient.cancelVideoJob === "function" &&
      typeof ollamaClient.videoOutputs === "function" &&
      typeof ollamaClient.deleteVideoOutput === "function" &&
      typeof ollamaClient.stopVideoServer === "function" &&
      typeof ollamaClient.videoDownloads === "function" &&
      typeof ollamaClient.startVideoDownload === "function" &&
      typeof ollamaClient.cancelVideoDownload === "function"
    );
  }

  function setProgress(visible, text) {
    if (progressEl) progressEl.style.display = visible ? "flex" : "none";
    if (progressTextEl && text) progressTextEl.textContent = text;
  }

  function setProgressPercent(percent) {
    if (!progressFillEl) return;
    if (percent === null || percent === undefined) {
      progressFillEl.style.width = "100%";
      progressFillEl.style.opacity = "0.35";
    } else {
      progressFillEl.style.width = `${Math.max(0, Math.min(100, percent))}%`;
      progressFillEl.style.opacity = "1";
    }
  }

  function updateGenerateButton() {
    if (generateBtn) {
      generateBtn.disabled = busy || !(currentStatus && currentStatus.available);
    }
  }

  function setBusy(value) {
    busy = Boolean(value);
    updateGenerateButton();
    if (cancelBtnEl) {
      cancelBtnEl.style.display = busy && activeJobId ? "inline-flex" : "none";
    }
  }

  // ---- Backend status ----

  function renderStatus(status) {
    currentStatus = status;
    if (statusLoadingEl) statusLoadingEl.style.display = "none";
    if (statusBodyEl) statusBodyEl.style.display = "flex";

    const reachable = Boolean(status && status.reachable);
    const available = Boolean(status && status.available);
    const supportsVideo = Boolean(status && status.supports_video);

    if (statusDotEl) {
      statusDotEl.classList.toggle("connected", reachable && supportsVideo);
      statusDotEl.classList.toggle("error", !reachable && !available);
    }
    if (statusTitleEl) {
      let title = "Video backend unavailable";
      if (reachable && supportsVideo) title = "Video backend ready";
      else if (reachable) title = "Video backend not serving video";
      else if (available) title = "Video backend ready to start";
      statusTitleEl.textContent = title;
    }
    if (statusTagEl) {
      statusTagEl.textContent = reachable
        ? status.managed
          ? "managed by dashboard"
          : "external server"
        : status.autostart
        ? "auto-start enabled"
        : "auto-start disabled";
    }

    if (statusDetailEl) {
      const parts = [];
      if (status.model_name) parts.push(`Model: ${status.model_name}`);
      if (status.server_url) parts.push(`Server: ${status.server_url}`);
      if (status.binary) parts.push(`Binary: ${status.binary}`);
      if (status.model_dir) parts.push(`Weights: ${status.model_dir}`);
      if (status.output_dir) parts.push(`Outputs: ${status.output_dir}`);
      statusDetailEl.textContent = parts.join(" · ");
    }

    if (statusHintsEl) {
      const hints = Array.isArray(status.hints) ? status.hints : [];
      statusHintsEl.innerHTML = hints.map((hint) => `<li>${escapeHtml(hint)}</li>`).join("");
    }

    if (stopServerBtn) {
      stopServerBtn.style.display = reachable && status.managed ? "inline-flex" : "none";
    }
    updateGenerateButton();
  }

  async function refreshVideoStatus(options) {
    const silent = options === true || (options && options.silent);
    if (!silent) {
      if (statusLoadingEl) statusLoadingEl.style.display = "flex";
      if (statusBodyEl) statusBodyEl.style.display = "none";
    }
    try {
      const status = await ollamaClient.videoStatus();
      renderStatus(status);
      return status;
    } catch (err) {
      renderStatus({
        available: false,
        reachable: false,
        supports_video: false,
        autostart: false,
        hints: [err.message || "Failed to check the video backend."],
      });
      return null;
    }
  }

  // ---- Profiles / capabilities ----

  function setValueIf(el, value) {
    if (el && value !== undefined && value !== null && value !== "") {
      el.value = value;
    }
  }

  function populateSelect(el, values, fallback) {
    if (!el) return;
    const list = (Array.isArray(values) && values.length ? values : fallback) || [];
    if (!list.length) return;
    const previous = el.value;
    el.innerHTML = list
      .map((value) => `<option value="${escapeHtml(value)}">${escapeHtml(value)}</option>`)
      .join("");
    if (list.indexOf(previous) !== -1) {
      el.value = previous;
    }
  }

  /** Choose a select value, adding an option when the server did not list it. */
  function ensureSelectValue(el, value) {
    if (!el || value === undefined || value === null || value === "") return;
    const text = String(value);
    const known = Array.prototype.some.call(el.options, (option) => option.value === text);
    if (!known) {
      const option = document.createElement("option");
      option.value = text;
      option.textContent = text;
      el.appendChild(option);
    }
    el.value = text;
  }

  /** Seed the form from the live sd-server defaults (vid_gen defaults block). */
  function applyServerDefaults() {
    const defaults = (currentModels && currentModels.defaults) || {};
    if (!defaults || Object.keys(defaults).length === 0) return;
    const sample = defaults.sample_params || {};
    const guidance = sample.guidance || {};
    setValueIf(widthEl, defaults.width);
    setValueIf(heightEl, defaults.height);
    setValueIf(framesEl, defaults.video_frames);
    setValueIf(fpsEl, defaults.fps);
    setValueIf(stepsEl, sample.sample_steps);
    setValueIf(cfgEl, guidance.txt_cfg);
    if (flowShiftEl && Object.prototype.hasOwnProperty.call(sample, "flow_shift")) {
      flowShiftEl.value =
        sample.flow_shift === null || sample.flow_shift === undefined
          ? ""
          : sample.flow_shift;
    }
    ensureSelectValue(samplerEl, sample.sample_method);
    ensureSelectValue(formatEl, defaults.output_format);
  }

  /** Seed the form from a profile and reflect its capabilities. */
  function applyProfile(profileId) {
    activeProfileId = profileId || null;
    const profile = activeProfileId ? profilesById.get(activeProfileId) : null;
    const constraints = (profile && profile.constraints) || {};
    const features = profile && Array.isArray(profile.features) ? profile.features : null;
    const serverFeatures =
      currentModels && currentModels.features && typeof currentModels.features === "object"
        ? currentModels.features
        : null;

    // Live server defaults are the safest baseline; profile defaults override.
    applyServerDefaults();
    if (profile && profile.defaults) {
      const defaults = profile.defaults;
      setValueIf(widthEl, defaults.width);
      setValueIf(heightEl, defaults.height);
      setValueIf(framesEl, defaults.video_frames);
      setValueIf(fpsEl, defaults.fps);
      setValueIf(stepsEl, defaults.steps);
      setValueIf(cfgEl, defaults.cfg_scale);
      ensureSelectValue(samplerEl, defaults.sampling_method);
      if (flowShiftEl) {
        flowShiftEl.value =
          defaults.flow_shift === null || defaults.flow_shift === undefined
            ? ""
            : defaults.flow_shift;
      }
    }

    const sizeMultiple = Number(constraints.size_multiple) || 8;
    const frameStep = Number(constraints.frame_step) || 1;
    const frameOffset = Number(constraints.frame_offset) || 0;
    if (widthEl) widthEl.step = sizeMultiple;
    if (heightEl) heightEl.step = sizeMultiple;
    if (framesEl) framesEl.step = frameStep;

    const showFlowShift = features !== null ? features.indexOf("flow_shift") !== -1 : true;
    if (flowShiftGroupEl) flowShiftGroupEl.style.display = showFlowShift ? "" : "none";

    const supportsInitImage =
      features !== null
        ? features.indexOf("init_image") !== -1
        : !(serverFeatures && serverFeatures.init_image === false);
    if (initGroupEl) initGroupEl.style.display = supportsInitImage ? "" : "none";
    if (!supportsInitImage) clearInitImage();

    if (constraintHintEl) {
      const frameRule =
        frameStep > 1 ? `${frameOffset} + n × ${frameStep}` : "any whole number";
      const parts = [
        `Width and height must be multiples of ${sizeMultiple}.`,
        `Frames: ${frameRule}.`,
      ];
      if (constraints.min_frames) parts.push(`Minimum ${constraints.min_frames} frames.`);
      parts.push("Video diffusion is heavy: start with a small size and few frames.");
      constraintHintEl.textContent = parts.join(" ");
    }

    if (profileHintEl) {
      if (profile) {
        const link = profile.model_url
          ? ` <a href="${escapeHtml(profile.model_url)}" target="_blank" rel="noopener noreferrer">weights</a>`
          : "";
        profileHintEl.innerHTML = `${escapeHtml(profile.description || "")}${link}`;
      } else {
        profileHintEl.textContent =
          "Profiles only seed the defaults below. The weights sd-server loads (SD_VIDEO_*) decide what the backend can actually run.";
      }
    }
  }

  function populateProfiles(models) {
    currentModels = models || {};
    profilesById = new Map();
    const profiles = Array.isArray(currentModels.profiles) ? currentModels.profiles : [];
    profiles.forEach((profile) => profilesById.set(profile.id, profile));

    let selection = activeProfileId || "";
    if (profileEl) {
      const previous = profileEl.value;
      const options = ['<option value="">Auto (detect from loaded model)</option>'].concat(
        profiles.map(
          (profile) =>
            `<option value="${escapeHtml(profile.id)}">${escapeHtml(
              profile.name || profile.id
            )}</option>`
        )
      );
      profileEl.innerHTML = options.join("");
      if (previous && profilesById.has(previous)) selection = previous;
      else if (
        currentModels.suggested_profile &&
        profilesById.has(currentModels.suggested_profile)
      ) {
        selection = currentModels.suggested_profile;
      } else {
        selection = "";
      }
      profileEl.value = selection;
    }
    populateSelect(formatEl, currentModels.output_formats, FALLBACK_FORMATS);
    populateSelect(samplerEl, currentModels.samplers, FALLBACK_SAMPLERS);
    applyProfile(selection);
  }

  async function refreshVideoModels() {
    try {
      const models = await ollamaClient.videoModels();
      populateProfiles(models);
      return models;
    } catch (_) {
      // Keep the static form defaults; status hints explain the backend state.
      return null;
    }
  }

  async function refreshVideos() {
    await Promise.all([
      refreshVideoStatus(),
      refreshVideoModels(),
      loadVideoGallery(),
      refreshVideoDownloads(),
    ]);
    await resumeActiveJob();
  }

  // ---- Job progress ----

  function jobElapsedMs(job) {
    if (job && job.started && job.completed && job.completed >= job.started) {
      return job.completed - job.started;
    }
    const progress = (job && job.progress) || {};
    return Number(progress.elapsed_ms) || 0;
  }

  function progressPercent(job) {
    const progress = (job && job.progress) || {};
    if (
      progress.total &&
      progress.completed !== null &&
      progress.completed !== undefined &&
      Number(progress.total) > 0
    ) {
      return Math.round((Number(progress.completed) / Number(progress.total)) * 100);
    }
    return null;
  }

  function describeJob(job) {
    const progress = (job && job.progress) || {};
    const parts = [];
    if (progress.stage) parts.push(String(progress.stage));
    if (progress.completed !== null && progress.completed !== undefined && progress.total) {
      parts.push(
        `${progress.completed}/${progress.total}${progress.unit ? " " + progress.unit : ""}`
      );
    } else if (progress.detail) {
      parts.push(String(progress.detail));
    }
    if (Number(job && job.queue_position) > 0) {
      parts.push(`queue position ${job.queue_position}`);
    }
    let text = parts.join(" · ");
    if (!text) {
      text = job && job.status === "queued" ? "Queued..." : "Generating video...";
    } else {
      text = text.charAt(0).toUpperCase() + text.slice(1);
    }
    const elapsed = jobElapsedMs(job);
    if (elapsed) text += ` · ${formatElapsed(elapsed)}`;
    return text;
  }

  function updateProgress(job) {
    if (progressTextEl) progressTextEl.textContent = describeJob(job);
    setProgressPercent(progressPercent(job));
  }

  // ---- Result panel ----

  function displayResult(job) {
    const result = job && job.result;
    if (!result || !result.url) return;
    const params = job.parameters || {};

    if (resultEmptyEl) resultEmptyEl.style.display = "none";
    if (resultContentEl) resultContentEl.style.display = "flex";

    // Animated WebP clips cannot be played by <video>, so show them as an image.
    const isAnimatedWebp =
      String(result.output_format || params.output_format || "").toLowerCase() === "webp";
    if (resultVideoEl) {
      if (isAnimatedWebp) {
        resultVideoEl.removeAttribute("src");
        resultVideoEl.style.display = "none";
      } else {
        resultVideoEl.style.display = "";
        resultVideoEl.src = result.url;
        try {
          resultVideoEl.load();
        } catch (_) {
          /* ignore */
        }
      }
    }
    if (resultImageEl) {
      if (isAnimatedWebp) {
        resultImageEl.src = result.url;
        resultImageEl.style.display = "";
      } else {
        resultImageEl.removeAttribute("src");
        resultImageEl.style.display = "none";
      }
    }
    if (downloadLinkEl) {
      downloadLinkEl.href = result.url;
      downloadLinkEl.setAttribute("download", result.filename || "video.webm");
    }

    if (resultMetaEl) {
      const items = [
        [
          "Size",
          `${result.width || params.width || "?"} × ${result.height || params.height || "?"}`,
        ],
        ["Frames", result.frame_count || params.video_frames || "?"],
        ["FPS", result.fps || params.fps || "?"],
        ["Steps", params.steps !== undefined ? params.steps : "?"],
        ["CFG", params.cfg_scale !== undefined ? params.cfg_scale : "?"],
        ["Seed", result.seed !== undefined && result.seed !== null ? result.seed : "random"],
        ["Format", result.output_format || params.output_format || "?"],
        ["Time", formatElapsed(jobElapsedMs(job))],
      ];
      if (params.profile) items.push(["Profile", params.profile]);
      if (params.flow_shift !== null && params.flow_shift !== undefined) {
        items.push(["Flow shift", params.flow_shift]);
      }
      const grid = items
        .map(
          ([label, value]) =>
            `<div class="video-meta-item"><span class="video-meta-label">${escapeHtml(
              label
            )}</span><span class="video-meta-value">${escapeHtml(value)}</span></div>`
        )
        .join("");
      const promptText = params.prompt
        ? `<p class="video-result-prompt">${escapeHtml(params.prompt)}</p>`
        : "";
      resultMetaEl.innerHTML = promptText + `<div class="video-meta-grid">${grid}</div>`;
    }

    if (reusePromptBtn) reusePromptBtn.disabled = false;
  }

  // ---- Saved gallery ----

  function renderGallery(videos) {
    if (!galleryEl) return;
    const list = Array.isArray(videos) ? videos : [];
    if (list.length === 0) {
      galleryEl.innerHTML = "";
      if (galleryEmptyEl) galleryEmptyEl.style.display = "flex";
      return;
    }
    if (galleryEmptyEl) galleryEmptyEl.style.display = "none";

    galleryEl.innerHTML = list
      .map((video) => {
        const filename = escapeHtml(video.filename);
        const url = `/api/video/outputs/${encodeURIComponent(video.filename)}`;
        const created = video.created_at ? new Date(video.created_at) : null;
        const createdLabel =
          created && !Number.isNaN(created.getTime())
            ? created.toLocaleString()
            : "unknown date";
        const format = escapeHtml((video.output_format || "").toUpperCase());
        const isWebp = String(video.output_format || "").toLowerCase() === "webp";
        const preview = isWebp
          ? `<img src="${url}" alt="Animated WebP preview" loading="lazy">`
          : `<video src="${url}#t=0.1" preload="metadata" muted playsinline></video>`;
        return `
        <div class="video-card" data-filename="${filename}">
          <a class="video-card-frame" href="${url}" target="_blank" rel="noopener noreferrer">
            ${preview}
            <span class="video-card-badge">${format}</span>
          </a>
          <div class="video-card-footer">
            <div class="video-card-meta">
              <span class="video-card-name" title="${filename}">${filename}</span>
              <span class="video-card-sub">${escapeHtml(createdLabel)} · ${utils.formatFileSize(
          video.size
        )}</span>
            </div>
            <div class="video-card-actions">
              <a class="btn btn-sm btn-secondary" href="${url}" download="${filename}" title="Download">
                <i class="fa-solid fa-download"></i>
              </a>
              <button class="btn btn-danger btn-sm" type="button"
                      onclick="window.deleteVideoOutput('${filename}')" title="Delete video">
                <i class="fa-solid fa-trash"></i>
              </button>
            </div>
          </div>
        </div>`;
      })
      .join("");
  }

  async function loadVideoGallery() {
    if (!galleryEl) return;
    if (galleryLoadingEl) galleryLoadingEl.style.display = "flex";
    try {
      const videos = await ollamaClient.videoOutputs();
      renderGallery(videos);
    } catch (err) {
      utils.toast(err.message || "Failed to load generated videos", "error");
      renderGallery([]);
    } finally {
      if (galleryLoadingEl) galleryLoadingEl.style.display = "none";
    }
  }

  async function deleteVideoOutput(filename) {
    if (!window.confirm(`Delete "${filename}" from disk?`)) return;
    try {
      await ollamaClient.deleteVideoOutput(filename);
      utils.toast(`Deleted "${filename}"`, "success");
      await loadVideoGallery();
    } catch (err) {
      utils.toast(err.message || "Failed to delete the video", "error");
    }
  }

  // ---- Start image (image-to-video) ----

  function clearInitImage() {
    initImageData = null;
    initImageName = "";
    if (initInputEl) initInputEl.value = "";
    if (initThumbEl) initThumbEl.removeAttribute("src");
    if (initNameEl) initNameEl.textContent = "";
    if (initPreviewEl) initPreviewEl.style.display = "none";
  }

  function handleInitImageChange() {
    const file = initInputEl && initInputEl.files && initInputEl.files[0];
    if (!file) return;
    if (!file.type || !file.type.startsWith("image/")) {
      utils.toast("The start image must be an image file (PNG or JPEG).", "error");
      clearInitImage();
      return;
    }
    if (file.size > MAX_INIT_IMAGE_BYTES) {
      utils.toast("The start image is larger than 15 MB.", "error");
      clearInitImage();
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const data = typeof reader.result === "string" ? reader.result : "";
      if (!data || data.length > MAX_INIT_IMAGE_CHARS) {
        utils.toast("The start image is too large to embed in a request.", "error");
        clearInitImage();
        return;
      }
      initImageData = data;
      initImageName = file.name;
      if (initThumbEl) initThumbEl.src = data;
      if (initNameEl) initNameEl.textContent = file.name;
      if (initPreviewEl) initPreviewEl.style.display = "flex";
    };
    reader.onerror = () => {
      utils.toast("Could not read the start image.", "error");
      clearInitImage();
    };
    reader.readAsDataURL(file);
  }

  // ---- Request building / validation ----

  function readNumber(el, label, options) {
    const opts = options || {};
    const raw = el ? String(el.value).trim() : "";
    if (raw === "") {
      if (opts.optional) return null;
      throw new Error(`${label} is required.`);
    }
    const value = Number(raw);
    if (!Number.isFinite(value)) throw new Error(`${label} must be a number.`);
    if (opts.integer && !Number.isInteger(value)) {
      throw new Error(`${label} must be a whole number.`);
    }
    if (opts.min !== undefined && value < opts.min) {
      throw new Error(`${label} must be at least ${opts.min}.`);
    }
    if (opts.max !== undefined && value > opts.max) {
      throw new Error(`${label} must be at most ${opts.max}.`);
    }
    if (opts.multiple && value % opts.multiple !== 0) {
      throw new Error(`${label} must be a multiple of ${opts.multiple}.`);
    }
    return value;
  }

  function buildRequest() {
    const prompt = promptEl ? promptEl.value.trim() : "";
    if (!prompt) throw new Error("Enter a prompt first.");
    if (prompt.length > 4000) throw new Error("The prompt is limited to 4000 characters.");

    const profile = activeProfileId || null;
    const profileInfo = profile ? profilesById.get(profile) : null;
    const constraints = (profileInfo && profileInfo.constraints) || {};
    const sizeMultiple = Number(constraints.size_multiple) || 8;
    const frameStep = Number(constraints.frame_step) || 1;
    const frameOffset = Number(constraints.frame_offset) || 0;
    const minFrames = Math.max(1, Number(constraints.min_frames) || 1);

    const width = readNumber(widthEl, "Width", {
      integer: true,
      min: 64,
      max: 2048,
      multiple: sizeMultiple,
    });
    const height = readNumber(heightEl, "Height", {
      integer: true,
      min: 64,
      max: 2048,
      multiple: sizeMultiple,
    });
    const frames = readNumber(framesEl, "Frames", {
      integer: true,
      min: minFrames,
      max: 1024,
    });
    if (frameStep > 1 && (frames - frameOffset) % frameStep !== 0) {
      throw new Error(
        `Frames must follow ${frameOffset} + n × ${frameStep} for this model (got ${frames}).`
      );
    }
    const fps = readNumber(fpsEl, "FPS", { integer: true, min: 1, max: 120 });
    const steps = readNumber(stepsEl, "Steps", { integer: true, min: 1, max: 100 });
    const cfgScale = readNumber(cfgEl, "CFG scale", { min: 0, max: 20 });

    const flowShiftVisible = flowShiftGroupEl ? flowShiftGroupEl.style.display !== "none" : true;
    const flowShift = flowShiftVisible
      ? readNumber(flowShiftEl, "Flow shift", { min: 0, max: 100, optional: true })
      : null;

    const seed = readNumber(seedEl, "Seed", { integer: true, min: -1, optional: true });

    const payload = {
      prompt,
      negative_prompt: negativeEl ? negativeEl.value.trim() : "",
      width,
      height,
      video_frames: frames,
      fps,
      steps,
      cfg_scale: cfgScale,
      flow_shift: flowShift,
      seed: seed === null ? null : seed,
      sampler: samplerEl && samplerEl.value ? samplerEl.value : null,
      profile,
      output_format: formatEl && formatEl.value ? formatEl.value : "webm",
    };

    const initVisible = initGroupEl ? initGroupEl.style.display !== "none" : true;
    if (initVisible && initImageData) payload.init_image = initImageData;
    return payload;
  }

  // ---- Job lifecycle ----

  function stopPolling() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  function finishJob(job) {
    stopPolling();
    activeJobId = null;
    setBusy(false);
    setProgress(false);
    if (job.result) {
      displayResult(job);
      utils.toast(`Video ready in ${formatElapsed(jobElapsedMs(job))}`, "success");
    }
    loadVideoGallery();
    refreshVideoStatus({ silent: true });
  }

  function failJob(job) {
    stopPolling();
    activeJobId = null;
    setBusy(false);
    setProgress(false);
    const cancelled = job && job.status === "cancelled";
    const message =
      (job && job.error && job.error.message) ||
      (cancelled ? "Video job cancelled." : "Video generation failed.");
    if (cancelled) {
      showError("");
      utils.toast(message, "info");
    } else {
      showError(message);
      utils.toast(message, "error");
    }
    refreshVideoStatus({ silent: true });
  }

  async function pollJob() {
    const jobId = activeJobId;
    if (!jobId) return;
    let delay = 1500;
    try {
      const job = await ollamaClient.videoJob(jobId);
      if (activeJobId !== jobId) return;
      updateProgress(job);
      if (job.status === "completed") {
        finishJob(job);
        return;
      }
      if (job.status === "failed" || job.status === "cancelled") {
        failJob(job);
        return;
      }
      const elapsed = Number((job.progress && job.progress.elapsed_ms) || 0);
      if (elapsed > 30000) delay = 3000;
    } catch (err) {
      if (activeJobId !== jobId) return;
      if (err && err.status === 404) {
        failJob({ status: "failed", error: { message: err.message } });
        return;
      }
      if (progressTextEl) {
        progressTextEl.textContent = `${err.message || "Polling failed"} — retrying...`;
      }
      delay = 4000;
    }
    pollTimer = setTimeout(pollJob, delay);
  }

  async function generateVideo(event) {
    if (event && typeof event.preventDefault === "function") event.preventDefault();
    if (busy) return;
    showError("");

    let payload;
    try {
      payload = buildRequest();
    } catch (err) {
      showError(err.message);
      return;
    }

    activeJobId = null;
    setBusy(true);
    lastRequest = payload;
    const needsStart = !currentStatus || !currentStatus.reachable;
    setProgress(
      true,
      needsStart
        ? "Starting stable-diffusion.cpp and loading the video weights... the first run can take several minutes."
        : "Submitting video job..."
    );
    setProgressPercent(null);

    try {
      const job = await ollamaClient.videoGenerate(payload);
      activeJobId = String(job.id);
      setBusy(true);
      updateProgress(job);
      stopPolling();
      pollTimer = setTimeout(pollJob, 1000);
    } catch (err) {
      const message = err && err.message ? err.message : "Video generation failed.";
      setBusy(false);
      setProgress(false);
      showError(message);
      utils.toast(message, "error");
      // 409 means a job is already running: attach to it so the progress
      // panel and its Cancel button are available.
      if (err && err.status === 409 && (await resumeActiveJob())) {
        showError("");
      }
      refreshVideoStatus({ silent: true });
    }
  }

  async function cancelVideoJob() {
    if (!activeJobId) return;
    if (cancelBtnEl) cancelBtnEl.disabled = true;
    try {
      const job = await ollamaClient.cancelVideoJob(activeJobId);
      if (job && (job.status === "cancelled" || job.status === "failed")) {
        failJob(job);
      } else {
        if (progressTextEl) progressTextEl.textContent = "Cancelling video job...";
        utils.toast("Cancellation requested", "info");
      }
    } catch (err) {
      utils.toast(err.message || "Failed to cancel the video job", "error");
    } finally {
      if (cancelBtnEl) cancelBtnEl.disabled = false;
    }
  }

  async function resumeActiveJob() {
    if (busy) return false;
    try {
      const jobs = await ollamaClient.videoJobs();
      const active = (Array.isArray(jobs) ? jobs : []).find(
        (job) => job.status === "queued" || job.status === "generating"
      );
      if (!active) return false;
      activeJobId = String(active.id);
      lastRequest = active.parameters || lastRequest;
      setBusy(true);
      setProgress(true, "Resuming video job...");
      updateProgress(active);
      stopPolling();
      pollTimer = setTimeout(pollJob, 500);
      return true;
    } catch (_) {
      return false;
    }
  }

  // ---- Prompt reuse / backend control ----

  function reusePrompt() {
    if (!lastRequest) return;
    const req = lastRequest;
    if (profileEl && (req.profile || "") !== profileEl.value) {
      profileEl.value = req.profile || "";
      applyProfile(profileEl.value);
    }
    if (promptEl) promptEl.value = req.prompt || "";
    if (negativeEl) negativeEl.value = req.negative_prompt || "";
    setValueIf(widthEl, req.width);
    setValueIf(heightEl, req.height);
    setValueIf(framesEl, req.video_frames);
    setValueIf(fpsEl, req.fps);
    setValueIf(stepsEl, req.steps);
    setValueIf(cfgEl, req.cfg_scale);
    if (flowShiftEl) {
      flowShiftEl.value =
        req.flow_shift === null || req.flow_shift === undefined ? "" : req.flow_shift;
    }
    setValueIf(samplerEl, req.sampler);
    if (seedEl) {
      seedEl.value =
        req.seed === null || req.seed === undefined || req.seed === -1 ? "" : req.seed;
    }
    if (formatEl && req.output_format) {
      const known = Array.prototype.some.call(
        formatEl.options,
        (option) => option.value === req.output_format
      );
      if (known) formatEl.value = req.output_format;
    }
    showError("");
    if (promptEl) promptEl.focus();
  }

  async function stopVideoServer() {
    if (stopServerBtn) stopServerBtn.disabled = true;
    try {
      const result = await ollamaClient.stopVideoServer();
      utils.toast(
        result && result.stopped ? "Video backend stopped" : "No managed backend was running",
        "success"
      );
      if (result && result.status) renderStatus(result.status);
      else await refreshVideoStatus({ silent: true });
    } catch (err) {
      utils.toast(err.message || "Failed to stop the video backend", "error");
    } finally {
      if (stopServerBtn) stopServerBtn.disabled = false;
    }
  }

  // ---- Model weight downloads ----

  function describeDownload(job) {
    if (!job) return "";
    const parts = [];
    const done = Number(job.downloaded_bytes) || 0;
    const total = Number(job.total_bytes) || 0;
    if (total) parts.push(`${utils.formatFileSize(done)} / ${utils.formatFileSize(total)}`);
    if (job.current_file) parts.push(job.current_file);
    const speed = Number(job.speed_bps) || 0;
    if (job.status === "downloading" && speed > 0) {
      parts.push(`${utils.formatFileSize(speed)}/s`);
    }
    if (job.status === "downloading" && job.eta_seconds) {
      parts.push(`${utils.formatDuration(job.eta_seconds)} left`);
    }
    if (job.status === "cancelled") parts.push("partial files kept for resume");
    return parts.join(" · ");
  }

  function renderDownloadPack(pack, data) {
    const jobs = (Array.isArray(data.jobs) ? data.jobs : []).filter(
      (job) => job.pack_id === pack.id
    );
    const activeJob = jobs.find((job) => job.status === "downloading") || null;
    const latestJob = jobs[0] || null;
    const enabled = Boolean(data.enabled);

    let badgeClass = "missing";
    let badgeText = "Missing";
    if (pack.installed) {
      badgeClass = "installed";
      badgeText = "Installed";
    } else if (activeJob) {
      badgeClass = "active";
      badgeText = `Downloading ${Math.round(Number(activeJob.percent) || 0)}%`;
    } else if (latestJob && latestJob.status === "failed") {
      badgeClass = "failed";
      badgeText = "Failed";
    } else if (pack.resumable_bytes > 0) {
      badgeClass = "partial";
      badgeText = "Partial";
    }

    const files = (pack.files || [])
      .map((file) => {
        const jobFile = activeJob
          ? (activeJob.files || []).find((item) => item.name === file.name)
          : null;
        let icon = "fa-regular fa-circle";
        let note = utils.formatFileSize(file.size);
        if (file.present) {
          icon = "fa-solid fa-circle-check";
        } else if (jobFile && jobFile.status === "completed") {
          icon = "fa-solid fa-circle-check";
        } else if (jobFile && jobFile.status === "downloading") {
          icon = "fa-solid fa-arrow-down";
          note = `${utils.formatFileSize(jobFile.downloaded)} / ${utils.formatFileSize(
            file.size
          )}`;
        } else if (file.part_size > 0 || (file.local_size > 0 && file.local_size < file.size)) {
          icon = "fa-solid fa-pause";
          const have = Math.max(
            Number(file.part_size) || 0,
            file.local_size > 0 && file.local_size < file.size ? file.local_size : 0
          );
          note = `${utils.formatFileSize(have)} / ${utils.formatFileSize(file.size)}`;
        }
        return `<li class="video-download-file">
            <span class="video-download-file-icon"><i class="${icon}"></i></span>
            <span class="video-download-file-role">${escapeHtml(
              file.role_label || file.role || "File"
            )}</span>
            <span class="video-download-file-name" title="${escapeHtml(
              file.name
            )}">${escapeHtml(file.name)}</span>
            <span class="video-download-file-size">${escapeHtml(note)}</span>
          </li>`;
      })
      .join("");

    let actions = "";
    if (enabled && !pack.installed) {
      if (activeJob) {
        actions = `<button class="btn btn-sm btn-danger" type="button"
            data-download-action="cancel" data-job-id="${escapeHtml(activeJob.id)}">
            <i class="fa-solid fa-ban"></i> Cancel
          </button>`;
      } else {
        const label = pack.resumable_bytes > 0 ? "Resume download" : "Download";
        actions = `<button class="btn btn-sm btn-primary" type="button"
            data-download-action="start" data-pack-id="${escapeHtml(pack.id)}">
            <i class="fa-solid fa-cloud-arrow-down"></i> ${label}
          </button>`;
      }
    }

    let progress = "";
    if (activeJob) {
      const pct = Math.max(0, Math.min(100, Number(activeJob.percent) || 0));
      progress = `<div class="video-download-progress">
          <div class="video-progress-track">
            <div class="video-progress-fill" style="width:${pct}%"></div>
          </div>
          <span class="video-download-progress-text">${escapeHtml(
            describeDownload(activeJob)
          )}</span>
        </div>`;
    }

    let message = "";
    if (latestJob && latestJob.status === "failed" && latestJob.error) {
      message = `<p class="video-download-error">${escapeHtml(
        latestJob.error.message || "Download failed."
      )}</p>`;
    } else if (latestJob && latestJob.status === "cancelled") {
      message = `<p class="video-download-note">Download cancelled — partial files are kept so you can resume later.</p>`;
    }

    return `<div class="video-download-pack" data-pack-id="${escapeHtml(pack.id)}">
        <div class="video-download-head">
          <div class="video-download-title">
            <strong>${escapeHtml(pack.name)}</strong>
            <span class="video-download-badge ${badgeClass}">${escapeHtml(badgeText)}</span>
          </div>
          <div class="video-download-actions">${actions}</div>
        </div>
        <p class="video-download-desc">${escapeHtml(pack.description)}</p>
        <ul class="video-download-files">${files}</ul>
        <p class="video-download-target">Target folder: <code>${escapeHtml(
          pack.target_dir
        )}</code> · ${utils.formatFileSize(pack.total_size)} total${
      pack.license ? ` · ${escapeHtml(pack.license)}` : ""
    }</p>
        ${progress}
        ${message}
      </div>`;
  }

  function watchDownloadTransitions(data) {
    const latest = (Array.isArray(data && data.jobs) ? data.jobs : [])[0] || null;
    const previous = lastDownloadJobSeen;
    if (previous && latest && previous.id === latest.id && previous.status !== latest.status) {
      if (latest.status === "completed") {
        utils.toast(`Model pack "${latest.pack_name}" downloaded`, "success");
        refreshVideoStatus({ silent: true });
        refreshVideoModels();
      } else if (latest.status === "failed") {
        const message =
          (latest.error && latest.error.message) || "Model download failed.";
        utils.toast(message, "error");
      } else if (latest.status === "cancelled") {
        utils.toast("Model download cancelled", "info");
      }
    }
    lastDownloadJobSeen = latest ? { id: latest.id, status: latest.status } : null;
  }

  function renderDownloads(data) {
    if (!downloadsSectionEl || !downloadsListEl) return;
    const packs = Array.isArray(data && data.packs) ? data.packs : [];
    downloadsSectionEl.style.display = packs.length ? "block" : "none";
    if (downloadsHintEl) {
      if (!data.enabled) {
        downloadsHintEl.textContent =
          "Model downloads are disabled on this dashboard (set SD_ALLOW_DOWNLOADS=true to enable them).";
      } else {
        downloadsHintEl.textContent =
          "Files are fetched from huggingface.co only when you click Download, verified " +
          "(size and SHA-256) and saved to the model folder. Only one download runs at a time.";
      }
    }
    downloadsListEl.innerHTML = packs
      .map((pack) => renderDownloadPack(pack, data))
      .join("");
    watchDownloadTransitions(data);
  }

  function scheduleDownloadPoll(active) {
    if (downloadsPollTimer) {
      clearTimeout(downloadsPollTimer);
      downloadsPollTimer = null;
    }
    if (active) {
      downloadsPollTimer = setTimeout(
        () => refreshVideoDownloads({ silent: true }),
        1000
      );
    }
  }

  async function refreshVideoDownloads(options) {
    if (!downloadsListEl) return null;
    const silent = options === true || (options && options.silent);
    try {
      const data = await ollamaClient.videoDownloads();
      renderDownloads(data);
      scheduleDownloadPoll(Boolean(data && data.active_job));
      return data;
    } catch (err) {
      // Keep polling through transient errors while a transfer is known active.
      scheduleDownloadPoll(
        Boolean(lastDownloadJobSeen && lastDownloadJobSeen.status === "downloading")
      );
      if (!silent) {
        if (downloadsSectionEl) downloadsSectionEl.style.display = "block";
        if (downloadsHintEl) {
          downloadsHintEl.textContent = err.message || "Failed to load the model packs.";
        }
      }
      return null;
    }
  }

  async function startDownload(packId) {
    try {
      const job = await ollamaClient.startVideoDownload(packId);
      lastDownloadJobSeen = { id: job.id, status: job.status };
      utils.toast(`Downloading ${job.pack_name || "model pack"}...`, "info");
    } catch (err) {
      utils.toast(err.message || "Failed to start the download", "error");
    }
    await refreshVideoDownloads({ silent: true });
  }

  async function cancelDownload(jobId) {
    try {
      const job = await ollamaClient.cancelVideoDownload(jobId);
      if (job && job.status === "cancelled") {
        lastDownloadJobSeen = { id: job.id, status: job.status };
        utils.toast("Model download cancelled", "info");
      } else {
        utils.toast("Cancelling download...", "info");
      }
    } catch (err) {
      utils.toast(err.message || "Failed to cancel the download", "error");
    }
    await refreshVideoDownloads({ silent: true });
  }

  function handleDownloadsClick(event) {
    const button =
      event.target && event.target.closest
        ? event.target.closest("button[data-download-action]")
        : null;
    if (!button || button.disabled) return;
    const action = button.dataset.downloadAction;
    if (action === "start") {
      button.disabled = true;
      startDownload(button.dataset.packId);
    } else if (action === "cancel") {
      button.disabled = true;
      cancelDownload(button.dataset.jobId);
    }
  }

  // ---- Events / init ----

  function bindEvents() {
    if (formEl) formEl.addEventListener("submit", generateVideo);
    if (profileEl) {
      profileEl.addEventListener("change", () => applyProfile(profileEl.value));
    }
    if (initInputEl) initInputEl.addEventListener("change", handleInitImageChange);
    if (initClearBtn) initClearBtn.addEventListener("click", clearInitImage);
    if (downloadsListEl) {
      downloadsListEl.addEventListener("click", handleDownloadsClick);
    }
    if (reusePromptBtn) {
      reusePromptBtn.disabled = true;
      reusePromptBtn.addEventListener("click", reusePrompt);
    }
    if (presetsEl) {
      presetsEl.addEventListener("click", (event) => {
        const button = event.target.closest ? event.target.closest("button[data-width]") : null;
        if (!button) return;
        if (widthEl) widthEl.value = button.dataset.width;
        if (heightEl) heightEl.value = button.dataset.height;
      });
    }
  }

  async function init() {
    bindEvents();
    if (!videoApiReady()) {
      showError("The video API client is unavailable. Reload the page.");
      renderStatus({
        available: false,
        reachable: false,
        supports_video: false,
        autostart: false,
        hints: ["Reload the dashboard to pick up the video API client."],
      });
      return;
    }
    await refreshVideos();
  }

  // ---- Public API (inline handlers in videos.html) ----
  window.refreshVideos = refreshVideos;
  window.refreshVideoStatus = refreshVideoStatus;
  window.loadVideoGallery = loadVideoGallery;
  window.deleteVideoOutput = deleteVideoOutput;
  window.cancelVideoJob = cancelVideoJob;
  window.stopVideoServer = stopVideoServer;
  window.refreshVideoDownloads = refreshVideoDownloads;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
