/**
 * Images Page Controller
 * Generates images through the stable-diffusion.cpp backend and manages the
 * locally saved PNG gallery.
 */

(function () {
  "use strict";

  // ---- DOM References ----
  const formEl = document.getElementById("imageForm");
  const modelEl = document.getElementById("imageModel");
  const modelHintEl = document.getElementById("imageModelHint");
  const sourceInputEl = document.getElementById("imageSourceInput");
  const sourcePreviewEl = document.getElementById("imageSourcePreview");
  const sourceThumbEl = document.getElementById("imageSourceThumb");
  const sourceNameEl = document.getElementById("imageSourceName");
  const sourceClearBtn = document.getElementById("imageSourceClearBtn");
  const strengthGroupEl = document.getElementById("imageStrengthGroup");
  const strengthEl = document.getElementById("imageDenoisingStrength");
  const strengthValueEl = document.getElementById("imageDenoisingValue");
  const sourceHintEl = document.getElementById("imageSourceHint");
  const promptEl = document.getElementById("imagePrompt");
  const negativeEl = document.getElementById("imageNegativePrompt");
  const widthEl = document.getElementById("imageWidth");
  const heightEl = document.getElementById("imageHeight");
  const stepsEl = document.getElementById("imageSteps");
  const cfgEl = document.getElementById("imageCfg");
  const seedEl = document.getElementById("imageSeed");
  const batchEl = document.getElementById("imageBatch");
  const presetsEl = document.getElementById("sizePresets");
  const errorEl = document.getElementById("imageError");
  const progressEl = document.getElementById("imageProgress");
  const progressTextEl = document.getElementById("imageProgressText");
  const generateBtn = document.getElementById("imageGenerateBtn");
  const generateLabelEl = document.getElementById("imageGenerateBtnLabel");
  const stopServerBtn = document.getElementById("imageStopServerBtn");
  const statusLoadingEl = document.getElementById("imageStatusLoading");
  const statusBodyEl = document.getElementById("imageStatusBody");
  const statusDotEl = document.getElementById("imageStatusDot");
  const statusTitleEl = document.getElementById("imageStatusTitle");
  const statusTagEl = document.getElementById("imageStatusTag");
  const statusDetailEl = document.getElementById("imageStatusDetail");
  const statusHintsEl = document.getElementById("imageStatusHints");
  const resultPanelEl = document.getElementById("imageResult");
  const resultEmptyEl = document.getElementById("imageResultEmpty");
  const resultContentEl = document.getElementById("imageResultContent");
  const resultImgEl = document.getElementById("imageResultImg");
  const resultMetaEl = document.getElementById("imageResultMeta");
  const downloadLinkEl = document.getElementById("imageDownloadLink");
  const reusePromptBtn = document.getElementById("imageReusePromptBtn");
  const useResultSourceBtn = document.getElementById("imageUseResultSourceBtn");
  const expandResultBtn = document.getElementById("imageExpandBtn");
  const galleryEl = document.getElementById("imageGallery");
  const galleryBodyEl = document.getElementById("imageGalleryBody");
  const galleryLoadingEl = document.getElementById("imageGalleryLoading");
  const galleryEmptyEl = document.getElementById("imageGalleryEmpty");
  const galleryToggleBtn = document.getElementById("imageGalleryToggleBtn");
  const galleryToggleIconEl = document.getElementById("imageGalleryToggleIcon");
  const galleryToggleLabelEl = document.getElementById("imageGalleryToggleLabel");
  const albumOpenBtn = document.getElementById("albumOpenBtn");
  const albumOverlayEl = document.getElementById("albumOverlay");
  const albumCounterEl = document.getElementById("albumCounter");
  const albumDownloadEl = document.getElementById("albumDownload");
  const albumDeleteBtn = document.getElementById("albumDelete");
  const albumCloseBtn = document.getElementById("albumClose");
  const albumPrevBtn = document.getElementById("albumPrev");
  const albumNextBtn = document.getElementById("albumNext");
  const albumStageEl = document.getElementById("albumStage");
  const albumImageEl = document.getElementById("albumImage");
  const albumMetaEl = document.getElementById("albumMeta");
  const albumZoomInBtn = document.getElementById("albumZoomIn");
  const albumZoomOutBtn = document.getElementById("albumZoomOut");
  const albumZoomResetBtn = document.getElementById("albumZoomReset");

  // ---- State ----
  const MODEL_STORAGE_KEY = "ollama-dashboard-image-model";
  const GALLERY_HIDDEN_KEY = "ollama-dashboard-image-gallery-hidden";
  // Mirror the backend limits (init_image max_length in routes.py and the
  // upload cap shared with the Videos page).
  const MAX_SOURCE_IMAGE_BYTES = 15 * 1024 * 1024;
  const MAX_SOURCE_IMAGE_CHARS = 21000000;
  const DEFAULT_EDIT_STRENGTH = 0.65;
  const SOURCE_IMAGE_TYPES = ["image/png", "image/jpeg", "image/jpg"];
  const DEFAULT_SOURCE_HINT = sourceHintEl
    ? sourceHintEl.textContent.trim().replace(/\s+/g, " ")
    : "";
  const DEFAULT_PROMPT_PLACEHOLDER = promptEl ? promptEl.placeholder : "";
  const ALBUM_MIN_ZOOM = 1;
  const ALBUM_MAX_ZOOM = 8;
  const ALBUM_ZOOM_STEP = 1.5;
  const ALBUM_DOUBLE_CLICK_ZOOM = 2.5;
  let currentStatus = null;
  let generating = false;
  let lastRequest = null;
  let modelInitialized = false;
  let sourceImageData = null;
  let sourceImageName = "";
  let resultFilename = "";
  let galleryImages = [];
  let galleryHidden = false;
  let albumOpen = false;
  let albumIndex = 0;
  let albumLastFocus = null;
  let albumTouchStartX = null;
  let albumZoom = 1;
  let albumPanX = 0;
  let albumPanY = 0;
  let albumPanning = false;
  let albumPanStart = null;
  let albumPinchDistance = null;

  function escapeHtml(value) {
    return utils.escapeHtml(value === undefined || value === null ? "" : String(value));
  }

  function formatElapsed(ms) {
    const seconds = (Number(ms) || 0) / 1000;
    return seconds >= 10 ? `${seconds.toFixed(0)}s` : `${seconds.toFixed(1)}s`;
  }

  function showError(message) {
    if (!errorEl) return;
    errorEl.textContent = message || "";
    errorEl.style.display = message ? "block" : "none";
  }

  function imageApiReady() {
    return (
      window.ollamaClient &&
      typeof ollamaClient.imageStatus === "function" &&
      typeof ollamaClient.imageGenerate === "function" &&
      typeof ollamaClient.imageOutputs === "function" &&
      typeof ollamaClient.deleteImageOutput === "function" &&
      typeof ollamaClient.stopImageServer === "function"
    );
  }

  function setProgress(visible, text) {
    if (progressEl) progressEl.style.display = visible ? "flex" : "none";
    if (progressTextEl && text) progressTextEl.textContent = text;
  }

  // ---- Model selection ----

  function readStoredModel() {
    try {
      return localStorage.getItem(MODEL_STORAGE_KEY) || "";
    } catch (_) {
      return "";
    }
  }

  function rememberModel(value) {
    try {
      if (value) localStorage.setItem(MODEL_STORAGE_KEY, value);
      else localStorage.removeItem(MODEL_STORAGE_KEY);
    } catch (_) {
      /* storage may be unavailable (private mode) */
    }
  }

  function availableModels() {
    return currentStatus && Array.isArray(currentStatus.models)
      ? currentStatus.models
      : [];
  }

  function modelById(id) {
    if (!id) return null;
    return availableModels().find((model) => model && model.id === id) || null;
  }

  function describeModel(model) {
    if (!model) return "";
    const parts = [];
    if (model.folder) parts.push(`folder: ${model.folder}`);
    if (model.size_bytes) parts.push(utils.formatFileSize(model.size_bytes));
    if (!model.complete && Array.isArray(model.missing) && model.missing.length) {
      parts.push(`missing: ${model.missing.join(", ")}`);
    }
    return parts.join(" · ");
  }

  function populateModelSelect(status) {
    if (!modelEl) return;
    if (!status || !Array.isArray(status.models)) return;
    const models = status.models;
    const previous = modelEl.value;

    const options = [];
    const autoOption = document.createElement("option");
    autoOption.value = "";
    autoOption.textContent = "Auto (use the default model)";
    options.push(autoOption);
    models.forEach((model) => {
      const option = document.createElement("option");
      option.value = model.id;
      const label = model.complete ? model.name : `${model.name} (incomplete)`;
      option.textContent = model.folder ? `${label} — ${model.folder}` : label;
      option.disabled = !model.complete;
      options.push(option);
    });
    modelEl.innerHTML = "";
    options.forEach((option) => modelEl.appendChild(option));

    const isSelectable = (id) =>
      Boolean(id) && models.some((model) => model.id === id && model.complete);

    let selection = previous || "";
    if (!modelInitialized) {
      const candidates = [readStoredModel(), status.active_model, status.default_model];
      selection = "";
      for (const candidate of candidates) {
        if (isSelectable(candidate)) {
          selection = candidate;
          break;
        }
      }
    } else if (selection && !isSelectable(selection)) {
      selection = "";
      if (isSelectable(status.active_model)) selection = status.active_model;
      else if (isSelectable(status.default_model)) selection = status.default_model;
    }
    modelInitialized = true;
    modelEl.value = selection;
    modelEl.disabled = generating;
  }

  function updateModelHint() {
    if (!modelHintEl) return;
    if (!currentStatus || !Array.isArray(currentStatus.models)) return;
    const selected = modelEl ? modelById(modelEl.value) : null;
    const fallbackId = currentStatus && currentStatus.default_model;
    const effective = selected || modelById(fallbackId);
    if (!effective) {
      modelHintEl.textContent =
        "No complete image model was found. Put a diffusion GGUF, a text encoder and a VAE in SD_MODEL_DIR or ~/models/<model>/.";
      return;
    }
    const details = describeModel(effective);
    const parts = [];
    if (selected) {
      parts.push(`Selected: ${effective.name}${details ? ` (${details})` : ""}.`);
    } else {
      parts.push(
        `Auto uses the default model: ${effective.name}${details ? ` (${details})` : ""}.`
      );
    }
    const activeId = currentStatus && currentStatus.active_model;
    if (currentStatus && currentStatus.reachable && activeId && activeId !== effective.id) {
      parts.push(
        "The backend is running a different model, so it restarts with the new weights on Generate."
      );
    }
    modelHintEl.textContent = parts.join(" ");
  }

  // ---- Source photo (img2img) ----

  function parseStrength() {
    const value = strengthEl ? Number(strengthEl.value) : DEFAULT_EDIT_STRENGTH;
    if (!Number.isFinite(value)) return DEFAULT_EDIT_STRENGTH;
    return Math.min(1, Math.max(0, value));
  }

  function updateStrengthLabel() {
    if (strengthValueEl) strengthValueEl.textContent = parseStrength().toFixed(2);
  }

  function setDefaultSourceHint() {
    if (sourceHintEl) sourceHintEl.textContent = DEFAULT_SOURCE_HINT;
  }

  function updateEditModeUi() {
    const editing = Boolean(sourceImageData);
    if (sourcePreviewEl) sourcePreviewEl.style.display = editing ? "flex" : "none";
    if (strengthGroupEl) strengthGroupEl.style.display = editing ? "flex" : "none";
    if (generateLabelEl) generateLabelEl.textContent = editing ? "Edit image" : "Generate";
    if (promptEl) {
      promptEl.placeholder = editing
        ? "Describe the edit, e.g. turn the background into a snowy mountain at sunset..."
        : DEFAULT_PROMPT_PLACEHOLDER;
    }
  }

  function syncSourceControls() {
    const unavailable = !(currentStatus && currentStatus.available);
    if (sourceInputEl) sourceInputEl.disabled = generating || unavailable;
    if (strengthEl) strengthEl.disabled = generating;
    if (sourceClearBtn) sourceClearBtn.disabled = generating;
    if (useResultSourceBtn) {
      const hasResult = Boolean(resultImgEl && resultImgEl.getAttribute("src"));
      useResultSourceBtn.disabled = generating || !hasResult;
    }
    if (expandResultBtn) {
      const hasResult = Boolean(resultImgEl && resultImgEl.getAttribute("src"));
      expandResultBtn.disabled = !hasResult;
    }
  }

  function clearSourceImage() {
    sourceImageData = null;
    sourceImageName = "";
    if (sourceInputEl) sourceInputEl.value = "";
    if (sourceThumbEl) sourceThumbEl.removeAttribute("src");
    if (sourceNameEl) sourceNameEl.textContent = "";
    setDefaultSourceHint();
    updateEditModeUi();
    syncSourceControls();
  }

  function fitSourceDimensions(width, height) {
    if (!width || !height) return null;
    let w = Number(width);
    let h = Number(height);
    if (!Number.isFinite(w) || !Number.isFinite(h)) return null;
    const maxSide = Math.max(w, h);
    if (maxSide > 2048) {
      const scale = 2048 / maxSide;
      w *= scale;
      h *= scale;
    }
    w = Math.min(2048, Math.max(64, Math.round(w / 8) * 8));
    h = Math.min(2048, Math.max(64, Math.round(h / 8) * 8));
    return { width: w, height: h };
  }

  function applySourceImage(data, name, width, height) {
    sourceImageData = data;
    sourceImageName = name || "source image";
    if (sourceThumbEl) sourceThumbEl.src = data;
    if (sourceNameEl) sourceNameEl.textContent = sourceImageName;
    const fitted = fitSourceDimensions(width, height);
    if (fitted) {
      if (widthEl) widthEl.value = fitted.width;
      if (heightEl) heightEl.value = fitted.height;
      if (sourceHintEl) {
        const original =
          width && height ? `${width} × ${height}` : `${fitted.width} × ${fitted.height}`;
        const resized =
          Boolean(width && height) && (fitted.width !== width || fitted.height !== height);
        sourceHintEl.textContent = resized
          ? `Source image is ${original}; output size set to ${fitted.width} × ${fitted.height} (multiples of 8, max 2048). Lower denoising strength keeps more of the photo; higher follows the prompt more closely.`
          : `Source image ${original}. Lower denoising strength keeps more of the photo; higher follows the prompt more closely.`;
      }
    } else {
      setDefaultSourceHint();
    }
    updateStrengthLabel();
    updateEditModeUi();
    syncSourceControls();
  }

  function imageDimensions(dataUrl) {
    return new Promise((resolve) => {
      const probe = new Image();
      probe.onload = () => {
        resolve({
          width: probe.naturalWidth || probe.width || 0,
          height: probe.naturalHeight || probe.height || 0,
        });
      };
      probe.onerror = () => resolve(null);
      probe.src = dataUrl;
    });
  }

  function readSourceFile(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const data = typeof reader.result === "string" ? reader.result : "";
        if (!data) reject(new Error("Could not read the source image."));
        else if (data.length > MAX_SOURCE_IMAGE_CHARS) {
          reject(new Error("The source image is too large to embed in a request."));
        } else resolve(data);
      };
      reader.onerror = () => reject(new Error("Could not read the source image."));
      reader.readAsDataURL(file);
    });
  }

  async function handleSourceImageChange() {
    const file = sourceInputEl && sourceInputEl.files && sourceInputEl.files[0];
    if (!file) return;
    const type = (file.type || "").toLowerCase();
    if (SOURCE_IMAGE_TYPES.indexOf(type) === -1) {
      utils.toast("Choose a PNG or JPEG image to edit.", "error");
      clearSourceImage();
      return;
    }
    if (file.size > MAX_SOURCE_IMAGE_BYTES) {
      utils.toast("The source image is larger than 15 MB.", "error");
      clearSourceImage();
      return;
    }
    try {
      const data = await readSourceFile(file);
      const dims = await imageDimensions(data);
      if (!dims || !dims.width || !dims.height) {
        throw new Error("The selected file could not be decoded as an image.");
      }
      applySourceImage(data, file.name, dims.width, dims.height);
    } catch (err) {
      utils.toast(err.message || "Could not load the source image.", "error");
      clearSourceImage();
    }
  }

  async function useResultAsSource() {
    const sourceUrl = resultImgEl && resultImgEl.getAttribute("src");
    if (!sourceUrl) return;
    try {
      const response = await fetch(sourceUrl);
      if (!response.ok) throw new Error("Could not load the result image.");
      const blob = await response.blob();
      const type = (blob.type || "").toLowerCase();
      if (type && SOURCE_IMAGE_TYPES.indexOf(type) === -1) {
        throw new Error("The result image is not a PNG or JPEG.");
      }
      if (blob.size > MAX_SOURCE_IMAGE_BYTES) {
        throw new Error("The result image is larger than 15 MB.");
      }
      const data = await readSourceFile(blob);
      const dims = await imageDimensions(data);
      if (!dims || !dims.width || !dims.height) {
        throw new Error("The result image could not be decoded.");
      }
      const name =
        (downloadLinkEl && downloadLinkEl.getAttribute("download")) || "Latest result";
      applySourceImage(data, name, dims.width, dims.height);
      if (promptEl) promptEl.focus();
      utils.toast("Loaded the result as the source image for editing.", "success");
    } catch (err) {
      utils.toast(err.message || "Could not use the result as a source image.", "error");
    }
  }

  // ---- Backend status ----

  function renderStatus(status) {
    currentStatus = status;
    if (statusLoadingEl) statusLoadingEl.style.display = "none";
    if (statusBodyEl) statusBodyEl.style.display = "flex";

    const reachable = Boolean(status && status.reachable);
    const available = Boolean(status && status.available);

    if (statusDotEl) {
      statusDotEl.classList.toggle("connected", reachable);
      statusDotEl.classList.toggle("error", !reachable && !available);
    }
    if (statusTitleEl) {
      statusTitleEl.textContent = reachable
        ? "Image backend ready"
        : available
        ? "Image backend ready to start"
        : "Image backend unavailable";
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
      statusDetailEl.textContent = parts.join(" · ");
    }

    if (statusHintsEl) {
      const hints = Array.isArray(status.hints) ? status.hints : [];
      statusHintsEl.innerHTML = hints.map((hint) => `<li>${escapeHtml(hint)}</li>`).join("");
    }

    if (stopServerBtn) {
      stopServerBtn.style.display = reachable && status.managed ? "inline-flex" : "none";
    }
    populateModelSelect(status);
    updateModelHint();
    if (modelEl) modelEl.disabled = generating || !available;
    if (generateBtn && !generating) {
      generateBtn.disabled = !available;
    }
    syncSourceControls();
  }

  async function refreshImageStatus(options) {
    const silent = options === true || (options && options.silent);
    if (!silent) {
      if (statusLoadingEl) statusLoadingEl.style.display = "flex";
      if (statusBodyEl) statusBodyEl.style.display = "none";
    }
    try {
      const status = await ollamaClient.imageStatus();
      renderStatus(status);
      return status;
    } catch (err) {
      renderStatus({
        available: false,
        reachable: false,
        autostart: false,
        hints: [err.message || "Failed to check the image backend."],
      });
      return null;
    }
  }

  async function refreshImages() {
    await Promise.all([refreshImageStatus(), loadImageGallery()]);
  }

  // ---- Result panel ----

  function displayResult(result) {
    if (!result || !Array.isArray(result.images) || result.images.length === 0) return;
    const first = result.images[0];
    const params = result.parameters || {};
    resultFilename = first.filename || "";

    if (resultEmptyEl) resultEmptyEl.style.display = "none";
    if (resultContentEl) resultContentEl.style.display = "flex";
    if (resultImgEl) {
      resultImgEl.src = first.url;
      resultImgEl.alt = params.prompt || "Generated image";
      resultImgEl.title = "View full screen";
    }
    if (downloadLinkEl) {
      downloadLinkEl.href = first.url;
      downloadLinkEl.setAttribute("download", first.filename || "image.png");
    }

    if (resultMetaEl) {
      const items = [];
      if (params.model || result.model_name) {
        items.push(["Model", params.model || result.model_name]);
      }
      const mode = result.mode || params.mode;
      if (mode) {
        items.push(["Mode", mode === "img2img" ? "Edit (img2img)" : "Text to image"]);
      }
      if (params.denoising_strength !== undefined && params.denoising_strength !== null) {
        items.push(["Strength", params.denoising_strength]);
      }
      items.push(
        ["Dimensions", `${params.width || "?"} × ${params.height || "?"}`],
        ["Steps", params.steps || "?"],
        ["CFG", params.cfg_scale !== undefined ? params.cfg_scale : "?"],
        ["Seed", result.seed !== undefined && result.seed !== null ? result.seed : "random"],
        ["Time", formatElapsed(result.elapsed_ms)]
      );
      if (result.images.length > 1) items.push(["Batch", `${result.images.length} images`]);
      const grid = items
        .map(
          ([label, value]) =>
            `<div class="image-meta-item"><span class="image-meta-label">${escapeHtml(
              label
            )}</span><span class="image-meta-value">${escapeHtml(value)}</span></div>`
        )
        .join("");
      const promptText = params.prompt
        ? `<p class="image-result-prompt">${escapeHtml(params.prompt)}</p>`
        : "";
      resultMetaEl.innerHTML = promptText + `<div class="image-meta-grid">${grid}</div>`;
    }

    if (reusePromptBtn) reusePromptBtn.disabled = false;
    syncSourceControls();
  }

  // ---- Saved gallery ----

  function imageOutputUrl(filename) {
    return `/api/image/outputs/${encodeURIComponent(filename)}`;
  }

  function formatImageDate(value) {
    const created = value ? new Date(value) : null;
    return created && !Number.isNaN(created.getTime())
      ? created.toLocaleString()
      : "unknown date";
  }

  // ---- Gallery visibility ----

  function readStoredGalleryHidden() {
    try {
      return localStorage.getItem(GALLERY_HIDDEN_KEY) === "1";
    } catch (_) {
      return false;
    }
  }

  function rememberGalleryHidden(value) {
    try {
      if (value) localStorage.setItem(GALLERY_HIDDEN_KEY, "1");
      else localStorage.removeItem(GALLERY_HIDDEN_KEY);
    } catch (_) {
      /* storage may be unavailable (private mode) */
    }
  }

  function applyGalleryVisibility() {
    if (galleryBodyEl) galleryBodyEl.style.display = galleryHidden ? "none" : "";
    // Keep the latest result image masked while images are hidden.
    if (resultPanelEl) resultPanelEl.classList.toggle("images-hidden", galleryHidden);
    if (galleryToggleBtn) {
      galleryToggleBtn.setAttribute("aria-expanded", galleryHidden ? "false" : "true");
      galleryToggleBtn.title = galleryHidden
        ? "Show generated images"
        : "Hide generated images";
    }
    if (galleryToggleLabelEl) {
      galleryToggleLabelEl.textContent = galleryHidden ? "Show images" : "Hide images";
    }
    if (galleryToggleIconEl) {
      galleryToggleIconEl.classList.toggle("fa-eye", !galleryHidden);
      galleryToggleIconEl.classList.toggle("fa-eye-slash", galleryHidden);
    }
  }

  function toggleGalleryVisibility() {
    galleryHidden = !galleryHidden;
    rememberGalleryHidden(galleryHidden);
    applyGalleryVisibility();
  }

  function renderGallery(images) {
    if (!galleryEl) return;
    const list = Array.isArray(images) ? images : [];
    galleryImages = list;
    if (albumOpenBtn) albumOpenBtn.disabled = list.length === 0;
    if (list.length === 0) {
      galleryEl.innerHTML = "";
      if (galleryEmptyEl) galleryEmptyEl.style.display = "flex";
      if (albumOpen) closeAlbum();
      return;
    }
    if (galleryEmptyEl) galleryEmptyEl.style.display = "none";

    galleryEl.innerHTML = list
      .map((image, index) => {
        const filename = escapeHtml(image.filename);
        const url = escapeHtml(imageOutputUrl(image.filename));
        const createdLabel = escapeHtml(formatImageDate(image.created_at));
        return `
        <div class="image-card" data-filename="${filename}">
          <a class="image-card-frame" href="${url}" target="_blank" rel="noopener noreferrer"
             data-album-index="${index}" title="View full screen">
            <img src="${url}" alt="Generated image ${filename}" loading="lazy">
          </a>
          <div class="image-card-footer">
            <div class="image-card-meta">
              <span class="image-card-name" title="${filename}">${filename}</span>
              <span class="image-card-sub">${createdLabel} · ${utils.formatFileSize(
          image.size
        )}</span>
            </div>
            <div class="image-card-actions">
              <a class="btn btn-sm btn-secondary" href="${url}" download="${filename}" title="Download">
                <i class="fa-solid fa-download"></i>
              </a>
              <button class="btn btn-danger btn-sm" type="button"
                      onclick="window.deleteImageOutput('${filename}')" title="Delete image">
                <i class="fa-solid fa-trash"></i>
              </button>
            </div>
          </div>
        </div>`;
      })
      .join("");
    if (albumOpen) syncAlbumAfterGalleryChange();
  }

  // ---- Fullscreen album ----

  function clampAlbumPan() {
    if (albumZoom <= ALBUM_MIN_ZOOM + 0.001) {
      albumPanX = 0;
      albumPanY = 0;
      return;
    }
    if (!albumImageEl) return;
    // The img box fills the stage and object-fit: contain letterboxes inside it,
    // so clamp against the rendered image content rather than the whole box.
    const boxW = albumImageEl.clientWidth;
    const boxH = albumImageEl.clientHeight;
    const natW = albumImageEl.naturalWidth;
    const natH = albumImageEl.naturalHeight;
    let contentW = boxW;
    let contentH = boxH;
    if (boxW && boxH && natW && natH) {
      const fit = Math.min(boxW / natW, boxH / natH);
      contentW = natW * fit;
      contentH = natH * fit;
    }
    const maxX = Math.max(0, (contentW * albumZoom - boxW) / 2);
    const maxY = Math.max(0, (contentH * albumZoom - boxH) / 2);
    albumPanX = Math.min(maxX, Math.max(-maxX, albumPanX));
    albumPanY = Math.min(maxY, Math.max(-maxY, albumPanY));
  }

  function applyAlbumTransform() {
    if (albumImageEl) {
      albumImageEl.style.transform =
        albumZoom <= ALBUM_MIN_ZOOM + 0.001
          ? ""
          : `translate(${albumPanX}px, ${albumPanY}px) scale(${albumZoom})`;
    }
    const zoomed = albumZoom > ALBUM_MIN_ZOOM + 0.001;
    if (albumStageEl) {
      albumStageEl.classList.toggle("zoomed", zoomed);
      if (!zoomed) albumStageEl.classList.remove("panning");
    }
    if (albumZoomResetBtn) albumZoomResetBtn.textContent = `${Math.round(albumZoom * 100)}%`;
    if (albumZoomInBtn) albumZoomInBtn.disabled = albumZoom >= ALBUM_MAX_ZOOM - 0.001;
    if (albumZoomOutBtn) albumZoomOutBtn.disabled = albumZoom <= ALBUM_MIN_ZOOM + 0.001;
  }

  function resetAlbumZoom() {
    albumZoom = 1;
    albumPanX = 0;
    albumPanY = 0;
    albumPanning = false;
    albumPanStart = null;
    albumPinchDistance = null;
    applyAlbumTransform();
  }

  function setAlbumZoom(nextZoom, clientX, clientY) {
    const clamped = Math.min(ALBUM_MAX_ZOOM, Math.max(ALBUM_MIN_ZOOM, nextZoom));
    // Anchor the zoom on the pointer when coordinates are supplied (wheel, pinch,
    // double-click) so the point under the cursor stays put.
    if (
      albumStageEl &&
      Number.isFinite(clientX) &&
      Number.isFinite(clientY) &&
      albumZoom > 0
    ) {
      const rect = albumStageEl.getBoundingClientRect();
      const pointX = clientX - (rect.left + rect.width / 2);
      const pointY = clientY - (rect.top + rect.height / 2);
      const ratio = clamped / albumZoom;
      albumPanX = pointX - (pointX - albumPanX) * ratio;
      albumPanY = pointY - (pointY - albumPanY) * ratio;
    }
    albumZoom = clamped;
    clampAlbumPan();
    applyAlbumTransform();
  }

  function stepAlbumZoom(direction) {
    const factor = direction > 0 ? ALBUM_ZOOM_STEP : 1 / ALBUM_ZOOM_STEP;
    setAlbumZoom(albumZoom * factor);
  }

  function handleAlbumWheel(event) {
    if (!albumOpen) return;
    event.preventDefault();
    // Trackpad "pinch" arrives as ctrl+wheel with small deltas.
    const scale = event.ctrlKey ? 0.01 : 0.0015;
    const factor = Math.min(ALBUM_ZOOM_STEP, Math.max(1 / ALBUM_ZOOM_STEP, Math.exp(-event.deltaY * scale)));
    setAlbumZoom(albumZoom * factor, event.clientX, event.clientY);
  }

  function handleAlbumDoubleClick(event) {
    if (!albumOpen) return;
    event.preventDefault();
    if (albumZoom > ALBUM_MIN_ZOOM + 0.001) resetAlbumZoom();
    else setAlbumZoom(ALBUM_DOUBLE_CLICK_ZOOM, event.clientX, event.clientY);
  }

  function handleAlbumPointerDown(event) {
    if (!albumOpen || albumZoom <= ALBUM_MIN_ZOOM + 0.001) return;
    if (event.pointerType === "touch") return; // touch pan is handled separately
    if (event.button !== undefined && event.button !== 0) return;
    albumPanning = true;
    albumPanStart = {
      x: event.clientX,
      y: event.clientY,
      panX: albumPanX,
      panY: albumPanY,
    };
    if (albumStageEl) albumStageEl.classList.add("panning");
  }

  function handleAlbumPointerMove(event) {
    if (!albumPanning || !albumPanStart) return;
    albumPanX = albumPanStart.panX + (event.clientX - albumPanStart.x);
    albumPanY = albumPanStart.panY + (event.clientY - albumPanStart.y);
    clampAlbumPan();
    applyAlbumTransform();
  }

  function handleAlbumPointerUp() {
    if (!albumPanning && !albumPanStart) return;
    albumPanning = false;
    albumPanStart = null;
    if (albumStageEl) albumStageEl.classList.remove("panning");
  }

  function albumTouchDistance(touches) {
    if (!touches || touches.length < 2) return 0;
    return Math.hypot(
      touches[0].clientX - touches[1].clientX,
      touches[0].clientY - touches[1].clientY
    );
  }

  function handleAlbumTouchMove(event) {
    if (!albumOpen || !event.touches) return;
    if (event.touches.length === 2) {
      event.preventDefault();
      const distance = albumTouchDistance(event.touches);
      if (albumPinchDistance && distance > 0) {
        const midX = (event.touches[0].clientX + event.touches[1].clientX) / 2;
        const midY = (event.touches[0].clientY + event.touches[1].clientY) / 2;
        setAlbumZoom(albumZoom * (distance / albumPinchDistance), midX, midY);
      }
      albumPinchDistance = distance;
      return;
    }
    if (albumZoom > ALBUM_MIN_ZOOM + 0.001 && albumPanStart && event.touches.length === 1) {
      event.preventDefault();
      const touch = event.touches[0];
      albumPanX = albumPanStart.panX + (touch.clientX - albumPanStart.x);
      albumPanY = albumPanStart.panY + (touch.clientY - albumPanStart.y);
      clampAlbumPan();
      applyAlbumTransform();
    }
  }

  function preloadAlbumNeighbours() {
    const total = galleryImages.length;
    if (total < 2) return;
    [albumIndex - 1, albumIndex + 1].forEach((offset) => {
      const wrapped = ((offset % total) + total) % total;
      const neighbour = galleryImages[wrapped];
      if (neighbour) {
        const probe = new Image();
        probe.src = imageOutputUrl(neighbour.filename);
      }
    });
  }

  function renderAlbum() {
    if (!albumImageEl || galleryImages.length === 0) return;
    const total = galleryImages.length;
    albumIndex = ((albumIndex % total) + total) % total;
    const image = galleryImages[albumIndex];
    const url = imageOutputUrl(image.filename);

    albumImageEl.src = url;
    albumImageEl.alt = `Generated image ${image.filename}`;
    if (albumCounterEl) albumCounterEl.textContent = `${albumIndex + 1} / ${total}`;
    if (albumDownloadEl) {
      albumDownloadEl.href = url;
      albumDownloadEl.setAttribute("download", image.filename);
    }
    if (albumMetaEl) {
      const sub = [formatImageDate(image.created_at), utils.formatFileSize(image.size)]
        .filter(Boolean)
        .join(" · ");
      albumMetaEl.innerHTML =
        `<span class="album-meta-name">${escapeHtml(image.filename)}</span>` +
        `<span class="album-meta-sub">${escapeHtml(sub)}</span>` +
        `<span class="album-meta-hint">Scroll, pinch or double-click to zoom · drag to pan</span>`;
    }
    const single = total < 2;
    [albumPrevBtn, albumNextBtn].forEach((button) => {
      if (!button) return;
      button.disabled = single;
      button.hidden = single;
    });
    resetAlbumZoom();
    preloadAlbumNeighbours();
  }

  function openAlbum(index) {
    if (!albumOverlayEl || galleryImages.length === 0) return;
    if (!albumOpen) albumLastFocus = document.activeElement;
    albumIndex = Number.isInteger(index) ? index : 0;
    albumOpen = true;
    renderAlbum();
    albumOverlayEl.classList.add("active");
    albumOverlayEl.setAttribute("aria-hidden", "false");
    document.body.classList.add("album-open");
    if (albumCloseBtn) albumCloseBtn.focus();
  }

  function closeAlbum() {
    if (!albumOverlayEl || !albumOpen) return;
    albumOpen = false;
    albumOverlayEl.classList.remove("active");
    albumOverlayEl.setAttribute("aria-hidden", "true");
    document.body.classList.remove("album-open");
    albumTouchStartX = null;
    resetAlbumZoom();
    if (albumLastFocus && typeof albumLastFocus.focus === "function") {
      try {
        albumLastFocus.focus();
      } catch (_) {
        /* the opener may be gone after a gallery refresh */
      }
    }
    albumLastFocus = null;
  }

  function stepAlbum(delta) {
    if (!albumOpen || galleryImages.length < 2) return;
    albumIndex += delta;
    renderAlbum();
  }

  function openImageAlbum() {
    if (galleryImages.length === 0) {
      utils.toast("No saved images to show yet.", "info");
      return;
    }
    openAlbum(0);
  }

  async function openAlbumForFilename(filename) {
    if (!filename) return;
    let index = galleryImages.findIndex((image) => image.filename === filename);
    if (index === -1) {
      // The result may not be in the gallery snapshot yet; refresh once.
      await loadImageGallery();
      index = galleryImages.findIndex((image) => image.filename === filename);
    }
    if (index === -1) {
      utils.toast("That image is not in the saved gallery yet.", "error");
      return;
    }
    openAlbum(index);
  }

  function syncAlbumAfterGalleryChange() {
    if (!albumOpen) return;
    if (galleryImages.length === 0) {
      closeAlbum();
      return;
    }
    if (albumIndex >= galleryImages.length) albumIndex = galleryImages.length - 1;
    renderAlbum();
  }

  function handleAlbumKeydown(event) {
    if (!albumOpen) return;
    if (event.key === "Escape") {
      event.preventDefault();
      closeAlbum();
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      stepAlbum(-1);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      stepAlbum(1);
    } else if (event.key === "Home") {
      event.preventDefault();
      albumIndex = 0;
      renderAlbum();
    } else if (event.key === "End") {
      event.preventDefault();
      albumIndex = galleryImages.length - 1;
      renderAlbum();
    } else if (event.key === "+" || event.key === "=") {
      event.preventDefault();
      stepAlbumZoom(1);
    } else if (event.key === "-" || event.key === "_") {
      event.preventDefault();
      stepAlbumZoom(-1);
    } else if (event.key === "0") {
      event.preventDefault();
      resetAlbumZoom();
    }
  }

  function handleAlbumTouchStart(event) {
    if (!albumOpen || !event.touches) return;
    if (event.touches.length === 2) {
      albumPinchDistance = albumTouchDistance(event.touches);
      albumTouchStartX = null;
      albumPanStart = null;
      return;
    }
    if (event.touches.length !== 1) return;
    if (albumZoom > ALBUM_MIN_ZOOM + 0.001) {
      // Zoomed in: one finger pans the image instead of swiping to the next one.
      albumTouchStartX = null;
      albumPinchDistance = null;
      albumPanStart = {
        x: event.touches[0].clientX,
        y: event.touches[0].clientY,
        panX: albumPanX,
        panY: albumPanY,
      };
      return;
    }
    albumPanStart = null;
    albumPinchDistance = null;
    albumTouchStartX = event.touches[0].clientX;
  }

  function handleAlbumTouchEnd(event) {
    if (!albumOpen) return;
    const remaining = event.touches ? event.touches.length : 0;
    if (remaining < 2) albumPinchDistance = null;
    if (remaining === 1 && albumZoom > ALBUM_MIN_ZOOM + 0.001) {
      // Re-anchor the pan to the finger still on screen after a pinch.
      albumPanStart = {
        x: event.touches[0].clientX,
        y: event.touches[0].clientY,
        panX: albumPanX,
        panY: albumPanY,
      };
    }
    if (albumZoom > ALBUM_MIN_ZOOM + 0.001) {
      albumTouchStartX = null;
      if (remaining === 0) albumPanStart = null;
      return;
    }
    albumPanStart = null;
    if (albumTouchStartX === null) return;
    const touch = event.changedTouches && event.changedTouches[0];
    const startX = albumTouchStartX;
    albumTouchStartX = null;
    if (!touch) return;
    const delta = touch.clientX - startX;
    if (Math.abs(delta) > 45) stepAlbum(delta < 0 ? 1 : -1);
  }

  function handleAlbumTouchCancel() {
    albumPinchDistance = null;
    albumPanStart = null;
    albumTouchStartX = null;
    albumPanning = false;
    if (albumStageEl) albumStageEl.classList.remove("panning");
  }

  function handleAlbumResize() {
    if (!albumOpen) return;
    clampAlbumPan();
    applyAlbumTransform();
  }

  function handleAlbumDelete() {
    if (!albumOpen || galleryImages.length === 0) return;
    const image = galleryImages[albumIndex];
    if (image) deleteImageOutput(image.filename);
  }

  async function loadImageGallery() {
    if (!galleryEl) return;
    if (galleryLoadingEl) galleryLoadingEl.style.display = "flex";
    try {
      const images = await ollamaClient.imageOutputs();
      renderGallery(images);
    } catch (err) {
      utils.toast(err.message || "Failed to load generated images", "error");
      renderGallery([]);
    } finally {
      if (galleryLoadingEl) galleryLoadingEl.style.display = "none";
    }
  }

  // ---- Generation ----

  function readNumber(el, fallback) {
    if (!el) return fallback;
    const value = Number(el.value);
    return Number.isFinite(value) ? value : fallback;
  }

  function buildRequest() {
    const prompt = (promptEl && promptEl.value ? promptEl.value : "").trim();
    if (!prompt) {
      throw new Error("Please enter a prompt.");
    }
    const width = readNumber(widthEl, 512);
    const height = readNumber(heightEl, 512);
    if (!Number.isInteger(width) || !Number.isInteger(height)) {
      throw new Error("Width and height must be whole numbers.");
    }
    if (width < 64 || width > 2048 || height < 64 || height > 2048) {
      throw new Error("Width and height must be between 64 and 2048.");
    }
    if (width % 8 !== 0 || height % 8 !== 0) {
      throw new Error("Width and height must be multiples of 8.");
    }
    const steps = readNumber(stepsEl, 8);
    if (!Number.isInteger(steps) || steps < 1 || steps > 100) {
      throw new Error("Steps must be between 1 and 100.");
    }
    const cfgScale = readNumber(cfgEl, 1);
    if (cfgScale < 0 || cfgScale > 20) {
      throw new Error("CFG scale must be between 0 and 20.");
    }
    const rawSeed = seedEl && seedEl.value !== "" ? Number(seedEl.value) : null;
    if (rawSeed !== null && (!Number.isInteger(rawSeed) || rawSeed < -1)) {
      throw new Error("Seed must be -1 (random) or a non-negative whole number.");
    }
    const batch = batchEl ? Number(batchEl.value) || 1 : 1;
    const model = modelEl ? modelEl.value : "";

    const payload = {
      prompt,
      negative_prompt: negativeEl ? negativeEl.value.trim() : "",
      width,
      height,
      steps,
      cfg_scale: cfgScale,
      seed: rawSeed,
      batch,
      model: model || null,
    };
    if (sourceImageData) {
      if (sourceImageData.length > MAX_SOURCE_IMAGE_CHARS) {
        throw new Error("The source image is too large to embed in a request.");
      }
      const strength = parseStrength();
      if (strength < 0 || strength > 1) {
        throw new Error("Denoising strength must be between 0 and 1.");
      }
      payload.init_image = sourceImageData;
      payload.denoising_strength = strength;
    }
    return payload;
  }

  async function generateImage(event) {
    if (event && typeof event.preventDefault === "function") event.preventDefault();
    if (generating) return;

    showError("");
    let payload;
    try {
      payload = buildRequest();
    } catch (err) {
      showError(err.message);
      return;
    }

    generating = true;
    const editing = Boolean(payload.init_image);
    // Keep prompt/parameter history small: the source photo can be megabytes of
    // base64 and "Reuse prompt" only restores the form fields.
    lastRequest = Object.assign({}, payload);
    delete lastRequest.init_image;
    if (generateBtn) generateBtn.disabled = true;
    if (modelEl) modelEl.disabled = true;
    syncSourceControls();
    const needsStart = !currentStatus || !currentStatus.reachable;
    const activeId = currentStatus && currentStatus.active_model;
    const needsSwitch = Boolean(
      payload.model && currentStatus && currentStatus.reachable && activeId && payload.model !== activeId
    );
    const action = editing ? "Editing image" : "Generating image";
    setProgress(
      true,
      needsSwitch
        ? "Switching model: restarting stable-diffusion.cpp and loading the selected weights..."
        : needsStart
        ? "Starting stable-diffusion.cpp and loading selected weights... the first run can take a minute."
        : `${action}...`
    );

    try {
      const result = await ollamaClient.imageGenerate(payload);
      displayResult(result);
      const verb = editing ? "Edited" : "Generated";
      utils.toast(
        `${verb} ${result.images.length} image${result.images.length === 1 ? "" : "s"} in ${formatElapsed(
          result.elapsed_ms
        )}`,
        "success"
      );
      await Promise.all([loadImageGallery(), refreshImageStatus({ silent: true })]);
    } catch (err) {
      showError(err.message || "Image generation failed.");
      utils.toast(err.message || "Image generation failed.", "error");
    } finally {
      generating = false;
      setProgress(false);
      if (generateBtn) generateBtn.disabled = !(currentStatus && currentStatus.available);
      if (modelEl) modelEl.disabled = !(currentStatus && currentStatus.available);
      syncSourceControls();
    }
  }

  // ---- Gallery actions ----

  async function deleteImageOutput(filename) {
    if (!filename) return;
    if (!confirm(`Delete the generated image "${filename}"?`)) return;
    try {
      await ollamaClient.deleteImageOutput(filename);
      utils.toast(`Deleted "${filename}"`, "success");
      await loadImageGallery();
    } catch (err) {
      utils.toast(err.message || "Failed to delete the image", "error");
    }
  }

  async function stopImageServer() {
    if (!confirm("Stop the stable-diffusion.cpp server started by the dashboard?")) return;
    try {
      const result = await ollamaClient.stopImageServer();
      utils.toast(result.stopped ? "Image backend stopped" : "No managed backend was running", "success");
      await refreshImageStatus();
    } catch (err) {
      utils.toast(err.message || "Failed to stop the image backend", "error");
    }
  }

  function reusePrompt() {
    if (!lastRequest) return;
    if (promptEl) promptEl.value = lastRequest.prompt || "";
    if (negativeEl) negativeEl.value = lastRequest.negative_prompt || "";
    if (widthEl) widthEl.value = lastRequest.width;
    if (heightEl) heightEl.value = lastRequest.height;
    if (stepsEl) stepsEl.value = lastRequest.steps;
    if (cfgEl) cfgEl.value = lastRequest.cfg_scale;
    if (seedEl) seedEl.value = lastRequest.seed === null ? "" : lastRequest.seed;
    if (modelEl && lastRequest.model !== undefined) {
      const wanted = lastRequest.model || "";
      const target = wanted ? modelById(wanted) : null;
      if (wanted === "" || (target && target.complete)) {
        modelEl.value = wanted;
        updateModelHint();
      }
    }
    if (
      strengthEl &&
      lastRequest.denoising_strength !== undefined &&
      lastRequest.denoising_strength !== null
    ) {
      strengthEl.value = lastRequest.denoising_strength;
      updateStrengthLabel();
    }
    if (promptEl) promptEl.focus();
  }

  // ---- Event Listeners ----

  function init() {
    if (!imageApiReady()) {
      const message =
        "Dashboard scripts are out of date. Reload the page (Ctrl+Shift+R) to load image generation support.";
      showError(message);
      utils.toast(message, "error");
      return;
    }

    if (formEl) formEl.addEventListener("submit", generateImage);

    if (modelEl) {
      modelEl.addEventListener("change", () => {
        rememberModel(modelEl.value);
        updateModelHint();
      });
    }

    if (sourceInputEl) {
      sourceInputEl.addEventListener("change", handleSourceImageChange);
    }
    if (sourceClearBtn) {
      sourceClearBtn.addEventListener("click", clearSourceImage);
    }
    if (strengthEl) {
      strengthEl.addEventListener("input", updateStrengthLabel);
    }
    if (useResultSourceBtn) {
      useResultSourceBtn.addEventListener("click", useResultAsSource);
    }

    if (presetsEl) {
      presetsEl.querySelectorAll("button[data-width]").forEach((button) => {
        button.addEventListener("click", () => {
          if (widthEl) widthEl.value = button.dataset.width;
          if (heightEl) heightEl.value = button.dataset.height;
        });
      });
    }

    if (reusePromptBtn) {
      reusePromptBtn.disabled = true;
      reusePromptBtn.addEventListener("click", reusePrompt);
    }

    if (expandResultBtn) {
      expandResultBtn.addEventListener("click", () => openAlbumForFilename(resultFilename));
    }
    if (resultImgEl) {
      resultImgEl.addEventListener("click", () => {
        if (resultFilename) openAlbumForFilename(resultFilename);
      });
    }

    if (galleryToggleBtn) {
      galleryToggleBtn.addEventListener("click", toggleGalleryVisibility);
    }
    galleryHidden = readStoredGalleryHidden();
    applyGalleryVisibility();

    if (galleryEl) {
      galleryEl.addEventListener("click", (event) => {
        if (
          event.defaultPrevented ||
          event.button !== 0 ||
          event.metaKey ||
          event.ctrlKey ||
          event.shiftKey ||
          event.altKey
        ) {
          return;
        }
        const target = event.target;
        const frame = target && target.closest ? target.closest(".image-card-frame") : null;
        if (!frame) return;
        const index = Number(frame.getAttribute("data-album-index"));
        if (!Number.isInteger(index) || galleryImages.length === 0) return;
        event.preventDefault();
        openAlbum(Math.min(Math.max(index, 0), galleryImages.length - 1));
      });
    }

    if (albumCloseBtn) albumCloseBtn.addEventListener("click", closeAlbum);
    if (albumPrevBtn) albumPrevBtn.addEventListener("click", () => stepAlbum(-1));
    if (albumNextBtn) albumNextBtn.addEventListener("click", () => stepAlbum(1));
    if (albumDeleteBtn) albumDeleteBtn.addEventListener("click", handleAlbumDelete);
    if (albumZoomInBtn) albumZoomInBtn.addEventListener("click", () => stepAlbumZoom(1));
    if (albumZoomOutBtn) albumZoomOutBtn.addEventListener("click", () => stepAlbumZoom(-1));
    if (albumZoomResetBtn) albumZoomResetBtn.addEventListener("click", resetAlbumZoom);
    if (albumStageEl) {
      albumStageEl.addEventListener("click", (event) => {
        if (event.target === albumStageEl) closeAlbum();
      });
      albumStageEl.addEventListener("wheel", handleAlbumWheel, { passive: false });
      albumStageEl.addEventListener("pointerdown", handleAlbumPointerDown);
      albumStageEl.addEventListener("touchstart", handleAlbumTouchStart, { passive: true });
      albumStageEl.addEventListener("touchmove", handleAlbumTouchMove, { passive: false });
      albumStageEl.addEventListener("touchend", handleAlbumTouchEnd, { passive: true });
      albumStageEl.addEventListener("touchcancel", handleAlbumTouchCancel, { passive: true });
    }
    if (albumImageEl) {
      albumImageEl.addEventListener("dblclick", handleAlbumDoubleClick);
    }
    window.addEventListener("pointermove", handleAlbumPointerMove);
    window.addEventListener("pointerup", handleAlbumPointerUp);
    window.addEventListener("pointercancel", handleAlbumPointerUp);
    window.addEventListener("resize", handleAlbumResize);
    if (albumOverlayEl) {
      albumOverlayEl.addEventListener("click", (event) => {
        if (event.target === albumOverlayEl) closeAlbum();
      });
    }
    document.addEventListener("keydown", handleAlbumKeydown);
    window.addEventListener("app:navigated", closeAlbum);

    applyAlbumTransform();

    updateStrengthLabel();
    updateEditModeUi();
    syncSourceControls();
    refreshImages();
  }

  // ---- Expose to window for HTML onclick bindings ----
  window.refreshImages = refreshImages;
  window.refreshImageStatus = refreshImageStatus;
  window.loadImageGallery = loadImageGallery;
  window.openImageAlbum = openImageAlbum;
  window.generateImage = generateImage;
  window.deleteImageOutput = deleteImageOutput;
  window.stopImageServer = stopImageServer;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
