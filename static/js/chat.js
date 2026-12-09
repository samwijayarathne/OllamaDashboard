/**
 * Chat Page Controller
 *
 * Streaming chat with model selection, temperature and a system prompt.
 *
 * State survives navigation in two layers:
 *   1. router.js keeps this page mounted, so the conversation (and a reply that
 *      is still streaming) simply continues while you visit other pages.
 *   2. The transcript, settings and draft are mirrored to localStorage, so a
 *      reload or a new browser tab restores the conversation as well.
 */

(function () {
  "use strict";

  const modelSelectEl = document.getElementById("modelSelect");
  const temperatureEl = document.getElementById("temperature");
  const temperatureValueEl = document.getElementById("temperatureValue");
  const maxTokensEl = document.getElementById("maxTokens");
  const systemPromptEl = document.getElementById("systemPrompt");
  const messagesEl = document.getElementById("chatMessages");
  const inputEl = document.getElementById("chatInput");
  const sendBtn = document.getElementById("chatSendBtn");
  const stopBtn = document.getElementById("chatStopBtn");

  const STORAGE_KEY = "ollama-dashboard-chat";
  const MODEL_KEY = "ollama-dashboard-model";
  const SAVE_THROTTLE_MS = 400;

  // ─────────────── State ───────────────

  /** [{ role, content, thinking?, interrupted?, error?, streaming? }] */
  let history = [];
  let controller = null;
  let streaming = false;
  let active = null; // element/entry refs for the reply currently streaming
  let saveTimer = null;

  // ─────────────── Persistence ───────────────

  function readSettings() {
    return {
      model: modelSelectEl ? modelSelectEl.value : "",
      temperature: temperatureEl ? parseFloat(temperatureEl.value) : 0.7,
      maxTokens: maxTokensEl ? parseInt(maxTokensEl.value, 10) : 2048,
      systemPrompt: systemPromptEl ? systemPromptEl.value : "",
    };
  }

  function snapshot() {
    return {
      version: 1,
      messages: history,
      draft: inputEl ? inputEl.value : "",
      settings: readSettings(),
      streaming: streaming,
      savedAt: Date.now(),
    };
  }

  /** Write immediately (also cancels a pending throttled write). */
  function saveNow() {
    if (saveTimer) {
      clearTimeout(saveTimer);
      saveTimer = null;
    }
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(snapshot()));
    } catch (_) {
      /* storage may be unavailable or full — chat still works in memory */
    }
  }

  /** Coalesce bursts of streamed chunks into a single write. */
  function scheduleSave() {
    if (saveTimer) return;
    saveTimer = setTimeout(() => {
      saveTimer = null;
      saveNow();
    }, SAVE_THROTTLE_MS);
  }

  function readStoredState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return null;
      const parsed = JSON.parse(raw);
      if (!parsed || !Array.isArray(parsed.messages)) return null;
      return parsed;
    } catch (_) {
      return null;
    }
  }

  function forgetState() {
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch (_) {
      /* ignore */
    }
  }

  function applySettings(settings) {
    if (!settings) return;
    if (temperatureEl && settings.temperature !== undefined && settings.temperature !== null) {
      temperatureEl.value = settings.temperature;
      if (temperatureValueEl) temperatureValueEl.textContent = temperatureEl.value;
    }
    if (maxTokensEl && settings.maxTokens) maxTokensEl.value = settings.maxTokens;
    if (systemPromptEl && settings.systemPrompt) systemPromptEl.value = settings.systemPrompt;
    if (settings.model && modelSelectEl) modelSelectEl.dataset.preferredModel = settings.model;
  }

  // ─────────────── Rendering ───────────────

  function hideWelcome() {
    const welcome = messagesEl ? messagesEl.querySelector("#chatWelcome") : null;
    if (welcome && welcome.parentNode) welcome.parentNode.removeChild(welcome);
  }

  function showWelcome() {
    if (!messagesEl) return;
    messagesEl.innerHTML =
      '<div class="chat-welcome" id="chatWelcome">' +
      '<div class="chat-welcome-icon"><i class="fa-solid fa-comments"></i></div>' +
      "<h2>Start a Conversation</h2>" +
      "<p>Choose a model and start chatting!</p></div>";
  }

  function scrollToBottom() {
    if (messagesEl) messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  /** Build an empty message bubble and return its content element. */
  function createMessage(role) {
    hideWelcome();
    const wrapper = document.createElement("div");
    wrapper.className = "message " + role;

    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.innerHTML =
      '<i class="fa-solid ' + (role === "user" ? "fa-user" : "fa-robot") + '"></i>';

    const content = document.createElement("div");
    content.className = "message-content";

    wrapper.appendChild(avatar);
    wrapper.appendChild(content);
    if (messagesEl) messagesEl.appendChild(wrapper);
    return content;
  }

  function appendMessage(role, text) {
    const content = createMessage(role);
    content.innerHTML = utils.markdownToHtml(text || "");
    scrollToBottom();
    return content;
  }

  function noteEl(text, kind) {
    const el = document.createElement("div");
    el.className = "message-note" + (kind ? " message-note-" + kind : "");
    el.textContent = text;
    return el;
  }

  /** Rebuild one stored message from the transcript. */
  function renderEntry(entry) {
    const content = createMessage(entry.role);

    if (entry.role !== "assistant") {
      content.innerHTML = utils.markdownToHtml(entry.content || "");
      return content;
    }

    if (entry.thinking) {
      const think = document.createElement("div");
      think.className = "message-thinking";
      think.textContent = entry.thinking;
      content.appendChild(think);
    }

    if (entry.content) {
      const answer = document.createElement("div");
      answer.innerHTML = utils.markdownToHtml(entry.content);
      content.appendChild(answer);
      highlight(answer);
    }

    if (!entry.content && !entry.thinking && !entry.error && !entry.interrupted) {
      content.appendChild(noteEl("No response was received.", "error"));
    }
    if (entry.error) {
      content.appendChild(noteEl("Error: " + entry.error, "error"));
    } else if (entry.interrupted) {
      content.appendChild(noteEl("Response stopped before it finished."));
    }

    return content;
  }

  function renderTranscript() {
    if (!messagesEl) return;
    if (!history.length) {
      showWelcome();
      return;
    }
    messagesEl.innerHTML = "";
    history.forEach((entry) => renderEntry(entry));
    scrollToBottom();
  }

  /** Rehydrate the transcript, settings and draft saved by a previous visit. */
  function restoreState() {
    const state = readStoredState();
    if (!state) return null;

    applySettings(state.settings);

    history = state.messages
      .filter((entry) => entry && (entry.role === "user" || entry.role === "assistant"))
      .map((entry) => ({
        role: entry.role,
        content: typeof entry.content === "string" ? entry.content : "",
        thinking: typeof entry.thinking === "string" ? entry.thinking : "",
        interrupted: Boolean(entry.interrupted) || Boolean(entry.streaming),
        error: entry.error || null,
      }));

    if (state.draft && inputEl) {
      inputEl.value = state.draft;
      autoResize();
    }

    renderTranscript();
    return state;
  }

  // ─────────────── Chrome ───────────────

  function setStreaming(state) {
    streaming = state;
    if (sendBtn) sendBtn.style.display = state ? "none" : "flex";
    if (stopBtn) stopBtn.style.display = state ? "flex" : "none";
    if (modelSelectEl) modelSelectEl.disabled = state;
  }

  function autoResize() {
    if (!inputEl) return;
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 200) + "px";
  }

  function rememberModel() {
    if (!modelSelectEl || !modelSelectEl.value) return;
    try {
      localStorage.setItem(MODEL_KEY, modelSelectEl.value);
    } catch (_) {
      /* storage may be unavailable */
    }
  }

  // ─────────────── Models ───────────────

  async function loadModels(preferred) {
    if (!modelSelectEl) return;
    try {
      const models = await ollamaClient.models();
      if (!models.length) {
        modelSelectEl.innerHTML = '<option value="">No models installed</option>';
        return;
      }

      const wanted =
        preferred ||
        modelSelectEl.dataset.preferredModel ||
        (function () {
          try {
            return localStorage.getItem(MODEL_KEY) || "";
          } catch (_) {
            return "";
          }
        })();

      modelSelectEl.innerHTML = models
        .map(
          (m) =>
            '<option value="' + utils.escapeHTML(m.name) + '">' +
            utils.escapeHTML(m.name) +
            "</option>"
        )
        .join("");

      modelSelectEl.value =
        wanted && models.some((m) => m.name === wanted) ? wanted : models[0].name;
      rememberModel();
    } catch (err) {
      modelSelectEl.innerHTML = '<option value="">Failed to load models</option>';
      utils.toast(err.message || "Failed to load models", "error");
    }
  }

  // ─────────────── Chat ───────────────

  async function sendMessage() {
    if (streaming || !inputEl) return;
    const text = inputEl.value.trim();
    if (!text) return;

    const model = modelSelectEl ? modelSelectEl.value : "";
    if (!model) {
      utils.toast("Select a model first", "warning");
      return;
    }

    // Only role/content go to the model — thinking notes and error flags are UI only.
    const messages = [];
    const system = systemPromptEl ? systemPromptEl.value.trim() : "";
    if (system) messages.push({ role: "system", content: system });
    history.forEach((entry) => {
      if (entry.content) messages.push({ role: entry.role, content: entry.content });
    });
    messages.push({ role: "user", content: text });

    history.push({ role: "user", content: text });
    appendMessage("user", text);

    inputEl.value = "";
    autoResize();

    const reply = { role: "assistant", content: "", thinking: "", streaming: true };
    history.push(reply);

    const contentEl = createMessage("assistant");
    contentEl.classList.add("message-thinking");
    contentEl.textContent = "Thinking...";
    scrollToBottom();

    const current = { reply, contentEl, thinkEl: null, answerEl: null, placeholder: true };
    active = current;

    function clearPlaceholder() {
      if (!current.placeholder) return;
      current.placeholder = false;
      contentEl.classList.remove("message-thinking");
      contentEl.innerHTML = "";
    }

    setStreaming(true);
    controller = new AbortController();
    scheduleSave();

    const options = {};
    if (temperatureEl) options.temperature = parseFloat(temperatureEl.value);
    if (maxTokensEl) options.num_predict = parseInt(maxTokensEl.value, 10);

    ollamaClient.chat({
      model,
      messages,
      options,
      signal: controller.signal,
      onThinking: (chunk) => {
        if (active !== current) return;
        clearPlaceholder();
        if (!current.thinkEl) {
          current.thinkEl = document.createElement("div");
          current.thinkEl.className = "message-thinking";
          contentEl.appendChild(current.thinkEl);
        }
        reply.thinking += chunk;
        current.thinkEl.textContent = reply.thinking;
        scrollToBottom();
        scheduleSave();
      },
      onChunk: (chunk) => {
        if (active !== current) return;
        clearPlaceholder();
        if (!current.answerEl) {
          current.answerEl = document.createElement("div");
          contentEl.appendChild(current.answerEl);
        }
        reply.content += chunk;
        current.answerEl.innerHTML = utils.markdownToHtml(reply.content);
        scrollToBottom();
        scheduleSave();
      },
      onDone: () => {
        if (active !== current) return;
        active = null;
        delete reply.streaming;

        if (!reply.content && !reply.thinking) {
          history.splice(history.lastIndexOf(reply), 1);
          contentEl.classList.remove("message-thinking");
          contentEl.textContent = "(empty response)";
        } else {
          highlight(current.answerEl || contentEl);
        }

        setStreaming(false);
        controller = null;
        scrollToBottom();
        saveNow();
      },
      onError: (err) => {
        if (active !== current) return;
        active = null;
        delete reply.streaming;
        reply.error = (err && err.message) || "Request failed";

        if (!reply.content && !reply.thinking) contentEl.textContent = "";
        contentEl.classList.remove("message-thinking");
        contentEl.appendChild(noteEl("Error: " + reply.error, "error"));

        utils.toast(reply.error, "error");
        setStreaming(false);
        controller = null;
        saveNow();
      },
    });
  }

  function stopGeneration() {
    if (active) {
      const current = active;
      active = null;
      delete current.reply.streaming;
      current.reply.interrupted = true;
      current.contentEl.classList.remove("message-thinking");
      if (current.reply.content || current.reply.thinking) {
        current.contentEl.appendChild(noteEl("Response stopped before it finished."));
      }
    }
    if (controller) {
      controller.abort();
      controller = null;
    }
    setStreaming(false);
    saveNow();
  }

  function highlight(container) {
    if (typeof window.hljs === "undefined" || !container) return;
    container.querySelectorAll("pre code").forEach((block) => {
      try {
        window.hljs.highlightElement(block);
      } catch (_) {
        /* ignore highlighting errors */
      }
    });
  }

  function clearChat() {
    if (controller) {
      controller.abort();
      controller = null;
    }
    active = null;
    setStreaming(false);
    history = [];
    if (inputEl) {
      inputEl.value = "";
      autoResize();
    }
    showWelcome();
    forgetState();
    utils.toast("Conversation cleared", "info");
  }

  // ─────────────── Events ───────────────

  function init() {
    // Bring back the conversation, settings and draft from the last visit.
    const state = restoreState();
    loadModels(state && state.settings ? state.settings.model : null);

    if (inputEl) {
      inputEl.addEventListener("input", () => {
        autoResize();
        scheduleSave();
      });
      inputEl.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey) {
          event.preventDefault();
          sendMessage();
        }
      });
    }

    if (temperatureEl && temperatureValueEl) {
      temperatureEl.addEventListener("input", () => {
        temperatureValueEl.textContent = temperatureEl.value;
        scheduleSave();
      });
    }

    if (maxTokensEl) maxTokensEl.addEventListener("change", scheduleSave);
    if (systemPromptEl) systemPromptEl.addEventListener("input", scheduleSave);

    if (modelSelectEl) {
      modelSelectEl.addEventListener("change", () => {
        rememberModel();
        scheduleSave();
      });
    }

    setStreaming(false);

    // Never lose the last few tokens when the page is hidden or closed.
    window.addEventListener("pagehide", saveNow);
    window.addEventListener("beforeunload", saveNow);
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") saveNow();
    });
  }

  // Expose to the template
  window.sendMessage = sendMessage;
  window.stopGeneration = stopGeneration;
  window.clearChat = clearChat;
  window.loadChatModels = loadModels;
  window.saveChatState = saveNow;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
