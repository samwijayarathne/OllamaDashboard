/**
 * router.js — In-app navigation.
 *
 * Every visited page stays mounted in memory and views are swapped inside
 * `.page-content` instead of triggering a full document load. Page state
 * therefore survives navigation: most importantly the chat conversation,
 * including a reply that is still streaming (its DOM is only detached, so the
 * open fetch keeps writing into it and it is complete when you come back).
 *
 * Each page controller script is injected lazily and exactly once.
 */

(function () {
  "use strict";

  const PAGES = {
    "/": { script: "/static/js/dashboard.js", refresh: "refreshDashboard" },
    "/models": { script: "/static/js/models.js", refresh: "loadModels" },
    "/chat": { script: "/static/js/chat.js", refresh: null },
    "/images": { script: "/static/js/images.js", refresh: "refreshImages" },
    "/videos": { script: "/static/js/videos.js", refresh: "refreshVideos" },
    "/system": { script: "/static/js/system.js", refresh: "refreshSystem" },
  };

  const views = new Map(); // path -> { el, scrollTop, title }
  const loadedScripts = new Set();
  let current = null;
  let navigating = false;

  function pageContent() {
    return document.querySelector(".page-content");
  }

  /** Normalise "/chat/" -> "/chat"; keep "/" intact. */
  function normalise(path) {
    if (!path) return "/";
    const clean = String(path).split("?")[0].split("#")[0];
    if (clean.length > 1 && clean.endsWith("/")) return clean.slice(0, -1);
    return clean || "/";
  }

  function isKnown(path) {
    return Object.prototype.hasOwnProperty.call(PAGES, path);
  }

  function setActiveNav(path) {
    document.querySelectorAll(".sidebar-nav .nav-item").forEach((link) => {
      const target = normalise(link.getAttribute("href") || "");
      link.classList.toggle("active", target === path);
    });
  }

  function closeMobileSidebar() {
    const sidebar = document.getElementById("sidebar");
    if (sidebar) sidebar.classList.remove("open");
  }

  /** Append the page's asset version so lazy controllers are never stale. */
  function assetUrl(src) {
    if (!src) return src;
    const meta = document.querySelector('meta[name="asset-version"]');
    const version = meta && meta.getAttribute("content");
    if (!version) return src;
    return src + (src.includes("?") ? "&" : "?") + "v=" + encodeURIComponent(version);
  }

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = assetUrl(src);
      script.async = false;
      script.onload = () => resolve();
      script.onerror = () => reject(new Error("Failed to load " + src));
      document.body.appendChild(script);
    });
  }

  /** Fetch a page and turn its `.page-content` into a detached view element. */
  async function fetchView(path) {
    const response = await fetch(path, {
      credentials: "same-origin",
      headers: { "X-Requested-With": "OllamaDashboard" },
    });
    if (!response.ok) throw new Error("HTTP " + response.status);

    const doc = new DOMParser().parseFromString(await response.text(), "text/html");
    const source = doc.querySelector(".page-content");

    const el = document.createElement("div");
    el.className = "page-view";
    el.dataset.path = path;
    el.innerHTML = source ? source.innerHTML : "<p>Page not found.</p>";
    return { el, scrollTop: 0, title: doc.title };
  }

  /** Ask a returning page controller to refresh its data. */
  function refreshPage(path) {
    const name = PAGES[path] && PAGES[path].refresh;
    if (!name || typeof window[name] !== "function") return;
    try {
      const result = window[name]();
      if (result && typeof result.catch === "function") result.catch(() => {});
    } catch (_) {
      /* refresh is best effort */
    }
  }

  async function navigate(path, options) {
    const opts = options || {};
    const target = normalise(path);

    if (!isKnown(target)) {
      window.location.assign(target);
      return;
    }
    if (target === current && !opts.force) return;
    if (navigating) return;

    navigating = true;
    document.body.classList.add("is-navigating");

    try {
      const container = pageContent();
      const cached = views.get(target);
      const view = cached || (await fetchView(target));
      if (!cached) views.set(target, view);

      // Remember where the page we are leaving was scrolled to.
      if (current && container) {
        const leaving = views.get(current);
        if (leaving) leaving.scrollTop = container.scrollTop;
      }

      if (container) {
        container.replaceChildren(view.el);
        container.scrollTop = view.scrollTop || 0;
      }

      const returning = loadedScripts.has(PAGES[target].script);
      current = target;
      setActiveNav(target);
      if (view.title) document.title = view.title;

      if (PAGES[target].script && !loadedScripts.has(PAGES[target].script)) {
        loadedScripts.add(PAGES[target].script);
        await loadScript(PAGES[target].script);
      } else if (returning) {
        // Cached page: its controller is still alive, just ask for fresh data.
        refreshPage(target);
      }

      if (opts.push !== false) history.pushState({ path: target }, "", target);
      window.dispatchEvent(new CustomEvent("app:navigated", { detail: { path: target } }));
    } catch (_) {
      // Anything unexpected (offline, template error) falls back to a real load.
      window.location.assign(target);
    } finally {
      navigating = false;
      document.body.classList.remove("is-navigating");
    }
  }

  function onClick(event) {
    if (event.defaultPrevented || event.button !== 0) return;
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;

    const link = event.target.closest ? event.target.closest("a[href]") : null;
    if (!link) return;
    if (link.target && link.target !== "_self") return;
    if (link.hasAttribute("download")) return;

    const href = link.getAttribute("href");
    if (!href || href.startsWith("#")) return;

    let url;
    try {
      url = new URL(href, location.origin);
    } catch (_) {
      return;
    }
    if (url.origin !== location.origin) return;
    if (!isKnown(normalise(url.pathname))) return;

    event.preventDefault();
    closeMobileSidebar();
    navigate(normalise(url.pathname));
  }

  function boot() {
    const container = pageContent();
    const path = normalise(location.pathname);

    // Wrap the server-rendered page so it can be cached like any other view.
    if (container && isKnown(path)) {
      const el = document.createElement("div");
      el.className = "page-view";
      el.dataset.path = path;
      while (container.firstChild) el.appendChild(container.firstChild);
      container.appendChild(el);
      views.set(path, { el, scrollTop: container.scrollTop || 0, title: document.title });
      if (PAGES[path].script) loadedScripts.add(PAGES[path].script);
      current = path;
      setActiveNav(path);
    }

    document.addEventListener("click", onClick);
    window.addEventListener("popstate", () => {
      const target = normalise(location.pathname);
      if (target === current) return;
      if (isKnown(target)) {
        navigate(target, { push: false });
      } else {
        window.location.reload();
      }
    });
  }

  window.appNavigate = function (path) {
    return navigate(path);
  };
  window.appRouter = {
    navigate,
    current: () => current,
    isKnown,
    paths: () => Object.keys(PAGES),
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
