/**
 * Shared utility functions used across all pages.
 * Includes toast notifications, modal helpers, DOM utilities, and formatting.
 */

// ─── Toast Notifications ───────────────────────────────────────────────────

let toastContainer = null;

function getToastContainer() {
  if (!toastContainer) {
    toastContainer = document.getElementById('toast-container') ||
      document.getElementById('toastContainer');
    if (!toastContainer) {
      toastContainer = document.createElement('div');
      toastContainer.id = 'toastContainer';
      toastContainer.className = 'toast-container';
      document.body.appendChild(toastContainer);
    }
  }
  return toastContainer;
}

function showToast(message, type = 'info', duration = 4000) {
  const container = getToastContainer();
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.setAttribute('role', 'alert');

  const icons = {
    success: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    error: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>',
    info: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
    warning: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
  };

  toast.innerHTML = `
    <span class="toast-icon">${icons[type] || icons.info}</span>
    <span class="toast-message">${message}</span>
    <button class="toast-close" aria-label="Close">&times;</button>
  `;

  container.appendChild(toast);

  const closeBtn = toast.querySelector('.toast-close');
  closeBtn.addEventListener('click', () => removeToast(toast));
  setTimeout(() => removeToast(toast), duration);
}

function removeToast(toast) {
  if (!toast || !toast.parentNode) return;
  toast.classList.add('toast-exit');
  setTimeout(() => {
    if (toast.parentNode) toast.parentNode.removeChild(toast);
  }, 300);
}

// ─── Modal Helpers ─────────────────────────────────────────────────────────

function openModal(modalId) {
  const modal = document.getElementById(modalId);
  if (modal) {
    modal.classList.add('active');
    modal.setAttribute('aria-modal', 'true');
    modal.setAttribute('role', 'dialog');
  }
}

function closeModal(modalId) {
  const modal = document.getElementById(modalId);
  if (modal) {
    modal.classList.remove('active');
    modal.removeAttribute('aria-modal');
    modal.removeAttribute('role');
  }
}

function toggleModal(modalId) {
  const modal = document.getElementById(modalId);
  if (modal) modal.classList.toggle('active');
}

// Alias helpers used by the page controllers (accept an element or an id).
function showModal(target) {
  const el = typeof target === 'string' ? document.getElementById(target) : target;
  if (el) {
    el.classList.add('active');
    el.setAttribute('aria-modal', 'true');
    el.setAttribute('role', 'dialog');
  }
}

function hideModal(target) {
  const el = typeof target === 'string' ? document.getElementById(target) : target;
  if (el) {
    el.classList.remove('active');
    el.removeAttribute('aria-modal');
    el.removeAttribute('role');
  }
}

// ─── DOM Utilities ─────────────────────────────────────────────────────────

function $(selector) { return document.querySelector(selector); }
function $$(selector) { return document.querySelectorAll(selector); }

function show(selector) { const el = $(selector); if (el) el.style.display = ''; }
function hide(selector) { const el = $(selector); if (el) el.style.display = 'none'; }
function setHTML(selector, html) { const el = $(selector); if (el) el.innerHTML = html; }
function setText(selector, text) { const el = $(selector); if (el) el.textContent = text; }
function setDisabled(selector, disabled) { const el = $(selector); if (el) el.disabled = disabled; }

function on(selector, event, handler, options = false) {
  const el = $(selector);
  if (el) el.addEventListener(event, handler, options);
}

function clearChildren(selector) { const el = $(selector); if (el) el.innerHTML = ''; }

// ─── Formatting Utilities ──────────────────────────────────────────────────

function formatTimestamp(timestamp) {
  if (!timestamp) return 'N/A';
  const date = new Date(timestamp);
  return date.toLocaleString(undefined, {
    year: 'numeric', month: 'short', day: 'numeric',
    hour: '2-digit', minute: '2-digit', second: '2-digit',
  });
}

function formatFileSize(bytes) {
  if (!bytes) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  while (bytes >= 1024 && i < units.length - 1) {
    bytes /= 1024;
    i++;
  }
  return `${bytes.toFixed(1)} ${units[i]}`;
}

function formatDuration(seconds) {
  if (!seconds || seconds < 0) return 'N/A';
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.floor(seconds % 60);
  const parts = [];
  if (h > 0) parts.push(`${h}h`);
  if (m > 0) parts.push(`${m}m`);
  parts.push(`${s}s`);
  return parts.join(' ');
}

function escapeHTML(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

// ─── Simple Markdown-to-HTML Parser ────────────────────────────────────────

function markdownToHtml(md) {
  if (!md) return '';

  let html = escapeHTML(md);
  html = html.replace(/```(\w*)\n?([\s\S]*?)```/g, (m, lang, code) =>
    '<pre><code class="language-' + (lang || 'text') + '">' + code.replace(/\n$/, '') + '</code></pre>');
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
  html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
  html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
  html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');
  html = html.replace(/^\s*[-*] (.+)$/gm, '<li>$1</li>');
  html = html.replace(/(?:<li>[\s\S]*?<\/li>)(?:\s*<li>[\s\S]*?<\/li>)*/g,
    (block) => '<ul>' + block + '</ul>');
  html = html.replace(/\n(<(?:ul|pre|h1|h2|h3)[ >])/g, '$1');
  html = html.replace(/(<\/(?:ul|pre|h1|h2|h3)>)\n/g, '$1');
  html = html.replace(/\n/g, '<br>');

  return html;
}

// ─── Export for module use ─────────────────────────────────────────────────

if (typeof window !== 'undefined') {
  window.utils = {
    // canonical names
    showToast, closeModal, openModal, toggleModal,
    $, $$, show, hide, setHTML, setText, setDisabled, on, clearChildren,
    formatTimestamp, formatFileSize, formatDuration, escapeHTML, markdownToHtml,
    // aliases used by page controllers
    toast: showToast,
    escapeHtml: escapeHTML,
    showModal,
    hideModal,
  };
}

