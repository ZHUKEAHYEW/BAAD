(function () {
  const $ = (selector) => document.querySelector(selector);
  let toastTimer = null;

  async function api(url, options) {
    const response = await fetch(url, options || {});
    let payload = {};
    try { payload = await response.json(); } catch (_error) { payload = {}; }
    if (!response.ok) throw new Error(payload.error || "请求失败（" + response.status + "）");
    return payload;
  }

  function toast(message, type) {
    const element = $("#toast");
    window.clearTimeout(toastTimer);
    element.textContent = message;
    element.classList.toggle("error", type === "error");
    element.classList.add("show");
    toastTimer = window.setTimeout(() => element.classList.remove("show"), 3600);
  }

  function busy(button, value) {
    button.disabled = value;
    button.classList.toggle("is-busy", value);
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return "";
    return bytes < 1048576 ? (bytes / 1024).toFixed(0) + " KB" : (bytes / 1048576).toFixed(1) + " MB";
  }

  function formatDuration(seconds) {
    if (!Number.isFinite(seconds)) return "—";
    const minutes = Math.floor(seconds / 60);
    const remainder = Math.round(seconds % 60);
    return minutes ? minutes + " 分 " + remainder + " 秒" : remainder + " 秒";
  }

  let navigating = false;
  function navigate(url, options) {
    if (navigating) return;
    navigating = true;
    document.body.classList.add("is-leaving");
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.setTimeout(() => {
      if (options && options.replace) window.location.replace(url);
      else window.location.assign(url);
    }, reducedMotion ? 0 : 180);
  }

  document.addEventListener("click", (event) => {
    const link = event.target.closest("a[href]");
    if (!link || event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const url = new URL(link.href, window.location.href);
    if (url.origin !== window.location.origin || link.target || link.hasAttribute("download") || (url.pathname === window.location.pathname && url.search === window.location.search && url.hash)) return;
    event.preventDefault();
    navigate(url.href);
  });
  window.addEventListener("pageshow", () => {
    navigating = false;
    document.body.classList.remove("is-leaving");
  });

  window.Goodminton = { $, api, toast, busy, formatBytes, formatDuration, navigate };
})();
