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

  async function health() {
    try {
      const data = await api("/api/health");
      const pill = $("#systemPill");
      const available = Object.values(data.weights).filter(Boolean).length;
      pill.classList.add(data.status === "ready" ? "ready" : "error");
      $("#systemLabel").textContent = data.status === "ready" ? "本机模型已就绪" : "部分模型缺失";
      $("#systemMeta").textContent = data.platform + " · " + available + "/" + Object.keys(data.weights).length + " MODELS";
    } catch (_error) {
      $("#systemPill").classList.add("error");
      $("#systemLabel").textContent = "后端未连接";
      $("#systemMeta").textContent = "";
    }
  }

  window.Goodminton = { $, api, toast, busy, formatBytes, formatDuration };
  health();
})();
