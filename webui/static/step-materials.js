(function () {
  const { $, api, toast, busy, formatBytes } = window.Goodminton;
  let videoFile = null;

  function setFile(file) {
    const zone = $("#videoDropzone");
    const label = $("#videoState");
    videoFile = file;
    zone.classList.toggle("has-file", Boolean(file));
    label.textContent = file ? file.name + " · " + formatBytes(file.size) : "MP4、MOV、AVI、MKV 或 WebM · 最大 2 GB";
    zone.classList.toggle("has-file", Boolean(file));
  }

  function bind(zone, input) {
    input.addEventListener("change", () => setFile(input.files[0] || null));
    ["dragenter", "dragover"].forEach((name) => zone.addEventListener(name, (event) => { event.preventDefault(); zone.classList.add("dragging"); }));
    ["dragleave", "drop"].forEach((name) => zone.addEventListener(name, (event) => { event.preventDefault(); zone.classList.remove("dragging"); }));
    zone.addEventListener("drop", (event) => { if (event.dataTransfer.files[0]) setFile(event.dataTransfer.files[0]); });
  }

  async function prepare() {
    if (!videoFile) return toast("请先选择比赛视频。", "error");
    const button = $("#prepareButton");
    busy(button, true);
    const form = new FormData();
    form.append("video", videoFile);
    try {
      const upload = await api("/api/uploads", { method: "POST", body: form });
      window.location.assign("/court?upload_id=" + encodeURIComponent(upload.id));
    } catch (error) { toast(error.message, "error"); busy(button, false); }
  }

  async function demo() {
    const button = $("#demoButton");
    busy(button, true);
    try {
      const upload = await api("/api/demo", { method: "POST" });
      window.location.assign("/court?upload_id=" + encodeURIComponent(upload.id));
    } catch (error) { toast(error.message, "error"); busy(button, false); }
  }

  bind($("#videoDropzone"), $("#videoInput"));
  $("#prepareButton").addEventListener("click", prepare);
  $("#demoButton").addEventListener("click", demo);
})();
