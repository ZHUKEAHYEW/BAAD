(function () {
  const { $, api, toast, busy, formatBytes, navigate } = window.Goodminton;
  let videoFile = null;
  let selectedSource = null;
  let previewUrl = null;
  let progressTimer = null;
  const methodSelect = $("#courtMethod");
  try { methodSelect.value = localStorage.getItem("baad.courtMethod") === "courtkeynet" ? "courtkeynet" : "rules"; } catch (_) {}
  function updateMethodHelp() {
    $("#courtMethodHelp").textContent = methodSelect.value === "courtkeynet"
      ? "用 CourtKeyNet 单帧直接预测球场四角，无需聚类投票"
      : "根据场线与球场几何关系预测四角";
    try { localStorage.setItem("baad.courtMethod", methodSelect.value); } catch (_) {}
  }
  methodSelect.addEventListener("change", updateMethodHelp);
  updateMethodHelp();

  function playWhenReady(video) {
    const start = () => {
      if ((video === $("#uploadPreview") && selectedSource !== "upload") ||
          (video === $("#demoPreview") && selectedSource !== "demo")) return;
      video.play().catch(() => {});
    };
    if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) start();
    else video.addEventListener("canplay", start, { once: true });
  }

  function capturePoster(video) {
    if (!video.videoWidth || !video.videoHeight) return;
    const canvas = document.createElement("canvas");
    canvas.width = Math.min(960, video.videoWidth);
    canvas.height = Math.round(canvas.width * video.videoHeight / video.videoWidth);
    try {
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      video.poster = canvas.toDataURL("image/jpeg", 0.82);
    } catch (_) {}
  }

  function prepareUploadedPreview(video) {
    const seekAndCapture = () => {
      const target = Number.isFinite(video.duration)
        ? Math.min(1, Math.max(0, video.duration * 0.08))
        : 0.5;
      const finish = () => {
        capturePoster(video);
        playWhenReady(video);
      };
      if (Math.abs(video.currentTime - target) < 0.02) finish();
      else {
        video.addEventListener("seeked", finish, { once: true });
        video.currentTime = target;
      }
    };
    if (video.readyState >= HTMLMediaElement.HAVE_METADATA) seekAndCapture();
    else video.addEventListener("loadedmetadata", seekAndCapture, { once: true });
  }

  function startProgress(isDemo) {
    const panel = $("#materialProgress");
    const bar = $("#progressBar");
    const percent = $("#progressPercent");
    const phase = $("#progressPhase");
    const detail = $("#progressDetail");
    let value = isDemo ? 12 : 3;
    panel.hidden = false;
    const update = () => {
      value = Math.min(94, value + (value < 30 ? 5 : value < 68 ? 3 : 1));
      bar.style.width = value + "%";
      percent.textContent = value + "%";
      if (value < 30) { phase.textContent = isDemo ? "正在载入演示素材" : "正在上传比赛视频"; detail.textContent = "读取视频信息与固定机位画面…"; }
      else if (value < 68) { phase.textContent = methodSelect.value === "courtkeynet" ? "CourtKeyNet 正在预测球场四角" : "正在匹配羽毛球场线"; detail.textContent = methodSelect.value === "courtkeynet" ? "抽取单帧并直接预测球场四角…" : "抽取 32 帧并检测球场四角…"; }
      else { phase.textContent = methodSelect.value === "courtkeynet" ? "正在生成模型预测结果" : "正在聚类投票"; detail.textContent = methodSelect.value === "courtkeynet" ? "保存球场四角与预测画面…" : "按空间距离归类并生成预测类别…"; }
    };
    update();
    progressTimer = window.setInterval(update, 520);
  }

  function finishProgress() {
    window.clearInterval(progressTimer);
    $("#progressBar").style.width = "100%";
    $("#progressPercent").textContent = "100%";
    $("#progressPhase").textContent = "球场预测完成";
    $("#progressDetail").textContent = methodSelect.value === "courtkeynet" ? "正在进入模型结果确认…" : "正在进入预测类别选择…";
  }

  function selectSource(source) {
    selectedSource = source;
    const uploadZone = $("#videoDropzone");
    const demoOption = $("#demoOption");
    const uploadPreview = $("#uploadPreview");
    const demoPreview = $("#demoPreview");
    uploadZone.classList.toggle("is-selected", source === "upload");
    demoOption.classList.toggle("is-selected", source === "demo");
    demoOption.setAttribute("aria-pressed", String(source === "demo"));
    uploadZone.setAttribute("aria-pressed", String(source === "upload"));
    if (source === "demo") {
      uploadPreview.pause();
      playWhenReady(demoPreview);
    } else {
      demoPreview.pause();
      playWhenReady(uploadPreview);
    }
  }

  function setFile(file) {
    const zone = $("#videoDropzone");
    const label = $("#videoState");
    videoFile = file;
    zone.classList.toggle("has-file", Boolean(file));
    label.textContent = file ? file.name + " · " + formatBytes(file.size) : "尚未选择视频";
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = file ? URL.createObjectURL(file) : null;
    const preview = $("#uploadPreview");
    preview.pause();
    preview.removeAttribute("poster");
    preview.src = previewUrl || "";
    if (file) {
      prepareUploadedPreview(preview);
      preview.load();
      selectSource("upload");
    }
  }

  function bind(zone, input) {
    input.addEventListener("change", () => setFile(input.files[0] || null));
    ["dragenter", "dragover"].forEach((name) => zone.addEventListener(name, (event) => { event.preventDefault(); zone.classList.add("dragging"); }));
    ["dragleave", "drop"].forEach((name) => zone.addEventListener(name, (event) => { event.preventDefault(); zone.classList.remove("dragging"); }));
    zone.addEventListener("drop", (event) => { if (event.dataTransfer.files[0]) setFile(event.dataTransfer.files[0]); });
  }

  async function prepare() {
    if (!selectedSource) return toast("请先选择演示或上传比赛视频。", "error");
    if (selectedSource === "demo") return demo();
    if (!videoFile) return toast("请先上传比赛视频。", "error");
    const button = $("#prepareButton");
    busy(button, true);
    methodSelect.disabled = true;
    startProgress(false);
    const form = new FormData();
    form.append("video", videoFile);
    form.append("court_method", methodSelect.value);
    try {
      const upload = await api("/api/uploads", { method: "POST", body: form });
      finishProgress();
      window.setTimeout(() => navigate("/court?upload_id=" + encodeURIComponent(upload.id)), 450);
    } catch (error) { window.clearInterval(progressTimer); $("#materialProgress").hidden = true; toast(error.message, "error"); busy(button, false); methodSelect.disabled = false; }
  }

  async function demo() {
    const button = $("#prepareButton");
    busy(button, true);
    methodSelect.disabled = true;
    startProgress(true);
    try {
      const upload = await api("/api/demo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ court_method: methodSelect.value }) });
      finishProgress();
      window.setTimeout(() => navigate("/court?upload_id=" + encodeURIComponent(upload.id)), 450);
    } catch (error) { window.clearInterval(progressTimer); $("#materialProgress").hidden = true; toast(error.message, "error"); busy(button, false); methodSelect.disabled = false; }
  }

  bind($("#videoDropzone"), $("#videoInput"));
  $("#videoDropzone").addEventListener("click", (event) => {
    if (event.target.closest("input, button")) return;
    if (videoFile) selectSource("upload");
    else $("#videoInput").click();
  });
  $("#videoDropzone").addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (videoFile) selectSource("upload");
      else $("#videoInput").click();
    }
  });
  $("#replaceVideo").addEventListener("click", (event) => {
    event.stopPropagation();
    $("#videoInput").click();
  });
  $("#prepareButton").addEventListener("click", prepare);
  $("#demoOption").addEventListener("click", (event) => {
    event.preventDefault();
    selectSource("demo");
  });
  $("#demoOption").addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      selectSource("demo");
    }
  });
  window.addEventListener("beforeunload", () => { if (previewUrl) URL.revokeObjectURL(previewUrl); });
})();
