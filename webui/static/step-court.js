(function () {
  const { $, api, toast, navigate } = window.Goodminton;
  const uploadId = $(".flow-stage").dataset.uploadId;
  const canvas = $("#courtCanvas");
  const ctx = canvas.getContext("2d");
  let upload = null;
  let image = null;
  let corners = [];
  let candidates = [];
  let selectedCandidate = 0;
  let detecting = false;
  try { $("#hitMethod").value = localStorage.getItem("baad.hitMethod") === "contact-cnn" ? "contact-cnn" : "gru"; } catch (_) {}
  $("#hitMethod").addEventListener("change", () => { try { localStorage.setItem("baad.hitMethod", $("#hitMethod").value); } catch (_) {} });
  const methodSelect = $("#courtMethod");
  const methodLabel = () => upload?.court_method === "courtkeynet" ? "CourtKeyNet 模型预测" : "规则预测";

  function setStatus(mode, text) {
    const node = $("#cornerStatus");
    node.classList.remove("ready", "editing");
    if (mode) node.classList.add(mode);
    node.querySelector("b").textContent = text;
  }

  function render() {
    if (!image) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    if (corners.length !== 4) return;
    ctx.save();
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.lineWidth = Math.max(3, canvas.width / 420);
    ctx.strokeStyle = "#d9ff45";
    ctx.shadowColor = "rgba(217,255,69,.55)"; ctx.shadowBlur = 12;
    ctx.beginPath();
    corners.forEach((point, index) => index ? ctx.lineTo(point[0], point[1]) : ctx.moveTo(point[0], point[1]));
    ctx.closePath(); ctx.stroke();
    corners.forEach((point, index) => {
      const radius = Math.max(10, canvas.width / 95);
      ctx.fillStyle = index < 2 ? "#ffbf48" : "#ef5ae6";
      ctx.beginPath(); ctx.arc(point[0], point[1], radius, 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0; ctx.fillStyle = "#07110f";
      ctx.font = "700 " + Math.max(12, canvas.width / 85) + "px sans-serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(String(index + 1), point[0], point[1] + 1);
    });
    ctx.restore();
  }

  function displayUpload(nextUpload) {
    upload = nextUpload;
    methodSelect.value = upload.court_method || "rules";
    $("#courtMethodHelp").textContent = methodLabel() + " · 切换后自动重新检测";
    try { localStorage.setItem("baad.courtMethod", methodSelect.value); } catch (_) {}
    $("#courtNext").disabled = true;
    const isModel = upload.court_method === "courtkeynet";
    candidates = !isModel && Array.isArray(upload.court_candidates) ? upload.court_candidates.slice(0, 3) : [];
    selectedCandidate = Math.min(Number(upload.selected_candidate || 0), Math.max(0, candidates.length - 1));
    corners = candidates[selectedCandidate]?.corners || (Array.isArray(upload.corners) ? upload.corners : []);
    setupCandidates();
    const vote = upload.court_vote || {};
    $("#predictionSummaryLabel").textContent = isModel ? "MODEL PREDICTION" : "CLUSTER VOTING";
    $("#voteSummary").textContent = isModel ? "单帧直接预测" + (upload.prediction_frame != null ? " · 第 " + (upload.prediction_frame + 1) + " 帧" : "") :
      "抽取 " + (vote.samples || 0) + " 帧 · " +
      (vote.valid || 0) + " 个有效结果 · 主类别 " +
      (vote.votes || 0) + " 票 / " + (vote.clusters || 0) + " 类";
    image = new Image();
    image.onload = () => {
      canvas.width = upload.width || image.naturalWidth;
      canvas.height = upload.height || image.naturalHeight;
      $("#canvasShell").classList.add("ready");
      $("#canvasEmpty").hidden = true;
      $("#canvasBadge").textContent = upload.court_method === "courtkeynet" ? "COURTKEYNET" : "RULE-BASED";
      render();
      if (corners.length === 4 && upload.calibration_confirmed) {
        setStatus("ready", methodLabel() + "完成");
        $("#runHint").textContent = upload.video_name + (isModel ? " · 使用模型直接预测的四角" : " · 已融合四角中位数");
        $("#courtNext").disabled = false;
      } else {
        setStatus("editing", isModel ? "没有有效的模型预测结果" : "没有稳定的投票结果");
      }
    };
    image.onerror = () => toast("代表帧加载失败。", "error");
    image.src = upload.template_url + "?v=" + Date.now();
  }

  function setupCandidates() {
    $("#candidateButtons").innerHTML = candidates.map((_, index) =>
      "<button type=\"button\" data-candidate=\"" + index + "\" aria-pressed=\"" + (index === selectedCandidate) + "\">" + (index + 1) + "</button>"
    ).join("");
    updateCandidateCopy();
  }

  function updateCandidateCopy() {
    const isModel = upload?.court_method === "courtkeynet";
    $("#predictionLabel").textContent = isModel ? "COURTKEYNET" : "AI PREDICTION CLASS";
    $("#candidateButtons").style.display = isModel ? "none" : "";
    document.querySelector(".candidate-help").hidden = isModel;
    if (isModel) {
      $("#candidateTitle").textContent = "模型预测结果";
      $("#candidateMeta").textContent = upload.prediction_confidence != null
        ? "模型置信评分 " + Number(upload.prediction_confidence).toFixed(3) : "直接使用模型预测的球场四角";
      return;
    }
    const candidate = candidates[selectedCandidate];
    $("#candidateTitle").textContent = "预测类别 " + String(selectedCandidate + 1).padStart(2, "0");
    $("#candidateMeta").textContent = candidate
      ? candidate.votes + " 帧支持 · " + (upload?.court_method === "courtkeynet" ? "模型置信评分 " : "规则评分 ") + Number(candidate.confidence || 0).toFixed(3)
      : "当前只有一个有效预测结果";
    Array.from($("#candidateButtons").children).forEach((button, index) => {
      button.classList.toggle("active", index === selectedCandidate);
      button.setAttribute("aria-pressed", String(index === selectedCandidate));
    });
  }

  function chooseCandidate(index) {
    selectedCandidate = Math.max(0, Math.min(index, candidates.length - 1));
    if (candidates[selectedCandidate]) corners = candidates[selectedCandidate].corners;
    updateCandidateCopy();
    render();
  }

  async function init() {
    if (!uploadId) return toast("缺少素材编号，请重新开始。", "error");
    try {
      displayUpload(await api("/api/uploads/" + uploadId));
    } catch (error) { toast(error.message, "error"); }
  }

  async function retryCourt() {
    if (detecting || !upload) return;
    detecting = true;
    const button = $("#courtRetry");
    button.disabled = true;
    methodSelect.disabled = true;
    Array.from($("#candidateButtons").children).forEach((node) => { node.disabled = true; });
    button.textContent = "预测中…";
    $("#courtNext").disabled = true;
    setStatus("editing", methodSelect.value === "courtkeynet" ? "正在执行 CourtKeyNet 模型预测" : "正在执行规则预测");
    $("#runHint").textContent = "正在重新检测球场，请稍候";
    try {
      displayUpload(await api("/api/uploads/" + uploadId + "/court/retry", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ court_method: methodSelect.value }) }));
      toast(methodLabel() + "完成。", "success");
    } catch (error) {
      toast(error.message, "error");
      methodSelect.value = upload.court_method || "rules";
      setStatus("editing", "重新检测失败，已保留上次结果");
      $("#runHint").textContent = error.message;
      $("#courtNext").disabled = !(corners.length === 4 && upload.calibration_confirmed);
    } finally {
      detecting = false;
      button.disabled = false;
      methodSelect.disabled = false;
      Array.from($("#candidateButtons").children).forEach((node) => { node.disabled = false; });
      button.textContent = "重新检测";
    }
  }

  $("#candidateButtons").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-candidate]");
    if (button) chooseCandidate(Number(button.dataset.candidate));
  });
  $("#courtNext").addEventListener("click", async () => {
    const button = $("#courtNext");
    button.disabled = true;
    try {
      if (candidates.length) await api("/api/uploads/" + uploadId + "/court/select", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ index: selectedCandidate }) });
      const job = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ upload_id: uploadId, options: { hit_method: $("#hitMethod").value } }) });
      navigate("/progress?upload_id=" + encodeURIComponent(uploadId) + "&job_id=" + encodeURIComponent(job.id));
    } catch (error) { toast(error.message, "error"); button.disabled = false; }
  });
  $("#courtRetry").addEventListener("click", retryCourt);
  methodSelect.addEventListener("change", retryCourt);
  init();
})();
