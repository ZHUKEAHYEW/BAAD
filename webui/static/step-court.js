(function () {
  const { $, api, toast } = window.Goodminton;
  const uploadId = $(".flow-stage").dataset.uploadId;
  const canvas = $("#courtCanvas");
  const ctx = canvas.getContext("2d");
  let upload = null;
  let image = null;
  let corners = [];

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

  async function init() {
    if (!uploadId) return toast("缺少素材编号，请重新开始。", "error");
    try {
      upload = await api("/api/uploads/" + uploadId);
      corners = Array.isArray(upload.corners) ? upload.corners : [];
      const vote = upload.court_vote || {};
      $("#voteSummary").textContent =
        "抽取 " + (vote.samples || 0) + " 帧 · " +
        (vote.valid || 0) + " 个有效结果 · 主类别 " +
        (vote.votes || 0) + " 票 / " + (vote.clusters || 0) + " 类";
      image = new Image();
      image.onload = () => {
        canvas.width = upload.width || image.naturalWidth;
        canvas.height = upload.height || image.naturalHeight;
        $("#canvasShell").style.aspectRatio = canvas.width + " / " + canvas.height;
        $("#canvasShell").classList.add("ready");
        $("#canvasEmpty").hidden = true;
        $("#canvasBadge").textContent = "VOTED PREDICTION";
        render();
        if (corners.length === 4 && upload.calibration_confirmed) {
          setStatus("ready", "最大类别投票完成");
          $("#runHint").textContent = upload.video_name + " · 已融合四角中位数";
          $("#courtNext").disabled = false;
        } else {
          setStatus("editing", "没有稳定的投票结果");
        }
      };
      image.onerror = () => toast("代表帧加载失败。", "error");
      image.src = upload.template_url + "?v=" + Date.now();
    } catch (error) { toast(error.message, "error"); }
  }

  $("#courtNext").addEventListener("click", () => {
    window.location.assign("/configure?upload_id=" + encodeURIComponent(uploadId));
  });
  init();
})();
