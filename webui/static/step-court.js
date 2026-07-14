(function () {
  const { $, api, toast, busy } = window.Goodminton;
  const root = $(".flow-stage");
  const uploadId = root.dataset.uploadId;
  const canvas = $("#courtCanvas");
  const ctx = canvas.getContext("2d");
  let upload = null;
  let image = null;
  let corners = [];
  let manual = false;

  function status(mode, text) {
    const node = $("#cornerStatus");
    node.classList.remove("ready", "editing");
    if (mode) node.classList.add(mode);
    node.querySelector("b").textContent = text;
  }

  function render() {
    if (!image) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    if (!corners.length) return;
    ctx.save(); ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.lineWidth = Math.max(3, canvas.width / 420); ctx.strokeStyle = corners.length === 4 ? "#d9ff45" : "#ffbf48";
    ctx.beginPath(); corners.forEach((point, index) => index ? ctx.lineTo(point[0], point[1]) : ctx.moveTo(point[0], point[1]));
    if (corners.length === 4) ctx.closePath(); ctx.stroke();
    corners.forEach((point, index) => { const radius = Math.max(10, canvas.width / 95); ctx.fillStyle = index < 2 ? "#ffbf48" : "#ef5ae6"; ctx.beginPath(); ctx.arc(point[0], point[1], radius, 0, Math.PI * 2); ctx.fill(); ctx.fillStyle = "#07110f"; ctx.font = "700 " + Math.max(12, canvas.width / 85) + "px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.fillText(String(index + 1), point[0], point[1] + 1); });
    ctx.restore();
  }

  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return [Math.round((event.clientX - rect.left) * canvas.width / rect.width), Math.round((event.clientY - rect.top) * canvas.height / rect.height)];
  }

  function beginManual() {
    manual = true; corners = [];
    $("#canvasBadge").textContent = "MANUAL CALIBRATION";
    $("#undoCorner").disabled = true; $("#confirmCorners").disabled = true; $("#courtNext").disabled = true;
    $("#runHint").textContent = "按左上、右上、右下、左下依次标注";
    status("editing", "请点击第 1 个角点：左上"); render();
  }

  async function confirm() {
    if (corners.length !== 4) return;
    const button = $("#confirmCorners"); busy(button, true);
    try {
      upload = await api("/api/uploads/" + uploadId + "/court", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ corners }) });
      corners = upload.corners; manual = false; render();
      $("#canvasBadge").textContent = "COURT LOCKED"; $("#courtNext").disabled = false;
      $("#runHint").textContent = upload.video_name + " · 球场边界已锁定"; status("ready", "球场校准完成");
      toast("校准已保存，请进入下一张网页。")
    } catch (error) { toast(error.message, "error"); }
    finally { busy(button, false); button.disabled = corners.length !== 4; }
  }

  async function init() {
    if (!uploadId) { toast("缺少素材编号，请返回重新上传。", "error"); return; }
    try {
      upload = await api("/api/uploads/" + uploadId);
      corners = Array.isArray(upload.corners) ? upload.corners : [];
      image = new Image();
      image.onload = () => {
        canvas.width = upload.width || image.naturalWidth; canvas.height = upload.height || image.naturalHeight;
        $("#canvasShell").style.aspectRatio = canvas.width + " / " + canvas.height; $("#canvasShell").classList.add("ready"); $("#canvasEmpty").hidden = true;
        $("#resetCorners").disabled = false; $("#undoCorner").disabled = !corners.length; $("#confirmCorners").disabled = corners.length !== 4;
        $("#canvasBadge").textContent = upload.calibration_confirmed ? "COURT LOCKED" : (upload.auto_detected ? "AUTO DETECT" : "MANUAL CALIBRATION");
        if (upload.calibration_confirmed) { status("ready", "球场校准完成"); $("#courtNext").disabled = false; $("#runHint").textContent = upload.video_name + " · 球场边界已锁定"; }
        else { status("editing", corners.length === 4 ? "已识别 4 个角点，请确认" : "请按顺序点击 4 个角点"); }
        render();
      };
      image.src = upload.template_url + "?v=" + Date.now();
    } catch (error) { toast(error.message, "error"); }
  }

  $("#resetCorners").addEventListener("click", beginManual);
  $("#undoCorner").addEventListener("click", () => { if (!corners.length) return; manual = true; corners.pop(); $("#undoCorner").disabled = !corners.length; $("#confirmCorners").disabled = true; $("#courtNext").disabled = true; status("editing", "请点击第 " + (corners.length + 1) + " 个角点"); render(); });
  canvas.addEventListener("pointerdown", (event) => { if (!manual || corners.length >= 4) return; corners.push(point(event)); $("#undoCorner").disabled = false; $("#confirmCorners").disabled = corners.length !== 4; status("editing", corners.length === 4 ? "4 个角点已选择，请确认" : "请点击第 " + (corners.length + 1) + " 个角点"); render(); });
  $("#confirmCorners").addEventListener("click", confirm);
  $("#courtNext").addEventListener("click", () => window.location.assign("/configure?upload_id=" + encodeURIComponent(uploadId)));
  init();
})();
