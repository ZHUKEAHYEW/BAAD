(function () {
  const { $, api, toast, navigate } = window.Goodminton;
  const uploadId = $(".flow-stage").dataset.uploadId;
  let starting = false;
  async function start() {
    if (starting || !uploadId) return;
    starting = true;
    $("#startButton").hidden = true;
    $("#startStatus").textContent = "正在使用推荐配置启动分析…";
    try {
      const upload = await api("/api/uploads/" + uploadId);
      if (!upload.calibration_confirmed) {
        navigate("/court?upload_id=" + encodeURIComponent(uploadId), { replace: true });
        return;
      }
      const job = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ upload_id: uploadId }) });
      navigate("/progress?upload_id=" + encodeURIComponent(uploadId) + "&job_id=" + encodeURIComponent(job.id), { replace: true });
    } catch (error) {
      $("#startStatus").textContent = error.message;
      $("#startButton").hidden = false;
      toast(error.message, "error");
    } finally { starting = false; }
  }
  $("#courtBack").href = "/court?upload_id=" + encodeURIComponent(uploadId || "");
  $("#startButton").addEventListener("click", start);
  if (uploadId) start();
  else $("#startStatus").textContent = "缺少素材编号，请返回球场重新开始。";
})();
