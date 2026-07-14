(function () {
  const { $, api, toast } = window.Goodminton;
  const root = $(".flow-stage");
  const uploadId = root.dataset.uploadId;
  const jobId = root.dataset.jobId;
  let timer = null;

  function render(job) {
    const percent = Math.max(0, Math.min(100, Math.round(job.progress * 100)));
    $("#progressPercent").textContent = percent + "%"; $("#progressMessage").textContent = job.message || "正在处理…";
    $("#progressBar").style.width = percent + "%"; $("#progressTrack").setAttribute("aria-valuenow", String(percent));
    const stage = percent < 8 ? 0 : percent < 78 ? 1 : percent < 97 ? 2 : 3;
    document.querySelectorAll(".progress-stages span").forEach((node, index) => node.classList.toggle("active", index <= stage));
  }

  async function poll() {
    try {
      const job = await api("/api/jobs/" + jobId); render(job);
      if (job.status === "complete") { window.clearInterval(timer); timer = null; $("#progressTitle").textContent = "分析完成"; $("#resultsNext").disabled = false; }
      else if (job.status === "failed") { window.clearInterval(timer); timer = null; $("#progressTitle").textContent = "分析未完成"; toast(job.message || "分析失败。", "error"); }
    } catch (error) { window.clearInterval(timer); timer = null; toast(error.message, "error"); }
  }

  if (!jobId || !uploadId) { $("#progressTitle").textContent = "任务信息不完整"; toast("缺少任务编号，请重新开始。", "error"); }
  else { poll(); timer = window.setInterval(poll, 1000); }
  $("#resultsNext").addEventListener("click", () => window.location.assign("/results?job_id=" + encodeURIComponent(jobId)));
})();
