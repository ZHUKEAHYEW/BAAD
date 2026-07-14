(function () {
  const { $, api, toast, formatDuration } = window.Goodminton;
  const root = $(".flow-stage");
  const jobId = root.dataset.jobId;
  const uploadId = root.dataset.uploadId;

  function render(result) {
    const metadata = result.summary || {}; const video = metadata.video || {};
    $("#resultVideo").src = result.video_url + "?v=" + Date.now();
    $("#resultVideoName").textContent = video.name ? video.name + " · 标注视频" : "标注视频";
    $("#summaryDuration").textContent = formatDuration(Number(video.duration_sec));
    $("#summaryResolution").textContent = video.width && video.height ? video.width + " × " + video.height : "—";
    $("#summaryFrames").textContent = Number.isFinite(Number(video.total_frames)) ? Number(video.total_frames).toLocaleString("zh-CN") : "—";
    $("#summaryModel").textContent = metadata.pose_model || metadata.pose_family || "已完成";
    $("#metadataDownload").href = result.metadata_url; $("#detectionsDownload").href = result.detections_url;
    const gallery = $("#resultGallery"); gallery.innerHTML = ""; const images = result.visualizations || []; $("#galleryBlock").hidden = !images.length; $("#galleryCount").textContent = images.length + " 张";
    images.forEach((item) => { const figure = document.createElement("figure"); figure.className = "gallery-item"; const image = document.createElement("img"); image.src = item.url; image.alt = item.name.includes("heatmap") ? "球员位置热力图" : "球员位置散点图"; image.loading = "lazy"; const caption = document.createElement("figcaption"); caption.textContent = item.name; figure.append(image, caption); gallery.append(figure); });
  }

  async function init() {
    if (!jobId) { toast("缺少分析任务编号，请重新开始。", "error"); return; }
    try {
      const job = await api("/api/jobs/" + jobId);
      if (job.status !== "complete" || !job.result) { toast("分析结果尚未完成。", "error"); return; }
      render(job.result);
    } catch (error) { toast(error.message, "error"); }
  }
  init();
})();
