(function () {
  const { $, api, toast, formatDuration } = window.Goodminton;
  const root = $(".flow-stage");
  const sidebar = $(".flow-summary");
  sidebar.append($("#hitNavPanel"));
  const jobId = root.dataset.jobId;
  let playbackRate = 1;
  const pendingReachRatio = 1.20;
  function closeHitNav() {
    if (!sidebar.classList.contains("show-hit-nav")) return;
    sidebar.classList.remove("show-hit-nav");
    $("#hitNavPanel").hidden = true;
    $("#hitNavOpen").setAttribute("aria-expanded", "false");
    $("#hitNavOpen").focus();
  }

  function openHitNav() {
    sidebar.classList.add("show-hit-nav");
    $("#hitNavPanel").hidden = false;
    $("#hitNavOpen").setAttribute("aria-expanded", "true");
    $("#hitNavOpen").focus();
  }

  $("#hitNavOpen").addEventListener("click", () => {
    if (sidebar.classList.contains("show-hit-nav")) closeHitNav();
    else openHitNav();
  });
  $("#hitNavClose").addEventListener("click", closeHitNav);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && sidebar.classList.contains("show-hit-nav")) closeHitNav();
  });

  function clock(seconds) {
    const value = Math.max(0, Number(seconds) || 0);
    const minutes = Math.floor(value / 60);
    return minutes + ":" + String(Math.floor(value % 60)).padStart(2, "0");
  }

  function renderHitTimeline(payload) {
    const launch = $("#hitNavOpen");
    const container = $("#hitMoments");
    const video = $("#resultVideo");
    const fallbackThreshold = Number(payload.config?.hand_distance_px || 120);
    const turnThreshold = Number(payload.config?.min_turn_angle_deg || 45);
    const isNearMiss = (candidate) => {
      if (candidate.confirmed === true || candidate.hand_distance_px == null) return false;
      const distance = Number(candidate.hand_distance_px);
      const threshold = Number(candidate.hand_threshold_px || fallbackThreshold);
      return Number.isFinite(distance) && Number.isFinite(threshold) && threshold > 0
        && distance <= threshold * pendingReachRatio;
    };
    const isModel = ["mds06-contact-cnn", "badminton-hit-gru"].includes(payload.hit_detection?.method);
    const modelName = payload.hit_detection?.method === "badminton-hit-gru" ? "GRU" : "Contact CNN";
    const hits = Array.isArray(payload.candidates)
      ? payload.candidates.filter((candidate) => isModel
          ? candidate.source === payload.hit_detection.method && candidate.confirmed === true
          : candidate.confirmed === true || isNearMiss(candidate))
      : (payload.rallies || []).flatMap((rally) =>
          (rally.hits || []).map((hit) => ({ ...hit, confirmed: true }))
        );
    const confirmedCount = hits.filter((hit) => hit.confirmed === true).length;
    const pendingCount = hits.length - confirmedCount;
    container.innerHTML = "";
    launch.hidden = !hits.length;
    $("#hitNavCount").textContent = String(hits.length);
    $("#hitNavSummary").textContent = isModel ? confirmedCount + " 次模型预测" : confirmedCount + " 次规则确认 · " + pendingCount + " 次待选";
    $("#hitNavMethod").textContent = isModel ? modelName + " · 点击击球时刻回看" : payload.hand_proximity_method === "court-local-racket-length"
      ? "球拍 " + Number(payload.config?.racket_length_m || 0.68).toFixed(2) + " 米 · 待选距阈值不超过 20%"
      : "近手阈值 " + fallbackThreshold.toFixed(0) + " 像素 · 待选距阈值不超过 20%";
    if (!hits.length) return;

    hits.forEach((hit, index) => {
      const modelHit = ["mds06-contact-cnn", "badminton-hit-gru"].includes(hit.source);
      const button = document.createElement("button");
      button.type = "button";
      button.className = "hit-moment " + (hit.confirmed ? "confirmed" : "pending");
      button.dataset.time = String(hit.time_sec);
      button.setAttribute("aria-label", "跳转到第 " + (index + 1) + " 个" + (modelHit ? "模型预测击球" : hit.confirmed ? "规则确认击球" : "待选击球") + "，" + clock(hit.time_sec));
      const confidence = Math.round(Number(hit.confidence || 0) * 100);
      const signalNames = { direction_change: "换向", speed_impulse: "加速", hand_proximity: "近手" };
      const signals = (hit.signals || []).map((signal) => signalNames[signal]).filter(Boolean);
      const angle = Number(hit.angle_deg || 0);
      const distance = hit.hand_distance_px == null ? null : Number(hit.hand_distance_px);
      const threshold = Number(hit.hand_threshold_px || fallbackThreshold);
      const speedGain = Number(hit.speed_gain_px_s || 0);
      const directionPass = angle >= turnThreshold;
      const distancePass = distance !== null && Number.isFinite(distance) && distance <= threshold;
      const speedPass = (hit.signals || []).includes("speed_impulse");
      button.title = (hit.confirmed ? "近手确认击球；" : "待选：接近近手阈值，但尚未确认，不计入击球统计；") + "证据：" + (signals.join("、") || "未记录")
        + "；手部距离 " + (hit.hand_distance_px == null ? "未知" : hit.hand_distance_px + " px")
        + "；当前阈值 " + (hit.hand_threshold_px == null ? "未知" : hit.hand_threshold_px + " px")
        + (hit.hand_distance_m_est == null ? "" : "（场地尺度估计 " + hit.hand_distance_m_est + " m）")
        + "；球速变化 " + Number(hit.speed_gain_px_s || 0).toFixed(0) + " px/s";
      const details = modelHit ? "模型预测 · 置信度 " + confidence + "%" : hit.confirmed ? "规则确认 · 得分 " + confidence : "待选 · 不计入统计";
      if (modelHit) button.title = (hit.source === "badminton-hit-gru" ? "GRU" : "Contact CNN") + " 模型预测 · 第 " + hit.frame + " 帧 · " + Number(hit.time_sec).toFixed(3) + " 秒 · 置信度 " + confidence + "%";
      if (hit.possible_hit_times) button.title += " · 接触范围 " + hit.possible_hit_times.map((time) => Number(time).toFixed(3)).join("–") + " 秒";
      const check = (passed, label, value) => "<span class=\"hit-check " + (passed ? "pass" : "fail") + "\">" + (passed ? "✓ " : "✕ ") + label + "<em>" + value + "</em></span>";
      const checks = modelHit ? "<span class=\"hit-check pass\">模型置信度<em>" + confidence + "% · 第 " + hit.frame + " 帧</em></span>" : check(directionPass, "换向", angle.toFixed(0) + "° / " + turnThreshold.toFixed(0) + "°")
        + check(distancePass, "近手距离", distance === null ? "未检测" : distance.toFixed(1) + " / " + threshold.toFixed(1) + " px")
        + check(speedPass, "加速佐证", (speedGain >= 0 ? "+" : "") + speedGain.toFixed(0) + " px/s");
      button.innerHTML = "<b>" + (index + 1) + "</b><strong>" + (hit.possible_hit_times ? hit.possible_hit_times.map((time) => Number(time).toFixed(2)).join("–") + "s" : clock(hit.time_sec)) + "</strong><small>" + details + "</small><span>跳转 ↗</span><span class=\"hit-checks\">" + checks + "</span>";
      button.addEventListener("click", () => {
        video.currentTime = Math.max(0, Number(hit.time_sec) - 0.3);
        video.play().catch(() => {});
        container.querySelectorAll(".hit-moment").forEach((item) => item.classList.toggle("active", item === button));
      });
      container.append(button);
    });

    video.addEventListener("timeupdate", () => {
      let nearest = null; let distance = 0.7;
      container.querySelectorAll(".hit-moment").forEach((button) => {
        const currentDistance = Math.abs(video.currentTime - Number(button.dataset.time));
        if (currentDistance <= distance) { nearest = button; distance = currentDistance; }
      });
      container.querySelectorAll(".hit-moment").forEach((button) => button.classList.toggle("active", button === nearest));
    });
  }

  function setupPlaybackRate(video) {
    const header = $(".flow-video-card > div");
    if (!header || $("#playbackRate")) return;
    const control = document.createElement("label");
    control.className = "playback-rate-control";
    control.innerHTML = '<span>播放速度</span><select id="playbackRate" aria-label="视频播放倍速"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="1.5">1.5×</option><option value="2">2×</option></select>';
    header.append(control);
    const select = $("#playbackRate");
    select.addEventListener("change", () => {
      playbackRate = Number(select.value) || 1;
      video.playbackRate = playbackRate;
    });
    video.addEventListener("loadedmetadata", () => { video.playbackRate = playbackRate; });
  }

  function render(result) {
    const metadata = result.summary || {}; const video = metadata.video || {};
    const resultVideo = $("#resultVideo");
    resultVideo.src = result.video_url + "?v=" + Date.now();
    if (window.BAAD2DTrail) window.BAAD2DTrail.configure({ detectionsUrl: result.detections_url });
    setupPlaybackRate(resultVideo);
    $("#resultVideoName").textContent = video.name ? video.name + " · 标注视频" : "标注视频";
    const rally = result.rally_summary || metadata.rally_analysis || {};
    const available = rally.status === "experimental";
    $("#summaryRallies").textContent = available ? Number(rally.rally_count || 0).toLocaleString("zh-CN") : "—";
    $("#summaryStrokes").textContent = available ? Number(rally.stroke_count || 0).toLocaleString("zh-CN") : "—";
    $("#summaryLongest").textContent = available ? formatDuration(Number(rally.longest_rally_sec || 0)) : "—";
    const isModel = ["mds06-contact-cnn", "badminton-hit-gru"].includes(rally.hit_detection?.method);
    const chosen = rally.hit_detection?.method === "badminton-hit-gru" ? "gru" : "contact-cnn";
    $("#hitMethod").value = chosen;
    $("#hitMethod").dataset.active = chosen;
    $("#hitMethod").disabled = false;
    $("#summaryStrokeLabel").textContent = isModel ? "模型预测击球" : "规则确认击球";
    $("#rallyNote").textContent = available
      ? (isModel ? (chosen === "gru" ? "GRU · 接触时间范围预测" : "Contact CNN · 击球时刻预测") : rally.hit_detection?.status === "fallback" ? "击球模型暂不可用，当前使用规则检测" : "规则检测 · 点击击球导航回看")
      : (rally.message || "当前任务没有可用的回合轨迹数据");
    if (result.rallies_url) {
      api(result.rallies_url).then(renderHitTimeline).catch(() => { $("#hitNavOpen").hidden = true; });
    }

  }

  async function init() {
    if (!jobId) { toast("缺少分析任务编号，请重新开始。", "error"); return; }
    try {
      const job = await api("/api/jobs/" + jobId);
      if (job.status !== "complete" || !job.result) { toast("分析结果尚未完成。", "error"); return; }
      render(job.result);
    } catch (error) { toast(error.message, "error"); }
  }
  $("#hitMethod").addEventListener("change", async () => {
    const select = $("#hitMethod");
    select.disabled = true;
    $("#hitModelStatus").textContent = "正在重算击球事件…";
    try {
      await api("/api/jobs/" + jobId + "/hits", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ hit_method: select.value }) });
      try { localStorage.setItem("baad.hitMethod", select.value); } catch (_) {}
      window.location.reload();
    } catch (error) {
      select.value = select.dataset.active;
      select.disabled = false;
      $("#hitModelStatus").textContent = error.message;
      toast(error.message, "error");
    }
  });
  init();
})();
