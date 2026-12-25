(function () {
  const video = document.querySelector("#resultVideo");
  const canvas = document.querySelector("#resultTrailCanvas");
  const toggle = document.querySelector("#retain2dTrail");
  if (!video || !canvas || !toggle) return;

  const ctx = canvas.getContext("2d");
  const label = toggle.nextElementSibling;
  let detectionsUrl = null;
  let points = null;
  let loading = null;
  let playbackFrame = 0;

  function countThrough(seconds) {
    let low = 0; let high = points.length;
    while (low < high) {
      const middle = Math.floor((low + high) / 2);
      if (points[middle].time <= seconds) low = middle + 1; else high = middle;
    }
    return low;
  }

  function draw() {
    if (!toggle.checked || !points || !video.videoWidth || !video.videoHeight) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const width = Math.max(1, Math.round(rect.width * ratio));
    const height = Math.max(1, Math.round(rect.height * ratio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width; canvas.height = height;
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const scale = Math.min(rect.width / video.videoWidth, rect.height / video.videoHeight);
    const left = (rect.width - video.videoWidth * scale) / 2;
    const top = (rect.height - video.videoHeight * scale) / 2;
    ctx.setTransform(ratio * scale, 0, 0, ratio * scale, ratio * left, ratio * top);
    ctx.lineWidth = Math.max(2, 3 / scale);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(205,255,46,.78)";
    ctx.beginPath();

    const count = countThrough(video.currentTime + 0.001);
    let previous = null;
    for (let index = 0; index < count; index += 1) {
      const point = points[index];
      const connected = previous
        && point.time - previous.time <= 0.15
        && Math.hypot(point.x - previous.x, point.y - previous.y) <= 180;
      if (connected) ctx.lineTo(point.x, point.y);
      else ctx.moveTo(point.x, point.y);
      previous = point;
    }
    ctx.stroke();
    if (previous) {
      ctx.beginPath();
      ctx.arc(previous.x, previous.y, Math.max(3, 5 / scale), 0, Math.PI * 2);
      ctx.fillStyle = "#ffbd59";
      ctx.fill();
    }
  }

  function animate() {
    cancelAnimationFrame(playbackFrame);
    const tick = () => {
      draw();
      if (toggle.checked && !video.paused && !video.ended) playbackFrame = requestAnimationFrame(tick);
    };
    playbackFrame = requestAnimationFrame(tick);
  }

  async function load() {
    if (points) return;
    if (loading) return loading;
    if (!detectionsUrl) throw new Error("当前结果没有逐帧检测数据");
    loading = (async () => {
      const response = await fetch(detectionsUrl);
      if (!response.ok) throw new Error("二维轨迹读取失败");
      const text = await response.text();
      const items = [];
      for (const line of text.split("\n")) {
        if (!line.trim()) continue;
        const record = JSON.parse(line);
        const image = record.shuttlecock?.image;
        if (!Array.isArray(image) || image.length < 2) continue;
        const time = Number(record.time_sec);
        const x = Number(image[0]); const y = Number(image[1]);
        if (!Number.isFinite(time) || !Number.isFinite(x) || !Number.isFinite(y)) continue;
        items.push({ time, x, y });
      }
      points = items.sort((a, b) => a.time - b.time);
    })();
    try { await loading; } finally { loading = null; }
  }

  toggle.addEventListener("change", async () => {
    canvas.hidden = !toggle.checked;
    if (!toggle.checked) {
      cancelAnimationFrame(playbackFrame);
      label.textContent = "保留全部 2D 轨迹";
      return;
    }
    label.textContent = "正在载入 2D 轨迹…";
    try {
      await load();
      if (!toggle.checked) return;
      label.textContent = "保留全部 2D 轨迹";
      animate();
    } catch (error) {
      toggle.checked = false; canvas.hidden = true;
      label.textContent = "轨迹载入失败";
      console.error(error);
    }
  });
  video.addEventListener("playing", animate);
  ["loadedmetadata", "timeupdate", "seeking", "seeked", "pause", "ended"].forEach((name) => video.addEventListener(name, draw));
  window.addEventListener("resize", draw);
  if ("ResizeObserver" in window) new ResizeObserver(draw).observe(canvas.parentElement);

  window.BAAD2DTrail = {
    configure(options) {
      detectionsUrl = options.detectionsUrl;
      toggle.disabled = !detectionsUrl;
    }
  };
})();
