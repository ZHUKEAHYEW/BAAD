(function () {
  const { $, api, toast, busy } = window.Goodminton;
  const uploadId = $(".flow-stage").dataset.uploadId;

  function collectOptions() {
    return {
      pose_family: $("#poseFamily").value, pose_mode: $("#poseMode").value,
      language: $("#outputLanguage").value, audio: $("#keepAudio").value === "true",
      show_skeletons: $("#showSkeletons").checked, show_player_trajectories: $("#showPlayerTrajectories").checked,
      show_court_trajectory: $("#showCourtTrajectory").checked, show_shuttlecock_trajectory: $("#showShuttleTrajectory").checked,
      show_player_stats: $("#showPlayerStats").checked, show_pose_roi: $("#showPoseRoi").checked,
      visualize_positions: $("#visualizePositions").checked,
      yolo_pose_model: "weights/yolo11n-pose.pt", ball_model: "weights/yolo11s-ball.pt",
    };
  }

  function syncMode() {
    const family = $("#poseFamily").value;
    $("#poseMode").disabled = family === "yolo-pose";
    $("#poseMode").value = family === "rtmo" ? "lightweight" : "balanced";
  }

  async function start() {
    const button = $("#startButton"); busy(button, true);
    try {
      const job = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ upload_id: uploadId, options: collectOptions() }) });
      window.location.assign("/progress?upload_id=" + encodeURIComponent(uploadId) + "&job_id=" + encodeURIComponent(job.id));
    } catch (error) { busy(button, false); toast(error.message, "error"); }
  }

  async function init() {
    if (!uploadId) { $("#startButton").disabled = true; return toast("缺少素材编号，请重新开始。", "error"); }
    $("#courtBack").href = "/court?upload_id=" + encodeURIComponent(uploadId);
    try {
      const upload = await api("/api/uploads/" + uploadId);
      if (!upload.calibration_confirmed) window.location.replace("/court?upload_id=" + encodeURIComponent(uploadId));
    } catch (error) { $("#startButton").disabled = true; toast(error.message, "error"); }
  }

  $("#poseFamily").addEventListener("change", syncMode);
  $("#startButton").addEventListener("click", start);
  syncMode(); init();
})();
