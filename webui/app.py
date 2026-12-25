"""Flask application for the Good-Badminton HTML workbench."""

from __future__ import annotations

import json
import os
import platform
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, jsonify, redirect, render_template, request, send_file, url_for
from werkzeug.utils import secure_filename

from .pipeline import PROJECT_ROOT, normalize_court_method, prepare_court, prepare_video_court, run_analysis


DATA_ROOT = PROJECT_ROOT / "webui" / "data"
UPLOAD_ROOT = DATA_ROOT / "uploads"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "webui"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MAX_VIDEO_BYTES = 2 * 1024 * 1024 * 1024
MAX_IMAGE_BYTES = 50 * 1024 * 1024

# The browser starts analysis directly after court confirmation.
RECOMMENDED_ANALYSIS_OPTIONS = {
    "hit_method": "gru",
    "pose_family": "yolo-pose", "pose_mode": "balanced",
    "yolo_pose_model": "weights/yolo11n-pose.pt",
    "ball_model": "weights/yolo11s-ball.pt",
    "language": "zh", "audio": False,
    "show_skeletons": True, "show_player_trajectories": True,
    "show_court_trajectory": True, "show_shuttlecock_trajectory": True,
    "show_player_stats": True, "show_pose_roi": False,
    "visualize_positions": True,
}

_uploads: dict[str, dict] = {}
_jobs: dict[str, dict] = {}
_state_lock = threading.RLock()
_hit_switch_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="goodminton")


def _recover_completed_job(job_id: str) -> dict | None:
    """Recover a completed result from disk after the local server restarts."""
    if len(job_id) != 12 or any(char not in "0123456789abcdef" for char in job_id.lower()):
        return None
    output_dir = OUTPUT_ROOT / job_id
    metadata_path = output_dir / "metadata.json"
    detections_path = output_dir / "detections.jsonl"
    if not metadata_path.is_file() or not detections_path.is_file():
        return None
    videos = sorted(output_dir.glob("web_*.mp4")) or sorted(output_dir.glob("detect_*.mp4"))
    if not videos:
        return None
    try:
        summary = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        summary = {}
    rally_path = output_dir / "rallies.json"
    visualization_dir = output_dir / "position_visualizations"
    visualizations = sorted(
        path for path in visualization_dir.rglob("*")
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ) if visualization_dir.is_dir() else []
    timestamp = metadata_path.stat().st_mtime
    job = {
        "id": job_id,
        "status": "complete",
        "progress": 1.0,
        "message": "已从本地结果目录恢复分析报告。",
        "created_at": timestamp,
        "started_at": timestamp,
        "finished_at": timestamp,
        "upload_id": None,
        "result": {
            "video": videos[0],
            "metadata": metadata_path,
            "detections": detections_path,
            "rallies": rally_path if rally_path.is_file() else None,
            "rally_summary": summary.get("rally_analysis", {}),
            "visualizations": visualizations,
            "summary": summary,
            "output_dir": output_dir,
        },
    }
    with _state_lock:
        _jobs[job_id] = job
    return job


def _public_upload(record: dict) -> dict:
    return {
        "id": record["id"],
        "video_name": record["video_name"],
        "template_name": record["template_name"],
        "template_url": f"/api/uploads/{record['id']}/template",
        "width": record["width"],
        "height": record["height"],
        "corners": record.get("corners"),
        "auto_detected": record.get("auto_detected", False),
        "calibration_confirmed": record.get("calibration_confirmed", False),
        "court_method": record.get("court_method", "rules"),
        "court_vote": record.get("court_vote") if record.get("court_method") != "courtkeynet" else None,
        "prediction_frame": record.get("prediction_frame"),
        "prediction_confidence": record.get("prediction_confidence"),
        "court_candidates": record.get("court_candidates", []),
        "selected_candidate": record.get("selected_candidate", 0),
    }


def _public_job(record: dict) -> dict:
    payload = {
        "id": record["id"],
        "status": record["status"],
        "progress": round(float(record.get("progress", 0)), 4),
        "message": record.get("message", ""),
        "created_at": record["created_at"],
        "started_at": record.get("started_at"),
        "finished_at": record.get("finished_at"),
        "upload_id": record.get("upload_id"),
    }
    if record.get("result"):
        result = record["result"]
        payload["result"] = {
            "video_url": f"/api/jobs/{record['id']}/artifacts/video",
            "metadata_url": f"/api/jobs/{record['id']}/artifacts/metadata?download=1",
            "detections_url": f"/api/jobs/{record['id']}/artifacts/detections?download=1",
            "rallies_url": (
                f"/api/jobs/{record['id']}/artifacts/rallies?download=1"
                if result.get("rallies") else None
            ),
            "rally_summary": result.get("rally_summary", {}),
            "visualizations": [
                {
                    "name": path.name,
                    "url": f"/api/jobs/{record['id']}/artifacts/visualization-{index}",
                }
                for index, path in enumerate(result["visualizations"])
            ],
            "summary": result.get("summary", {}),
        }
    return payload


def _validate_extension(filename: str, allowed: set[str], label: str) -> str:
    original = filename or ""
    suffix = Path(original).suffix.lower()
    if suffix not in allowed:
        raise ValueError(f"{label}格式不支持。")
    safe_stem = secure_filename(Path(original).stem) or "upload"
    return f"{safe_stem}{suffix}"


def _save_upload(file_storage, destination: Path, limit: int) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_storage.save(destination)
    if destination.stat().st_size > limit:
        destination.unlink(missing_ok=True)
        raise ValueError("上传文件超过大小限制。")
    return destination


def _normalize_selected_candidate(corners, record: dict) -> list[tuple[int, int]]:
    if not isinstance(corners, list) or len(corners) != 4:
        raise ValueError("预测类别的球场角点无效。")
    width, height = int(record["width"]), int(record["height"])
    result = []
    for point in corners:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("预测类别的球场角点无效。")
        x, y = int(point[0]), int(point[1])
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("预测类别的球场角点越界。")
        result.append((x, y))
    return result


def _register_upload(video_path: Path, template_path: Path, court: dict | None = None) -> dict:
    upload_id = uuid.uuid4().hex[:12]
    court = court or prepare_court(template_path)
    record = {
        "id": upload_id,
        "video_path": video_path.resolve(),
        "template_path": template_path.resolve(),
        "video_name": video_path.name,
        "template_name": template_path.name,
        "width": court["width"],
        "height": court["height"],
        "corners": court["corners"],
        "auto_detected": court["auto_detected"],
        "calibration_confirmed": bool(court.get("calibration_confirmed", False)),
        "court_method": court.get("court_method", "rules"),
        "court_vote": {
            "samples": court.get("sample_count", 1),
            "valid": court.get("valid_predictions", 1),
            "votes": court.get("winning_votes", 1),
            "clusters": court.get("cluster_count", 1),
        },
        "prediction_frame": court.get("prediction_frame"),
        "prediction_confidence": court.get("prediction_confidence"),
        "court_candidates": court.get("candidates", []),
        "selected_candidate": 0,
        "created_at": time.time(),
    }
    with _state_lock:
        _uploads[upload_id] = record
    return record


def _run_job(job_id: str, upload_record: dict, corners, options: dict) -> None:
    with _state_lock:
        _jobs[job_id].update(
            status="running",
            progress=0.01,
            message="正在加载模型并准备视频…",
            started_at=time.time(),
        )

    def progress_callback(frame_count: int, total_frames: int) -> None:
        progress = frame_count / total_frames if total_frames else 0
        with _state_lock:
            job = _jobs[job_id]
            job["progress"] = min(0.96, max(0.02, progress * 0.94))
            job["message"] = f"正在分析第 {frame_count:,} / {total_frames:,} 帧"

    try:
        options = {**options, "court_method": upload_record.get("court_method", "rules")}
        result = run_analysis(
            video_path=upload_record["video_path"],
            template_path=upload_record["template_path"],
            corners=corners,
            options=options,
            output_dir=OUTPUT_ROOT / job_id,
            progress_callback=progress_callback,
        )
        summary = {}
        try:
            summary = json.loads(result["metadata"].read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        result["summary"] = summary

        with _state_lock:
            _jobs[job_id].update(
                status="complete",
                progress=1.0,
                message="分析完成，结果已就绪。",
                finished_at=time.time(),
                result=result,
            )
    except Exception as exc:
        with _state_lock:
            _jobs[job_id].update(
                status="failed",
                message=str(exc) or "分析失败。",
                finished_at=time.time(),
            )


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.update(
        MAX_CONTENT_LENGTH=MAX_VIDEO_BYTES + MAX_IMAGE_BYTES,
        JSON_AS_ASCII=False,
    )
    if test_config:
        app.config.update(test_config)

    def asset_url(filename: str) -> str:
        """Return a cache-busted URL for a local static asset."""
        asset_path = Path(app.static_folder or "") / filename
        try:
            version = asset_path.stat().st_mtime_ns
        except OSError:
            version = 0
        return url_for("static", filename=filename, v=version)

    app.jinja_env.globals["asset_url"] = asset_url

    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    @app.get("/")
    def index():
        return render_template("index.html", active_step=1, step_label="01 / MATERIALS")

    @app.get("/materials")
    def materials_page():
        return render_template("materials.html", active_step=2, step_label="02 / INPUT")

    @app.get("/court")
    def court_page():
        return render_template(
            "court.html",
            active_step=3,
            step_label="03 / COURT",
            upload_id=request.args.get("upload_id", ""),
        )

    @app.get("/configure")
    def configure_page():
        return render_template(
            "configure.html",
            active_step=4,
            step_label="04 / STARTING",
            upload_id=request.args.get("upload_id", ""),
        )

    @app.get("/analysis")
    def legacy_analysis_page():
        return redirect(url_for("configure_page", upload_id=request.args.get("upload_id", "")))

    @app.get("/progress")
    def progress_page():
        return render_template(
            "progress.html",
            active_step=5,
            step_label="05 / PROCESSING",
            upload_id=request.args.get("upload_id", ""),
            job_id=request.args.get("job_id", ""),
        )

    @app.get("/results")
    def results_page():
        job_id = request.args.get("job_id", "")
        with _state_lock:
            job = _jobs.get(job_id)
        return render_template(
            "results.html",
            active_step=6,
            step_label="06 / RESULTS",
            job_id=job_id,
            upload_id=job.get("upload_id", "") if job else "",
        )

    @app.get("/api/health")
    def health():
        weights = {
            "羽毛球检测": PROJECT_ROOT / "weights" / "yolo11s-ball.pt",
            "YOLO Pose": PROJECT_ROOT / "weights" / "yolo11n-pose.pt",
            "RTMPose": PROJECT_ROOT
            / "weights"
            / "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.onnx",
            "RTMO": PROJECT_ROOT
            / "weights"
            / "rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.onnx",
        }
        with _state_lock:
            active_jobs = sum(
                job["status"] in {"queued", "running"} for job in _jobs.values()
            )
        return jsonify(
            {
                "status": "ready"
                if all(path.is_file() for path in weights.values())
                else "degraded",
                "platform": f"{platform.system()} {platform.machine()}",
                "weights": {name: path.is_file() for name, path in weights.items()},
                "active_jobs": active_jobs,
            }
        )

    @app.post("/api/demo")
    def demo():
        video_path = PROJECT_ROOT / "videos" / "demo.mp4"
        if not video_path.is_file():
            return jsonify({"error": "演示素材不存在。"}), 404
        try:
            payload = request.get_json(silent=True) or {}
            court_method = normalize_court_method(payload.get("court_method", "rules"))
            demo_dir = UPLOAD_ROOT / uuid.uuid4().hex[:12]
            template_path, court = prepare_video_court(
                video_path,
                demo_dir / "voted-template.png",
                court_method=court_method,
            )
            return jsonify(_public_upload(_register_upload(video_path, template_path, court)))
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/demo/video")
    def demo_video():
        video_path = PROJECT_ROOT / "videos" / "demo.mp4"
        if not video_path.is_file():
            return jsonify({"error": "演示视频不存在。"}), 404
        return send_file(video_path, conditional=True)

    @app.post("/api/uploads")
    def upload():
        if "video" not in request.files:
            return jsonify({"error": "请选择比赛视频。"}), 400

        video_file = request.files["video"]
        template_file = request.files.get("template")
        try:
            court_method = normalize_court_method(request.form.get("court_method", "rules"))
            video_name = _validate_extension(
                video_file.filename, VIDEO_EXTENSIONS, "视频"
            )
            upload_dir = UPLOAD_ROOT / uuid.uuid4().hex[:12]
            video_path = _save_upload(
                video_file, upload_dir / video_name, MAX_VIDEO_BYTES
            )

            if template_file and template_file.filename:
                template_name = _validate_extension(
                    template_file.filename, IMAGE_EXTENSIONS, "模板图像"
                )
                template_path = _save_upload(
                    template_file,
                    upload_dir / template_name,
                    MAX_IMAGE_BYTES,
                )
                court = prepare_court(template_path, court_method=court_method)
            else:
                template_path, court = prepare_video_court(
                    video_path, upload_dir / "voted-template.png", court_method=court_method
                )

            record = _register_upload(video_path, template_path, court)
            return jsonify(_public_upload(record)), 201
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/uploads/<upload_id>/template")
    def upload_template(upload_id: str):
        with _state_lock:
            record = _uploads.get(upload_id)
        if record is None:
            return jsonify({"error": "上传记录不存在。"}), 404
        return send_file(record["template_path"], conditional=True)

    @app.get("/api/uploads/<upload_id>")
    def upload_status(upload_id: str):
        with _state_lock:
            record = _uploads.get(upload_id)
        if record is None:
            return jsonify({"error": "上传记录不存在，请重新准备素材。"}), 404
        return jsonify(_public_upload(record))

    @app.post("/api/uploads/<upload_id>/court/retry")
    def retry_court(upload_id: str):
        payload = request.get_json(silent=True) or {}
        with _state_lock:
            record = _uploads.get(upload_id)
            retry_count = int(record.get("court_retry_count", 0)) + 1 if record else 0
        if record is None:
            return jsonify({"error": "上传记录不存在，请重新准备素材。"}), 404
        try:
            court_method = normalize_court_method(payload.get("court_method", record.get("court_method", "rules")))
            changed_method = court_method != record.get("court_method", "rules")
            # Keep the old representative image intact if a re-detection fails.
            destination = record["template_path"].parent / f"court-{uuid.uuid4().hex[:12]}.png"
            template_path, court = prepare_video_court(
                record["video_path"],
                destination,
                sample_offset=0.0 if changed_method else 0.011 * ((retry_count - 1) % 5 + 1),
                court_method=court_method,
            )
            with _state_lock:
                record.update(
                    template_path=template_path.resolve(),
                    template_name=template_path.name,
                    width=court["width"],
                    height=court["height"],
                    corners=court["corners"],
                    auto_detected=True,
                    calibration_confirmed=True,
                    court_method=court_method,
                    court_retry_count=retry_count,
                    court_vote={
                        "samples": court.get("sample_count", 1),
                        "valid": court.get("valid_predictions", 1),
                        "votes": court.get("winning_votes", 1),
                        "clusters": court.get("cluster_count", 1),
                    },
                    prediction_frame=court.get("prediction_frame"),
                    prediction_confidence=court.get("prediction_confidence"),
                    court_candidates=court.get("candidates", []),
                    selected_candidate=0,
                )
            return jsonify(_public_upload(record))
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/uploads/<upload_id>/court/select")
    def select_court_candidate(upload_id: str):
        payload = request.get_json(silent=True) or {}
        with _state_lock:
            record = _uploads.get(upload_id)
        if record is None:
            return jsonify({"error": "上传记录不存在。"}), 404
        try:
            index = int(payload.get("index", 0))
            candidates = record.get("court_candidates", [])
            if not 0 <= index < len(candidates):
                raise ValueError("预测类别不存在。")
            corners = _normalize_selected_candidate(candidates[index]["corners"], record)
            with _state_lock:
                record["corners"] = corners
                record["selected_candidate"] = index
                record["calibration_confirmed"] = True
            return jsonify(_public_upload(record))
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/uploads/<upload_id>/court")
    def update_court(upload_id: str):
        with _state_lock:
            record = _uploads.get(upload_id)
        if record is None:
            return jsonify({"error": "上传记录不存在。"}), 404
        payload = request.get_json(silent=True) or {}
        try:
            court = prepare_court(
                record["template_path"],
                manual_corners=payload.get("corners"),
                court_method=record.get("court_method", "rules"),
            )
            with _state_lock:
                record["corners"] = court["corners"]
                record["auto_detected"] = False
                record["calibration_confirmed"] = True
            return jsonify(_public_upload(record))
        except (ValueError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/jobs")
    def create_job():
        payload = request.get_json(silent=True) or {}
        upload_id = payload.get("upload_id")
        with _state_lock:
            upload_record = _uploads.get(upload_id)
        if upload_record is None:
            return jsonify({"error": "请先上传并校准比赛素材。"}), 400

        corners = payload.get("corners") or upload_record.get("corners")
        try:
            court = prepare_court(
                upload_record["template_path"],
                manual_corners=corners,
            )
        except (ValueError, FileNotFoundError) as exc:
            return jsonify({"error": str(exc)}), 400

        options = {**RECOMMENDED_ANALYSIS_OPTIONS, **(payload.get("options") or {})}
        from badminton_analysis.analysis.hits import normalize_hit_method
        try:
            normalize_hit_method(options.get("hit_method"))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "status": "queued",
            "progress": 0,
            "message": "任务已进入本机分析队列。",
            "created_at": time.time(),
            "upload_id": upload_id,
            "result": None,
        }
        with _state_lock:
            _jobs[job_id] = job
        _executor.submit(
            _run_job,
            job_id,
            upload_record.copy(),
            court["corners"],
            options,
        )
        return jsonify(_public_job(job)), 202

    @app.get("/api/jobs/<job_id>")
    def job_status(job_id: str):
        with _state_lock:
            job = _jobs.get(job_id)
        if job is None:
            job = _recover_completed_job(job_id)
        with _state_lock:
            payload = _public_job(job) if job else None
        if payload is None:
            return jsonify({"error": "分析任务不存在。"}), 404
        return jsonify(payload)

    @app.post("/api/jobs/<job_id>/hits")
    def switch_hit_model(job_id: str):
        from badminton_analysis.analysis.hits import normalize_hit_method, reanalyze_report
        payload = request.get_json(silent=True) or {}
        try:
            method = normalize_hit_method(payload.get("hit_method"))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        with _state_lock:
            job = _jobs.get(job_id)
        if job is None:
            job = _recover_completed_job(job_id)
        if job is None:
            return jsonify({"error": "分析报告不存在。"}), 404
        if job.get("status") != "complete":
            return jsonify({"error": "请等待视频分析完成后切换击球模型。"}), 409
        if not _hit_switch_lock.acquire(blocking=False):
            return jsonify({"error": "正在切换击球模型，请稍候重试。"}), 409
        try:
            metadata, summary = reanalyze_report(job["result"]["output_dir"], method)
            with _state_lock:
                job["result"].update(summary=metadata, rally_summary=summary,
                                       rallies=Path(job["result"]["output_dir"]) / "rallies.json")
            return jsonify(_public_job(job))
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            return jsonify({"error": str(exc)}), 400
        finally:
            _hit_switch_lock.release()

    @app.get("/api/jobs/<job_id>/artifacts/<artifact_key>")
    def artifact(job_id: str, artifact_key: str):
        with _state_lock:
            job = _jobs.get(job_id)
        if job is None:
            job = _recover_completed_job(job_id)
        with _state_lock:
            result = job.get("result") if job else None
        if not result:
            return jsonify({"error": "结果尚未生成。"}), 404

        if artifact_key in {"video", "metadata", "detections", "rallies"}:
            path = result[artifact_key]
        elif artifact_key.startswith("visualization-"):
            try:
                index = int(artifact_key.split("-", 1)[1])
                path = result["visualizations"][index]
            except (ValueError, IndexError):
                return jsonify({"error": "结果文件不存在。"}), 404
        else:
            return jsonify({"error": "结果文件不存在。"}), 404

        path = Path(path)
        if not path.is_file():
            return jsonify({"error": "结果文件不存在。"}), 404
        as_attachment = request.args.get("download") == "1"
        return send_file(
            path,
            as_attachment=as_attachment,
            download_name=path.name,
            conditional=True,
        )

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify({"error": "上传文件超过 2 GB 限制。"}), 413

    return app


app = create_app()


if __name__ == "__main__":
    host = os.environ.get("GOODMINTON_HOST", "127.0.0.1")
    port = int(os.environ.get("GOODMINTON_PORT", "7860"))
    app.run(host=host, port=port, debug=False, threaded=True)
