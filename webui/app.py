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

from .pipeline import PROJECT_ROOT, prepare_court, prepare_video_court, run_analysis


DATA_ROOT = PROJECT_ROOT / "webui" / "data"
UPLOAD_ROOT = DATA_ROOT / "uploads"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "webui"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MAX_VIDEO_BYTES = 2 * 1024 * 1024 * 1024
MAX_IMAGE_BYTES = 50 * 1024 * 1024

_uploads: dict[str, dict] = {}
_jobs: dict[str, dict] = {}
_state_lock = threading.RLock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="goodminton")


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
        "court_vote": record.get("court_vote"),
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
        "court_vote": {
            "samples": court.get("sample_count", 1),
            "valid": court.get("valid_predictions", 1),
            "votes": court.get("winning_votes", 1),
            "clusters": court.get("cluster_count", 1),
        },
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
            step_label="04 / CONFIGURE",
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
        demo_dir = UPLOAD_ROOT / uuid.uuid4().hex[:12]
        template_path, court = prepare_video_court(
            video_path,
            demo_dir / "voted-template.png",
        )
        return jsonify(_public_upload(_register_upload(video_path, template_path, court)))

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
                court = prepare_court(template_path)
            else:
                template_path, court = prepare_video_court(
                    video_path, upload_dir / "voted-template.png"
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

        options = payload.get("options") or {}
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
            payload = _public_job(job) if job else None
        if payload is None:
            return jsonify({"error": "分析任务不存在。"}), 404
        return jsonify(payload)

    @app.get("/api/jobs/<job_id>/artifacts/<artifact_key>")
    def artifact(job_id: str, artifact_key: str):
        with _state_lock:
            job = _jobs.get(job_id)
            result = job.get("result") if job else None
        if not result:
            return jsonify({"error": "结果尚未生成。"}), 404

        if artifact_key in {"video", "metadata", "detections"}:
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
