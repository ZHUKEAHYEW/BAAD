"""Bridge the browser interface to the existing analysis pipeline."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from badminton_analysis.court.detector import (
    auto_detect_court_corners,
    render_auto_court_preview,
)
from badminton_analysis.court.mapper import CourtMapper, compute_expanded_roi
from badminton_analysis.system import BadmintonAnalysisSystem, load_runtime_dependencies


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
_environment_bin = str(Path(sys.executable).parent)
if _environment_bin not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = _environment_bin + os.pathsep + os.environ.get("PATH", "")
_runtime_lock = threading.Lock()
_runtime_loaded = False


def normalize_court_method(method: str = "rules") -> str:
    if not isinstance(method, str) or method not in {"rules", "courtkeynet"}:
        raise ValueError("球场预测方式无效，请选择规则预测或模型预测。")
    return method


def _court_predictor(method: str):
    if normalize_court_method(method) == "courtkeynet":
        from badminton_analysis.court.model import get_model_detector
        return get_model_detector()
    return _detect_court_preserving_aspect


def _ensure_runtime() -> None:
    global _runtime_loaded
    if _runtime_loaded:
        return
    with _runtime_lock:
        if not _runtime_loaded:
            load_runtime_dependencies()
            _runtime_loaded = True


def imread_safe(path: str | Path, flags: int = cv2.IMREAD_COLOR):
    """Read images whose path may contain non-ASCII characters."""
    path = Path(path)
    image = cv2.imread(str(path), flags)
    if image is None and path.is_file():
        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, flags)
    return image


def extract_template(video_path: str | Path, destination: str | Path) -> Path:
    """Select the representative frame from the dominant court prediction."""
    template_path, _court = prepare_video_court(video_path, destination)
    return template_path


def _court_prediction_distance(corners_a, corners_b, width: int, height: int) -> float:
    """Mean normalized distance between corresponding court corners."""
    a = np.asarray(corners_a, dtype=np.float32)
    b = np.asarray(corners_b, dtype=np.float32)
    scale = np.asarray([max(1, width), max(1, height)], dtype=np.float32)
    return float(np.linalg.norm((a - b) / scale, axis=1).mean())


def _cluster_court_predictions(predictions, width: int, height: int, eps: float = 0.022):
    """DBSCAN-style clustering for a small set of four-corner predictions."""
    count = len(predictions)
    neighbors = []
    for index in range(count):
        group = [
            other
            for other in range(count)
            if _court_prediction_distance(
                predictions[index]["corners"],
                predictions[other]["corners"],
                width,
                height,
            )
            <= eps
        ]
        neighbors.append(group)

    visited = set()
    clusters = []
    for start in range(count):
        if start in visited:
            continue
        queue = [start]
        visited.add(start)
        cluster = []
        while queue:
            current = queue.pop()
            cluster.append(current)
            for neighbor in neighbors[current]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        clusters.append(cluster)
    return clusters


def prepare_video_court(
    video_path: str | Path,
    destination: str | Path,
    sample_count: int = 32,
    sample_offset: float = 0.0,
    court_method: str = "rules",
) -> tuple[Path, dict]:
    """Use a direct model prediction, or fuse rule predictions across frames."""
    predictor = _court_predictor(court_method)
    video_path = Path(video_path)
    destination = Path(destination)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("无法读取上传的视频。")

    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    if court_method == "courtkeynet":
        target_frame = min(total_frames - 1, int(total_frames * np.clip(0.03 + sample_offset, 0.01, 0.98)))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("无法读取模型预测所需的视频帧。")
            height, width = frame.shape[:2]
            corners, debug = predictor(frame)
            if not corners:
                raise RuntimeError("本帧没有得到有效球场，请重新检测或切换预测方式。")
            corners = _normalize_corners(corners, width, height)
        finally:
            cap.release()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), frame):
            raise RuntimeError("球场模板帧保存失败。")
        roi = compute_expanded_roi(corners, frame.shape)
        return destination, {
            "court_method": court_method, "corners": corners,
            "roi_corners": roi, "mid_height": CourtMapper(corners).mid_height,
            "width": width, "height": height,
            "auto_detected": True, "calibration_confirmed": True,
            "prediction_frame": target_frame,
            "prediction_confidence": float(debug.get("score") or 0.0),
            "candidates": [],
            "preview": render_auto_court_preview(frame, corners, roi_corners=roi, debug=None),
        }

    sample_ratios = np.clip(
        np.linspace(0.03, 0.94, max(8, sample_count)) + sample_offset,
        0.01,
        0.98,
    )
    predictions = []
    frame_width = 0
    frame_height = 0

    try:
        for ratio in sample_ratios:
            target_frame = max(0, min(total_frames - 1, int(total_frames * ratio)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frame_height, frame_width = frame.shape[:2]
            corners, debug = predictor(frame)
            if not corners:
                continue
            try:
                corners = _normalize_corners(corners, frame_width, frame_height)
            except ValueError:
                continue
            predictions.append(
                {
                    "frame_index": target_frame,
                    "corners": corners,
                    "score": float(debug.get("score") or 0.0),
                }
            )
    except Exception:
        cap.release()
        raise

    if not predictions:
        cap.release()
        label = "模型预测" if court_method == "courtkeynet" else "规则预测"
        raise RuntimeError(f"{label}没有得到有效球场，请切换预测方式或更换视频。")

    clusters = _cluster_court_predictions(predictions, frame_width, frame_height)
    clusters.sort(
        key=lambda cluster: (
            len(cluster),
            sum(predictions[index]["score"] for index in cluster) / len(cluster),
        ),
        reverse=True,
    )
    winner = clusters[0]
    candidates = []
    for rank, cluster in enumerate(clusters[:6]):
        cluster_corners = np.asarray(
            [predictions[index]["corners"] for index in cluster], dtype=np.float32
        )
        fused = [
            (int(round(point[0])), int(round(point[1])))
            for point in np.median(cluster_corners, axis=0)
        ]
        try:
            fused = _normalize_corners(fused, frame_width, frame_height)
        except ValueError:
            continue
        candidates.append({
            "rank": rank + 1,
            "corners": fused,
            "votes": len(cluster),
            "confidence": round(float(np.mean([predictions[index]["score"] for index in cluster])), 3),
        })
    winning_corners = np.asarray(
        [predictions[index]["corners"] for index in winner],
        dtype=np.float32,
    )
    fused_corners = [
        (int(round(point[0])), int(round(point[1])))
        for point in np.median(winning_corners, axis=0)
    ]
    fused_corners = _normalize_corners(fused_corners, frame_width, frame_height)

    representative = min(
        winner,
        key=lambda index: _court_prediction_distance(
            predictions[index]["corners"],
            fused_corners,
            frame_width,
            frame_height,
        ),
    )
    cap.set(cv2.CAP_PROP_POS_FRAMES, predictions[representative]["frame_index"])
    ok, best_frame = cap.read()
    cap.release()
    if not ok or best_frame is None:
        raise RuntimeError("无法读取投票结果对应的视频帧。")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), best_frame):
        raise RuntimeError("球场模板帧保存失败。")

    roi_corners = compute_expanded_roi(fused_corners, best_frame.shape)
    mid_height = CourtMapper(fused_corners).mid_height
    preview = render_auto_court_preview(
        best_frame,
        fused_corners,
        roi_corners=roi_corners,
        debug=None,
    )
    court = {
        "court_method": court_method,
        "corners": fused_corners,
        "roi_corners": roi_corners,
        "mid_height": mid_height,
        "width": frame_width,
        "height": frame_height,
        "auto_detected": True,
        "calibration_confirmed": True,
        "sample_count": len(sample_ratios),
        "valid_predictions": len(predictions),
        "winning_votes": len(winner),
        "cluster_count": len(clusters),
        "candidates": candidates,
        "preview": preview,
    }
    return destination, court


def _detect_court_preserving_aspect(image, max_dimension: int = 960):
    """Detect court corners without changing the source aspect ratio."""
    height, width = image.shape[:2]
    scale = min(1.0, max_dimension / max(width, height))
    detect_width = max(1, int(round(width * scale)))
    detect_height = max(1, int(round(height * scale)))
    if (detect_width, detect_height) == (width, height):
        detection_image = image
    else:
        detection_image = cv2.resize(
            image,
            (detect_width, detect_height),
            interpolation=cv2.INTER_AREA,
        )

    detected, _mask, debug = auto_detect_court_corners(detection_image)
    if not detected:
        return None, debug

    scale_x = width / detect_width
    scale_y = height / detect_height
    corners = [
        (int(round(x * scale_x)), int(round(y * scale_y)))
        for x, y in detected
    ]
    return corners, debug


def _normalize_corners(corners, width: int, height: int):
    if not corners or len(corners) != 4:
        raise ValueError("需要按顺序提供 4 个球场角点。")

    normalized = []
    for point in corners:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("球场角点格式无效。")
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("球场角点超出图像范围。")
        normalized.append((x, y))

    area = abs(cv2.contourArea(np.asarray(normalized, dtype=np.float32)))
    if area < width * height * 0.03:
        raise ValueError("球场区域过小，请重新标注四个外边界角点。")
    if not cv2.isContourConvex(np.asarray(normalized, dtype=np.int32)):
        raise ValueError("角点顺序应为左上、右上、右下、左下。")
    return normalized


def prepare_court(template_path: str | Path, manual_corners=None, court_method: str = "rules") -> dict:
    """Detect or validate court corners in template-image coordinates."""
    template_path = Path(template_path)
    normalize_court_method(court_method)
    image = imread_safe(template_path)
    if image is None:
        raise FileNotFoundError(f"无法读取模板图像：{template_path.name}")

    height, width = image.shape[:2]
    auto_detected = manual_corners is None

    prediction_confidence = None
    if manual_corners is not None:
        corners = _normalize_corners(manual_corners, width, height)
    else:
        detected, _debug = _court_predictor(court_method)(image)
        if court_method == "courtkeynet":
            prediction_confidence = float(_debug.get("score") or 0.0)
        if detected:
            corners = detected
            corners = _normalize_corners(corners, width, height)
        else:
            corners = None

    roi_corners = None
    mid_height = None
    if corners:
        roi_corners = compute_expanded_roi(corners, image.shape)
        mid_height = CourtMapper(corners).mid_height

    preview = render_auto_court_preview(
        image,
        corners,
        roi_corners=roi_corners,
        debug=None,
    )
    return {
        "court_method": court_method,
        "prediction_confidence": prediction_confidence,
        "corners": corners,
        "roi_corners": roi_corners,
        "mid_height": mid_height,
        "width": width,
        "height": height,
        "auto_detected": bool(corners) and auto_detected,
        "preview": preview,
    }


def _scale_corners_to_video(corners, template_path: Path, video_path: Path):
    template = imread_safe(template_path)
    if template is None:
        return corners
    template_height, template_width = template.shape[:2]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return corners
    video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if (template_width, template_height) == (video_width, video_height):
        return corners
    scale_x = video_width / template_width
    scale_y = video_height / template_height
    return [
        (int(round(x * scale_x)), int(round(y * scale_y)))
        for x, y in corners
    ]


def _find_ffmpeg():
    path = shutil.which("ffmpeg")
    if path:
        return path
    environment_ffmpeg = Path(sys.executable).with_name("ffmpeg")
    if environment_ffmpeg.is_file():
        return str(environment_ffmpeg)
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _browser_video(video_path: Path, output_dir: Path) -> Path:
    """Convert OpenCV MP4V output to browser-friendly H.264."""
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None or not video_path.is_file():
        return video_path

    web_path = output_dir / f"web_{video_path.name}"
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-c:a",
        "aac",
        "-movflags",
        "faststart",
        str(web_path),
    ]
    try:
        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=900,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return video_path
    return web_path if web_path.is_file() and web_path.stat().st_size else video_path


def run_analysis(
    video_path: str | Path,
    template_path: str | Path,
    corners,
    options: dict,
    output_dir: str | Path,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict:
    """Run the complete analysis headlessly for one browser job."""
    _ensure_runtime()
    video_path = Path(video_path)
    template_path = Path(template_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    template = imread_safe(template_path)
    if template is None:
        raise FileNotFoundError("球场模板图像不可读。")
    corners = _normalize_corners(corners, template.shape[1], template.shape[0])
    corners = _scale_corners_to_video(corners, template_path, video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("输入视频不可读。")
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    roi_corners = compute_expanded_roi(corners, (frame_height, frame_width, 3))
    mid_height = CourtMapper(corners).mid_height
    annotation_path = output_dir / "court_annotations.txt"
    annotation_path.write_text(
        f"corners={corners}\n"
        f"roi_corners={roi_corners}\n"
        f"mid_height={mid_height}\n",
        encoding="utf-8",
    )

    language = options.get("language", "zh")
    system = BadmintonAnalysisSystem(
        str(video_path),
        show_display=False,
        show_skeletons=bool(options.get("show_skeletons", True)),
        show_player_trajectories=bool(options.get("show_player_trajectories", True)),
        show_court_trajectory=bool(options.get("show_court_trajectory", True)),
        show_shuttlecock_trajectory=bool(options.get("show_shuttlecock_trajectory", True)),
        show_player_stats=bool(options.get("show_player_stats", True)),
        show_performance_stats=False,
        save_images=False,
        language=language,
        output_dir=str(output_dir),
        ball_model_path=str(
            PROJECT_ROOT / options.get("ball_model", "weights/yolo11s-ball.pt")
        ),
        template_path=str(template_path),
        pose_mode=options.get("pose_mode", "balanced"),
        pose_family=options.get("pose_family", "yolo-pose"),
        yolo_pose_model=str(
            PROJECT_ROOT / options.get("yolo_pose_model", "weights/yolo11n-pose.pt")
        ),
        show_pose_roi=bool(options.get("show_pose_roi", False)),
    )
    system.keep_audio = bool(options.get("audio", True))
    system.process_video(progress_callback=progress_callback)

    rally_path = output_dir / "rallies.json"
    rally_summary = {
        "status": "unavailable",
        "rally_count": 0,
        "stroke_count": 0,
        "longest_rally_sec": 0,
        "longest_rally_strokes": 0,
    }
    rally_result = None
    try:
        from badminton_analysis.analysis.hits import analyze_hits

        rally_result = analyze_hits(system.detections_path, method=options.get("hit_method", "gru"),
                                    court_corners=system.court_corners, width=system.frame_width, height=system.frame_height)
        rally_path.write_text(
            json.dumps(rally_result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        rallies = rally_result.get("rallies", [])
        longest = max(rallies, key=lambda item: item.get("duration_sec", 0), default={})
        rally_summary = {
            "status": "experimental",
            "method": rally_result.get("method", "direction-candidates-hand-confirmation"),
            "hit_detection": rally_result.get("hit_detection", {}),
            "hand_proximity_method": rally_result.get("hand_proximity_method", "fixed-pixel-fallback"),
            "rally_boundary_method": rally_result.get("rally_boundary_method", ""),
            "boundary_events": rally_result.get("boundary_events", []),
            "speed_unit": rally_result.get("speed_unit", "px/s"),
            "speed_note": rally_result.get("speed_note", ""),
            "speed_summary": rally_result.get("speed_summary", {}),
            "speed_series": rally_result.get("speed_series", []),
            "rally_count": int(rally_result.get("rally_count", 0)),
            "candidate_count": int(rally_result.get("candidate_count", 0)),
            "stroke_count": int(rally_result.get("stroke_count", 0)),
            "longest_rally_sec": float(longest.get("duration_sec", 0)),
            "longest_rally_strokes": int(longest.get("stroke_count", 0)),
            "rallies": [
                {
                    "id": int(item.get("id", index + 1)),
                    "start_sec": float(item.get("start_sec", 0)),
                    "end_sec": float(item.get("end_sec", 0)),
                    "duration_sec": float(item.get("duration_sec", 0)),
                    "stroke_count": int(item.get("stroke_count", 0)),
                }
                for index, item in enumerate(rallies)
            ],
        }
    except Exception as exc:
        rally_summary["message"] = str(exc) or "回合分析暂不可用"

    try:
        metadata_path = Path(system.metadata_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["player_movement"] = {
            "method": "direction-segment-endpoints", "unit": "meter",
            "smooth_window_frames": 5, "deadband_m": .12,
            "turn_distance_m": .30, "turn_angle_deg": 45,
            "players": system.player_tracker.get_player_movement_stats(),
        }
        metadata["rally_analysis"] = rally_summary
        metadata["court_prediction"] = {"method": options.get("court_method", "rules")}
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError):
        pass

    visualization_paths = []
    if bool(options.get("visualize_positions", True)):
        if language == "en":
            from badminton_analysis.visualization.player_positions_en import (
                analyze_player_positions,
            )
        else:
            from badminton_analysis.visualization.player_positions_zh import (
                analyze_player_positions,
            )

        visualization_dir = output_dir / "position_visualizations"
        analyze_player_positions(
            system.detections_path,
            str(visualization_dir),
            fps=system.fps,
        )
        if visualization_dir.is_dir():
            visualization_paths = sorted(
                path
                for path in visualization_dir.rglob("*")
                if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )

    browser_video = _browser_video(Path(system.output_video_path), output_dir)
    return {
        "video": browser_video,
        "metadata": Path(system.metadata_path),
        "detections": Path(system.detections_path),
        "rallies": rally_path if rally_path.is_file() else None,
        "rally_summary": rally_summary,
        "visualizations": visualization_paths,
        "output_dir": output_dir,
    }
