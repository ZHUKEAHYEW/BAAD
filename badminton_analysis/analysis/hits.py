"""Select a hit detector and update an existing report without retracking video."""
import json
from pathlib import Path
from .rally import _load_records, analyze_records, _estimate_fps
from .contact import analyze_with_contact_model, apply_contacts


def normalize_hit_method(method):
    if method not in ("gru", "contact-cnn"):
        raise ValueError("击球检测方式必须是 gru 或 contact-cnn")
    return method


def analyze_hits(path, method="gru", court_corners=None, width=0, height=0, fps=None):
    normalize_hit_method(method)
    if method == "contact-cnn":
        return analyze_with_contact_model(path, court_corners)
    from .gru_hits import predict_gru_hits, METHOD
    records = _load_records(Path(path))
    result = analyze_records(records, court_corners=court_corners)
    events = predict_gru_hits(records, width, height, fps or _estimate_fps(records))
    result = apply_contacts(result, events, method=METHOD)
    result["hit_detection"].update(threshold=.95, window_frames=14, positive_last_frames=6,
                                   nms_frames=int((fps or _estimate_fps(records)) / 2) + 1,
                                   timestamp_kind="interval-representative")
    return result


def reanalyze_report(directory, method):
    normalize_hit_method(method)
    directory = Path(directory)
    metadata_path, rally_path = directory / "metadata.json", directory / "rallies.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    video = metadata.get("video", {})
    result = analyze_hits(directory / "detections.jsonl", method,
                          metadata.get("court", {}).get("corners"),
                          video.get("width", 0), video.get("height", 0), video.get("fps"))
    if result.get("hit_detection", {}).get("status") != "ready":
        raise RuntimeError(result.get("hit_detection", {}).get("message", "击球模型未就绪"))
    summary = dict(metadata.get("rally_analysis", {}))
    summary.update({key: result[key] for key in ("method", "hit_detection", "candidate_count", "rally_count", "stroke_count")})
    summary["status"] = "experimental"
    longest = max(result["rallies"], key=lambda rally: rally["duration_sec"], default={})
    summary["longest_rally_strokes"] = longest.get("stroke_count", 0)
    summary["rallies"] = [{key: rally[key] for key in ("id", "start_sec", "end_sec", "duration_sec", "stroke_count")} for rally in result["rallies"]]
    metadata["rally_analysis"] = summary
    for path, payload in ((rally_path, result), (metadata_path, metadata)):
        backup = path.with_name(path.stem + ".before-hit-switch.json")
        if path.exists() and not backup.exists():
            backup.write_bytes(path.read_bytes())
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    return metadata, summary
