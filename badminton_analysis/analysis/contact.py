"""Adapter for MDS06's pretrained trajectory contact CNN (21-frame windows).

Network topology and feature convention follow bryanlje/mds06-backend,
revision 492556b03470c465298837be000d89948be3aec1. No upstream app is imported.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "weights/contact/contact_model.pth"
METHOD = "mds06-contact-cnn"


def build_model():
    import torch
    from torch import nn

    class ContactCNN(nn.Module):
        def __init__(self):
            super().__init__()
            channels = [(9, 64, 5, 2), (64, 64, 5, 2), (64, 128, 3, 2), (128, 128, 3, 1)]
            for index, (inputs, outputs, kernel, padding) in enumerate(channels, 1):
                setattr(self, f"conv{index}", nn.Conv1d(inputs, outputs, kernel, padding=padding))
                setattr(self, f"bn{index}", nn.BatchNorm1d(outputs))
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.fc = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 2))

        def forward(self, values):
            first = torch.relu(self.bn1(self.conv1(values)))
            second = torch.relu(self.bn2(self.conv2(first))) + first
            third = torch.relu(self.bn3(self.conv3(second)))
            fourth = torch.relu(self.bn4(self.conv4(third))) + third
            return self.fc(self.pool(fourth).squeeze(-1))

    return ContactCNN()


@lru_cache(maxsize=2)
def _load_model(path: str, modified: int):
    import torch
    model = build_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def extract_features(points: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Match upstream: forward fill, five-frame mean, then nine pixel features."""
    points = np.asarray(points, dtype=np.float32).copy()
    for index in range(1, len(points)):
        if not visible[index]:
            points[index] = points[index - 1]
    smoothed = np.stack([
        np.convolve(np.pad(points[:, axis], 2, mode="edge"), np.ones(5) / 5, mode="valid")
        for axis in (0, 1)
    ], axis=1).astype(np.float32)
    velocity = np.diff(smoothed, axis=0, prepend=smoothed[:1])
    acceleration = np.diff(velocity, axis=0, prepend=velocity[:1])
    direction = np.arctan2(velocity[:, 1], velocity[:, 0])
    return np.column_stack((smoothed, velocity, np.linalg.norm(velocity, axis=1), acceleration,
                            direction, np.diff(direction, prepend=direction[0]))).astype(np.float32)


def predict_contacts(records: list[dict], weights: str | Path | None = None,
                     threshold: float = .6, nms_frames: int = 10) -> list[dict]:
    """Return model-selected original frame/time stamps; never compress missing frames."""
    import torch
    path = Path(weights or os.environ.get("BAAD_CONTACT_WEIGHTS", DEFAULT_WEIGHTS)).resolve()
    if not path.is_file():
        raise FileNotFoundError("缺少击球模型权重，请运行 scripts/setup_contact_model.py")
    model = _load_model(str(path), path.stat().st_mtime_ns)
    if not records:
        return []
    frames = np.array([int(record["frame"]) for record in records])
    if np.any(np.diff(frames) <= 0):
        raise ValueError("击球模型要求逐帧记录按帧号严格递增")
    points = np.zeros((len(records), 2), dtype=np.float32)
    visible = np.zeros(len(records), dtype=bool)
    for index, record in enumerate(records):
        point = record.get("shuttlecock", {}).get("image")
        if isinstance(point, (list, tuple)) and len(point) == 2 and np.isfinite(point).all() and any(point):
            points[index] = point
            visible[index] = True
    if len(records) < 21 or not visible.any():
        return []
    features = extract_features(points, visible)
    # Match the published window convention. Skip incomplete windows and tracking gaps.
    centers = [i for i in range(10, len(records) - 10)
               if frames[i + 10] - frames[i - 10] == 20
               and visible[i - 10:i + 11].mean() >= .6
               and visible[i - 1:i + 2].any()]
    candidates = []
    with torch.inference_mode():
        for start in range(0, len(centers), 256):
            batch = centers[start:start + 256]
            values = np.stack([features[i - 10:i + 11].T for i in batch])
            scores = torch.softmax(model(torch.from_numpy(values)), dim=1)[:, 1].numpy()
            for index, score in zip(batch, scores):
                if float(score) >= threshold:
                    candidates.append({"frame": int(frames[index]), "time_sec": float(records[index]["time_sec"]),
                                       "confidence": round(float(score), 6), "source": METHOD,
                                       "signals": ["contact_model"], "confirmed": True})
    selected = []
    for event in sorted(candidates, key=lambda event: (-event["confidence"], event["frame"])):
        if all(abs(event["frame"] - other["frame"]) >= nms_frames for other in selected):
            selected.append(event)
    return sorted(selected, key=lambda event: event["frame"])


def apply_contacts(result: dict, events: list[dict], method: str = METHOD) -> dict:
    """Use only model events in model-mode hit counts and navigation."""
    ranges = result.get("rallies", [])
    hits = [dict(event) for event in events if any(rally["start_frame"] <= event["frame"] <= rally["end_frame"] for rally in ranges)]
    candidates = hits.copy()
    candidates.sort(key=lambda event: event["frame"])
    for rally in ranges:
        rally["hits"] = [event for event in hits if rally["start_frame"] <= event["frame"] <= rally["end_frame"]]
        rally["candidates"] = [event for event in candidates if rally["start_frame"] <= event["frame"] <= rally["end_frame"]]
        rally["stroke_count"] = len(rally["hits"])
        rally["candidate_count"] = len(rally["candidates"])
    result.update(method=method, candidates=candidates, candidate_count=len(candidates), stroke_count=len(hits),
                  hit_detection={"method": method, "status": "ready", "threshold": .6,
                                 "window_frames": 21, "nms_frames": 10,
                                 "raw_model_hits": len(events), "counted_hits": len(hits)})
    return result


def analyze_with_contact_model(path, court_corners=None):
    from .rally import _load_records, analyze_records
    records = _load_records(Path(path))
    result = analyze_records(records, court_corners=court_corners)
    try:
        return apply_contacts(result, predict_contacts(records))
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        # Existing deployments remain usable, with an explicit reason in report metadata.
        result["hit_detection"] = {"method": "trajectory-rule", "status": "fallback", "message": str(exc)}
        return result
