"""NumPy inference for kwyoke/Badminton-hit-detection's published GRU.

Matches Keras reset_after=True, z/r/h gate order. TensorFlow is only used
for checkpoint export; runtime needs NumPy and the existing detection records.
"""
from functools import lru_cache
from pathlib import Path
import os
import numpy as np

METHOD = "badminton-hit-gru"
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "weights/hit-gru/weights.npz"


@lru_cache(maxsize=2)
def _load_weights(path, modified):
    shapes = {"embedding_kernel": (70, 32), "embedding_bias": (32,),
              "head_kernel": (32, 3), "head_bias": (3,)}
    for i in (1, 2):
        shapes.update({f"gru{i}_kernel": (32, 96), f"gru{i}_recurrent_kernel": (32, 96), f"gru{i}_bias": (2, 96)})
    with np.load(path, allow_pickle=False) as source:
        weights = {key: np.asarray(source[key], dtype=np.float32) for key in shapes}
    if any(weights[key].shape != shape or not np.isfinite(weights[key]).all() for key, shape in shapes.items()):
        raise ValueError("GRU 权重形状或数值不正确")
    return weights


def _sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -80, 80)))


def probabilities(windows, weights):
    values = np.maximum(windows @ weights["embedding_kernel"] + weights["embedding_bias"], 0)
    for layer in (1, 2):
        state = np.zeros((len(values), 32), dtype=np.float32)
        output = []
        for step in range(values.shape[1]):
            projected = values[:, step] @ weights[f"gru{layer}_kernel"] + weights[f"gru{layer}_bias"][0]
            recurrent = state @ weights[f"gru{layer}_recurrent_kernel"] + weights[f"gru{layer}_bias"][1]
            xz, xr, xh = np.split(projected, 3, axis=1)
            hz, hr, hh = np.split(recurrent, 3, axis=1)
            update, reset = _sigmoid(xz + hz), _sigmoid(xr + hr)
            state = update * state + (1 - update) * np.tanh(xh + reset * hh)
            output.append(state)
        values = np.stack(output, axis=1)
    logits = values[:, -1] @ weights["head_kernel"] + weights["head_bias"]
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    return scores / scores.sum(axis=1, keepdims=True)


def extract_features(records, width, height):
    if width <= 0 or height <= 0:
        raise ValueError("GRU 需要有效的视频画面尺寸")
    features = np.zeros((len(records), 70), dtype=np.float32)
    scale = np.array([width, height], dtype=np.float32)
    for index, record in enumerate(records):
        ball = record.get("shuttlecock", {}).get("image")
        if ball is not None and np.asarray(ball).shape == (2,) and np.isfinite(ball).all():
            features[index, :2] = np.asarray(ball) / scale
        for player, start in (("lower", 2), ("upper", 36)):
            pose = record.get("players", {}).get(player, {}).get("pose_keypoints")
            if pose is None:
                continue
            pose = np.asarray(pose, dtype=np.float32)
            if pose.ndim == 2 and pose.shape[0] == 17 and pose.shape[1] >= 2:
                points = pose[:, :2].copy()
                points[~np.isfinite(points)] = 0
                features[index, start:start + 34] = (points / scale).ravel()
    return features


def predict_gru_hits(records, width, height, fps=30, weights=None):
    path = Path(weights or os.environ.get("BAAD_GRU_WEIGHTS", DEFAULT_WEIGHTS)).resolve()
    if not path.is_file():
        raise FileNotFoundError("GRU 权重未安装，请先导出 weights/hit-gru/weights.npz")
    parameters = _load_weights(str(path), path.stat().st_mtime_ns)
    if len(records) < 14:
        return []
    frames = np.array([int(record["frame"]) for record in records])
    if np.any(np.diff(frames) <= 0):
        raise ValueError("GRU 输入帧号必须严格递增")
    features = extract_features(records, width, height)
    starts = [i for i in range(len(records) - 13) if frames[i + 13] - frames[i] == 13]
    events = []
    last_frame = -float("inf")
    for offset in range(0, len(starts), 256):
        batch = starts[offset:offset + 256]
        windows = np.stack([features[i:i + 14] for i in batch])
        scores = probabilities(windows, parameters)
        for index, score in zip(batch, scores):
            label = int(np.argmax(score))
            end = records[index + 13]
            if not label or score[label] <= .95 or end["frame"] <= last_frame + int(fps / 2):
                continue
            last_frame = end["frame"]
            # A six-frame positive region is not an exact contact timestamp.
            representative = records[index + 10]
            events.append({"frame": representative["frame"], "time_sec": representative["time_sec"],
                           "confidence": float(score[label]), "source": METHOD, "confirmed": True,
                           "signals": ["gru_model"], "player": "near" if label == 1 else "far",
                           "possible_hit_frames": [records[index + 8]["frame"], end["frame"]],
                           "possible_hit_times": [records[index + 8]["time_sec"], end["time_sec"]],
                           "window_end_frame": end["frame"], "timestamp_kind": "interval-representative"})
    return events
