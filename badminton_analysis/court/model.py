"""CourtKeyNet inference adapter. Heavy dependencies are loaded on demand."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np


DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parents[2]
    / "weights/courtkeynet/courtkeynet_finetuned.safetensors"
)
_model_lock = threading.Lock()
_cached_detector = None
_cached_key = None


def model_weights_path() -> Path:
    return Path(os.environ.get("BAAD_COURTKEYNET_WEIGHTS", str(DEFAULT_WEIGHTS))).expanduser()


class CourtKeyNetDetector:
    def __init__(self, weights: Path, device: str = "cpu"):
        try:
            import torch
            import yaml
            from safetensors import safe_open
            from safetensors.torch import load_file
            from ._courtkeynet import CourtKeyNet
        except ImportError as exc:
            raise RuntimeError(
                "CourtKeyNet 依赖未安装，请在运行服务的环境执行 "
                "pip install -r requirements-courtkeynet.txt。"
            ) from exc

        if not weights.is_file():
            raise RuntimeError(
                "CourtKeyNet 权重不存在，请先运行 python scripts/setup_courtkeynet.py。"
            )
        if device == "auto":
            # The upstream architecture uses complex FFTs; CPU is portable on Macs.
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device not in {"cpu", "cuda"}:
            raise RuntimeError("CourtKeyNet 设备仅支持 cpu、cuda 或 auto。")
        try:
            with safe_open(str(weights), framework="pt", device="cpu") as handle:
                metadata = handle.metadata() or {}
            config_path = weights.with_name("config.yaml")
            if not config_path.is_file():
                config_path = Path(__file__).with_name("_courtkeynet") / "config.yaml"
            config = json.loads(metadata["config"]) if "config" in metadata else yaml.safe_load(
                config_path.read_text(encoding="utf-8")
            )
            self.model = CourtKeyNet(config)
            self.model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
            self.model.to(device).eval()
        except Exception as exc:
            raise RuntimeError(
                "CourtKeyNet 权重加载失败，请检查权重、配置与设备是否匹配。"
            ) from exc
        self.torch = torch
        self.device = device
        self._inference_lock = threading.Lock()

    def __call__(self, image):
        """Return TL, TR, BR, BL in source-image pixels, plus diagnostic score."""
        torch = self.torch
        height, width = image.shape[:2]
        # Match the official inference preprocessing (640 square, RGB, [0,1]).
        rgb = cv2.cvtColor(cv2.resize(image, (640, 640)), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255).unsqueeze(0)
        with self._inference_lock, torch.inference_mode():
            result = self.model(tensor.to(self.device))
            points = result["kpts_refined"][0].cpu().numpy()
            probabilities = result["heatmaps"].flatten(2).softmax(dim=-1)
            entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1)
            concentration = float((1 - entropy / np.log(probabilities.shape[-1])).mean().cpu())
            peak = float(((probabilities.max(-1).values - .05) / .35).clamp(0, 1).mean().cpu())
        debug = {"method": "courtkeynet", "score": 0.0}
        if points.shape != (4, 2) or not np.isfinite(points).all():
            return None, debug
        if np.any(points < 0) or np.any(points > 1):
            return None, debug
        center = points.mean(axis=0)
        relative = points - center
        if not (relative[0, 0] < 0 and relative[0, 1] < 0
                and relative[1, 0] > 0 and relative[1, 1] < 0
                and relative[2, 0] > 0 and relative[2, 1] > 0
                and relative[3, 0] < 0 and relative[3, 1] > 0):
            return None, debug
        avg_width = np.linalg.norm(points[1] - points[0]) + np.linalg.norm(points[2] - points[3])
        avg_height = np.linalg.norm(points[3] - points[0]) + np.linalg.norm(points[2] - points[1])
        if not .3 < avg_width / max(float(avg_height), 1e-6) < 5:
            return None, debug
        points = points * np.array([width, height], dtype=np.float32)
        points = np.rint(points).astype(np.int32)
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        # Preserve semantic corner order; do not turn crossed predictions into a court.
        area = abs(cv2.contourArea(points)) / (width * height)
        if not cv2.isContourConvex(points) or not .03 < area < .95:
            return None, debug
        if not (points[0, 0] < points[1, 0] and points[3, 0] < points[2, 0]
                and points[:2, 1].mean() < points[2:, 1].mean()):
            return None, debug
        # Official GUI confidence weights: heatmap .4, geometry .4, entropy .2.
        # All geometry checks passed above; retain the upstream default .5 gate.
        score = float(np.clip(.4 * peak + .4 + .2 * concentration, 0, 1))
        debug.update(score=round(score, 4), concentration=round(concentration, 4))
        if score < .5:
            return None, debug
        return [tuple(map(int, point)) for point in points], debug


def get_model_detector() -> CourtKeyNetDetector:
    """Cache one verified model per checkpoint/device; rules never load PyTorch."""
    global _cached_detector, _cached_key
    path = model_weights_path()
    if not path.is_file():
        raise RuntimeError("CourtKeyNet 权重不存在，请先运行 python scripts/setup_courtkeynet.py。")
    stat = path.stat()
    config_path = path.with_name("config.yaml")
    config_mtime = config_path.stat().st_mtime_ns if config_path.is_file() else 0
    device = os.environ.get("BAAD_COURTKEYNET_DEVICE", "auto")
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size, config_mtime, device)
    with _model_lock:
        if _cached_detector is None or _cached_key != key:
            detector = CourtKeyNetDetector(path, device)
            _cached_detector, _cached_key = detector, key
        return _cached_detector
