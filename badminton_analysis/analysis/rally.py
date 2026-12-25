"""Experimental rally detection from recorded shuttlecock trajectories.

This module is intentionally offline and independent from the main inference
pipeline.  It consumes ``detections.jsonl`` after analysis, so it can be tuned
or removed without changing pose or shuttlecock inference.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2

from badminton_analysis.court.mapper import CourtMapper


Point = tuple[float, float]


@dataclass(frozen=True)
class RallyConfig:
    smooth_window: int = 5
    velocity_window: int = 4
    min_motion_px_per_sec: float = 72.0
    max_step_px_per_sec: float = 1800.0
    bridge_gap_sec: float = 0.20
    activity_padding_sec: float = 0.0
    min_rally_sec: float = 1.20
    min_hit_gap_sec: float = 0.22
    min_turn_angle_deg: float = 45.0
    racket_length_m: float = 0.68
    hand_distance_px: float = 120.0
    hand_match_window_frames: int = 2
    speed_peak_min_px_per_sec: float = 320.0
    speed_gain_min_px_per_sec: float = 170.0
    speed_gain_ratio: float = 1.55


@dataclass(frozen=True)
class HitEvent:
    frame: int
    time_sec: float
    angle_deg: float
    hand_distance_px: float | None
    confidence: float
    speed_before_px_s: float = 0.0
    speed_after_px_s: float = 0.0
    speed_gain_px_s: float = 0.0
    signals: tuple[str, ...] = ()
    confirmed: bool = False
    hand_threshold_px: float | None = None
    hand_distance_m_est: float | None = None


@dataclass(frozen=True)
class RallyEvent:
    id: int
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float
    stroke_count: int
    hits: tuple[HitEvent, ...]
    candidate_count: int = 0
    candidates: tuple[HitEvent, ...] = ()


def _median_point(points: list[Point | None], center: int, radius: int) -> Point | None:
    values = [p for p in points[max(0, center - radius): center + radius + 1] if p is not None]
    if not values:
        return None
    return statistics.median(p[0] for p in values), statistics.median(p[1] for p in values)


def _distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _court_mapper(corners: Iterable[Iterable[float]] | None) -> CourtMapper | None:
    if corners is None:
        return None
    try:
        points = [(float(x), float(y)) for x, y in corners]
        if len(points) != 4 or not all(math.isfinite(value) for point in points for value in point):
            return None
        area = abs(sum(points[index][0] * points[(index + 1) % 4][1] - points[(index + 1) % 4][0] * points[index][1] for index in range(4))) / 2
        if area < 100:
            return None
        return CourtMapper(points)
    except (TypeError, ValueError, RuntimeError, cv2.error):
        return None


def _hand_threshold_px(player: dict, mapper: CourtMapper | None, config: RallyConfig) -> tuple[float, bool]:
    if mapper is None:
        return config.hand_distance_px, False
    court_point = player.get("court")
    if not isinstance(court_point, list) or len(court_point) != 2:
        image_point = player.get("image")
        if not isinstance(image_point, list) or len(image_point) != 2:
            return config.hand_distance_px, False
        court_point = mapper.image_to_court(image_point)
    try:
        width_m, length_m = mapper.court_dimensions
        depth = max(0.0, min(length_m, float(court_point[1])))
        left = mapper.court_to_image([0.0, depth])
        right = mapper.court_to_image([width_m, depth])
        width_px = _distance((float(left[0]), float(left[1])), (float(right[0]), float(right[1])))
        threshold = width_px * config.racket_length_m / width_m
        return (threshold, True) if math.isfinite(threshold) and threshold > 0 else (config.hand_distance_px, False)
    except (TypeError, ValueError, IndexError, cv2.error):
        return config.hand_distance_px, False


def _nearest_hand(record: dict, point: Point, mapper: CourtMapper | None, config: RallyConfig) -> tuple[float, float, bool] | None:
    best: tuple[float, float, bool] | None = None
    for player in record.get("players", {}).values():
        threshold, calibrated = _hand_threshold_px(player, mapper, config)
        for hand in player.get("hands", {}).values():
            if isinstance(hand, list) and len(hand) == 2:
                distance = _distance(point, (float(hand[0]), float(hand[1])))
                if best is None or distance / threshold < best[0] / best[1]:
                    best = (distance, threshold, calibrated)
    return best


def _contact_distance(records: list[dict], points: list[Point | None], index: int, radius: int, mapper: CourtMapper | None, config: RallyConfig) -> tuple[float, float, bool] | None:
    """Allow a small pose/ball timing offset around a direction change."""
    distances = [
        _nearest_hand(records[frame], points[frame], mapper, config)
        for frame in range(max(0, index - radius), min(len(records), index + radius + 1))
        if points[frame] is not None
    ]
    valid = [distance for distance in distances if distance is not None]
    return min(valid, key=lambda item: item[0] / item[1]) if valid else None


def _velocity(a: Point | None, b: Point | None, fps: float, frames: int) -> Point | None:
    if a is None or b is None or frames <= 0:
        return None
    return ((b[0] - a[0]) * fps / frames, (b[1] - a[1]) * fps / frames)


def _magnitude(vector: Point | None) -> float:
    return math.hypot(*vector) if vector is not None else 0.0


def _load_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
    return records


def _estimate_fps(records: list[dict], fallback: float = 30.0) -> float:
    samples = []
    for before, after in zip(records, records[1:]):
        dt = float(after.get("time_sec", 0)) - float(before.get("time_sec", 0))
        df = int(after.get("frame", 0)) - int(before.get("frame", 0))
        if dt > 0 and df > 0:
            samples.append(df / dt)
    return statistics.median(samples) if samples else fallback


def _bridge_activity(active: list[bool], max_gap: int) -> list[bool]:
    result = active[:]
    last = None
    for index, value in enumerate(active):
        if not value:
            continue
        if last is not None and index - last - 1 <= max_gap:
            for gap_index in range(last + 1, index):
                result[gap_index] = True
        last = index
    return result


def _segments(active: list[bool], padding: int, minimum: int) -> list[tuple[int, int]]:
    raw = []
    start = None
    for index, value in enumerate(active + [False]):
        if value and start is None:
            start = index
        elif not value and start is not None:
            raw.append((max(0, start - padding), min(len(active) - 1, index - 1 + padding)))
            start = None
    merged: list[tuple[int, int]] = []
    for start, end in raw:
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return [(start, end) for start, end in merged if end - start + 1 >= minimum]


def analyze_records(records: Iterable[dict], config: RallyConfig | None = None, court_corners: Iterable[Iterable[float]] | None = None) -> dict:
    """Return experimental rally and stroke estimates for detection records."""
    config = config or RallyConfig()
    mapper = _court_mapper(court_corners)
    records = list(records)
    if not records:
        return {"schema_version": "1.0-experimental", "method": "direction-candidates-hand-confirmation", "rally_boundary_method": "zero-to-nonzero-speed / nonzero-to-zero-speed", "hand_proximity_method": "court-local-racket-length" if mapper is not None else "fixed-pixel-fallback", "candidate_count": 0, "candidates": [], "rally_count": 0, "boundary_events": [], "stroke_count": 0, "rallies": []}

    fps = _estimate_fps(records)
    raw: list[Point | None] = []
    for record in records:
        point = record.get("shuttlecock", {}).get("image")
        raw.append((float(point[0]), float(point[1])) if isinstance(point, list) and len(point) == 2 else None)

    radius = max(1, config.smooth_window // 2)
    smooth = [_median_point(raw, index, radius) for index in range(len(raw))]
    speeds = [0.0] * len(records)
    for index in range(1, len(records)):
        if smooth[index] is None or smooth[index - 1] is None:
            continue
        speed = _distance(smooth[index], smooth[index - 1]) * fps
        if speed <= config.max_step_px_per_sec:
            speeds[index] = speed

    # Rally boundaries follow the ball-speed state: the first non-zero sample
    # starts a rally, and the first zero after sustained motion ends it. Short
    # zero gaps are bridged because a missed detection is not a stopped ball.
    activity = [speed > 0.0 for speed in speeds]
    activity = _bridge_activity(activity, round(config.bridge_gap_sec * fps))
    ranges = _segments(
        activity,
        padding=round(config.activity_padding_sec * fps),
        minimum=round(config.min_rally_sec * fps),
    )
    ranges = [
        (start, end + 1 if end + 1 < len(speeds) and speeds[end + 1] == 0.0 else end)
        for start, end in ranges
    ]

    direction_candidates: list[tuple[int, HitEvent]] = []
    window = max(2, config.velocity_window)
    for index in range(window, len(records) - window):
        if raw[index] is None:
            continue
        before, center, after = smooth[index - window], smooth[index], smooth[index + window]
        if before is None or center is None or after is None:
            continue
        incoming = _velocity(before, center, fps, window)
        outgoing = _velocity(center, after, fps, window)
        speed_in, speed_out = _magnitude(incoming), _magnitude(outgoing)
        if max(speed_in, speed_out) > config.max_step_px_per_sec:
            continue
        if min(speed_in, speed_out) < config.min_motion_px_per_sec:
            continue
        cosine = max(-1.0, min(1.0, (incoming[0] * outgoing[0] + incoming[1] * outgoing[1]) / (speed_in * speed_out)))
        angle = math.degrees(math.acos(cosine))
        # Direction changes in any image-plane orientation become candidates.
        # The natural arc apex may also turn; only hand proximity confirms a hit.
        if angle < config.min_turn_angle_deg:
            continue
        contact = _contact_distance(records, smooth, index, config.hand_match_window_frames, mapper, config)
        hand_distance, hand_threshold, calibrated = contact if contact is not None else (None, None, False)
        hand_near = hand_distance is not None and hand_distance <= hand_threshold
        # Speed increase supports the score but cannot create or confirm a hit.
        speed_gain = speed_out - speed_in
        speed_impulse = (
            speed_out >= config.speed_peak_min_px_per_sec
            and speed_gain >= config.speed_gain_min_px_per_sec
            and speed_out >= max(speed_in, 1.0) * config.speed_gain_ratio
        )
        angle_score = min(1.0, angle / 180.0)
        speed_score = min(1.0, max(0.0, speed_gain / 600.0)) if speed_impulse else 0.0
        hand_score = 0.0 if hand_distance is None else max(0.0, 1.0 - hand_distance / hand_threshold)
        confidence = round(0.65 * angle_score + 0.20 * hand_score + 0.15 * speed_score, 3)
        signals = tuple(name for name, active in (("direction_change", True), ("speed_impulse", speed_impulse), ("hand_proximity", hand_near)) if active)
        event = HitEvent(
            int(records[index].get("frame", index + 1)),
            float(records[index].get("time_sec", index / fps)),
            round(angle, 1),
            None if hand_distance is None else round(hand_distance, 1),
            confidence,
            round(speed_in, 1),
            round(speed_out, 1),
            round(speed_gain, 1),
            signals,
            hand_near,
            None if hand_threshold is None else round(hand_threshold, 1),
            None if not calibrated else round(hand_distance / hand_threshold * config.racket_length_m, 3),
        )
        direction_candidates.append((index, event))

    # Multiple adjacent windows describe one change. Prefer a confirmed
    # near-hand frame within the cluster without losing far-hand candidates.
    selected: list[tuple[int, HitEvent]] = []
    min_gap = max(1, round(config.min_hit_gap_sec * fps))
    for index, event in sorted(direction_candidates, key=lambda item: (-item[1].confirmed, -item[1].confidence, item[0])):
        if any(abs(index - kept_index) < min_gap for kept_index, _ in selected):
            continue
        selected.append((index, event))
    candidates = [event for _, event in sorted(selected)]
    hits = [event for event in candidates if event.confirmed]

    rallies = []
    for start, end in ranges:
        start_frame = int(records[start].get("frame", start + 1))
        end_frame = int(records[end].get("frame", end + 1))
        selected_hits = tuple(hit for hit in hits if start_frame <= hit.frame <= end_frame)
        selected_candidates = tuple(candidate for candidate in candidates if start_frame <= candidate.frame <= end_frame)
        start_sec = float(records[start].get("time_sec", start / fps))
        end_sec = float(records[end].get("time_sec", end / fps))
        rallies.append(RallyEvent(len(rallies) + 1, start_frame, end_frame, round(start_sec, 3), round(end_sec, 3), round(max(0.0, end_sec - start_sec), 3), len(selected_hits), selected_hits, len(selected_candidates), selected_candidates))

    boundary_events = [
        {"rally_id": rally.id, "type": event_type, "frame": frame, "time_sec": time_sec}
        for rally in rallies
        for event_type, frame, time_sec in (
            ("start", rally.start_frame, rally.start_sec),
            ("end", rally.end_frame, rally.end_sec),
        )
    ]

    # Compact chart-ready series. These are image-plane speeds (px/s), not
    # physical shuttlecock speeds; perspective still affects the values.
    chart_step = max(1, math.ceil(len(records) / 360))
    speed_series = [
        {
            "frame": int(records[index].get("frame", index + 1)),
            "time_sec": round(float(records[index].get("time_sec", index / fps)), 3),
            "speed_px_s": round(float(speeds[index]), 2),
            "detected": smooth[index] is not None,
        }
        for index in range(0, len(records), chart_step)
    ]
    nonzero_speeds = [speed for speed in speeds if speed > 0]
    return {
        "schema_version": "1.0-experimental",
        "method": "direction-candidates-hand-confirmation",
        "rally_boundary_method": "zero-to-nonzero-speed / nonzero-to-zero-speed",
        "hand_proximity_method": "court-local-racket-length" if mapper is not None else "fixed-pixel-fallback",
        "fps": round(fps, 3),
        "speed_unit": "px/s",
        "speed_note": "基于平滑后的图像坐标，受机位透视影响，不代表真实物理速度。",
        "speed_summary": {
            "max_px_s": round(max(speeds, default=0.0), 2),
            "mean_px_s": round(statistics.mean(nonzero_speeds), 2) if nonzero_speeds else 0.0,
            "detected_ratio": round(sum(1 for point in smooth if point is not None) / len(records), 3),
        },
        "speed_series": speed_series,
        "rally_count": len(rallies),
        "boundary_events": boundary_events,
        "candidate_count": len(candidates),
        "candidates": [asdict(candidate) for candidate in candidates],
        "stroke_count": sum(rally.stroke_count for rally in rallies),
        "config": asdict(config),
        "rallies": [asdict(rally) for rally in rallies],
    }


def analyze_jsonl(path: str | Path, config: RallyConfig | None = None, court_corners: Iterable[Iterable[float]] | None = None) -> dict:
    return analyze_records(_load_records(Path(path)), config, court_corners)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimental rally detection from detections.jsonl")
    parser.add_argument("detections", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--court-metadata", type=Path, help="metadata.json containing court.corners for perspective-aware hand proximity")
    args = parser.parse_args()
    corners = None
    if args.court_metadata:
        corners = json.loads(args.court_metadata.read_text(encoding="utf-8")).get("court", {}).get("corners")
    result = analyze_jsonl(args.detections, court_corners=corners)
    payload = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
