from collections import deque

import numpy as np

from ..court.mapper import CourtMapper
from .movement import StraightenedMovement


class PlayerTracker:
    """
    Player tracking system.

    Tracks player positions, court coordinates, movement statistics, and writes
    one structured detection record per processed court frame.
    """

    def __init__(self, corners, threshold=680, history_size=50, detection_writer=None, fps=30):
        self.threshold = threshold
        self.fps = fps
        self.detection_writer = detection_writer
        self.max_frame_distance = 8.0 / self.fps

        self.players = {
            "upper": None,
            "lower": None,
        }
        self.history = {
            "upper": deque(maxlen=history_size),
            "lower": deque(maxlen=history_size),
        }
        self.court_history = {
            "upper": deque(maxlen=history_size),
            "lower": deque(maxlen=history_size),
        }

        self.match_stats = {
            "upper": {"total_distance": 0, "max_speed": 0, "total_frames": 0},
            "lower": {"total_distance": 0, "max_speed": 0, "total_frames": 0},
        }
        self.rally_stats = {
            "upper": {"total_distance": 0, "max_speed": 0, "total_frames": 0},
            "lower": {"total_distance": 0, "max_speed": 0, "total_frames": 0},
        }
        self.current_speed = {
            "upper": 0,
            "lower": 0,
        }

        self.court_mapper = CourtMapper(corners)
        self.movement = {region: StraightenedMovement(fps, history_size=history_size) for region in self.players}
        self.rally_distance_base = {region: 0. for region in self.players}
        self.distance_history = {region: deque() for region in self.players}
        self.frame_index = 0

    def _empty_player_record(self):
        return {
            "image": None,
            "court": None,
            "speed": None,
            "pose_keypoints": None,
            "hands": {
                "left": None,
                "right": None,
            },
        }

    def _initialize_player_record(self):
        return {
            "upper": self._empty_player_record(),
            "lower": self._empty_player_record(),
        }

    def _point_or_none(self, point, zero_is_none=False):
        if point is None:
            return None
        try:
            x, y = point[0], point[1]
        except (TypeError, IndexError):
            return None
        if x is None or y is None:
            return None
        if zero_is_none and float(x) == 0.0 and float(y) == 0.0:
            return None
        return [float(x), float(y)]

    def write_detection_record(self, frame_index, players_record, ball_image_position, detect_frame_count):
        if self.detection_writer is None:
            return

        record = {
            "schema_version": "1.0",
            "frame": int(frame_index),
            "time_sec": round(frame_index / self.fps, 6) if self.fps else None,
            "detect_frame": int(detect_frame_count),
            "players": players_record,
            "shuttlecock": {
                "image": self._point_or_none(ball_image_position, zero_is_none=True),
            },
        }
        self.detection_writer.write(record)

    def update(self, frame_index, centroids, ball_image_position, left_hand_positions, right_hand_positions, detect_frame_count, pose_data=None):
        self.frame_index = frame_index
        players_record = self._initialize_player_record()

        for region in ["upper", "lower"]:
            if self.players[region] is not None:
                self.match_stats[region]["total_frames"] += 1
                self.rally_stats[region]["total_frames"] += 1

        upper_court_centroids = []
        lower_court_centroids = []
        for centroid in centroids:
            if centroid[1] < self.threshold:
                upper_court_centroids.append(centroid)
            else:
                lower_court_centroids.append(centroid)

        if len(upper_court_centroids) > 1:
            upper_court_centroids.sort(key=lambda p: -p[1])
            upper_court_centroids = [upper_court_centroids[0]]

        filtered_centroids = upper_court_centroids + lower_court_centroids

        for centroid in filtered_centroids:
            try:
                region = "upper" if centroid[1] < self.threshold else "lower"
                left_hand = left_hand_positions.get(centroid[1])
                right_hand = right_hand_positions.get(centroid[1])
                self._update_player_position(region, centroid, left_hand, right_hand, players_record)
            except Exception as exc:
                print(f"Error processing player position: {exc}")
                import traceback
                traceback.print_exc()

        self._attach_pose_keypoints(players_record, pose_data)

        self.write_detection_record(frame_index, players_record, ball_image_position, detect_frame_count)
        return self.players

    def _attach_pose_keypoints(self, players_record, pose_data):
        """Associate full-image COCO keypoints with the tracked court player."""
        if not pose_data:
            return
        keypoints = pose_data.get("keypoints")
        if keypoints is None:
            return
        offset_x = float(pose_data.get("offset_x", 0))
        offset_y = float(pose_data.get("offset_y", 0))
        people = np.asarray(keypoints)
        if people.ndim == 2:
            people = people[None, ...]
        for person in people:
            if person.ndim != 2 or person.shape[0] < 17 or person.shape[1] < 2:
                continue
            full = person[:, :2].astype(float).copy()
            valid = (full[:, 0] > 1) & (full[:, 1] > 1)
            full[valid, 0] += offset_x
            full[valid, 1] += offset_y
            feet = full[[15, 16]]
            feet = feet[(feet[:, 0] > 1) & (feet[:, 1] > 1)]
            if not len(feet):
                continue
            foot = feet.mean(axis=0)
            candidates = []
            for region, player in players_record.items():
                image = player.get("image")
                if image is not None:
                    candidates.append((float(np.linalg.norm(foot - np.asarray(image))), region))
            if not candidates:
                continue
            distance, region = min(candidates)
            if distance <= 120:
                players_record[region]["pose_keypoints"] = full.tolist()

    def _update_player_position(self, region, centroid, left_hand_pos, right_hand_pos, players_record):
        self.players[region] = centroid
        self.history[region].append(centroid)

        court_position = self.court_mapper.image_to_court(centroid)
        self.court_history[region].append(court_position)
        movement = self.movement[region]
        movement.update(self.frame_index, court_position)
        distance = movement.distance
        history = self.distance_history[region]
        history.append((self.frame_index, distance))
        while len(history) > 1 and history[1][0] <= self.frame_index - self.fps / 2:
            history.popleft()
        elapsed = (self.frame_index - history[0][0]) / self.fps
        speed = min(8., max(0., (distance - history[0][1]) / elapsed)) if elapsed > 0 else 0.
        self.current_speed[region] = speed
        self.match_stats[region]["total_distance"] = distance
        self.rally_stats[region]["total_distance"] = max(0., distance - self.rally_distance_base[region])
        for stats in (self.match_stats, self.rally_stats):
            stats[region]["max_speed"] = max(stats[region]["max_speed"], speed)

        player_record = players_record[region]
        player_record["image"] = self._point_or_none(centroid)
        player_record["court"] = self._point_or_none(court_position)
        player_record["speed"] = float(self.current_speed[region])
        player_record["court_straightened"] = self.movement[region].path()
        player_record["movement_distance_m"] = self.movement[region].distance
        if left_hand_pos:
            player_record["hands"]["left"] = self._point_or_none(left_hand_pos)
        if right_hand_pos:
            player_record["hands"]["right"] = self._point_or_none(right_hand_pos)

    def start_new_rally(self):
        for region in ["upper", "lower"]:
            self.movement[region].break_segment()
            self.rally_distance_base[region] = self.movement[region].distance
            self.distance_history[region].clear()
            self.current_speed[region] = 0
            self.rally_stats[region]["total_distance"] = 0
            self.rally_stats[region]["max_speed"] = 0
            self.rally_stats[region]["total_frames"] = 0

    @property
    def straightened_court_history(self):
        return {region: movement.path() for region, movement in self.movement.items()}

    def get_player_movement_stats(self):
        """Read-only snapshot: no distance is accumulated by rendering statistics."""
        stats = {}
        for region in self.players:
            rally = self.rally_stats[region]
            match = self.match_stats[region]
            stats[region] = {
                "current_speed": round(self.current_speed[region], 2),
                "rally_avg_speed": round(rally["total_distance"] * self.fps / rally["total_frames"], 2) if rally["total_frames"] else 0,
                "rally_max_speed": round(rally["max_speed"], 2),
                "rally_distance": round(rally["total_distance"], 2),
                "match_avg_speed": round(match["total_distance"] * self.fps / match["total_frames"], 2) if match["total_frames"] else 0,
                "match_max_speed": round(match["max_speed"], 2),
                "match_distance": round(match["total_distance"], 2),
                "position_count": len(self.court_history[region]),
            }
        return stats

    def get_player_trajectories(self):
        return {region: list(history) for region, history in self.history.items()}

    def close(self):
        if self.detection_writer is not None:
            self.detection_writer.close()
