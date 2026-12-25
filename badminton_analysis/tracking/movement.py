"""Direction-segment distance in court metres, with bounded tracking noise."""
from collections import deque
import math
import numpy as np


class StraightenedMovement:
    def __init__(self, fps=30, deadband=.12, turn_distance=.30, turn_angle=45, history_size=50, smooth_window=5):
        self.fps = fps
        self.deadband = deadband
        self.turn_distance = turn_distance
        self.turn_cos = math.cos(math.radians(turn_angle))
        self.samples = deque(maxlen=smooth_window)
        self.vertices = deque(maxlen=history_size)
        self.start = self.end = self.probe = self.extreme = None
        self.last_frame = None
        self.closed_distance = 0.

    @property
    def distance(self):
        return self.closed_distance + (float(np.linalg.norm(self.end - self.start)) if self.start is not None else 0.)

    def break_segment(self):
        self.closed_distance = self.distance
        if self.end is not None:
            self.vertices.append(self.end.copy())
            self.vertices.append(None)
        self.start = self.end = self.probe = self.extreme = None
        self.last_frame = None
        self.samples.clear()

    def update(self, frame, point):
        point = np.asarray(point, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            return
        if self.last_frame is not None:
            if frame <= self.last_frame:
                return
            if frame - self.last_frame > max(1, round(.5 * self.fps)):
                self.break_segment()
        self.samples.append(point)
        position = np.median(np.asarray(self.samples), axis=0)
        if self.end is not None and self.last_frame is not None:
            # Discard implausible localization jumps rather than joining them.
            if np.linalg.norm(position - self.end) > 8 * (frame - self.last_frame) / self.fps + self.deadband:
                return
        self.last_frame = frame
        if self.start is None:
            self.start = self.end = self.probe = self.extreme = position.copy()
            self.vertices.append(position.copy())
            return
        if np.linalg.norm(position - self.end) < self.deadband:
            return
        direction = self.probe - self.start
        if np.linalg.norm(direction) < self.turn_distance:
            self.extreme = position.copy()
        elif np.dot(position - self.extreme, direction) > 0:
            self.extreme = position.copy()
        motion = position - self.probe
        if np.linalg.norm(motion) >= self.turn_distance:
            direction = self.probe - self.start
            length = np.linalg.norm(direction)
            if length >= self.turn_distance and np.dot(direction, motion) / (length * np.linalg.norm(motion)) < self.turn_cos:
                self.closed_distance += float(np.linalg.norm(self.extreme - self.start))
                self.vertices.append(self.extreme.copy())
                self.start = self.extreme.copy()
                self.extreme = position.copy()
            self.probe = position.copy()
        self.end = position.copy()

    def path(self):
        points = [None if point is None else point.tolist() for point in self.vertices]
        if self.end is not None and (not points or points[-1] != self.end.tolist()):
            points.append(self.end.tolist())
        return points
