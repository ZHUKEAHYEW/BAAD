import unittest
import numpy as np
from badminton_analysis.tracking.movement import StraightenedMovement
from badminton_analysis.tracking.player import PlayerTracker


class MovementTests(unittest.TestCase):
    def follow(self, points, **kwargs):
        movement = StraightenedMovement(**kwargs)
        for frame, point in enumerate(points, 1):
            movement.update(frame, point)
        return movement

    def test_straight_noise_uses_endpoint_distance(self):
        points = [[x, .04 * (-1) ** i] for i, x in enumerate(np.linspace(0, 4, 100))]
        movement = self.follow(points, smooth_window=1)
        self.assertLessEqual(movement.distance, 4.01)
        self.assertGreater(movement.distance, 3.85)
        self.assertEqual(len(movement.path()), 2)

    def test_turn_and_reversal_keep_travelled_legs(self):
        points = [[x, 0] for x in np.linspace(0, 3, 61)] + [[3, y] for y in np.linspace(.05, 3, 60)]
        movement = self.follow(points, smooth_window=1)
        self.assertAlmostEqual(movement.distance, 6, delta=.25)
        self.assertGreaterEqual(len(movement.path()), 3)
        points = [[x, 0] for x in np.linspace(0, 3, 61)] + [[x, 0] for x in np.linspace(2.95, 0, 60)]
        movement = self.follow(points, smooth_window=1)
        self.assertAlmostEqual(movement.distance, 6, delta=.25)

    def test_stationary_jitter_and_single_jump_do_not_add_distance(self):
        points = [[2 + .03 * (-1)**i, 3 + .03 * (-1)**i] for i in range(100)]
        points[40] = [4, 6]
        self.assertLess(self.follow(points).distance, .12)

    def test_gap_is_not_connected(self):
        movement = self.follow([[0, 0], [.2, 0], [.4, 0]], smooth_window=1)
        before = movement.distance
        movement.update(100, [5, 8])
        self.assertEqual(movement.distance, before)
        self.assertIn(None, movement.path())

    def test_stats_reads_are_idempotent_and_rally_reset_preserves_match(self):
        tracker = PlayerTracker([(0, 0), (610, 0), (610, 1340), (0, 1340)], threshold=680)
        for frame in range(1, 61):
            tracker.update(frame, [(100 + frame * 2, 300)], None, {}, {}, frame)
        before = tracker.get_player_movement_stats()
        for _ in range(20):
            self.assertEqual(tracker.get_player_movement_stats(), before)
        distance = before['upper']['match_distance']
        self.assertGreater(distance, .5)
        tracker.start_new_rally()
        after = tracker.get_player_movement_stats()
        self.assertEqual(after['upper']['match_distance'], distance)
        self.assertEqual(after['upper']['rally_distance'], 0)
