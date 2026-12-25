import unittest

from badminton_analysis.analysis.rally import RallyConfig, _court_mapper, _nearest_hand, analyze_records


def record(frame, point, fps=30):
    return {
        "frame": frame,
        "time_sec": frame / fps,
        "players": {},
        "shuttlecock": {"image": list(point) if point else None},
    }


class RallyAnalysisTests(unittest.TestCase):
    def test_racket_reach_uses_local_court_width(self):
        corners = [(100, 100), (405, 100), (710, 700), (100, 700)]
        mapper = _court_mapper(corners)
        config = RallyConfig()
        far_player = {"court": [3.0, 0.0], "hands": {"right": [200.0, 200.0]}}
        near_player = {"court": [3.0, 13.4], "hands": {"right": [200.0, 200.0]}}
        far_distance, far_threshold, far_calibrated = _nearest_hand({"players": {"upper": far_player}}, (250.0, 200.0), mapper, config)
        near_distance, near_threshold, near_calibrated = _nearest_hand({"players": {"lower": near_player}}, (250.0, 200.0), mapper, config)
        self.assertEqual((far_distance, near_distance), (50.0, 50.0))
        self.assertTrue(far_calibrated and near_calibrated)
        self.assertAlmostEqual(far_threshold, 34.0, delta=0.1)
        self.assertAlmostEqual(near_threshold, 68.0, delta=0.1)
        self.assertGreater(far_distance, far_threshold)
        self.assertLessEqual(near_distance, near_threshold)
        self.assertEqual(_nearest_hand({"players": {"upper": far_player}}, (250.0, 200.0), None, config), (50.0, 120.0, False))

    def test_calibrated_reach_controls_hit_confirmation(self):
        points = [(300, 500 - index * 15) for index in range(20)]
        points += [(300, 200 + index * 15) for index in range(1, 21)]
        corners = [(100, 100), (405, 100), (710, 700), (100, 700)]

        def analyze_at_depth(depth):
            records = [record(index + 1, point) for index, point in enumerate(points)]
            for item in records:
                x, y = item["shuttlecock"]["image"]
                item["players"] = {"upper": {"court": [3.0, depth], "hands": {"right": [x + 50, y]}}}
            return analyze_records(records, RallyConfig(min_rally_sec=0.5), court_corners=corners)

        far = analyze_at_depth(0.0)
        near = analyze_at_depth(13.4)
        self.assertEqual(far["hand_proximity_method"], "court-local-racket-length")
        self.assertEqual(far["stroke_count"], 0)
        self.assertGreaterEqual(near["stroke_count"], 1)

    def test_direction_changes_near_hands_become_strokes_in_one_rally(self):
        points = []
        anchors = [(300, 500), (330, 180), (370, 520), (410, 170), (450, 510)]
        for start, end in zip(anchors, anchors[1:]):
            for step in range(15):
                ratio = step / 15
                points.append((start[0] + (end[0] - start[0]) * ratio, start[1] + (end[1] - start[1]) * ratio))
        records = [record(index + 1, point) for index, point in enumerate(points)]
        for item in records:
            item["players"] = {"upper": {"hands": {"right": item["shuttlecock"]["image"]}}}
        result = analyze_records(records, RallyConfig(min_rally_sec=0.5))
        self.assertEqual(result["rally_count"], 1)
        self.assertGreaterEqual(result["stroke_count"], 3)
        self.assertGreaterEqual(result["candidate_count"], result["stroke_count"])

    def test_long_idle_gap_splits_rallies(self):
        moving = [(200 + index * 4, 200 + index * 5) for index in range(20)]
        moving += [(280 + index * 4, 300 - index * 5) for index in range(20)]
        points = moving + [None] * 30 + moving
        records = [record(index + 1, point) for index, point in enumerate(points)]
        for item in records:
            point = item["shuttlecock"]["image"]
            item["players"] = {"upper": {"hands": {"right": point}}} if point else {}
        result = analyze_records(records, RallyConfig(min_rally_sec=0.5, bridge_gap_sec=0.3))
        self.assertEqual(result["rally_count"], 2)

    def test_rally_boundaries_follow_nonzero_and_zero_speed(self):
        points = [(300, 500)] * 12
        points += [(300, 500 - index * 15) for index in range(1, 21)]
        points += [(300, 200 + index * 15) for index in range(1, 21)]
        points += [(300, 500)] * 18
        records = [record(index + 1, point) for index, point in enumerate(points)]
        for item in records:
            item["players"] = {"upper": {"hands": {"right": item["shuttlecock"]["image"]}}}
        result = analyze_records(records, RallyConfig(min_rally_sec=0.5, bridge_gap_sec=0.1))
        self.assertEqual(result["rally_boundary_method"], "zero-to-nonzero-speed / nonzero-to-zero-speed")
        self.assertEqual(result["rally_count"], 1)
        rally = result["rallies"][0]
        speeds = [item["speed_px_s"] for item in result["speed_series"]]
        self.assertEqual(speeds[rally["start_frame"] - 2], 0)
        self.assertGreater(speeds[rally["start_frame"] - 1], 0)
        self.assertGreater(speeds[rally["end_frame"] - 2], 0)
        self.assertEqual(speeds[rally["end_frame"] - 1], 0)

    def test_empty_input(self):
        self.assertEqual(analyze_records([])["rally_count"], 0)

    def test_speed_increase_without_turn_does_not_create_candidate(self):
        points = [(200 + index * 3, 320) for index in range(25)]
        points += [(275 + index * 20, 320) for index in range(1, 26)]
        records = [record(index + 1, point) for index, point in enumerate(points)]
        for item in records:
            item["players"] = {"upper": {"hands": {"right": [275, 320]}}}
        result = analyze_records(records, RallyConfig(min_rally_sec=0.5))
        self.assertEqual(result["candidate_count"], 0)
        self.assertEqual(result["stroke_count"], 0)

    def test_speed_jump_far_from_player_is_not_a_hit(self):
        points = [(200 + index * 3, 320) for index in range(25)]
        points += [(275 + index * 20, 320) for index in range(1, 26)]
        records = [record(index + 1, point) for index, point in enumerate(points)]
        for item in records:
            item["players"] = {"upper": {"hands": {"right": [900, 600]}}}
        result = analyze_records(records, RallyConfig(min_rally_sec=0.5))
        self.assertEqual(result["stroke_count"], 0)

    def test_direction_change_far_from_player_is_not_a_hit(self):
        points = [(300, 500 - index * 15) for index in range(20)]
        points += [(300, 200 + index * 15) for index in range(1, 21)]
        records = [record(index + 1, point) for index, point in enumerate(points)]
        for item in records:
            item["players"] = {"upper": {"hands": {"right": [900, 600]}}}
        result = analyze_records(records, RallyConfig(min_rally_sec=0.5))
        self.assertGreaterEqual(result["candidate_count"], 1)
        self.assertEqual(result["stroke_count"], 0)
        self.assertEqual(result["rally_count"], 1)
        self.assertEqual(result["rallies"][0]["stroke_count"], 0)

    def test_direction_change_without_hand_is_only_candidate(self):
        points = [(300, 500 - index * 15) for index in range(20)]
        points += [(300, 200 + index * 15) for index in range(1, 21)]
        result = analyze_records([record(index + 1, point) for index, point in enumerate(points)], RallyConfig(min_rally_sec=0.5))
        self.assertGreaterEqual(result["candidate_count"], 1)
        self.assertEqual(result["stroke_count"], 0)
        self.assertEqual(result["rally_count"], 1)
        self.assertEqual(result["rallies"][0]["stroke_count"], 0)

    def test_lateral_direction_change_can_be_confirmed(self):
        points = [(200 + index * 12, 300) for index in range(20)]
        points += [(440, 300 + index * 12) for index in range(1, 21)]
        records = [record(index + 1, point) for index, point in enumerate(points)]
        for item in records:
            item["players"] = {"upper": {"hands": {"right": [440, 300]}}}
        result = analyze_records(records, RallyConfig(min_rally_sec=0.5))
        self.assertGreaterEqual(result["candidate_count"], 1)
        self.assertEqual(result["rally_count"], 1)
        self.assertGreaterEqual(result["stroke_count"], 1)

    def test_single_pixel_jump_does_not_trigger_speed_contact(self):
        points = [(200 + index * 5, 320) for index in range(60)]
        points[30] = (800, 100)
        records = [record(index + 1, point) for index, point in enumerate(points)]
        for item in records:
            item["players"] = {"upper": {"hands": {"right": [350, 320]}}}
        result = analyze_records(records, RallyConfig(min_rally_sec=0.5))
        self.assertEqual(result["stroke_count"], 0)


if __name__ == "__main__":
    unittest.main()
