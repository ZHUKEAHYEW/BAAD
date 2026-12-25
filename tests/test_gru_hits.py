import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from badminton_analysis.analysis.gru_hits import extract_features, predict_gru_hits
from badminton_analysis.analysis.hits import normalize_hit_method, reanalyze_report


class GruTests(unittest.TestCase):
    def test_feature_order_scaling_and_missing_points(self):
        record = {"shuttlecock": {"image": [50, 25]}, "players": {
            "lower": {"pose_keypoints": [[80, 40]] * 17},
            "upper": {"pose_keypoints": [[20, 10]] * 17}}}
        features = extract_features([record, {}], 100, 50)
        self.assertEqual(features.shape, (2, 70))
        np.testing.assert_allclose(features[0, :4], [.5, .5, .8, .8])
        np.testing.assert_allclose(features[0, 36:38], [.2, .2])
        self.assertFalse(features[1].any())

    def test_temporal_range_original_frame_numbers_and_suppression(self):
        records = [{"frame": i + 101, "time_sec": (i + 101) / 30} for i in range(40)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.npz"
            path.touch()
            with patch("badminton_analysis.analysis.gru_hits._load_weights", return_value={}), patch(
                "badminton_analysis.analysis.gru_hits.probabilities",
                side_effect=lambda windows, _: np.tile([.01, .98, .01], (len(windows), 1))):
                events = predict_gru_hits(records, 1280, 720, weights=path)
        self.assertEqual([e["window_end_frame"] for e in events], [114, 130])
        self.assertEqual(events[0]["frame"], 111)
        self.assertEqual(events[0]["possible_hit_frames"], [109, 114])
        self.assertEqual(events[0]["player"], "near")
        self.assertEqual(events[0]["source"], "badminton-hit-gru")

    def test_failed_switch_does_not_overwrite_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            metadata = json.dumps({"video": {"width": 100, "height": 50}})
            (path / "metadata.json").write_text(metadata)
            (path / "rallies.json").write_text("original")
            with patch("badminton_analysis.analysis.hits.analyze_hits", side_effect=RuntimeError("missing model")):
                with self.assertRaises(RuntimeError):
                    reanalyze_report(path, "gru")
            self.assertEqual((path / "metadata.json").read_text(), metadata)
            self.assertEqual((path / "rallies.json").read_text(), "original")

    def test_unknown_method_is_rejected(self):
        for method in (None, "rules", "bouncenet"):
            with self.assertRaises(ValueError):
                normalize_hit_method(method)
