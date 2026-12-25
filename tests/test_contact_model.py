"""Check temporal alignment, gap masking, NMS and model/rule separation."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from badminton_analysis.analysis.contact import apply_contacts, extract_features, predict_contacts, analyze_with_contact_model


class PeakModel:
    def __call__(self, batch):
        # Constant high model probability; NMS must preserve frame spacing.
        return torch.tensor([[0., 3.]]).repeat(len(batch), 1)


class ContactTests(unittest.TestCase):
    def records(self, count=45):
        return [{"frame": i + 101, "time_sec": (i + 101) / 60,
                 "shuttlecock": {"image": [100 + i, 200 + i]}} for i in range(count)]

    def run_predict(self, records):
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "model.pth"
            weights.touch()
            with patch("badminton_analysis.analysis.contact._load_model", return_value=PeakModel()):
                return predict_contacts(records, weights)

    def test_features_forward_fill_and_original_pixel_units(self):
        points = np.array([[10, 20], [0, 0], [20, 30]], dtype=np.float32)
        features = extract_features(points, np.array([True, False, True]))
        self.assertEqual(features.shape, (3, 9))
        np.testing.assert_allclose(features[:, :2], [[12, 22], [14, 24], [16, 26]])
        np.testing.assert_allclose(features[1, 2:5], [2, 2, 8 ** .5])

    def test_original_frame_time_alignment_and_nms(self):
        events = self.run_predict(self.records())
        self.assertEqual([event["frame"] for event in events], [111, 121, 131])
        for event in events:
            self.assertAlmostEqual(event["time_sec"], event["frame"] / 60)
            self.assertEqual(event["source"], "mds06-contact-cnn")

    def test_missing_context_and_discontinuous_frames_do_not_predict(self):
        self.assertEqual(self.run_predict(self.records(20)), [])
        missing = self.records()
        for record in missing:
            record["shuttlecock"] = {}
        self.assertEqual(self.run_predict(missing), [])
        gaps = self.records(21)
        gaps[10]["frame"] += 1
        with self.assertRaises(ValueError):
            self.run_predict(gaps)
        gaps = self.records(21)
        for record in gaps[10:]:
            record["frame"] += 10
        self.assertEqual(self.run_predict(gaps), [])

    def test_model_results_exclude_all_rule_candidates(self):
        result = {"rallies": [{"start_frame": 10, "end_frame": 100}],
                  "candidates": [{"frame": 20, "confirmed": True}, {"frame": 80, "confirmed": True}]}
        events = [{"frame": 21, "confirmed": True}, {"frame": 150, "confirmed": True}]
        result = apply_contacts(result, events)
        self.assertEqual(result["stroke_count"], 1)
        self.assertEqual(result["rallies"][0]["stroke_count"], 1)
        self.assertEqual([(e["frame"], e["confirmed"]) for e in result["candidates"]], [(21, True)])

    def test_missing_model_exposes_fallback_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "detections.jsonl"
            path.write_text("")
            with patch("badminton_analysis.analysis.contact.predict_contacts", side_effect=FileNotFoundError("test missing weights")):
                result = analyze_with_contact_model(path)
        self.assertEqual(result["hit_detection"]["status"], "fallback")
        self.assertIn("missing weights", result["hit_detection"]["message"])


if __name__ == "__main__":
    unittest.main()
