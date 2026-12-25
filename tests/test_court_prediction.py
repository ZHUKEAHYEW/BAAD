"""Court method routing and calibration consistency across browser requests."""

import importlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import cv2
import numpy as np

from webui.pipeline import prepare_court, prepare_video_court


web = importlib.import_module("webui.app")


class CourtPredictionTests(unittest.TestCase):
    def test_model_video_predicts_once_without_clustering(self):
        with tempfile.TemporaryDirectory() as directory:
            cap = MagicMock()
            cap.isOpened.return_value = True
            cap.get.return_value = 100
            cap.read.return_value = (True, np.zeros((72, 128, 3), dtype=np.uint8))
            corners = [(30, 15), (90, 15), (110, 65), (10, 65)]
            predictor = MagicMock(return_value=(corners, {"score": .83}))
            with patch("webui.pipeline.cv2.VideoCapture", return_value=cap), \
                 patch("webui.pipeline._court_predictor", return_value=predictor), \
                 patch("webui.pipeline._cluster_court_predictions") as cluster:
                _, court = prepare_video_court("video.mp4", Path(directory) / "frame.png", court_method="courtkeynet")
            predictor.assert_called_once()
            cap.read.assert_called_once()
            cap.release.assert_called_once()
            cluster.assert_not_called()
            self.assertEqual(court["corners"], corners)
            self.assertEqual(court["prediction_frame"], 3)
            self.assertEqual(court["prediction_confidence"], .83)
            self.assertEqual(court["candidates"], [])
            self.assertNotIn("winning_votes", court)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "videos").mkdir()
        (self.root / "videos/demo.mp4").write_bytes(b"test video")
        self.corners = [(30, 15), (90, 15), (110, 65), (10, 65)]
        self.court = {
            "corners": self.corners, "width": 128, "height": 72,
            "auto_detected": True, "calibration_confirmed": True,
            "sample_count": 32, "valid_predictions": 25, "winning_votes": 20,
            "cluster_count": 2,
            "candidates": [{"corners": self.corners, "votes": 20, "confidence": .7}],
        }
        for name, value in [("PROJECT_ROOT", self.root), ("UPLOAD_ROOT", self.root / "uploads"),
                            ("OUTPUT_ROOT", self.root / "outputs")]:
            mocked = patch.object(web, name, value)
            mocked.start()
            self.addCleanup(mocked.stop)
        self.client = web.create_app({"TESTING": True}).test_client()
        self.ids = []
        self.addCleanup(lambda: [web._uploads.pop(key, None) for key in self.ids])

    def prediction(self, video, destination, **kwargs):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(destination), np.full((72, 128, 3), 80, np.uint8))
        return destination, {**self.court, "court_method": kwargs.get("court_method", "rules")}

    def register(self):
        template = self.root / "original.png"
        cv2.imwrite(str(template), np.full((72, 128, 3), 80, np.uint8))
        record = web._register_upload(self.root / "videos/demo.mp4", template, self.court)
        self.ids.append(record["id"])
        return record

    def test_analysis_starts_with_recommended_options_without_configuration(self):
        record = self.register()
        with patch.object(web._executor, "submit") as submit:
            response = self.client.post("/api/jobs", json={"upload_id": record["id"]})
        self.assertEqual(response.status_code, 202)
        self.addCleanup(lambda: web._jobs.pop(response.json["id"], None))
        options = submit.call_args.args[-1]
        self.assertEqual(options["pose_family"], "yolo-pose")
        self.assertEqual(options["yolo_pose_model"], "weights/yolo11n-pose.pt")
        self.assertTrue(options["show_shuttlecock_trajectory"])
        self.assertTrue(options["visualize_positions"])
        self.assertFalse(options["audio"])
        self.assertFalse(options["show_pose_roi"])
        page = self.client.get("/configure?upload_id=" + record["id"]).get_data(as_text=True)
        self.assertNotIn("<select", page)
        self.assertNotIn('type="checkbox"', page)
        self.assertIn("自动使用推荐模型", page)

    def test_demo_and_multipart_upload_route_both_methods(self):
        with patch.object(web, "prepare_video_court", side_effect=self.prediction) as detector:
            for method in ("rules", "courtkeynet"):
                response = self.client.post("/api/demo", json={"court_method": method})
                self.assertEqual(response.status_code, 200)
                self.ids.append(response.json["id"])
                self.assertEqual(response.json["court_method"], method)
                self.assertEqual(detector.call_args.kwargs["court_method"], method)
                response = self.client.post("/api/uploads", data={
                    "video": (io.BytesIO(b"video"), "match.mp4"), "court_method": method,
                })
                self.assertEqual(response.status_code, 201)
                self.ids.append(response.json["id"])
                self.assertEqual(response.json["court_method"], method)

    def test_legacy_demo_defaults_to_rules(self):
        with patch.object(web, "prepare_video_court", side_effect=self.prediction):
            response = self.client.post("/api/demo")
        self.assertEqual(response.status_code, 200)
        self.ids.append(response.json["id"])
        self.assertEqual(response.json["court_method"], "rules")

    def test_switch_and_retry_retain_selected_method(self):
        record = self.register()
        with patch.object(web, "prepare_video_court", side_effect=self.prediction) as detector:
            response = self.client.post(f"/api/uploads/{record['id']}/court/retry",
                                        json={"court_method": "courtkeynet"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json["court_method"], "courtkeynet")
            self.assertEqual(detector.call_args.kwargs["sample_offset"], 0)
            self.client.post(f"/api/uploads/{record['id']}/court/retry")
            self.assertEqual(detector.call_args.kwargs["court_method"], "courtkeynet")

    def test_failed_switch_preserves_corners_and_image(self):
        record = self.register()
        before = web._public_upload(record)
        image_before = record["template_path"].read_bytes()
        with patch.object(web, "prepare_video_court", side_effect=RuntimeError("权重加载失败")):
            response = self.client.post(f"/api/uploads/{record['id']}/court/retry",
                                        json={"court_method": "courtkeynet"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(web._public_upload(record), before)
        self.assertEqual(record["template_path"].read_bytes(), image_before)

    def test_invalid_method_rejected_before_prediction(self):
        record = self.register()
        with patch.object(web, "prepare_video_court") as detector:
            for endpoint in ("/api/demo", f"/api/uploads/{record['id']}/court/retry"):
                response = self.client.post(endpoint, json={"court_method": "unknown"})
                self.assertEqual(response.status_code, 400)
            detector.assert_not_called()

    def test_model_load_error_does_not_fall_back_to_rules(self):
        with patch("badminton_analysis.court.model.get_model_detector",
                   side_effect=RuntimeError("missing checkpoint")), \
                patch("webui.pipeline._detect_court_preserving_aspect") as rules:
            with self.assertRaisesRegex(RuntimeError, "missing checkpoint"):
                prepare_video_court(self.root / "videos/demo.mp4", self.root / "out.png",
                                    court_method="courtkeynet")
            rules.assert_not_called()

    def test_template_model_keeps_original_image_coordinates(self):
        image = self.root / "wide.png"
        cv2.imwrite(str(image), np.zeros((720, 1280, 3), np.uint8))
        expected = [(400, 200), (900, 200), (1100, 650), (200, 650)]
        with patch("badminton_analysis.court.model.get_model_detector",
                   return_value=lambda frame: (expected, {"score": .8})):
            result = prepare_court(image, court_method="courtkeynet")
        self.assertEqual(result["corners"], expected)
        self.assertEqual((result["width"], result["height"]), (1280, 720))
        self.assertEqual(result["court_method"], "courtkeynet")

    def test_report_and_court_pages_keep_2d_controls_without_3d(self):
        court_page = self.client.get("/court?upload_id=example").get_data(as_text=True)
        report = self.client.get("/results?job_id=example").get_data(as_text=True)
        self.assertIn('id="courtMethod"', court_page)
        self.assertIn('value="courtkeynet"', court_page)
        self.assertNotIn("cameraCalibrate", court_page)
        self.assertNotIn("court3d", report)
        self.assertIn('id="retain2dTrail"', report)
        self.assertIn('id="hitNavPanel"', report)
        self.assertEqual(self.client.post("/api/uploads/example/camera", json={}).status_code, 404)

    def test_saved_2d_report_still_recovers_without_3d_artifacts(self):
        job_id = "0123456789ab"
        output = self.root / "outputs" / job_id
        output.mkdir(parents=True)
        (output / "metadata.json").write_text('{"video":{"width":128,"height":72}}')
        (output / "detections.jsonl").write_text("")
        (output / "web_demo.mp4").write_bytes(b"saved video")
        self.addCleanup(lambda: web._jobs.pop(job_id, None))
        response = self.client.get(f"/api/jobs/{job_id}")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "complete")
        self.assertEqual(response.json["result"]["summary"]["video"]["width"], 128)
        self.assertNotIn("camera_calibration_url", response.json["result"])
        self.assertNotIn("match_3d_url", response.json["result"])
        self.assertEqual(self.client.get(f"/api/jobs/{job_id}/artifacts/match_3d").status_code, 404)


if __name__ == "__main__":
    unittest.main()
