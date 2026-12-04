"""Check Save uses the displayed detections and camera cleanup always runs."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Results

import webcam


class WebcamTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((50, 60, 3), dtype=np.uint8)
        boxes = torch.tensor([[5, 5, 40, 40, 0.9, 0]])
        self.result = Results(self.frame, path="original.png", names={0: "person"}, boxes=boxes)

    def test_save_exact_result_and_empty_detections(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(webcam, "CAPTURE_DIR", Path(directory)):
            for result in (self.result, Results(self.frame, path="empty.png", names={}, boxes=torch.empty((0, 6)))):
                annotated = result.plot()
                folder = webcam.save_capture(self.frame, result, annotated)
                self.assertTrue(np.array_equal(cv2.imread(str(folder / "original.png")), self.frame))
                self.assertIsNotNone(cv2.imread(str(folder / "annotated.jpg")))
                self.assertIsNotNone(cv2.imread(str(folder / "chart.png")))
                saved = json.loads((folder / "predictions.json").read_text())["predictions"]
                self.assertEqual(len(saved), len(result.boxes))
                if saved:
                    self.assertEqual(saved[0]["box"], [5, 5, 40, 40])
                    self.assertAlmostEqual(saved[0]["confidence"], 0.9)

    def test_main_runs_one_inference_per_frame_and_releases_camera(self):
        camera = Mock()
        camera.read.return_value = (True, self.frame)
        detector = Mock()
        detector.predict.return_value = [self.result]
        with patch.object(webcam, "YOLO", return_value=detector), \
                patch.object(webcam.cv2, "VideoCapture", return_value=camera), \
                patch.object(webcam.cv2, "imshow"), \
                patch.object(webcam.cv2, "waitKey", side_effect=[ord("s"), ord("q")]), \
                patch.object(webcam.cv2, "getWindowProperty", return_value=1), \
                patch.object(webcam.cv2, "destroyAllWindows") as close, \
                patch.object(webcam, "save_capture") as save:
            webcam.main()
        self.assertEqual(detector.predict.call_count, 2)
        self.assertIs(save.call_args.args[1], self.result)
        camera.release.assert_called_once()
        close.assert_called_once()

    def test_camera_failures_release_device(self):
        for opened in (False, True):
            camera = Mock()
            camera.isOpened.return_value = opened
            camera.read.return_value = (False, None)
            with patch.object(webcam, "YOLO"), \
                    patch.object(webcam.cv2, "VideoCapture", return_value=camera), \
                    patch.object(webcam.cv2, "destroyAllWindows"):
                with self.assertRaises(RuntimeError):
                    webcam.main()
            camera.release.assert_called_once()

    def test_failed_save_reports_the_file(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(webcam, "CAPTURE_DIR", Path(directory)), \
                patch.object(webcam.cv2, "imwrite", return_value=False):
            with self.assertRaisesRegex(OSError, "original.png"):
                webcam.save_capture(self.frame, self.result, self.frame)


if __name__ == "__main__":
    unittest.main()
