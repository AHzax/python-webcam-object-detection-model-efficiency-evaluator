"""Check that S saves the displayed pixels and the camera is always released."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import webcam


class WebcamTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((50, 60, 3), dtype=np.uint8)
        self.annotated = np.full_like(self.frame, 127)
        self.result = Mock()
        self.result.plot.return_value = self.annotated
        self.detector = Mock()
        self.detector.predict.return_value = [self.result]
        self.camera = Mock()
        self.camera.read.return_value = (True, self.frame)

    def test_saves_only_displayed_image_and_runs_once_per_frame(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(webcam, "CAPTURE_DIR", Path(directory)), \
                patch.object(webcam, "YOLO", return_value=self.detector), \
                patch.object(webcam.cv2, "VideoCapture", return_value=self.camera), \
                patch.object(webcam.cv2, "imshow") as show, \
                patch.object(webcam.cv2, "waitKey", side_effect=[ord("s"), ord("q")]), \
                patch.object(webcam.cv2, "getWindowProperty", return_value=1), \
                patch.object(webcam.cv2, "destroyAllWindows") as close:
            webcam.main()
            files = list(Path(directory).iterdir())
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0].suffix, ".png")
            self.assertTrue(np.array_equal(cv2.imread(str(files[0])), self.annotated))
            self.assertIs(show.call_args.args[1], self.annotated)
        self.assertEqual(self.detector.predict.call_count, 2)
        self.camera.release.assert_called_once()
        close.assert_called_once()

    def test_camera_failures_release_device(self):
        for opened in (False, True):
            camera = Mock()
            camera.isOpened.return_value = opened
            camera.read.return_value = (False, None)
            with tempfile.TemporaryDirectory() as directory, \
                    patch.object(webcam, "CAPTURE_DIR", Path(directory)), \
                    patch.object(webcam, "YOLO"), \
                    patch.object(webcam.cv2, "VideoCapture", return_value=camera), \
                    patch.object(webcam.cv2, "destroyAllWindows"):
                with self.assertRaises(RuntimeError):
                    webcam.main()
            camera.release.assert_called_once()

    def test_failed_save_reports_the_file_and_releases_camera(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(webcam, "CAPTURE_DIR", Path(directory)), \
                patch.object(webcam, "YOLO", return_value=self.detector), \
                patch.object(webcam.cv2, "VideoCapture", return_value=self.camera), \
                patch.object(webcam.cv2, "imshow"), \
                patch.object(webcam.cv2, "waitKey", return_value=ord("s")), \
                patch.object(webcam.cv2, "imwrite", return_value=False), \
                patch.object(webcam.cv2, "destroyAllWindows"):
            with self.assertRaisesRegex(OSError, r"\.png"):
                webcam.main()
        self.camera.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
