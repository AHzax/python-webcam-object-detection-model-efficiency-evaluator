"""Check saved-capture reports with known detections and real small images."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from detection_eval.capture_reports import process_capture


class TensorValues:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


@unittest.skipIf(cv2 is None, "Capture report tests require the optional vision dependencies")
class CaptureReportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.capture = self.root / "frame.png"
        self.assertTrue(cv2.imwrite(str(self.capture), np.zeros((100, 200, 3), dtype=np.uint8)))
        self.original_bytes = self.capture.read_bytes()
        self.labels = self.root / "labels"
        self.labels.mkdir()
        result = SimpleNamespace(boxes=SimpleNamespace(
            xyxy=TensorValues([[60, 40, 140, 60], [0, 0, 20, 20], [20, 20, 30, 30]]),
            cls=TensorValues([0, 1, 1]),
            conf=TensorValues([0.8, 0.25, 0.01]),
        ))
        self.detector = Mock(names={0: "person", 1: "book"})
        self.detector.predict.return_value = [result]

    def assert_valid_images(self, report):
        for path in (report.annotated_path, report.chart_path):
            path = Path(path)
            self.assertEqual(path.parent, self.root / "reports" / self.capture.stem)
            image = cv2.imread(str(path))
            self.assertIsNotNone(image, str(path))
            self.assertGreater(image.size, 0)
        self.assertEqual(self.capture.read_bytes(), self.original_bytes)

    def previous_report_files(self):
        report_dir = self.root / "reports" / self.capture.stem
        report_dir.mkdir(parents=True, exist_ok=True)
        previous = {}
        for name in ("annotated.jpg", "chart.png", "predictions.json"):
            previous[name] = f"previous {name}".encode()
            (report_dir / name).write_bytes(previous[name])
        return report_dir, previous

    def assert_previous_report_preserved(self, report_dir, previous):
        self.assertEqual({path.name: path.read_bytes() for path in report_dir.iterdir()}, previous)
        self.assertEqual(self.capture.read_bytes(), self.original_bytes)

    def test_unlabeled_capture_exports_confidence_chart_and_all_candidates(self):
        report = process_capture(self.capture, self.detector)

        self.assertEqual(Path(report.path), self.capture)
        self.assertIsNone(report.evaluation)
        self.assertIn("confidence", report.chart_title.lower())
        self.assertTrue(report.note)
        self.assertEqual(report.confidence_threshold, 0.25)
        self.assertGreaterEqual(report.processing_ms, 0)
        self.assertEqual([record["confidence"] for record in report.predictions], [0.8, 0.25, 0.01])
        self.assertEqual({record["image"] for record in report.predictions}, {"frame.png"})
        call = self.detector.predict.call_args
        self.assertEqual(call.kwargs["conf"], 0.01)
        self.assertEqual(call.kwargs["device"], "cpu")
        self.assert_valid_images(report)

    def test_missing_label_file_uses_unlabeled_analysis(self):
        report = process_capture(self.capture, self.detector, labels_dir=self.labels)

        self.assertIsNone(report.evaluation)
        self.assertIn("confidence", report.chart_title.lower())
        self.assertFalse((self.labels / "frame.txt").exists())
        self.assert_valid_images(report)

    def test_empty_label_file_evaluates_a_zero_object_image(self):
        (self.labels / "frame.txt").write_text("", encoding="utf-8")

        report = process_capture(self.capture, self.detector, labels_dir=self.labels)

        result = report.evaluation
        self.assertIsNotNone(result)
        self.assertEqual((result.tp, result.fp, result.fn), (0, 2, 0))
        self.assertEqual((result.precision, result.recall), (0.0, 0.0))
        self.assert_valid_images(report)

    def test_matching_labels_use_pixel_conversion_and_inclusive_confidence(self):
        (self.labels / "frame.txt").write_text("0 0.5 0.5 0.4 0.2\n", encoding="utf-8")

        report = process_capture(self.capture, self.detector, labels_dir=self.labels)

        result = report.evaluation
        self.assertEqual((result.tp, result.fp, result.fn), (1, 1, 0))
        self.assertEqual(result.precision, 0.5)
        self.assertEqual(result.recall, 1.0)
        self.assertEqual(result.confidence_threshold, 0.25)
        self.assert_valid_images(report)

    def test_malformed_label_preserves_capture_and_previous_report(self):
        report_dir, previous = self.previous_report_files()
        (self.labels / "frame.txt").write_text("0 0.5 0.5 0 0.2\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "frame.txt"):
            process_capture(self.capture, self.detector, labels_dir=self.labels)

        self.assert_previous_report_preserved(report_dir, previous)

    def test_failed_evaluation_export_preserves_capture_and_previous_report(self):
        report_dir, previous = self.previous_report_files()
        (self.labels / "frame.txt").write_text("0 0.5 0.5 0.4 0.2\n", encoding="utf-8")

        with patch("detection_eval.capture_reports.export_report", side_effect=OSError("chart export failed")):
            with self.assertRaisesRegex(OSError, "chart export failed"):
                process_capture(self.capture, self.detector, labels_dir=self.labels)

        self.assert_previous_report_preserved(report_dir, previous)

    def test_reprocessing_without_labels_removes_previous_accuracy_csv(self):
        label = self.labels / "frame.txt"
        label.write_text("0 0.5 0.5 0.4 0.2\n", encoding="utf-8")
        report = process_capture(self.capture, self.detector, labels_dir=self.labels)
        metrics = Path(report.chart_path).parent / "confidence_metrics.csv"
        self.assertTrue(metrics.is_file())
        label.unlink()

        report = process_capture(self.capture, self.detector, labels_dir=self.labels)

        self.assertIsNone(report.evaluation)
        self.assertFalse(metrics.exists())
        self.assert_valid_images(report)

    def test_failed_unlabeled_publication_restores_previous_accuracy_csv(self):
        report_dir, previous = self.previous_report_files()
        previous["confidence_metrics.csv"] = b"previous accuracy metrics"
        (report_dir / "confidence_metrics.csv").write_bytes(previous["confidence_metrics.csv"])

        with patch("detection_eval.capture_reports.publish_files", side_effect=OSError("publish failed")):
            with self.assertRaisesRegex(OSError, "publish failed"):
                process_capture(self.capture, self.detector, labels_dir=self.labels)

        self.assert_previous_report_preserved(report_dir, previous)


if __name__ == "__main__":
    unittest.main()
