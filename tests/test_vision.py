"""Label conversion and exported benchmarks using small fake detections."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from detection_eval import vision


class TensorValues:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


def fake_result(boxes=None, classes=None, confidences=None):
    return SimpleNamespace(boxes=SimpleNamespace(
        xyxy=TensorValues(boxes or []),
        cls=TensorValues(classes or []),
        conf=TensorValues(confidences or []),
    ))


class LabelTests(unittest.TestCase):
    def test_normalized_conversion_uses_original_image_dimensions(self):
        self.assertEqual(
            vision.normalized_box_to_xyxy([0.5, 0.5, 0.4, 0.2], 200, 100),
            [60, 40, 140, 60],
        )

    def test_normalized_conversion_rejects_nonnumeric_and_boolean_values(self):
        bad_values = (None, "abcd", [True, 0.5, 0.4, 0.2], ["0.5", 0.5, 0.4, 0.2])
        for values in bad_values:
            with self.subTest(values=values), self.assertRaises(ValueError):
                vision.normalized_box_to_xyxy(values, 200, 100)
        for width in (False, "200", 0, float("inf")):
            with self.subTest(width=width), self.assertRaises(ValueError):
                vision.normalized_box_to_xyxy([0.5, 0.5, 0.4, 0.2], width, 100)

    def test_empty_and_missing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.txt"
            path.write_text("\n", encoding="utf-8")
            self.assertEqual(vision.load_yolo_labels(path, "empty.jpg", 200, 100, {0: "person"}), [])
            missing = Path(directory) / "missing.txt"
            with self.assertRaisesRegex(FileNotFoundError, "missing.txt"):
                vision.load_yolo_labels(missing, "missing.jpg", 200, 100, {0: "person"})

    def test_malformed_labels_identify_file_and_line(self):
        bad_rows = [
            "0 0.5 0.5 0.4", "nope 0.5 0.5 0.4 0.2", "1 0.5 0.5 0.4 0.2",
            "0 nan 0.5 0.4 0.2", "0 0.5 0.5 0 0.2", "0 1.5 0.5 0.4 0.2",
            "0 0.5 inf 0.4 0.2", "0 0.5 0.5 -0.4 0.2",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.txt"
            for row in bad_rows:
                with self.subTest(row=row):
                    path.write_text("\n" + row, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, r"bad.txt:2"):
                        vision.load_yolo_labels(path, "bad.jpg", 200, 100, {0: "person"})

    def test_names_support_list_and_mapping(self):
        self.assertEqual(vision._normalize_names(["person", "bag"], "test"), {0: "person", 1: "bag"})
        self.assertEqual(vision._normalize_names({"0": "person"}, "test"), {0: "person"})
        for names in ({True: "person"}, {0: ""}, {0: "person", 1: "person"}, [], {"a": "person"}):
            with self.subTest(names=names), self.assertRaises(ValueError):
                vision._normalize_names(names, "test")


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.images = self.root / "images"
        self.labels = self.root / "labels"
        self.output = self.root / "results"
        for parent in (self.images, self.labels):
            (parent / "nested").mkdir(parents=True)
        for image_id in ("first.jpg", "nested/first.jpg"):
            (self.images / image_id).write_bytes(b"fake image")
        (self.labels / "first.txt").write_text("0 0.5 0.5 0.4 0.2\n", encoding="utf-8")
        (self.labels / "nested/first.txt").write_text("", encoding="utf-8")
        self.detector = Mock(names={0: "person"})
        self.detector.predict.side_effect = [
            [fake_result([[60, 40, 140, 60]], [0], [0.8])],
            [fake_result([[0, 0, 10, 10]], [0], [0.9])],
        ]
        self.cv2 = Mock()
        self.cv2.imread.return_value = SimpleNamespace(shape=(100, 200, 3))

    def run_benchmark(self):
        with patch.object(vision, "_opencv", return_value=self.cv2), patch.object(
            vision, "load_class_names", return_value={0: "person"}
        ), contextlib.redirect_stdout(io.StringIO()):
            return vision.benchmark(
                self.images, self.labels, self.root / "names.yaml", output_dir=self.output,
                detector=self.detector,
            )

    def test_export_preserves_relative_image_ids_and_generates_report(self):
        data = self.run_benchmark()
        saved = json.loads((self.output / "detections.json").read_text(encoding="utf-8"))
        self.assertEqual(data, saved)
        self.assertEqual(saved["ground_truth"][0]["image"], "first.jpg")
        self.assertEqual([r["image"] for r in saved["predictions"]], ["first.jpg", "nested/first.jpg"])
        self.assertEqual(len({r["id"] for r in saved["predictions"]}), 2)
        self.assertEqual(saved["predictions"][0]["class_id"], 0)
        self.assertEqual(saved["metadata"]["image_count"], 2)
        self.assertEqual(saved["metadata"]["collection_cutoff"], 0.01)
        with (self.output / "confidence_metrics.csv").open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 21)
        default = next(row for row in rows if float(row["confidence_threshold"]) == 0.5)
        self.assertEqual((default["tp"], default["fp"], default["fn"]), ("1", "1", "0"))
        self.assertTrue((self.output / "precision_recall_vs_confidence.png").read_bytes().startswith(b"\x89PNG"))
        for call in self.detector.predict.call_args_list:
            self.assertEqual(call.kwargs["conf"], 0.01)
            self.assertEqual(call.kwargs["device"], "cpu")

    def test_class_map_mismatch_stops_inference(self):
        self.detector.names = {0: "bag"}
        with self.assertRaisesRegex(ValueError, "class map"):
            self.run_benchmark()
        self.detector.predict.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_missing_label_does_not_publish_partial_results(self):
        (self.labels / "nested/first.txt").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "first.txt"):
            self.run_benchmark()
        self.assertFalse(self.output.exists())

    def test_unreadable_image_reports_its_path(self):
        self.cv2.imread.return_value = None
        with self.assertRaisesRegex(ValueError, "first.jpg.*decode"):
            self.run_benchmark()

    def test_report_failure_preserves_previous_run(self):
        self.output.mkdir()
        for name in ("detections.json", "confidence_metrics.csv", "precision_recall_vs_confidence.png"):
            (self.output / name).write_bytes(b"previous run")
        with patch("detection_eval.cli.export_report", side_effect=OSError("render failed")):
            with self.assertRaisesRegex(OSError, "render failed"):
                self.run_benchmark()
        self.assertEqual(len(list(self.output.iterdir())), 3)
        for path in self.output.iterdir():
            self.assertEqual(path.read_bytes(), b"previous run")

    def test_output_directory_conflict_preserves_previous_run(self):
        self.output.mkdir()
        (self.output / "detections.json").write_bytes(b"previous detections")
        (self.output / "confidence_metrics.csv").write_bytes(b"previous metrics")
        (self.output / "precision_recall_vs_confidence.png").mkdir()
        with self.assertRaises((OSError, ValueError)):
            self.run_benchmark()
        self.assertEqual((self.output / "detections.json").read_bytes(), b"previous detections")
        self.assertEqual((self.output / "confidence_metrics.csv").read_bytes(), b"previous metrics")
        self.assertTrue((self.output / "precision_recall_vs_confidence.png").is_dir())


class WebcamTests(unittest.TestCase):
    def test_webcam_launches_workspace_with_capture_and_report_paths(self):
        with patch("detection_eval.webcam_ui.run_webcam") as launch:
            vision.webcam(camera=2, capture_dir="photos", labels_dir="labels")
        launch.assert_called_once_with(
            camera=2, model="yolo11n.pt", device="cpu", confidence_threshold=0.25,
            capture_dir=Path("photos"), labels_dir=Path("labels"),
            report_dir=Path("results/coco8"),
        )

    def test_webcam_defaults_to_a_savable_capture_folder(self):
        with patch("detection_eval.webcam_ui.run_webcam") as launch:
            vision.webcam()
        self.assertEqual(launch.call_args.kwargs["capture_dir"], Path("captures"))

    def test_invalid_camera_and_cutoff_do_not_open_workspace(self):
        with patch("detection_eval.webcam_ui.run_webcam") as launch:
            for camera in (-1, True, "0"):
                with self.subTest(camera=camera), self.assertRaises(ValueError):
                    vision.webcam(camera=camera)
            with self.assertRaises(ValueError):
                vision.webcam(confidence_threshold=float("nan"))
        launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
