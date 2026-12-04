"""Known answers for the overlap, matching, label loading and report outputs."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import evaluate as project


ROOT = Path(__file__).resolve().parents[1]


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT / "data/practice_detections.json").read_text())

    def score(self, confidence=0.5, iou=0.5):
        return project.evaluate(self.data["ground_truth"], self.data["predictions"], confidence, iou)

    def test_geometry_cases(self):
        for box, expected in [([0, 0, 4, 4], 1), ([4, 0, 8, 4], 0),
                              ([2, 2, 6, 6], 1 / 7), ([1, 1, 3, 3], 0.25)]:
            self.assertAlmostEqual(project.intersection_over_union([0, 0, 4, 4], box), expected)
            self.assertAlmostEqual(project.intersection_over_union(box, [0, 0, 4, 4]), expected)

    def test_three_practice_results_and_inclusive_cutoffs(self):
        for confidence, iou, counts, precision, recall in [
            (0.5, 0.5, (2, 2, 1), 0.5, 2 / 3),
            (0.4, 0.5, (3, 2, 0), 0.6, 1),
            (0.5, 0.75, (1, 3, 2), 0.25, 1 / 3),
        ]:
            result = self.score(confidence, iou)
            self.assertEqual((result["tp"], result["fp"], result["fn"]), counts)
            self.assertAlmostEqual(result["precision"], precision)
            self.assertAlmostEqual(result["recall"], recall)
        self.assertEqual(self.score(0.7, 2 / 3)["tp"], 2)

    def test_duplicates_class_image_and_empty_predictions(self):
        reference = self.data["ground_truth"][0]
        prediction = self.data["predictions"][0]
        duplicate = dict(prediction, id="duplicate")
        result = project.evaluate([reference], [prediction, duplicate])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))
        for wrong in [dict(prediction, label="bag"), dict(prediction, image="other")]:
            result = project.evaluate([reference], [wrong])
            self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))
        for references, predictions in [([reference], []), ([], []), ([], [prediction])]:
            result = project.evaluate(references, predictions)
            self.assertEqual(result["precision"], 0)
            self.assertEqual(result["recall"], 0)
            self.assertEqual(result["fn"], len(references))

    def test_repeat_runs_ties_and_input_order(self):
        self.data["predictions"][1]["confidence"] = 0.95
        before = json.dumps(self.data)
        result = self.score()
        self.assertEqual(result, self.score())
        self.assertEqual(json.dumps(self.data), before)
        self.data["predictions"].reverse()
        self.data["ground_truth"].reverse()
        self.assertEqual(result, self.score())

    def test_invalid_boxes_scores_and_duplicate_ids(self):
        for box in ([1, 0, 1, 4], [4, 0, 1, 4], [0, 0, float("inf"), 4], [0, 1]):
            with self.assertRaises(ValueError):
                project.validate_box(box)
        for score in (-1, 2, float("nan"), True):
            self.data["predictions"][0]["confidence"] = score
            with self.assertRaises(ValueError):
                project.validate_data(self.data)
        self.data["predictions"] = []
        self.data["ground_truth"].append(self.data["ground_truth"][0])
        with self.assertRaises(ValueError):
            project.validate_data(self.data)

    def test_all_saved_coco8_sweep_results(self):
        data = json.loads((ROOT / "docs/results/coco8-detections.json").read_text())
        project.validate_data(data)
        with (ROOT / "docs/results/coco8-confidence-metrics.csv").open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 21)
        for row in rows:
            result = project.evaluate(data["ground_truth"], data["predictions"],
                                      float(row["confidence_threshold"]), float(row["iou_threshold"]))
            for name in ("tp", "fp", "fn", "precision", "recall"):
                self.assertAlmostEqual(result[name], float(row[name]))

    def test_label_conversion_empty_file_and_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cv2.imwrite(str(root / "photo.jpg"), np.zeros((100, 200, 3), dtype=np.uint8))
            label = root / "photo.txt"
            label.write_text("0 0.5 0.5 0.4 0.2\n")
            detector = Mock(names={0: "person"})
            detector.predict.return_value = [Mock(boxes=[])]
            with patch.object(project, "IMAGE_DIR", root), patch.object(project, "LABEL_DIR", root), \
                    patch("ultralytics.YOLO", return_value=detector):
                data = project.collect_detections()
                self.assertEqual(data["ground_truth"][0]["box"], [60, 40, 140, 60])
                label.write_text("")
                self.assertEqual(project.collect_detections()["ground_truth"], [])
                label.unlink()
                with self.assertRaises(FileNotFoundError):
                    project.collect_detections()

    def test_report_files_and_row_count(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report"
            project.save_report(self.data, output)
            with (output / "confidence_metrics.csv").open() as source:
                self.assertEqual(len(list(csv.DictReader(source))), 21)
            self.assertEqual(json.loads((output / "detections.json").read_text()), self.data)
            self.assertIsNotNone(cv2.imread(str(output / "precision_recall_vs_confidence.png")))


if __name__ == "__main__":
    unittest.main()
