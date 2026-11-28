"""Exercise the JSON evaluator through its public command-line entry point."""

import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRACTICE_FILE = PROJECT_ROOT / "data" / "practice_detections.json"


class CliTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.temporary_path = Path(self.directory.name)

    def run_cli(self, *arguments):
        environment = os.environ.copy()
        environment["MPLBACKEND"] = "Agg"
        return subprocess.run(
            [sys.executable, "-m", "detection_eval.cli", *map(str, arguments)],
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def write_input(self, data):
        path = self.temporary_path / "detections.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def assert_clean_failure(self, result):
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr.strip())
        self.assertNotIn("Traceback", result.stdout + result.stderr)

    def test_single_run_prints_verified_practice_metrics(self):
        result = self.run_cli(
            PRACTICE_FILE,
            "--confidence-threshold", "0.50",
            "--iou-threshold", "0.50",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        output = result.stdout.lower()
        self.assertRegex(output, r"confidence[^\n]*0\.50")
        self.assertRegex(output, r"iou[^\n]*0\.50")
        self.assertRegex(output, r"\btp\s*[=:]\s*2\b")
        self.assertRegex(output, r"\bfp\s*[=:]\s*2\b")
        self.assertRegex(output, r"\bfn\s*[=:]\s*1\b")
        self.assertRegex(output, r"precision[^\n]*0\.5000")
        self.assertRegex(output, r"recall[^\n]*0\.6667")

    def test_defaults_match_explicit_cutoffs(self):
        default = self.run_cli(PRACTICE_FILE)
        explicit = self.run_cli(
            PRACTICE_FILE,
            "--confidence-threshold", "0.5",
            "--iou-threshold", "0.5",
        )
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertEqual(explicit.returncode, 0, explicit.stderr)
        self.assertEqual(default.stdout, explicit.stdout)

    def test_sweep_exports_all_cutoffs_and_chart(self):
        output_dir = self.temporary_path / "nested" / "report"
        result = self.run_cli(
            PRACTICE_FILE, "--sweep", "--output-dir", output_dir,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        with (output_dir / "confidence_metrics.csv").open(newline="") as file:
            reader = csv.DictReader(file)
            self.assertEqual(
                reader.fieldnames,
                ["confidence_threshold", "iou_threshold", "tp", "fp", "fn",
                 "precision", "recall"],
            )
            rows = list(reader)
        self.assertEqual(len(rows), 21)
        self.assertEqual(
            [float(row["confidence_threshold"]) for row in rows],
            [step / 20 for step in range(21)],
        )
        self.assertTrue(all(float(row["iou_threshold"]) == 0.5 for row in rows))
        boundary = rows[19]
        self.assertEqual(
            tuple(int(boundary[field]) for field in ("tp", "fp", "fn")),
            (1, 0, 2),
        )
        self.assertEqual(float(rows[10]["precision"]), 0.5)
        self.assertAlmostEqual(float(rows[10]["recall"]), 2 / 3)
        chart = output_dir / "precision_recall_vs_confidence.png"
        self.assertGreater(chart.stat().st_size, 100)
        self.assertEqual(chart.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_public_sweep_preserves_inputs_and_boundary_scores(self):
        from detection_eval.cli import evaluate_sweep

        data = json.loads(PRACTICE_FILE.read_text(encoding="utf-8"))
        original = copy.deepcopy(data)
        results = evaluate_sweep(data["ground_truth"], data["predictions"])
        self.assertEqual(len(results), 21)
        self.assertEqual(results[19].confidence_threshold, 0.95)
        self.assertEqual((results[19].tp, results[19].fp, results[19].fn), (1, 0, 2))
        self.assertEqual(data, original)

    def test_missing_file_has_clear_failure(self):
        path = self.temporary_path / "missing.json"
        result = self.run_cli(path)
        self.assert_clean_failure(result)
        self.assertIn("missing.json", result.stderr)

    def test_malformed_json_has_clear_failure(self):
        path = self.temporary_path / "broken.json"
        path.write_text('{"ground_truth": [}', encoding="utf-8")
        result = self.run_cli(path)
        self.assert_clean_failure(result)
        self.assertIn("broken.json", result.stderr)

    def test_invalid_box_identifies_record_or_field(self):
        data = {
            "ground_truth": [
                {"id": "bad-box", "image": "frame", "label": "person",
                 "box": [1, 0, 1, 4]},
            ],
            "predictions": [],
        }
        result = self.run_cli(self.write_input(data))
        self.assert_clean_failure(result)
        self.assertIn("box", result.stderr.lower())
        self.assertRegex(result.stderr, r"bad-box|ground_truth\[0\]")

    def test_nonfinite_confidence_is_rejected(self):
        data = {
            "ground_truth": [],
            "predictions": [
                {"id": "bad-score", "image": "frame", "label": "person",
                 "box": [0, 0, 4, 4], "confidence": float("nan")},
            ],
        }
        result = self.run_cli(self.write_input(data))
        self.assert_clean_failure(result)
        self.assertRegex(result.stderr.lower(), r"confidence|nan|non.finite")

    def test_invalid_thresholds_have_clear_failures(self):
        for flag, value in [
            ("--confidence-threshold", "-0.1"),
            ("--confidence-threshold", "1.1"),
            ("--confidence-threshold", "nan"),
            ("--iou-threshold", "0"),
            ("--iou-threshold", "1.1"),
            ("--iou-threshold", "inf"),
        ]:
            with self.subTest(flag=flag, value=value):
                self.assert_clean_failure(self.run_cli(PRACTICE_FILE, flag, value))

    def test_confidence_flag_and_sweep_are_mutually_exclusive(self):
        result = self.run_cli(
            PRACTICE_FILE, "--sweep", "--confidence-threshold", "0.5",
        )
        self.assert_clean_failure(result)
        self.assertIn("--confidence-threshold", result.stderr)
        self.assertIn("--sweep", result.stderr)


class PublishFilesTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.staging = self.root / "staging"
        self.output = self.root / "output"
        self.staging.mkdir()
        self.output.mkdir()
        self.filenames = ["confidence_metrics.csv", "precision_recall_vs_confidence.png"]
        for name in self.filenames:
            (self.staging / name).write_bytes(b"new " + name.encode())

    def test_destination_directory_conflict_preserves_previous_report(self):
        from detection_eval.cli import publish_files

        previous_csv = self.output / self.filenames[0]
        previous_csv.write_bytes(b"previous CSV")
        (self.output / self.filenames[1]).mkdir()
        with self.assertRaisesRegex(IsADirectoryError, "precision_recall_vs_confidence.png"):
            publish_files(self.staging, self.output, self.filenames)
        self.assertEqual(previous_csv.read_bytes(), b"previous CSV")
        self.assertTrue((self.output / self.filenames[1]).is_dir())

    def test_late_replace_failure_restores_previous_complete_report(self):
        from detection_eval.cli import publish_files

        for name in self.filenames:
            (self.output / name).write_bytes(b"previous " + name.encode())
        original_replace = Path.replace

        def fail_chart_promotion(source, destination):
            if source == self.staging / self.filenames[1]:
                raise OSError("simulated chart promotion failure")
            return original_replace(source, destination)

        with patch("detection_eval.cli.Path.replace", new=fail_chart_promotion):
            with self.assertRaisesRegex(OSError, "simulated chart promotion failure"):
                publish_files(self.staging, self.output, self.filenames)
        for name in self.filenames:
            self.assertEqual((self.output / name).read_bytes(), b"previous " + name.encode())


if __name__ == "__main__":
    unittest.main()
