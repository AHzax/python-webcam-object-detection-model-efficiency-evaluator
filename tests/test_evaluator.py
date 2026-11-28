"""Geometry, input validation and one-to-one matching regression checks."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from detection_eval.evaluator import evaluate, validate_dataset
from detection_eval.geometry import intersection_over_union, validate_box


FIXTURE = Path(__file__).resolve().parents[1] / "data" / "practice_detections.json"


def reference(identifier="g1", image="frame", label="person", box=None):
    return {"id": identifier, "image": image, "label": label,
            "box": box if box is not None else [0, 0, 4, 4]}


def prediction(identifier="p1", confidence=0.9, **kwargs):
    return {**reference(identifier=identifier, **kwargs), "confidence": confidence}


class GeometryTests(unittest.TestCase):
    def test_guide_geometry_cases_and_symmetry(self):
        for box_b, expected in (
            ([0, 0, 4, 4], 1.0),
            ([4, 0, 8, 4], 0.0),
            ([2, 2, 6, 6], 1 / 7),
            ([1, 1, 3, 3], 0.25),
            ([5, 5, 9, 9], 0.0),
        ):
            with self.subTest(box_b=box_b):
                self.assertAlmostEqual(intersection_over_union([0, 0, 4, 4], box_b), expected)
                self.assertAlmostEqual(intersection_over_union(box_b, [0, 0, 4, 4]), expected)

    def test_rejects_malformed_boxes_with_field_context(self):
        invalid = [None, "1234", [], [0, 0, 4], [0, 0, 4, 4, 5],
                   [True, 0, 4, 4], ["0", 0, 4, 4], [0, 0, float("nan"), 4],
                   [0, 0, float("inf"), 4], [1, 0, 1, 4], [4, 0, 1, 4],
                   [0, 4, 4, 4], [0, 4, 4, 1]]
        for box in invalid:
            with self.subTest(box=box):
                with self.assertRaisesRegex(ValueError, "example.box"):
                    validate_box(box, "example.box")

    def test_negative_and_fractional_coordinates(self):
        self.assertAlmostEqual(intersection_over_union([-1, -1, 1, 1], [0, 0, 0.5, 0.5]), 0.0625)

    def test_extreme_finite_coordinates(self):
        for size in (1e-300, 1e300):
            with self.subTest(size=size):
                self.assertEqual(intersection_over_union([0, 0, size, size], [0, 0, size, size]), 1.0)
        self.assertEqual(intersection_over_union([-1e308, -1e308, 1e308, 1e308],
                                                [-1e308, -1e308, 1e308, 1e308]), 1.0)
        self.assertEqual(intersection_over_union([-1e308, -1e-308, 1e308, 1e-308],
                                                [-1e-308, -1e308, 1e-308, 1e308]), 0.0)


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_three_expected_result_rows(self):
        for confidence, iou, counts, precision, recall in (
            (0.5, 0.5, (2, 2, 1), 0.5, 2 / 3),
            (0.4, 0.5, (3, 2, 0), 0.6, 1.0),
            (0.5, 0.75, (1, 3, 2), 0.25, 1 / 3),
        ):
            with self.subTest(confidence=confidence, iou=iou):
                result = evaluate(**self.data, confidence_threshold=confidence, iou_threshold=iou)
                self.assertEqual((result.tp, result.fp, result.fn), counts)
                self.assertEqual(result.precision, precision)
                self.assertEqual(result.recall, recall)

    def test_other_image_and_other_class_stay_unmatched(self):
        for change in ({"image": "another-frame"}, {"label": "bag"}):
            with self.subTest(change=change):
                result = evaluate([reference()], [prediction(**change)])
                self.assertEqual((result.tp, result.fp, result.fn), (0, 1, 1))

    def test_duplicate_prediction_is_false_positive(self):
        result = evaluate([reference()], [prediction(), prediction("p2")])
        self.assertEqual((result.tp, result.fp, result.fn), (1, 1, 0))

    def test_exact_confidence_and_iou_cutoffs_qualify(self):
        result = evaluate([reference(box=[0, 0, 2, 2])],
                          [prediction(confidence=0.5, box=[0, 0, 4, 2])])
        self.assertEqual((result.tp, result.fp, result.fn), (1, 0, 0))

    def test_confidence_zero_and_one_and_iou_one(self):
        for confidence in (0.0, 1.0):
            with self.subTest(confidence=confidence):
                result = evaluate([reference()], [prediction(confidence=confidence)], confidence, 1.0)
                self.assertEqual(result.tp, 1)

    def test_empty_arrays_and_zero_denominators(self):
        empty_predictions = evaluate(self.data["ground_truth"], [])
        self.assertEqual((empty_predictions.tp, empty_predictions.fp, empty_predictions.fn), (0, 0, 3))
        self.assertEqual((empty_predictions.precision, empty_predictions.recall), (0.0, 0.0))
        empty_references = evaluate([], self.data["predictions"])
        self.assertEqual((empty_references.tp, empty_references.fp, empty_references.fn), (0, 4, 0))
        both_empty = evaluate([], [])
        self.assertEqual((both_empty.tp, both_empty.fp, both_empty.fn), (0, 0, 0))
        self.assertEqual((both_empty.precision, both_empty.recall), (0.0, 0.0))

    def test_repeated_calls_and_reordered_input_leave_data_intact(self):
        original = deepcopy(self.data)
        first = evaluate(**self.data)
        self.assertEqual(evaluate(**self.data), first)
        self.assertEqual(evaluate(list(reversed(self.data["ground_truth"])),
                                  list(reversed(self.data["predictions"]))), first)
        self.assertEqual(self.data, original)

    def test_equal_iou_uses_reference_id(self):
        references = [reference("b", box=[2, 0, 4, 2]), reference("a", box=[0, 0, 2, 2])]
        predictions = [prediction("p1", 0.95, box=[0, 0, 4, 2]),
                       prediction("p2", 0.9, box=[0, 0, 2, 2])]
        result = evaluate(references, predictions)
        self.assertEqual((result.tp, result.fp, result.fn), (1, 1, 1))
        self.assertEqual(evaluate(list(reversed(references)), predictions), result)

    def test_equal_confidence_uses_prediction_id(self):
        references = [reference("a", box=[0, 0, 2, 2]), reference("b", box=[2, 0, 4, 2])]
        predictions = [prediction("z", 0.9, box=[0, 0, 2, 2]),
                       prediction("a", 0.9, box=[0, 0, 4, 2])]
        result = evaluate(references, predictions)
        self.assertEqual((result.tp, result.fp, result.fn), (1, 1, 1))
        self.assertEqual(evaluate(references, list(reversed(predictions))), result)

    def test_highest_iou_is_preferred_over_reference_id(self):
        references = [reference("a", box=[0, 0, 4, 2]), reference("z", box=[0, 0, 2, 2])]
        predictions = [prediction("p1", 0.95, box=[0, 0, 2, 2]),
                       prediction("p2", 0.9, box=[2, 0, 4, 2])]
        result = evaluate(references, predictions)
        self.assertEqual((result.tp, result.fp, result.fn), (2, 0, 0))

    def test_invalid_thresholds(self):
        for name, invalid_values in (
            ("confidence_threshold", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"]),
            ("iou_threshold", [0, -0.1, 1.1, float("nan"), float("inf"), False, "0.5"]),
        ):
            for value in invalid_values:
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        evaluate([], [], **{name: value})


class DatasetValidationTests(unittest.TestCase):
    def test_requires_object_and_arrays(self):
        for data in (None, [], {}, {"ground_truth": [], "predictions": None},
                     {"ground_truth": {}, "predictions": []}):
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    validate_dataset(data)

    def test_requires_record_objects_and_string_fields(self):
        for field in ("id", "image", "label"):
            for value in (None, 1, True, []):
                record = reference()
                record[field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, field):
                        validate_dataset({"ground_truth": [record], "predictions": []})
        with self.assertRaisesRegex(ValueError, "ground_truth\\[0\\]"):
            validate_dataset({"ground_truth": [None], "predictions": []})

    def test_duplicate_ids_rejected_within_each_array(self):
        for key, records in (("ground_truth", [reference(), reference()]),
                             ("predictions", [prediction(), prediction()])):
            data = {"ground_truth": [], "predictions": []}
            data[key] = records
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "duplicated"):
                    validate_dataset(data)

    def test_same_id_across_arrays_is_allowed(self):
        result = evaluate([reference("same")], [prediction("same")])
        self.assertEqual(result.tp, 1)

    def test_bad_box_names_record_and_field(self):
        bad = reference("broken", box=[0, 0, 0, 4])
        with self.assertRaisesRegex(ValueError, "ground_truth\\[0\\].*broken.*box.*width"):
            evaluate([bad], [])

    def test_invalid_confidence_is_rejected_even_below_cutoff(self):
        for value in (None, -0.1, 1.1, True, "0.9", float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "predictions\\[0\\].*confidence"):
                    evaluate([], [prediction(confidence=value)])

    def test_validated_data_is_a_fresh_copy(self):
        data = {"ground_truth": [reference()], "predictions": [prediction()]}
        validated = validate_dataset(data)
        validated["ground_truth"][0]["box"][0] = -10
        self.assertEqual(data["ground_truth"][0]["box"][0], 0)


if __name__ == "__main__":
    unittest.main()
